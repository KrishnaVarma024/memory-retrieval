import time

import pytest
from fastapi.testclient import TestClient
from fakes import MODEL, FakeEncoder, FakeModels, embed, wait_ready

from memret.api import create_app
from memret.embed import ModelSpec
from memret.engine import Engine
from memret.hybrid import SHIPPED
from memret.migrate import snapshot_index
from memret.rerank import RerankConfig
from memret.service import Service, Settings
from memret.store import ModelChanged, ModelMismatch, NewDocument

NEW = ModelSpec("test/model-b", "2", 12)
TOPICS = ["billing", "rollback", "frankfurt", "lunch", "oncall", "budget", "hiring", "launch", "security", "travel"]


def doc(i):
    return f"note {i} about {TOPICS[i % 10]} and {TOPICS[(i * 3) % 10]}"


def factory(name):
    assert name == NEW.name
    return FakeModels(spec=NEW, delay=0.002)


def make(tmp_path, models=None):
    s = Settings(home=tmp_path / "home", maintain_every_s=0.02,
                 rerank=RerankConfig(candidates=4, max_length=64, weight=1.0))
    return Service(s, models or FakeModels(encoder=FakeEncoder()), model_factory=factory)


def test_search_keeps_answering_through_backfill_switch_and_rollback(tmp_path):
    service = make(tmp_path)
    with TestClient(create_app(service)) as c:
        wait_ready(c)
        for i in range(40):
            c.post("/v1/documents", json={"owner": "u", "external_id": f"d{i}", "text": doc(i)})
        assert c.post("/v1/admin/migration", json={"model": NEW.name, "batch": 3}).status_code == 202

        # While it backfills: every search is answered, by the old model, undegraded; writes keep landing.
        seen, written = set(), []
        for i in range(400):
            state = c.get("/v1/admin/migration").json()["state"]
            seen.add(state)
            if state == "ready":
                break
            body = c.post("/v1/search", json={"owner": "u", "query": TOPICS[i % 10]}).json()
            assert body["degraded"] == [] and body["results"], body
            if i % 5 == 0:
                written.append(f"w{i}")
                c.post("/v1/documents", json={"owner": "u", "external_id": f"w{i}", "text": f"written during {i}"})
        assert "backfilling" in seen and state == "ready" and written
        assert c.get("/health").json()["model"] == MODEL.fingerprint

        # Writes after the candidate was built, with maintenance running: the outbox rows it needs are kept.
        for j in range(3):
            c.post("/v1/documents", json={"owner": "u", "external_id": f"late{j}", "text": f"a late note {j}"})
        time.sleep(0.1)

        judged = [{"owner": "u", "query": doc(i), "relevant": [f"d{i}"]} for i in range(5)]
        cmp = c.post("/v1/admin/migration/compare", json={"queries": judged, "k": 5}).json()
        assert cmp["judged"] == 5 and cmp["new_ndcg"] == pytest.approx(1.0) and cmp["better"] + cmp["tied"] == 5

        switched = c.post("/v1/admin/migration/switch").json()
        assert switched["active"] == NEW.fingerprint and switched["chunks"] == 40 + len(written) + 3
        assert c.get("/health").json()["model"] == NEW.fingerprint
        for ext in written + ["late0"]:  # written during the migration: found by the new model's vector search
            text = f"written during {ext[1:]}" if ext.startswith("w") else "a late note 0"
            top = c.post("/v1/search", json={"owner": "u", "query": text, "rerank": False}).json()["results"][0]
            assert top["provenance"]["external_id"] == ext and top["explanation"]["vector_rank"] == 1

        c.post("/v1/documents", json={"owner": "u", "external_id": "after", "text": "written after the switch"})
        back = c.post("/v1/admin/migration/rollback").json()
        assert back["active"] == MODEL.fingerprint and back["embedded_at_switch"] + back["chunks"] > 0
        top = c.post("/v1/search", json={"owner": "u", "query": "written after the switch", "rerank": False}).json()
        assert top["results"][0]["provenance"]["external_id"] == "after"
        assert top["results"][0]["explanation"]["vector_rank"] == 1

        finished = c.post("/v1/admin/migration/finish").json()
        assert finished["retired"] == NEW.fingerprint and finished["vectors_deleted"] == 40 + len(written) + 4
        models = {m["name"]: m["status"] for m in c.portal.call(service._store, service.engine.store.embedding_models)}
        assert models == {MODEL.fingerprint: "active", NEW.fingerprint: "retired"}
        assert c.portal.call(service._store, lambda: service.engine.store.con.execute(
            "SELECT count(*) FROM embedding_cache WHERE model_id = 2").fetchone()[0]) == 0


def test_a_search_whose_query_was_embedded_by_the_old_model_answers_keyword_only(tmp_path):
    service = make(tmp_path)
    with TestClient(create_app(service)) as c:
        wait_ready(c)
        c.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": "billing runs in Frankfurt"})
        timings = {}
        old_vector = embed(["billing"])[0]
        retrieved = c.portal.call(service._store, service._retrieve, "u", "billing", old_vector, 5, None, None, None,
                                  timings, "some/other-model@1|cls|max512|l2")
    assert retrieved.degraded == ["keyword_only"] and len(retrieved.order) == 1
    assert service.counts["model_switched_mid_search"] == 1


def test_a_document_embedded_under_the_old_model_is_refused_after_a_switch(tmp_path):
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    owner = e.store.owner("u")
    e.put(owner, "file", "a", "first note")
    stale = e.plan(owner, "file", "b", "planned before the switch")
    model_id = e.store.register_model(NEW)
    e.store.add_embeddings(NEW, model_id, [(c, t, embed([t], NEW.dim)[0]) for c, t in e.store.missing_embeddings(model_id, 10)])
    e.switch_model(NEW, lambda t: embed(t, NEW.dim), snapshot_index(tmp_path / "m.sqlite", NEW, model_id))
    with pytest.raises(ModelChanged):
        e.store.put_document(stale.finish(embed(list(stale.todo))))
    # Untagged, only the vectors' size can give it away: caught here (8 vs 12 dimensions), not for two models
    # of one size. That is why the service tags every document with the model it was planned under.
    with pytest.raises(ValueError, match="12-d vector"):
        e.store.put_document(NewDocument(owner, "file", "c", "x", [(0, 1)], embed(["x"])))
    e.close()


def test_a_crash_after_the_switch_rebuilds_the_index_for_the_new_model_and_the_old_one_is_refused(tmp_path):
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    owner = e.store.owner("u")
    for i in range(10):
        e.put(owner, "file", f"d{i}", doc(i))
    e.checkpoint()  # the index file is the old model's
    model_id = e.store.register_model(NEW)
    e.store.add_embeddings(NEW, model_id, [(c, t, embed([t], NEW.dim)[0]) for c, t in e.store.missing_embeddings(model_id, 100)])
    e.switch_model(NEW, lambda t: embed(t, NEW.dim), snapshot_index(tmp_path / "m.sqlite", NEW, model_id))
    e.close()  # a crash before the new index was saved
    with pytest.raises(ModelMismatch):
        Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", NEW, lambda t: embed(t, NEW.dim))
    try:
        assert e.recovery.how == "rebuilt: built with a different embedding model" and len(e.index) == 10
        hits = e.search(doc(3), embed([doc(3)], NEW.dim)[0], SHIPPED, 1, owner)
        assert hits[0].chunk.external_id == "d3"
    finally:
        e.close()


def test_a_migration_stopped_midway_resumes_where_it_left_off(tmp_path):
    def slow_factory(name):
        return FakeModels(spec=NEW, delay=0.02)
    service = make(tmp_path)
    service.model_factory = slow_factory
    with TestClient(create_app(service)) as c:
        wait_ready(c)
        for i in range(60):
            c.post("/v1/documents", json={"owner": "u", "external_id": f"d{i}", "text": doc(i)})
        c.post("/v1/admin/migration", json={"model": NEW.name, "batch": 5})
        while c.get("/v1/admin/migration").json()["backfilled"] < 10:
            time.sleep(0.01)
    first = service.migration.backfilled  # the service stopped mid-backfill
    assert 10 <= first < 60

    again = make(tmp_path)
    again.model_factory = slow_factory
    with TestClient(create_app(again)) as c:
        wait_ready(c)
        c.post("/v1/admin/migration", json={"model": NEW.name, "batch": 5})
        while c.get("/v1/admin/migration").json()["state"] != "ready":
            time.sleep(0.01)
        status = c.get("/v1/admin/migration").json()
    assert first + status["backfilled"] == 60 and status["candidate_chunks"] == 60


def test_switching_before_the_backfill_is_done_is_a_409(tmp_path):
    service = make(tmp_path)
    service.model_factory = lambda name: FakeModels(spec=NEW, delay=0.05)
    with TestClient(create_app(service)) as c:
        wait_ready(c)
        for i in range(20):
            c.post("/v1/documents", json={"owner": "u", "external_id": f"d{i}", "text": doc(i)})
        c.post("/v1/admin/migration", json={"model": NEW.name, "batch": 2})
        r = c.post("/v1/admin/migration/switch")
        assert r.status_code == 409 and r.json()["error"] == "migration_not_ready"
        assert c.post("/v1/admin/migration", json={"model": NEW.name}).status_code == 409  # one at a time
