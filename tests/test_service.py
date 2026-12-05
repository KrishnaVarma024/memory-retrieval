import asyncio
import socket
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient
from fakes import FakeEncoder, FakeModels, wait_ready

from memret.api import create_app
from memret.extract import ScriptedExtractor, make_fact
from memret.rerank import CostModel, RerankConfig
from memret.service import Overloaded, Service, Settings, TimedOut

RERANK = RerankConfig(candidates=4, max_length=64, weight=1.0)
NOTES = ("We deployed the billing service to Frankfurt on Tuesday. " * 3 +
         "The rollback plan uses the blue cluster. " * 2 + "Lunch is at noon on Fridays.")


def settings(tmp_path, **kw):
    kw.setdefault("rerank", RERANK)
    kw.setdefault("maintain_every_s", 0.05)
    return Settings(home=tmp_path / "home", chunk_words=12, chunk_overlap=2, **kw)


@pytest.fixture
def client(tmp_path):
    app = create_app(Service(settings(tmp_path), FakeModels(encoder=FakeEncoder())))
    with TestClient(app) as c:
        wait_ready(c)
        yield c


def turn(session, position, text, at, role="user", owner="u"):
    return {"owner": owner, "session_id": session, "position": position, "role": role, "text": text,
            "occurred_at": at}


def test_until_ready_every_route_answers_503_with_retry_after(tmp_path):
    gate = threading.Event()
    with TestClient(create_app(Service(settings(tmp_path), FakeModels(gate=gate)))) as c:
        r = c.get("/health")
        assert r.status_code == 503 and r.headers["retry-after"] == "1" and r.json()["status"] == "starting"
        r = c.post("/v1/search", json={"owner": "u", "query": "x"})
        assert r.status_code == 503 and r.json()["error"] == "not_ready" and r.headers["retry-after"] == "1"
        gate.set()
        assert wait_ready(c)["status"] == "ready"
        assert c.post("/v1/search", json={"owner": "u", "query": "x"}).status_code == 200


def test_a_document_is_searchable_at_once_with_provenance_an_explanation_and_timings(client):
    r = client.post("/v1/documents", json={"owner": "u", "external_id": "notes/ops.md", "text": NOTES})
    assert r.status_code == 201 and r.json()["chunks"] > 1
    r = client.post("/v1/search", json={"owner": "u", "query": "rollback blue cluster", "k": 3},
                    headers={"X-Request-ID": "abc-123"})
    body = r.json()
    assert r.status_code == 200 and r.headers["x-request-id"] == "abc-123" == body["request_id"]
    top = body["results"][0]
    p = top["provenance"]
    assert "rollback" in top["text"] and p["external_id"] == "notes/ops.md" and p["source"] == "file"
    assert NOTES[p["start_char"]:p["end_char"]] == top["text"]
    assert set(top["explanation"]) == {"keyword_rank", "vector_rank", "keyword_score", "vector_score",
                                       "fused_score", "rerank_score"}
    assert body["degraded"] == [] and body["reranked"] == body["planned"] > 0
    assert {"queue_ms", "embed_ms", "refresh_ms", "keyword_ms", "vector_ms", "fuse_ms", "fetch_ms", "rerank_ms",
            "total_ms"} <= set(body["timings_ms"])


def test_storing_the_same_document_twice_changes_nothing_so_a_retry_is_safe(client):
    doc = {"owner": "u", "external_id": "a", "text": NOTES}
    first, again = client.post("/v1/documents", json=doc), client.post("/v1/documents", json=doc)
    assert (first.status_code, again.status_code) == (201, 200)
    assert again.json()["status"] == "unchanged" and again.json()["document_id"] == first.json()["document_id"]


@pytest.mark.parametrize("path,body,field", [
    ("/v1/search", {"query": "x"}, "owner"),
    ("/v1/search", {"owner": "u", "query": "x", "k": 0}, "k"),
    ("/v1/search", {"owner": "u", "query": "x", "sources": ["web"]}, "sources.0"),
    ("/v1/search", {"owner": "u", "query": "x", "since": "last week"}, "since"),
    ("/v1/turns", turn("s", 0, "hi", "yesterday"), "occurred_at"),
    ("/v1/turns", dict(turn("s", 0, "hi", "2026-01-01"), role="system"), "role"),
    ("/v1/documents", {"owner": "u", "external_id": "a", "text": ""}, "text"),
])
def test_bad_input_gets_a_422_naming_the_field(client, path, body, field):
    r = client.post(path, json=body)
    assert r.status_code == 422 and field in [f["field"] for f in r.json()["fields"]]
    assert r.json()["request_id"] == r.headers["x-request-id"]


def test_a_query_that_cant_be_embedded_is_answered_by_keywords_and_says_so(tmp_path):
    models = FakeModels(encoder=FakeEncoder())
    with TestClient(create_app(Service(settings(tmp_path), models))) as c:
        wait_ready(c)
        c.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": NOTES})
        models.fail = True
        body = c.post("/v1/search", json={"owner": "u", "query": "rollback cluster"}).json()
    assert body["degraded"] == ["keyword_only"] and "rollback" in body["results"][0]["text"]
    assert all(r["explanation"]["vector_rank"] is None for r in body["results"])


def test_a_broken_reranker_returns_the_fused_order_and_says_so(tmp_path):
    with TestClient(create_app(Service(settings(tmp_path), FakeModels(encoder=FakeEncoder(fail=True))))) as c:
        wait_ready(c)
        c.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": NOTES})
        body = c.post("/v1/search", json={"owner": "u", "query": "rollback cluster"}).json()
    assert body["degraded"] == ["not_reranked"] and body["reranked"] == 0 and body["results"]


def test_a_reranker_that_wont_fit_the_budget_is_skipped_and_the_search_says_so(tmp_path):
    slow = CostModel(fixed_ms=10_000.0, per_token_ms=0.0)
    with TestClient(create_app(Service(settings(tmp_path), FakeModels(encoder=FakeEncoder(), cost=slow)))) as c:
        wait_ready(c)
        c.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": NOTES})
        body = c.post("/v1/search", json={"owner": "u", "query": "rollback", "budget_ms": 250}).json()
        assert body["degraded"] == ["not_reranked"]
        assert c.post("/v1/search", json={"owner": "u", "query": "rollback", "rerank": False}).json()["degraded"] == []


def test_a_disk_error_is_a_503_with_the_request_id_and_no_partial_answer(client, monkeypatch):
    client.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": NOTES})

    def disk(*a, **kw):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(client.app.state.service.engine.store, "bm25_arrays", disk)
    r = client.post("/v1/search", json={"owner": "u", "query": "rollback"})
    assert r.status_code == 503 and r.json()["error"] == "store_unavailable" and "results" not in r.json()
    assert r.json()["request_id"] == r.headers["x-request-id"] and r.headers["retry-after"] == "5"


def test_chat_turns_are_searchable_within_a_time_window_with_their_session(client):
    for i, (text, at) in enumerate([("we talked about the Frankfurt deploy", "2026-03-01T10:00:00Z"),
                                    ("the Frankfurt deploy slipped to Thursday", "2026-03-05T10:00:00Z"),
                                    ("Frankfurt deploy is done", "2026-03-09T10:00:00Z")]):
        assert client.post("/v1/turns", json=turn("s1", i, text, at)).status_code == 201
    body = client.post("/v1/search", json={"owner": "u", "query": "Frankfurt deploy", "sources": ["chat"],
                                          "since": "2026-03-03", "until": "2026-03-07"}).json()
    assert [r["text"] for r in body["results"]] == ["the Frankfurt deploy slipped to Thursday"]
    p = body["results"][0]["provenance"]
    assert (p["session_id"], p["position"], p["role"], p["occurred_at"]) == ("s1", 1, "user", "2026-03-05T10:00:00Z")


def test_a_turn_that_exists_with_other_text_is_a_409_and_the_same_text_is_unchanged(client):
    assert client.post("/v1/turns", json=turn("s", 0, "hello", "2026-01-01")).status_code == 201
    again = client.post("/v1/turns", json=turn("s", 0, "hello", "2026-01-01"))
    assert again.status_code == 200 and again.json()["status"] == "unchanged"
    assert client.post("/v1/turns", json=turn("s", 0, "goodbye", "2026-01-01")).status_code == 409


def test_facts_change_over_time_through_the_api(tmp_path):
    script = {("s", 0): [make_fact("Lives in Boston", "home_city", "boston")],
              ("s", 1): [make_fact("Lives in Atlanta", "home_city", "atlanta")]}
    service = Service(settings(tmp_path), FakeModels(), extractor=ScriptedExtractor(script),
                      clock=lambda: "2026-06-01T00:00:00Z")
    with TestClient(create_app(service)) as c:
        wait_ready(c)
        r = c.post("/v1/turns", json=turn("s", 0, "I live in Boston", "2026-01-10T09:00:00Z"))
        assert r.json()["extraction"] == "pending"
        assert c.post("/v1/turns", json=turn("s", 1, "Moved to Atlanta!", "2026-03-20T09:00:00Z")).status_code == 201
        assert c.post("/v1/turns", json=turn("s", 2, "sounds good", "2026-03-20T09:01:00Z",
                                             role="assistant")).json()["extraction"] == "skipped"
        assert c.portal.call(service.extract_once) == {"done": 2}
        now = c.get("/v1/facts", params={"owner": "u"}).json()["facts"]
        then = c.get("/v1/facts", params={"owner": "u", "as_of": "2026-02-01"}).json()["facts"]
        assert [f["value"] for f in now] == ["atlanta"] and [f["value"] for f in then] == ["boston"]
        hits = c.post("/v1/recall", json={"owner": "u", "query": "where does the user live"}).json()["memories"]
        assert [m["value"] for m in hits] == ["atlanta"]
        history = c.get("/v1/facts/history", params={"owner": "u", "slot": "home_city"}).json()["history"]
        assert [h["value"] for h in history] == ["boston", "atlanta"]


def test_a_stranger_gets_empty_results_and_is_not_created_by_asking(client):
    for path, body, key in [("/v1/search", {"owner": "nobody", "query": "x"}, "results"),
                            ("/v1/recall", {"owner": "nobody", "query": "x"}, "memories")]:
        r = client.post(path, json=body)
        assert r.status_code == 200 and r.json()[key] == []
    assert client.get("/v1/facts", params={"owner": "nobody"}).json() == {"facts": []}
    service = client.app.state.service
    assert client.portal.call(service._store, lambda: service.engine.store.owner_id("nobody")) is None


def test_forgetting_a_document_deletes_and_erases_it_and_a_second_forget_finds_nothing(client):
    client.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": NOTES})
    r = client.delete("/v1/documents", params={"owner": "u", "external_id": "a"})
    assert r.json() == {"deleted": True, "erased": True}
    assert client.post("/v1/search", json={"owner": "u", "query": "rollback"}).json()["results"] == []
    assert client.delete("/v1/documents", params={"owner": "u", "external_id": "a"}).json() == \
        {"deleted": False, "erased": None}


def test_health_reports_what_to_alert_on(client):
    client.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": NOTES})
    client.post("/v1/search", json={"owner": "u", "query": "rollback"})
    h = client.get("/health").json()
    assert h["status"] == "ready" and h["recovery"]["how"].startswith("rebuilt")
    assert h["admission"] == {"running": 0, "waiting": 0, "max_running": 4, "max_waiting": 32}
    assert h["counts"]["ingest"] == 1 and h["counts"]["search"] == 1 and set(h["index_lag"]) == {"rows", "oldest_seconds"}


def test_by_default_nothing_leaves_the_machine(tmp_path, monkeypatch):
    """Phase 0's privacy rule: with no language model configured, the service makes no network call."""
    attempts = []

    def refuse(self, address, *a, **kw):
        attempts.append(address)
        raise OSError("network calls are not allowed in this test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: attempts.append(a) or (_ for _ in ()).throw(OSError()))
    with TestClient(create_app(Service(settings(tmp_path), FakeModels(encoder=FakeEncoder())))) as c:
        wait_ready(c)
        c.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": NOTES})
        c.post("/v1/turns", json=turn("s", 0, "I moved to Atlanta", "2026-01-01"))
        c.post("/v1/search", json={"owner": "u", "query": "Atlanta"})
        c.delete("/v1/owners", params={"owner": "u"})
    assert attempts == []


# ----- straight to the service: concurrency, deadlines, threads -----------------------------------

def run(coro_fn, tmp_path, models, **kw):
    async def main():
        service = Service(settings(tmp_path, **kw), models)
        await service.start()
        try:
            return await coro_fn(service)
        finally:
            await service.stop()
    return asyncio.run(main())


def test_back_pressure_refuses_at_once_what_it_cannot_queue(tmp_path):
    models = FakeModels(delay=0.3)

    async def burst(service):
        await service.ingest("u", "file", "a", NOTES)

        async def one():
            t = time.perf_counter()
            try:
                await service.search("u", "rollback", rerank=False)
                return "ok", time.perf_counter() - t
            except Overloaded:
                return "overloaded", time.perf_counter() - t
        return await asyncio.gather(*[one() for _ in range(6)])
    out = run(burst, tmp_path, models, max_running=1, max_waiting=1)
    assert sorted(o for o, _ in out) == ["ok", "ok"] + ["overloaded"] * 4
    assert max(s for o, s in out if o == "overloaded") < 0.05  # refused at once, not after waiting


def test_a_request_past_its_deadline_times_out_and_the_service_keeps_working(tmp_path):
    models = FakeModels()

    async def slow_then_fast(service):
        await service.ingest("u", "file", "a", NOTES)
        models.delay = 0.5
        with pytest.raises(TimedOut):
            await service.search("u", "rollback", rerank=False)
        models.delay = 0.0
        await asyncio.sleep(0.6)  # the abandoned embedding finishes in the background
        return await service.search("u", "rollback", rerank=False)
    out = run(slow_then_fast, tmp_path, models, timeout_s=0.2)
    assert out["results"] and out["degraded"] == []


def test_a_write_that_timed_out_after_committing_is_found_done_by_its_retry(tmp_path):
    async def go(service):
        real = service.engine.store.put_document

        def slow_put(doc):
            time.sleep(0.4)
            return real(doc)
        service.engine.store.put_document = slow_put
        with pytest.raises(TimedOut):
            await service.ingest("u", "file", "a", NOTES)
        await asyncio.sleep(0.5)  # the commit was already on the engine thread: it finishes
        service.engine.store.put_document = real
        return await service.ingest("u", "file", "a", NOTES)
    assert run(go, tmp_path, FakeModels(), timeout_s=0.2)["status"] == "unchanged"


def test_models_run_only_on_the_models_thread_and_the_store_only_on_the_engine_thread(tmp_path):
    """The store half is enforced by SQLite itself: a connection used from a thread other than the one that
    opened it raises ProgrammingError, so every passing store call here ran on the engine thread."""
    models = FakeModels(encoder=FakeEncoder())

    async def go(service):
        await service.ingest("u", "file", "a", NOTES)
        await service.remember("u", "s", 0, "user", "I live in Boston", "2026-01-01")
        await service.search("u", "rollback")
        await service.recall("u", "where")
        await service.forget_owner("u")
    run(go, tmp_path, models)
    assert models.threads and all(t.startswith("models") for t in models.threads)
    assert models.encoder.threads and all(t.startswith("models") for t in models.encoder.threads)
