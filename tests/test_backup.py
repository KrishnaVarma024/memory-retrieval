import sqlite3
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient
from fakes import MODEL, FakeModels, embed, wait_ready

from memret.api import create_app
from memret.backup import backup_database, drill, restore, table_counts
from memret.engine import Engine, StoreInUse
from memret.hybrid import SHIPPED
from memret.memory import Memory
from memret.service import Service, Settings


def open_engine(home):
    home.mkdir(parents=True, exist_ok=True)
    return Engine.open(home / "memory.sqlite", home / "memory.index", MODEL, embed)


def test_a_backup_taken_during_writes_is_one_consistent_moment(tmp_path):
    """The writer keeps committing while the backup runs; every document in the copy is whole.

    How many writes land during the backup depends on the machine (10 to 16 here, measured with 200 and 2,000
    documents), so the test doesn't assert a number: it asserts that whatever the copy holds is whole."""
    engine = open_engine(tmp_path / "live")
    owner = engine.store.owner("u")
    for i in range(200):
        engine.put(owner, "file", f"d{i}", f"document {i} " + "word " * 50)
    done = threading.Event()
    result = {}

    def take():
        result.update(backup_database(tmp_path / "live" / "memory.sqlite", tmp_path / "b.sqlite"))
        done.set()
    t = threading.Thread(target=take)
    t.start()
    i = 200
    while not done.is_set() and i < 2000:
        engine.put(owner, "file", f"d{i}", f"document {i} " + "word " * 50)
        i += 1
    t.join()
    engine.close()
    assert result["integrity"] == "ok"
    con = sqlite3.connect(tmp_path / "b.sqlite")
    docs = con.execute("SELECT count(*) FROM documents").fetchone()[0]
    torn = con.execute("SELECT count(*) FROM documents d WHERE NOT EXISTS "
                       "(SELECT 1 FROM chunks c WHERE c.document_id = d.id)").fetchone()[0]
    unembedded = con.execute("SELECT count(*) FROM chunks c WHERE NOT EXISTS "
                             "(SELECT 1 FROM chunk_embeddings e WHERE e.chunk_id = c.id)").fetchone()[0]
    con.close()
    assert docs >= 200 and torn == 0 and unembedded == 0


def test_a_restore_brings_back_the_moment_of_the_backup_and_rebuilds_the_index(tmp_path):
    live = tmp_path / "live"
    engine = open_engine(live)
    owner = engine.store.owner("u")
    engine.put(owner, "file", "a", "the cat sat on the mat")
    engine.put(owner, "file", "b", "stock markets fell sharply")
    engine.checkpoint()
    backup_database(live / "memory.sqlite", tmp_path / "b.sqlite")
    engine.put(owner, "file", "c", "a document written after the backup")
    engine.forget(owner, "file", "a", erase=True)
    engine.close()

    restore(tmp_path / "b.sqlite", live)
    engine = open_engine(live)
    try:
        assert engine.recovery.how == "rebuilt: no index file"
        ids = {r[0] for r in engine.store.con.execute("SELECT external_id FROM documents")}
        assert ids == {"a", "b"}
        hits = engine.search("cat mat", embed(["cat mat"])[0], SHIPPED, 1, engine.store.owner_id("u"))
        assert hits[0].chunk.external_id == "a"
    finally:
        engine.close()


def test_restore_refuses_while_the_store_is_open(tmp_path):
    engine = open_engine(tmp_path / "live")
    backup_database(tmp_path / "live" / "memory.sqlite", tmp_path / "b.sqlite")
    try:
        with pytest.raises(StoreInUse):
            restore(tmp_path / "b.sqlite", tmp_path / "live")
    finally:
        engine.close()


def test_a_damaged_backup_is_refused_before_anything_is_replaced(tmp_path):
    engine = open_engine(tmp_path / "live")
    engine.put(engine.store.owner("u"), "file", "a", "the cat sat on the mat " * 200)
    engine.close()
    backup_database(tmp_path / "live" / "memory.sqlite", tmp_path / "b.sqlite")
    data = bytearray((tmp_path / "b.sqlite").read_bytes())
    data[4096:8192] = b"\xff" * 4096  # page 2 overwritten with junk
    (tmp_path / "b.sqlite").write_bytes(bytes(data))
    before = (tmp_path / "live" / "memory.sqlite").read_bytes()
    with pytest.raises(RuntimeError, match="integrity"):
        restore(tmp_path / "b.sqlite", tmp_path / "live")
    assert (tmp_path / "live" / "memory.sqlite").read_bytes() == before


def test_the_drill_backs_up_restores_and_checks_a_store_in_use(tmp_path):
    engine = open_engine(tmp_path / "live")
    memory = Memory(engine)
    owner = engine.store.owner("u")
    for i in range(30):
        engine.put(owner, "file", f"d{i}", f"note {i} about topic {i % 5}")
    try:
        report = drill(tmp_path / "live", tmp_path / "drill", MODEL, embed,
                       ["note about topic 1", "topic 3"], owner="u")
    finally:
        engine.close()
    assert report.passed and report.counts_match and report.memory_problems == [] and report.searches_ok == 2
    assert report.counts["documents"] == 30 and report.recovery == "rebuilt: no index file"
    assert memory is not None


def test_an_erase_a_backup_blocks_is_finished_by_maintenance(tmp_path):
    """A backup holds a read snapshot of the log, so the erase can't truncate it yet. The forget still
    commits at once; the service says erased: false, and maintenance finishes the job once the reader is gone."""
    service = Service(Settings(home=tmp_path / "home", maintain_every_s=0.05), FakeModels())
    with TestClient(create_app(service)) as c:
        wait_ready(c)
        c.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": "zqxjv marker text"})
        reader = sqlite3.connect(tmp_path / "home" / "memory.sqlite")
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM chunks").fetchone()  # a snapshot, as a backup in progress holds
        out = c.delete("/v1/documents", params={"owner": "u", "external_id": "a"}).json()
        assert out == {"deleted": True, "erased": False} and c.get("/health").json()["erase_pending"] is True
        reader.rollback()
        reader.close()
        for _ in range(200):
            if "erase_pending" not in c.get("/health").json():
                break
            threading.Event().wait(0.02)
        assert "erase_pending" not in c.get("/health").json()
    assert b"zqxjv" not in (tmp_path / "home" / "memory.sqlite").read_bytes()


def test_the_service_backs_itself_up_while_serving(tmp_path):
    with TestClient(create_app(Service(Settings(home=tmp_path / "home"), FakeModels()))) as c:
        wait_ready(c)
        c.post("/v1/documents", json={"owner": "u", "external_id": "a", "text": "the cat sat on the mat"})
        r = c.post("/v1/admin/backup")
        assert r.status_code == 201 and r.json()["integrity"] == "ok"
        assert c.post("/v1/search", json={"owner": "u", "query": "cat"}).json()["results"]
    counts = table_counts(r.json()["path"])
    assert counts["documents"] == 1 and counts["owners"] == 1
    assert np.isfinite(r.json()["seconds"])
