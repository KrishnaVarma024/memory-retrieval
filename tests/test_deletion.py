"""Phase 0's gate: deletion you can prove.

A unique marker string is planted in an owner's document, in a chat turn, and
(through extraction) in a fact derived from that turn. Both owners store the
same passage word for word, so the two share one cached embedding (the test
checks that they do before it forgets anything). Everything is checkpointed,
so the marker is in the vector index file too. Then the first owner's data is forgotten through the
API, and the test looks for the marker every way it could come back:

- the API: search (by keyword and by the exact vector), recall, facts;
- every row of every table, and the keyword index's terms;
- the in-memory copy of the keyword index, which must still equal SQLite's;
- the vector index, in memory and on disk;
- every file in the store's folder, byte by byte: the database, its
  write-ahead log and shared-memory file, the index file. The needles are the
  marker, every term the analyzer makes of it, the exact bytes of each
  forgotten chunk's vector, the cache key of each forgotten text and the
  content hash of each forgotten document;
- every log record, from every logger at every level.

The other owner's copy of the shared passage must survive: its cached vector
loses one reference, not its row, and it is still found by both retrievers.
"""

import hashlib
import logging
import secrets
import string
import unicodedata

import pytest
from fastapi.testclient import TestClient
from fakes import FakeEncoder, FakeModels, wait_ready

from memret.api import create_app
from memret.extract import ScriptedExtractor, make_fact
from memret.rerank import RerankConfig
from memret.service import Service, Settings
from memret.store import cache_key

SHARED = "the quarterly planning meeting moved to the large conference room"


def marker() -> str:
    return "zq" + "".join(secrets.choice(string.ascii_lowercase) for _ in range(14)) + "x"


def needles(service, texts: list[str], chunk_ids: list[int], doc_ids: list[int], mark: str) -> dict[str, bytes]:
    """Every form the forgotten data could take on disk, by name."""
    engine = service.engine
    out = {"marker": mark.encode()}
    for term in engine.analyzer(mark):
        out[f"term {term}"] = term.encode()
    ids, vectors = engine.store.vectors(chunk_ids)
    for cid, vec in zip(ids.tolist(), vectors):
        out[f"vector of chunk {cid}"] = vec.astype("float32").tobytes()
    for text in texts:
        out[f"cache key of {text[:30]!r}"] = cache_key(engine.store.model.fingerprint, text).encode()
    for doc_id, (h,) in zip(doc_ids, [engine.store.con.execute(
            "SELECT content_hash FROM documents WHERE id = ?", (d,)).fetchone() for d in doc_ids]):
        out[f"content hash of document {doc_id}"] = h.encode()
    return out


def leaks(home, found: dict[str, bytes]) -> dict[str, list[str]]:
    return {p.name: [name for name, needle in found.items() if needle in p.read_bytes()]
            for p in sorted(home.iterdir()) if p.is_file() and any(n in p.read_bytes() for n in found.values())}


@pytest.mark.parametrize("how", ["piece by piece", "the whole owner"])
def test_a_forgotten_marker_is_gone_from_every_answer_row_index_cache_and_file(tmp_path, caplog, how):
    mark = marker()
    note = (f"Private: the launch code name is {mark} and nobody outside the team may know it. "
            f"Also, {SHARED}. More filler so the note spans several chunks of twelve words each.")
    said = f"remember that my locker combination is {mark}"
    script = {("s", 0): [make_fact(f"Locker combination is {mark}")]}
    service = Service(Settings(home=tmp_path / "home", chunk_words=12, chunk_overlap=2, maintain_every_s=60,
                               rerank=RerankConfig(candidates=4, max_length=64, weight=1.0)),
                      FakeModels(encoder=FakeEncoder()), extractor=ScriptedExtractor(script))
    caplog.set_level(logging.DEBUG)  # every logger, every level: a leak can come through any of them
    with TestClient(create_app(service)) as c:
        wait_ready(c)
        c.post("/v1/documents", json={"owner": "alice", "external_id": "notes/secret.md", "text": note})
        c.post("/v1/turns", json={"owner": "alice", "session_id": "s", "position": 0, "role": "user", "text": said,
                                  "occurred_at": "2026-01-05T10:00:00Z"})
        c.post("/v1/documents", json={"owner": "alice", "external_id": "notes/other.md",
                                      "text": "an unrelated note about lunch on fridays"})
        c.post("/v1/documents", json={"owner": "alice", "external_id": "notes/shared.md", "text": SHARED})
        c.post("/v1/documents", json={"owner": "bob", "external_id": "shared.md", "text": SHARED})
        assert c.portal.call(service.extract_once) == {"done": 1}

        def on_engine(fn):
            return c.portal.call(service._store, fn)

        def alices():  # alice's chunks holding the marker, and the forgotten texts and documents
            con = service.engine.store.con
            rows = con.execute("SELECT c.id, c.text, c.document_id FROM chunks c JOIN owners o ON o.id = c.owner_id "
                               "WHERE o.external_id = 'alice' AND c.text LIKE ?", (f"%{mark}%",)).fetchall()
            secret_doc = con.execute("SELECT d.id FROM documents d JOIN owners o ON o.id = d.owner_id WHERE "
                                     "o.external_id = 'alice' AND d.external_id = 'notes/secret.md'").fetchone()[0]
            all_secret = con.execute("SELECT id, text FROM chunks WHERE document_id = ?", (secret_doc,)).fetchall()
            return rows, all_secret, secret_doc
        marked, secret_chunks, secret_doc = on_engine(alices)
        shared_key = cache_key(service.engine.store.model.fingerprint, SHARED)

        def shared_refs():
            return on_engine(lambda: service.engine.store.con.execute(
                "SELECT ref_count FROM embedding_cache WHERE key = ?", (shared_key,)).fetchone())
        assert shared_refs() == (2,)  # one cached vector, really shared: otherwise the check on Bob proves nothing
        assert len(marked) == 3  # the note's chunk, the turn, the extracted fact
        on_engine(service.engine.checkpoint)  # the marker's vectors are in the index file now
        assert mark.encode() in (tmp_path / "home" / "memory.sqlite").read_bytes() or \
            mark.encode() in (tmp_path / "home" / "memory.sqlite-wal").read_bytes()
        forgotten_texts = sorted({t for _, t, _ in marked} | {t for _, t in secret_chunks if t != SHARED})
        forgotten_ids = sorted({i for i, _, _ in marked} | {i for i, t in secret_chunks if t != SHARED})
        docs = sorted({d for _, _, d in marked})
        found = on_engine(lambda: needles(service, forgotten_texts, forgotten_ids, docs, mark))
        assert set(leaks(tmp_path / "home", found)) >= {"memory.index"}  # planted: the test can see it

        if how == "piece by piece":
            assert c.delete("/v1/documents", params={"owner": "alice", "external_id": "notes/secret.md"}).json() == \
                {"deleted": True, "erased": True}
            assert c.delete("/v1/turns", params={"owner": "alice", "session_id": "s", "position": 0}).json() == \
                {"deleted": True, "erased": True}
            assert c.delete("/v1/documents", params={"owner": "alice", "external_id": "notes/shared.md"}).json() == \
                {"deleted": True, "erased": True}
        else:
            assert c.delete("/v1/owners", params={"owner": "alice"}).json() == {"deleted": True, "erased": True}

        # The files, the moment the forget returns: a crash now must not leave the marker on disk. (Checking
        # only after a clean shutdown would miss a broken erase: shutdown saves the index file anyway.)
        assert leaks(tmp_path / "home", found) == {}

        # The API: by keyword, by the exact vector of each forgotten chunk, as a fact.
        for query in [mark, "launch code name", "locker combination"] + forgotten_texts:
            body = c.post("/v1/search", json={"owner": "alice", "query": query, "k": 50}).json()
            assert all(mark not in r["text"] for r in body["results"]), query
        assert all(mark not in m["text"] for m in c.post("/v1/recall", json={"owner": "alice", "query": "locker"})
                   .json()["memories"])
        assert all(mark not in f["text"] for f in c.get("/v1/facts", params={"owner": "alice"}).json()["facts"])

        # Every row of every table, and the vector index in memory.
        def rows_with_marker():
            con = service.engine.store.con
            tables = [t for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            return {t: n for t in tables if (n := sum(mark in repr(r) for r in con.execute(f"SELECT * FROM {t}")))}
        assert on_engine(rows_with_marker) == {}
        assert not set(forgotten_ids) & set(on_engine(lambda: service.engine.index.ids.tolist()))
        assert on_engine(service.engine.store.postings_problems) == []  # the in-memory keyword copy let go too
        assert on_engine(lambda: service.engine.store.con.execute(
            "SELECT count(*) FROM terms WHERE term IN (%s)" % ",".join("?" * len(service.engine.analyzer(mark))),
            service.engine.analyzer(mark)).fetchone()[0]) == 0

        # Bob's copy of the shared passage: still found by both retrievers, its cache row one reference lighter.
        bob = c.post("/v1/search", json={"owner": "bob", "query": SHARED}).json()["results"]
        assert bob and bob[0]["text"] == SHARED
        assert bob[0]["explanation"]["keyword_rank"] == 1 and bob[0]["explanation"]["vector_rank"] == 1
        assert shared_refs() == (1,)

    # And again after the service shut down: closing must not bring anything back.
    assert leaks(tmp_path / "home", found) == {}
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert mark not in logged and "launch code" not in logged
    assert unicodedata.normalize("NFC", note) and hashlib.sha256(note.encode()).hexdigest() not in logged
