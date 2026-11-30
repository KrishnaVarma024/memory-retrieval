import sqlite3

import numpy as np
import pytest

from memret.bm25 import BM25, InvertedIndex
from memret.embed import ModelSpec
from memret.store import NewDocument, Store, cache_key, content_hash
from memret.text import DEFAULT

MODEL = ModelSpec("test/model", "1", 4)
TEXTS = [
    "heart rate and pulse",
    "lower your mortgage payment",
    "pulse oximeters measure blood oxygen",
    "",  # no terms at all: BM25's length average must skip it, as Phase 1 does
    "ways to reduce heart rate heart rate",
    "the heart of the city",
]


def vec(i: int) -> np.ndarray:
    v = np.random.default_rng(i).standard_normal(MODEL.dim).astype(np.float32)
    return v / np.linalg.norm(v)


def doc(owner: int, ext: str, text: str, spans=None, vectors=None, source: str = "file") -> NewDocument:
    spans = spans or [(0, len(text))]
    vectors = np.vstack([vec(hash((ext, a)) % 2**32) for a, _ in spans]) if vectors is None else vectors
    return NewDocument(owner, source, ext, text, spans, vectors)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "m.sqlite", MODEL)
    yield s
    s.close()


def rows(store: Store, sql: str) -> list[tuple]:
    return store.con.execute(sql).fetchall()


def test_reopening_keeps_the_schema_and_refuses_an_unknown_version(tmp_path):
    s = Store(tmp_path / "m.sqlite", MODEL)
    s.put_document(doc(s.owner("a"), "x", "kept across opens"))
    s.close()
    s = Store(tmp_path / "m.sqlite", MODEL)
    assert s.stats()["chunks"] == 1
    s.con.execute("PRAGMA user_version = 99")
    s.close()
    with pytest.raises(RuntimeError, match="schema version 99"):
        Store(tmp_path / "m.sqlite", MODEL)


def test_the_connection_is_set_up_for_durability(store):
    assert store.con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert store.con.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL
    assert store.con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert store.con.execute("PRAGMA secure_delete").fetchone()[0] == 1
    assert store.con.execute("PRAGMA fullfsync").fetchone()[0] == 1


def test_a_model_registered_with_another_dimension_is_refused(tmp_path):
    Store(tmp_path / "m.sqlite", MODEL).close()
    with pytest.raises(ValueError, match="dim 4"):
        Store(tmp_path / "m.sqlite", ModelSpec("test/model", "1", 8))


def test_owner_is_created_once(store):
    assert store.owner("agent-1") == store.owner("agent-1") != store.owner("agent-2")


def test_put_inserts_then_recognises_the_same_text_then_replaces(store):
    o = store.owner("a")
    first = store.put_document(doc(o, "notes", "deployed to staging"))
    assert first.status == "inserted" and len(first.chunk_ids) == 1
    same = store.put_document(doc(o, "notes", "deployed to staging"))
    assert same.status == "unchanged" and same.chunk_ids == first.chunk_ids
    assert len(rows(store, "SELECT * FROM outbox")) == 1  # nothing to redo for the same text
    new = store.put_document(doc(o, "notes", "deployed to production"))
    assert new.status == "replaced" and new.removed == first.chunk_ids
    assert set(new.chunk_ids).isdisjoint(first.chunk_ids)
    assert [r[0] for r in rows(store, "SELECT text FROM chunks")] == ["deployed to production"]
    assert rows(store, "SELECT op, payload FROM outbox ORDER BY id")[1:] == [
        ("unindex", f'{{"chunks": [{first.chunk_ids[0]}]}}'), ("index", f'{{"chunks": [{new.chunk_ids[0]}]}}')]
    assert "stage" not in {t for (t,) in rows(store, "SELECT term FROM terms")}  # the old text left no terms


def test_documents_are_told_apart_by_owner_source_and_id(store):
    a, b = store.owner("a"), store.owner("b")
    store.put_documents([doc(a, "x", "one"), doc(b, "x", "two"), doc(a, "x", "three", source="chat")])
    assert len(rows(store, "SELECT * FROM documents")) == 3


def test_bad_documents_are_refused_before_anything_is_written(store):
    o = store.owner("a")
    with pytest.raises(ValueError, match="unknown source"):
        store.put_document(doc(o, "x", "text", source="email"))
    with pytest.raises(ValueError, match="vector per chunk"):
        store.put_document(doc(o, "x", "text", vectors=np.zeros((2, MODEL.dim), np.float32)))
    with pytest.raises(ValueError, match="outside"):
        store.put_document(doc(o, "x", "text", spans=[(0, 99)]))
    assert rows(store, "SELECT count(*) FROM documents") == [(0,)]


def test_a_failed_transaction_leaves_nothing_behind(store):
    o = store.owner("a")
    store.put_document(doc(o, "keep", "pulse rate"))
    before = {t: rows(store, f"SELECT * FROM {t} ORDER BY 1") for t in ("documents", "chunks", "terms", "postings", "outbox")}
    with pytest.raises(sqlite3.IntegrityError):  # no owner 9999: a foreign-key error after two documents went in
        store.put_documents([doc(o, "new", "brand new words"), doc(o, "bad", "pulse oximeter"),
                             doc(9999, "x", "no such owner")])
    assert {t: rows(store, f"SELECT * FROM {t} ORDER BY 1") for t in before} == before
    # and the store's own cache of term ids forgot what the failed transaction created
    store.put_document(doc(o, "after", "brand new words"))
    assert store.bm25_scores(DEFAULT("brand"), 1.2, 0.75)


def test_forget_removes_the_document_and_everything_derived_from_it(store):
    o = store.owner("a")
    kept = store.put_document(doc(o, "kept", "heart rate"))
    gone = store.put_document(doc(o, "gone", "heart oximeter"))
    result = store.forget(o, "file", "gone")
    assert result.removed == gone.chunk_ids
    assert rows(store, "SELECT external_id FROM documents") == [("kept",)]
    assert rows(store, "SELECT term, df FROM terms ORDER BY term") == [("heart", 1), ("rate", 1)]
    assert rows(store, "SELECT DISTINCT chunk_id FROM postings") == [(kept.chunk_ids[0],)]
    assert store.stats() == {"chunks": 1, "nonempty": 1, "total_terms": 2}
    assert len(rows(store, "SELECT * FROM embedding_cache")) == 1
    assert rows(store, "SELECT op FROM outbox ORDER BY id DESC LIMIT 1") == [("unindex",)]
    assert store.forget(o, "file", "gone").document_id is None  # forgetting twice is harmless


def test_a_shared_vector_lives_until_its_last_chunk_goes(store):
    o = store.owner("a")
    v = vec(7)[None, :]
    store.put_documents([doc(o, "one", "same words", vectors=v), doc(o, "two", "same words", vectors=v)])
    assert rows(store, "SELECT ref_count FROM embedding_cache") == [(2,)]
    store.forget(o, "file", "one")
    assert rows(store, "SELECT ref_count FROM embedding_cache") == [(1,)]
    store.forget(o, "file", "two")
    assert rows(store, "SELECT count(*) FROM embedding_cache") == [(0,)]


def test_cached_vectors_are_found_by_text(store):
    o = store.owner("a")
    v = vec(3)[None, :]
    store.put_document(doc(o, "x", "remember me", vectors=v))
    found = store.cached_vectors(["remember me", "never stored"])
    assert list(found) == ["remember me"]
    np.testing.assert_array_equal(found["remember me"], v[0])
    key = rows(store, "SELECT key FROM embedding_cache")[0][0]
    assert key == cache_key(MODEL.fingerprint, "remember me")


def test_chunk_ids_are_never_reused(store):
    o = store.owner("a")
    first = store.put_document(doc(o, "x", "first")).chunk_ids[0]
    store.forget(o, "file", "x")
    assert store.put_document(doc(o, "y", "second")).chunk_ids[0] > first


def test_bm25_scores_match_phase_1_exactly_including_after_deletes(store):
    o = store.owner("a")
    results = store.put_documents([doc(o, f"d{i}", t) for i, t in enumerate(TEXTS)])
    store.forget(o, "file", "d1")
    store.put_document(doc(o, "d2", "pulse oximeters and heart monitors"))  # replaced: new chunk id, new length
    live = {r[0]: r[1] for r in rows(store, "SELECT c.id, c.text FROM chunks c ORDER BY c.id")}
    ids = sorted(live)
    phase1 = BM25(InvertedIndex([DEFAULT(live[i]) for i in ids]), k1=0.9, b=0.4)
    for query in ("heart rate", "pulse pulse oximeters", "mortgage", "the heart of heart rate", "nothing matches"):
        terms = DEFAULT(query)
        theirs = phase1.scores(terms)
        ours = store.bm25_scores(terms, 0.9, 0.4)
        assert ours == {ids[i]: float(s) for i, s in enumerate(theirs) if s > 0}  # equal to the last bit
    assert results[3].chunk_ids  # the empty text is still a chunk, just one no query can match


def test_live_filters_by_owner_and_existence(store):
    a, b = store.owner("a"), store.owner("b")
    ra = store.put_document(doc(a, "x", "mine")).chunk_ids[0]
    rb = store.put_document(doc(b, "x", "theirs")).chunk_ids[0]
    assert store.live([ra, rb, 999]) == {ra, rb}
    assert store.live([ra, rb], a) == {ra}


def test_chunks_and_vectors_read_back_what_was_written(store):
    o = store.owner("a")
    text = "first part. second part."
    v = np.vstack([vec(1), vec(2)])
    r = store.put_document(doc(o, "x", text, spans=[(0, 11), (12, len(text))], vectors=v))
    chunks = store.chunks(list(r.chunk_ids))
    assert [chunks[i].text for i in r.chunk_ids] == ["first part.", "second part."]
    assert chunks[r.chunk_ids[1]].start_char == 12 and chunks[r.chunk_ids[1]].external_id == "x"
    ids, vectors = store.vectors(list(r.chunk_ids) + [999])
    assert ids.tolist() == list(r.chunk_ids)
    np.testing.assert_array_equal(vectors, v)


def test_content_hash_ignores_unicode_normal_form():
    assert content_hash("café") == content_hash("café") != content_hash("cafe")


@pytest.mark.parametrize("secure", [True, False])
def test_forgotten_text_leaves_the_files_only_with_secure_delete(tmp_path, secure):
    """The point of secure_delete: deleted bytes are zeroed, not just unlinked from the b-tree.

    The control (secure_delete off) shows the test can see leftover bytes at all.
    """
    s = Store(tmp_path / "m.sqlite", MODEL, secure_delete=secure)
    o = s.owner("a")
    s.put_document(doc(o, "keep", "ordinary text " * 50))
    s.put_document(doc(o, "secret", "zqxjv-marker-8841 " * 20))
    s.forget(o, "file", "secret", checkpoint=True)  # also folds the WAL into the main file and empties it
    on_disk = b"".join(p.read_bytes() for p in tmp_path.iterdir() if p.name.startswith("m.sqlite"))
    s.close()
    assert (b"zqxjv-marker-8841" in on_disk) is (not secure)
