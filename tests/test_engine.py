import time

import numpy as np
import pytest

from memret.bm25 import BM25, InvertedIndex
from memret.dense import ExactIndex
from memret.embed import ModelSpec
from memret.engine import Engine, Lag, StoreInUse, ingest_corpus, whole, word_chunker
from memret.hybrid import SHIPPED, FusionConfig, HybridSearcher
from memret.text import DEFAULT

MODEL = ModelSpec("test/model", "1", 8)
DOCS = [
    "heart rate and pulse",
    "lower your mortgage payment",
    "pulse oximeters measure blood oxygen",
    "ways to reduce heart rate",
    "cats and dogs",
    "the heart of the city",
    "resting pulse rate in athletes",
    "mortgage rates and the heart of lending",
    "heart rate",  # ties with other short heart documents, to exercise tie breaking
    "heart rate",
]
CONFIGS = [SHIPPED, FusionConfig("rrf", depth=3, k=60.0, weight=0.5), FusionConfig("bm25", depth=5),
           FusionConfig("dense", depth=5), FusionConfig("convex", depth=4, weight=0.3, norm="zscore")]


def embed(texts: list[str]) -> np.ndarray:
    """Deterministic fake vectors, so tests need no model."""
    out = np.vstack([np.random.default_rng(abs(hash(t)) % 2**32).standard_normal(MODEL.dim) for t in texts])
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


def query(i: int) -> np.ndarray:
    v = np.random.default_rng(100 + i).standard_normal(MODEL.dim).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def engine(tmp_path):
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed, k1=1.2, b=0.75)
    yield e
    e.close()


@pytest.fixture
def loaded(engine):
    owner = engine.store.owner("bench")
    vectors = embed(DOCS)
    ingest_corpus(engine, owner, [f"d{i}" for i in range(len(DOCS))], DOCS, vectors, batch=4)
    engine.checkpoint()
    phase3 = HybridSearcher(BM25(InvertedIndex([DEFAULT(d) for d in DOCS]), k1=1.2, b=0.75), DEFAULT, ExactIndex(vectors))
    return engine, owner, phase3


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: c.label())
@pytest.mark.parametrize("text", ["heart rate", "pulse oximeters", "mortgage heart", "zebra"])
def test_search_returns_phase_3s_ranking_on_the_same_collection(loaded, config, text):
    engine, _, phase3 = loaded
    q = query(len(text))
    expected = [f"d{i}" for i in phase3.search(text, q, config, k=6)]
    assert [h.chunk.external_id for h in engine.search(text, q, config, k=6)] == expected
    theirs, ours = phase3.candidates(text, q, config.depth), engine.candidates(text, q, config.depth)
    np.testing.assert_array_equal(ours.docs - 1, theirs.docs)
    np.testing.assert_array_equal(ours.scores, theirs.scores)  # bit for bit
    np.testing.assert_array_equal(ours.ranks, theirs.ranks)


def test_forgotten_text_is_never_returned_even_before_the_index_catches_up(loaded):
    engine, owner, _ = loaded
    target = embed(["heart rate and pulse"])[0]
    assert engine.search("heart rate and pulse", target, SHIPPED, k=1)[0].chunk.external_id == "d0"
    engine.forget(owner, "corpus", "d0")  # no checkpoint: d0's vector is still in the index
    assert 1 in engine.index
    hits = engine.search("heart rate and pulse", target, FusionConfig("dense", depth=3), k=3)
    assert "d0" not in [h.chunk.external_id for h in hits] and len(hits) == 3  # and it took no one's place


def test_a_chunk_the_index_hasnt_seen_still_gets_its_true_cosine(loaded):
    engine, owner, _ = loaded
    engine.put(owner, "memory", "fresh", "brand new memory about otters")
    assert len(engine.index) == len(DOCS)  # not checkpointed
    q = embed(["brand new memory about otters"])[0]
    c = engine.candidates("otters", q, 5)
    fresh = int(np.flatnonzero(c.docs == len(DOCS) + 1)[0])
    assert c.scores[1, fresh] == pytest.approx(1.0, abs=1e-6)
    assert engine.search("otters", q, SHIPPED, k=1)[0].chunk.external_id == "fresh"


def test_search_can_be_limited_to_one_owner(engine):
    a, b = engine.store.owner("a"), engine.store.owner("b")
    engine.put(a, "memory", "m", "the deploy went to staging")
    engine.put(b, "memory", "m", "the deploy went to production")
    engine.checkpoint()
    q = embed(["the deploy went to production"])[0]
    hits = engine.search("deploy production", q, SHIPPED, k=5, owner_id=a)
    assert [h.chunk.owner_id for h in hits] == [a]


def test_prepare_embeds_only_texts_the_store_has_never_seen(tmp_path):
    seen: list[list[str]] = []

    def counting(texts):
        seen.append(list(texts))
        return embed(texts)

    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, counting)
    o = e.store.owner("a")
    chunker = word_chunker(3, 0)
    e.put(o, "file", "x", "one two three four five six", chunker)
    e.put(o, "file", "y", "one two three seven", chunker)  # first chunk already stored
    e.close()
    assert seen == [["four five six", "one two three"], ["seven"]]


def test_word_chunker_covers_the_text_with_overlap():
    text = "a b c d e f g"
    spans = word_chunker(3, 1)(text)
    assert [text[a:b] for a, b in spans] == ["a b c", "c d e", "e f g"]
    assert whole(text) == [(0, len(text))]


def test_reopening_recovers_writes_that_were_never_checkpointed(tmp_path):
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    o = e.store.owner("a")
    e.put(o, "file", "x", "kept")
    e.checkpoint()
    e.put(o, "file", "y", "written after the checkpoint")
    e.forget(o, "file", "x")
    e.close()
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    assert (e.recovery.how, e.recovery.replayed) == ("loaded", 2)
    assert e.index.ids.tolist() == [2]
    e.close()


@pytest.mark.parametrize("erase", [False, True])
def test_erase_takes_the_vector_out_of_the_index_file_and_the_log(tmp_path, erase):
    """Without erase the forgotten vector is still in the index file (and old pages in the WAL); with it, nowhere.

    The erase=False case is the control: it shows this test can see a leftover vector at all.
    """
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    o = e.store.owner("a")
    e.put(o, "file", "keep", "ordinary text about rivers")
    e.put(o, "file", "secret", "zqxjv marker text")
    e.checkpoint()
    secret = embed(["zqxjv marker text"])[0].tobytes()
    assert secret in (tmp_path / "m.index").read_bytes()
    e.forget(o, "file", "secret", erase=erase)
    on_disk = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    e.close()
    holding = sorted(name for name, data in on_disk.items() if secret in data or b"zqxjv" in data)
    if erase:
        assert holding == []
    else:
        assert "m.index" in holding


def test_retrying_an_interrupted_erase_finishes_it(tmp_path):
    from memret.vector_store import VectorIndex
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    o = e.store.owner("a")
    e.put(o, "file", "secret", "zqxjv marker text")
    e.checkpoint()
    e.forget(o, "file", "secret")  # as if killed just after the delete committed
    assert 1 in VectorIndex.load(tmp_path / "m.index")
    assert e.forget(o, "file", "secret", erase=True).document_id is None  # the retry: nothing left to delete...
    assert len(VectorIndex.load(tmp_path / "m.index")) == 0  # ...but the erase still ran
    e.close()


def test_a_second_engine_on_the_same_store_is_refused(tmp_path):
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    with pytest.raises(StoreInUse):
        Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    e.close()
    Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed).close()  # free once closed


def test_a_failed_open_releases_the_store(tmp_path, monkeypatch):
    import memret.engine as engine_module

    def broken(store, path):
        raise RuntimeError("recovery failed")
    monkeypatch.setattr(engine_module, "recover", broken)
    with pytest.raises(RuntimeError, match="recovery failed"):
        Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    monkeypatch.undo()
    Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed).close()


def test_lag_counts_rows_the_index_hasnt_applied_and_how_old_the_oldest_is(engine):
    assert engine.lag() == Lag(0, None)
    o = engine.store.owner("a")
    before = time.time()
    engine.put(o, "file", "x", "first text")
    after = time.time()
    assert engine.lag().rows == 1  # one 'index' row
    engine.put(o, "file", "x", "replaced text")
    assert engine.lag().rows == 3  # plus 'unindex' the old chunk and 'index' the new one
    # The oldest row was written between `before` and `after`, stamped in whole seconds (rounded down).
    # Bounds from the clock, not a guess at how long a put takes: a busy machine made a +-1 s guess flaky.
    assert 30 <= engine.lag(now=after + 30).oldest_seconds <= after + 30 - int(before)
    engine.checkpoint()
    assert engine.lag() == Lag(0, None)


def test_lag_is_zero_after_reopening_because_recovery_catches_up(tmp_path):
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    e.put(e.store.owner("a"), "file", "x", "never checkpointed")
    assert e.lag().rows == 1
    e.close()
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    assert e.lag() == Lag(0, None)
    e.close()
