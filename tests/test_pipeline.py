import hashlib
import sqlite3

import numpy as np
import pytest

from memret import pipeline
from memret.embed import ModelSpec
from memret.engine import Engine
from memret.hybrid import SHIPPED, FusionConfig
from memret.pipeline import (KEYWORD_ONLY, NOT_RERANKED, PARTIALLY_RERANKED, VECTOR_ONLY, NothingToSearchWith,
                             StoreUnavailable)
from memret.rerank import CostModel, RerankConfig

MODEL = ModelSpec("test/model", "1", 8)
DOCS = ["the cat sat on the mat", "dogs chase cats in the park", "a quiet mat by the door",
        "stock markets fell sharply", "cats and dogs living together", "the park opens at nine",
        "a mat of moss on the stone", "nine lives of a cat"]


def embed(texts):
    rows = [np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).standard_normal(MODEL.dim)
            for t in texts]
    out = np.vstack(rows)
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


def embed_one(q):
    return embed([q])[0]


@pytest.fixture
def engine(tmp_path):
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    o = e.store.owner("a")
    for i, t in enumerate(DOCS):
        e.put(o, "file", f"d{i}", t)
    e.refresh()
    yield e
    e.close()


class FakeEncoder:
    """Scores a chunk 1 if it contains `prefer`, else 0. Counts what it reads."""

    def __init__(self, prefer="moss", batch_size=2, fail=False):
        self.prefer, self.batch_size, self.fail, self.read = prefer, batch_size, fail, 0

    def tokenize(self, pairs):
        return {"input_ids": np.ones((len(pairs), 8), dtype=np.int64), "pairs": list(pairs)}

    def forward(self, encoded):
        if self.fail:
            raise RuntimeError("out of memory")
        self.read += len(encoded["pairs"])
        return np.array([float(self.prefer in d) for _, d in encoded["pairs"]], dtype=np.float32)


def ids(outcome):
    return [r.chunk.id for r in outcome.results]


@pytest.mark.parametrize("config", [SHIPPED, FusionConfig("rrf", depth=5, k=60.0, weight=0.5)])
@pytest.mark.parametrize("query", ["cat mat", "the park", "nothing matches zzz"])
def test_without_reranking_it_returns_exactly_what_engine_search_does(engine, config, query):
    out = pipeline.search(engine, embed_one, query, fusion=config, k=5)
    want = engine.search(query, embed_one(query), config, 5)
    assert ids(out) == [h.chunk.id for h in want]
    assert [r.score for r in out.results] == pytest.approx([h.score for h in want])
    assert out.degraded == () and set(out.timings_ms) >= {"embed_ms", "keyword_ms", "vector_ms", "fuse_ms",
                                                          "fetch_ms", "total_ms"}


def test_a_query_that_cant_be_embedded_is_answered_by_keyword_search_alone(engine):
    def broken(q):
        raise MemoryError("model not loaded")
    out = pipeline.search(engine, broken, "cat mat", fusion=SHIPPED, k=5)
    want = engine.search("cat mat", embed_one("cat mat"), FusionConfig("bm25", depth=SHIPPED.depth), 5)
    assert out.degraded == (KEYWORD_ONLY,)
    assert ids(out) == [h.chunk.id for h in want]
    assert all(r.explanation.vector_rank is None and r.explanation.vector_score is None for r in out.results)


def test_a_keyword_search_failure_leaves_vector_search_to_answer(engine, monkeypatch):
    def broken(*a, **kw):
        raise ValueError("the analyzer choked")
    want = engine.search("cat mat", embed_one("cat mat"), FusionConfig("dense", depth=SHIPPED.depth), 5)
    monkeypatch.setattr(engine, "keyword_candidates", broken)
    out = pipeline.search(engine, embed_one, "cat mat", fusion=SHIPPED, k=5)
    assert out.degraded == (VECTOR_ONLY,)
    assert ids(out) == [h.chunk.id for h in want]
    assert all(r.explanation.keyword_rank is None and r.explanation.keyword_score is None for r in out.results)


def test_with_neither_retriever_there_is_nothing_to_answer_with(engine, monkeypatch):
    monkeypatch.setattr(engine, "keyword_candidates", lambda *a, **kw: (_ for _ in ()).throw(ValueError("x")))
    with pytest.raises(NothingToSearchWith):
        pipeline.search(engine, lambda q: (_ for _ in ()).throw(RuntimeError("y")), "cat", fusion=SHIPPED)


def test_a_disk_error_stops_the_search_instead_of_answering_from_half_a_store(engine, monkeypatch):
    def disk(*a, **kw):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(engine.store, "bm25_arrays", disk)
    with pytest.raises(StoreUnavailable, match="disk I/O error"):
        pipeline.search(engine, embed_one, "cat", fusion=SHIPPED)


def test_query_syntax_from_other_engines_is_just_text_here(engine):
    """Phase 0's F4 was FTS5 rejecting quotes, hyphens or NOT. The keyword index is our own postings table
    (Phase 5), and the analyzer only tokenizes, so no query can be a syntax error: nothing degrades."""
    for q in ['"cat" -mat NOT dogs*', 'cats AND (dogs OR "park"', "NEAR(cat mat)", "'; DROP TABLE chunks; --"]:
        out = pipeline.search(engine, embed_one, q, fusion=SHIPPED, k=3)
        assert out.degraded == () and len(out.results) == 3
    assert engine.store.stats()["chunks"] == len(DOCS)


def test_a_chunk_deleted_between_scoring_and_fetching_is_dropped(engine, monkeypatch):
    first = pipeline.search(engine, embed_one, "cat mat", fusion=SHIPPED, k=5)
    gone = first.results[0].chunk.id
    real = engine.store.chunks
    monkeypatch.setattr(engine.store, "chunks", lambda cids: {c: v for c, v in real(cids).items() if c != gone})
    out = pipeline.search(engine, embed_one, "cat mat", fusion=SHIPPED, k=5)
    assert gone not in ids(out) and ids(out) == ids(first)[1:] + ids(out)[4:]


def test_every_result_is_explained_by_the_stages_that_placed_it(engine):
    query = "cat mat"
    out = pipeline.search(engine, embed_one, query, fusion=SHIPPED, k=8)
    c = engine.candidates(query, embed_one(query), SHIPPED.depth)
    for r in out.results:
        p = int(np.searchsorted(c.docs, r.chunk.id))
        e = r.explanation
        assert e.keyword_score == pytest.approx(c.scores[0, p]) and e.vector_score == pytest.approx(c.scores[1, p])
        assert e.keyword_rank == (int(c.ranks[0, p]) if np.isfinite(c.ranks[0, p]) else None)
        assert e.vector_rank == (int(c.ranks[1, p]) if np.isfinite(c.ranks[1, p]) else None)
        assert e.fused_score == pytest.approx(r.score) and e.rerank_score is None


def test_the_reranker_reorders_the_fused_top_candidates_and_says_so(engine):
    enc = FakeEncoder("moss")
    out = pipeline.search(engine, embed_one, "a mat", fusion=SHIPPED, k=5, encoder=enc,
                          rerank=RerankConfig(candidates=4, max_length=64, weight=1.0))
    plain = pipeline.search(engine, embed_one, "a mat", fusion=SHIPPED, k=5)
    head = [r.chunk.id for r in plain.results[:4]]
    moss = next(r.chunk.id for r in plain.results[:4] if "moss" in r.chunk.text)
    assert out.reranked == out.planned == 4 and enc.read == 4 and out.degraded == ()
    assert ids(out)[0] == moss and sorted(ids(out)[:4]) == sorted(head) and ids(out)[4] == plain.results[4].chunk.id
    assert [r.explanation.rerank_score is not None for r in out.results] == [True] * 4 + [False]


def test_out_of_time_before_the_first_batch_returns_the_fused_order_marked_not_reranked(engine):
    enc = FakeEncoder("moss")
    slow = CostModel(fixed_ms=1000.0, per_token_ms=0.0)  # every batch is predicted to take a second
    out = pipeline.search(engine, embed_one, "a mat", fusion=SHIPPED, k=5, encoder=enc, cost=slow, budget_ms=50,
                          rerank=RerankConfig(candidates=4, max_length=64, weight=1.0))
    plain = pipeline.search(engine, embed_one, "a mat", fusion=SHIPPED, k=5)
    assert out.degraded == (NOT_RERANKED,) and out.reranked == 0 and enc.read == 0
    assert ids(out) == ids(plain)


def test_time_for_one_batch_reranks_the_fused_top_two_and_says_partially(engine):
    enc = FakeEncoder("moss", batch_size=2)

    class OneBatch:  # the first prediction fits, the next ones don't
        calls = 0

        def predict(self, tokens):
            OneBatch.calls += 1
            return 0.0 if OneBatch.calls == 1 else 1e6
    out = pipeline.search(engine, embed_one, "a mat", fusion=SHIPPED, k=5, encoder=enc, cost=OneBatch(),
                          budget_ms=10_000, rerank=RerankConfig(candidates=4, max_length=64, weight=1.0))
    assert out.degraded == (PARTIALLY_RERANKED,) and out.reranked == 2 and out.planned == 4


def test_a_broken_reranker_costs_the_reordering_not_the_answer(engine):
    out = pipeline.search(engine, embed_one, "a mat", fusion=SHIPPED, k=5, encoder=FakeEncoder(fail=True),
                          rerank=RerankConfig(candidates=4, max_length=64, weight=1.0))
    plain = pipeline.search(engine, embed_one, "a mat", fusion=SHIPPED, k=5)
    assert out.degraded == (NOT_RERANKED,) and ids(out) == ids(plain)


def test_owner_and_allowed_filters_reach_both_retrievers(engine):
    other = engine.store.owner("b")
    engine.put(other, "file", "x", "the cat sat on the mat again")
    engine.refresh()
    a = engine.store.owner("a")
    out = pipeline.search(engine, embed_one, "cat mat", fusion=SHIPPED, k=20, owner_id=a)
    assert {r.chunk.owner_id for r in out.results} == {a} and len(out.results) == len(DOCS)
    allowed = np.array(sorted(r.chunk.id for r in out.results[:2]), dtype=np.int64)
    only = pipeline.search(engine, embed_one, "cat mat", fusion=SHIPPED, k=20, owner_id=a, allowed=allowed)
    assert sorted(ids(only)) == allowed.tolist()
