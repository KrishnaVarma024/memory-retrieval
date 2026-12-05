"""The reranker's logic: blending, reordering, the score cache, the cost model and the time budget.

Everything except the last two tests runs without torch: the searcher is driven
by a fake encoder whose scores and costs are known in advance.
"""

import numpy as np
import pytest

import memret.rerank as rr
from memret.bm25 import BM25, InvertedIndex
from memret.dense import ExactIndex
from memret.hybrid import SHIPPED, HybridSearcher, fuse_scored
from memret.rerank import (CostModel, PairScoreCache, RerankConfig, RerankedSearcher, SearchResult, blend,
                           fit_cost_model, rerank)
from memret.text import DEFAULT

DOCS = [
    "heart rate and pulse",
    "lower your mortgage payment",
    "pulse oximeters measure blood oxygen",
    "ways to reduce heart rate",
    "cats and dogs",
    "the heart of the city",
    "resting pulse rate in athletes",
    "mortgage rates and the heart of lending",
]


# ----- reordering ---------------------------------------------------------------------------------------------

def test_weight_zero_leaves_the_fused_order_alone():
    docs, fused = np.array([7, 3, 5, 1]), np.array([0.9, 0.8, 0.8, 0.1])
    assert rerank(docs, fused, np.array([0.0, 5.0, 1.0]), 0.0).tolist() == [7, 3, 5, 1]


def test_weight_one_follows_the_reranker_and_keeps_the_rest_behind():
    docs, fused = np.array([7, 3, 5, 1, 9]), np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    out = rerank(docs, fused, np.array([-2.0, 4.0, 1.0]), 1.0)
    assert out.tolist() == [3, 5, 7, 1, 9]  # first three reordered; 1 and 9 untouched behind them


def test_equal_blended_scores_keep_the_fused_order():
    docs, fused = np.array([4, 2, 8]), np.array([3.0, 2.0, 1.0])
    assert rerank(docs, fused, np.array([1.0, 1.0, 1.0]), 1.0).tolist() == [4, 2, 8]


def test_blending_trades_the_two_orders_off():
    docs, fused = np.array([0, 1]), np.array([1.0, 0.0])  # fused: 0 before 1
    ce = np.array([0.0, 1.0])  # reranker: 1 before 0
    assert rerank(docs, fused, ce, 0.4).tolist() == [0, 1]
    assert rerank(docs, fused, ce, 0.6).tolist() == [1, 0]


def test_blend_puts_both_scores_on_zero_to_one_first():
    out = blend(np.array([-10.0, 0.0, 10.0]), np.array([0.5, 0.6, 0.7]), 0.5)
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(blend(np.array([3.0, 3.0]), np.array([1.0, 0.0]), 1.0), [0.0, 0.0])


def test_no_scores_means_no_change_and_too_many_is_an_error():
    docs = np.array([1, 2])
    assert rerank(docs, np.array([1.0, 0.0]), np.empty(0), 1.0).tolist() == [1, 2]
    with pytest.raises(ValueError):
        rerank(docs, np.array([1.0, 0.0]), np.zeros(3), 1.0)


def test_config_validates_its_fields():
    assert RerankConfig(20, 128, 0.7).label() == "top 20, 128 tokens, reranker weight 0.7"
    for bad in ((0, 128, 1.0), (10, 4, 1.0), (10, 128, 1.5)):
        with pytest.raises(ValueError):
            RerankConfig(*bad)


# ----- the score cache ----------------------------------------------------------------------------------------

class Scorer:
    def __init__(self):
        self.calls = []

    def __call__(self, pairs):
        self.calls.append(list(pairs))
        return np.array([len(q) * 10 + len(d) for q, d in pairs], dtype=np.float32)


def test_the_key_cannot_be_fooled_by_moving_text_between_query_and_document():
    cache = PairScoreCache("m")
    assert cache.key(("ab", "c")) != cache.key(("a", "bc"))
    assert cache.key(("a\x00b", "c")) != cache.key(("a", "b\x00c"))
    assert PairScoreCache("m").key(("q", "d")) != PairScoreCache("other").key(("q", "d"))


def test_scores_are_computed_once_and_survive_a_restart(tmp_path):
    scorer = Scorer()
    pairs = [("q1", "doc a"), ("q2", "doc bb"), ("q1", "doc a")]
    first = PairScoreCache("model@rev|max128", tmp_path).scores(pairs, scorer)
    assert first.tolist() == [25.0, 26.0, 25.0]
    assert scorer.calls == [[("q1", "doc a"), ("q2", "doc bb")]]  # the repeated pair is computed once
    again = PairScoreCache("model@rev|max128", tmp_path).scores(pairs, scorer)
    assert again.tolist() == first.tolist() and len(scorer.calls) == 1  # all from disk


def test_the_fingerprint_names_model_revision_and_length():
    fp = rr.MINILM_L6.fingerprint(256)
    assert rr.MINILM_L6.name in fp and rr.MINILM_L6.revision in fp and "max256" in fp
    assert rr.MINILM_L6.fingerprint(128) != fp


# ----- cost model and budget, with a fake encoder and a fake clock -----------------------------------------------

class Clock:
    """Stands in for time.perf_counter: time moves only when the fake encoder works."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeEncoder:
    """Scores a pair by a fixed table; each forward pass costs fixed + per-token milliseconds on the fake clock."""

    def __init__(self, clock, scores, *, batch_size=2, max_length=16, fixed_ms=5.0, per_token_ms=1.0):
        self.clock, self.scores, self.batch_size, self.max_length = clock, scores, batch_size, max_length
        self.fixed_ms, self.per_token_ms, self.forwards = fixed_ms, per_token_ms, 0

    def tokenize(self, pairs):
        width = min(self.max_length, max(len(q.split()) + len(d.split()) + 3 for q, d in pairs))
        return {"input_ids": np.zeros((len(pairs), width)), "pairs": list(pairs)}

    def forward(self, encoded):
        self.forwards += 1
        self.clock.now += (self.fixed_ms + self.per_token_ms * encoded["input_ids"].size) / 1000
        return np.array([self.scores.get(d, 0.0) for _, d in encoded["pairs"]], dtype=np.float32)


@pytest.fixture
def hybrid():
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((len(DOCS), 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return HybridSearcher(BM25(InvertedIndex([DEFAULT(d) for d in DOCS])), DEFAULT, ExactIndex(vectors))


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(rr.time, "perf_counter", c)
    return c


def query_vector():
    v = np.random.default_rng(1).standard_normal(8).astype(np.float32)
    return v / np.linalg.norm(v)


def table():
    """Reranker scores that reverse the documents' positions: the last document is best."""
    return {d: float(i) for i, d in enumerate(DOCS)}


def test_the_cost_model_recovers_the_cost_line(clock):
    enc = FakeEncoder(clock, {}, batch_size=4, fixed_ms=7.0, per_token_ms=0.5)
    model = fit_cost_model(enc, [("heart rate", d) for d in DOCS])
    assert model.fixed_ms == pytest.approx(7.0, abs=1e-6) and model.per_token_ms == pytest.approx(0.5, abs=1e-9)
    assert model.predict(100) == pytest.approx(57.0)


def test_a_margin_plans_for_the_slow_batches_not_the_typical_ones(clock):
    class Jittery(FakeEncoder):  # every fifth pass takes 1.6 times as long
        def forward(self, encoded):
            out = super().forward(encoded)
            if self.forwards % 5 == 0:
                self.clock.now += 0.6 * (self.fixed_ms + self.per_token_ms * encoded["input_ids"].size) / 1000
            return out
    pairs = [("heart rate", d) for d in DOCS]
    plain = fit_cost_model(Jittery(clock, {}, batch_size=4, fixed_ms=7.0, per_token_ms=0.5), pairs)
    careful = fit_cost_model(Jittery(clock, {}, batch_size=4, fixed_ms=7.0, per_token_ms=0.5), pairs,
                             margin_quantile=0.95)
    assert plain.margin == 1.0 and careful.margin > 1.3
    assert careful.predict(100) == pytest.approx(careful.margin * (careful.fixed_ms + 100 * careful.per_token_ms))


def test_without_a_budget_the_searcher_matches_reranking_offline(hybrid, clock):
    enc = FakeEncoder(clock, table())
    config = RerankConfig(candidates=4, max_length=16, weight=1.0)
    res = RerankedSearcher(hybrid, DOCS, enc, config).search("heart rate pulse", query_vector(), k=6)
    docs, fused = fuse_scored(hybrid.candidates("heart rate pulse", query_vector(), SHIPPED.depth), SHIPPED, 6)
    expected = rerank(docs, fused, np.array([table()[DOCS[d]] for d in docs[:4]]), 1.0)
    assert res.docs.tolist() == expected[:6].tolist()
    assert (res.status, res.reranked, res.planned, enc.forwards) == ("reranked", 4, 4, 2)


def test_a_budget_too_small_for_any_batch_returns_the_fused_order(hybrid, clock):
    enc = FakeEncoder(clock, table())
    searcher = RerankedSearcher(hybrid, DOCS, enc, RerankConfig(4, 16), cost=CostModel(5.0, 1.0))
    res = searcher.search("heart rate pulse", query_vector(), k=4, budget_ms=10.0)
    fused = fuse_scored(hybrid.candidates("heart rate pulse", query_vector(), SHIPPED.depth), SHIPPED, 4)[0]
    assert res.status == "not_reranked" and res.reranked == 0 and enc.forwards == 0
    assert res.docs.tolist() == fused.tolist()


def test_a_budget_for_one_batch_reranks_the_first_batch_only(hybrid, clock):
    enc = FakeEncoder(clock, table())
    cost = CostModel(enc.fixed_ms, enc.per_token_ms)  # a perfect model of the fake's cost
    docs, fused = fuse_scored(hybrid.candidates("heart rate pulse", query_vector(), SHIPPED.depth), SHIPPED, 4)
    batches = [[("heart rate pulse", DOCS[d]) for d in docs[i:i + 2]] for i in (0, 2)]
    first, second = (cost.predict(enc.tokenize(b)["input_ids"].size) for b in batches)
    searcher = RerankedSearcher(hybrid, DOCS, enc, RerankConfig(4, 16), cost=cost)
    res = searcher.search("heart rate pulse", query_vector(), k=4, budget_ms=first + second - 1)  # one fits, two don't
    assert (res.status, res.reranked, enc.forwards) == ("partial", 2, 1)
    assert res.docs.tolist() == rerank(docs, fused, np.array([table()[DOCS[d]] for d in docs[:2]]), 1.0).tolist()


def test_a_budget_needs_a_cost_model_and_lengths_must_agree(hybrid, clock):
    enc = FakeEncoder(clock, table())
    with pytest.raises(ValueError):
        RerankedSearcher(hybrid, DOCS, enc, RerankConfig(4, 16)).search("heart", query_vector(), budget_ms=50)
    with pytest.raises(ValueError):
        RerankedSearcher(hybrid, DOCS, enc, RerankConfig(4, 32))
    with pytest.raises(ValueError):
        RerankedSearcher(hybrid, DOCS[:-1], enc, RerankConfig(4, 16))


def test_status_names_what_happened():
    t = {}
    assert SearchResult(np.array([1]), 5, 5, t).status == "reranked"
    assert SearchResult(np.array([1]), 2, 5, t).status == "partial"
    assert SearchResult(np.array([1]), 0, 5, t).status == "not_reranked"
