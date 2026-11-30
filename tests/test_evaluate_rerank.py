"""The Phase 4 evaluation: the choice respects the budget, the ceiling is a true ceiling, and the protocol holds."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import memret.evaluate_rerank as er
from memret.datasets import SOURCES, Dataset
from memret.metrics import ndcg_at_k, oracle_ndcg_at_k
from memret.rerank import SHIPPED, RerankConfig

DOC_IDS = [f"d{i}" for i in range(12)]
TEXTS = [f"document number {i}" for i in range(12)]


def toy_split(split: str, name: str = "toy") -> er.Split:
    """Three queries over twelve documents; the hybrid ranks d0..d11 in order, and the relevant ones sit low."""
    queries = {"q1": "first", "q2": "second", "q3": "third"}
    qrels = {"q1": {"d7": 1, "d0": 0}, "q2": {"d3": 2, "d9": 1}, "q3": {"d11": 1}}
    ds = Dataset(name, split, DOC_IDS, TEXTS, queries, qrels)
    docs = [np.arange(12) for _ in queries]
    fused = [np.linspace(1.0, 0.0, 12) for _ in queries]
    return er.Split(ds, sorted(queries), docs, fused)


def oracle_scores(split: er.Split, depth: int) -> list[np.ndarray]:
    """A reranker that knows the judgements: relevant documents score their grade, the rest 0."""
    return [np.array([split.dataset.qrels[q].get(DOC_IDS[d], 0) for d in docs[:depth]], dtype=np.float32)
            for q, docs in zip(split.query_ids, split.docs)]


# ----- pieces -------------------------------------------------------------------------------------------------

def test_the_oracle_reorders_only_what_it_was_given():
    judged = {"a": 2, "b": 1, "c": 1}
    assert oracle_ndcg_at_k(["x", "b", "a"], judged, 10) == pytest.approx(ndcg_at_k(["a", "b"], judged, 10))
    assert oracle_ndcg_at_k(["x", "y"], judged, 10) == 0.0
    assert oracle_ndcg_at_k(["c", "b", "a"], judged, 10) == pytest.approx(1.0)


def test_recall_is_not_a_ceiling_for_ndcg():
    """Phase 0 planned to show reranked nDCG@10 below Recall@50. One relevant document of five, ranked first,
    gives recall 0.2 but nDCG@10 about 0.34: the two aren't on one scale, so the true ceiling is the oracle's."""
    judged = {f"r{i}": 1 for i in range(5)}
    assert ndcg_at_k(["r0"], judged, 10) > 0.2


def test_the_dev_sample_is_fixed_and_sorted():
    ids = [f"q{i}" for i in range(500)]
    a, b = er.dev_sample(ids, 200), er.dev_sample(list(reversed(ids)), 200)
    assert a == b == sorted(a) and len(a) == 200 and len(set(a)) == 200
    assert er.dev_sample(ids[:50], 200) == sorted(ids[:50])


def test_weight_zero_is_the_hybrid_and_a_perfect_reranker_reaches_the_ceiling():
    split = toy_split("test")
    scored = er.Scored(split, {128: oracle_scores(split, 12)})
    hybrid = er.hybrid_run(split)
    assert er.ranked(scored, RerankConfig(10, 128, 0.0)) == hybrid
    perfect = er.mean_ndcg(er.ranked(scored, RerankConfig(10, 128, 1.0), 10), split.dataset.qrels)
    assert perfect == pytest.approx(er.ceilings(split)["10"]["oracle_nDCG@10"])
    assert er.ceilings(split)["10"]["oracle_nDCG@10"] < er.ceilings(split)["100"]["oracle_nDCG@10"]


def test_a_setting_needing_scores_that_were_never_computed_is_an_error():
    split = toy_split("test")
    with pytest.raises(KeyError):
        er.ranked(er.Scored(split, {128: oracle_scores(split, 12)}), RerankConfig(10, 512, 1.0))


def test_the_budget_limits_the_choice():
    split = toy_split("dev")
    dev = {"toy": er.Scored(split, {length: oracle_scores(split, 12) for length in er.LENGTHS})}
    grid = er.rerank_grid()
    fast = {(10, 128)}  # only this setting fits the budget
    p95 = [50.0 if (c.candidates, c.max_length) in fast else 10_000.0 for c in grid]
    choice = er.choose(dev, grid, p95)
    assert (choice.budgeted.candidates, choice.budgeted.max_length) == (10, 128)
    assert choice.unbudgeted.candidates > 10  # the oracle scores reward reaching d11, beyond the top 10
    assert choice.fits(choice.budgeted) and not choice.fits(choice.unbudgeted)
    with pytest.raises(ValueError, match="refusing to choose"):
        er.choose(dev, grid, [None] * len(grid))  # unmeasured is not "too slow": no choice at all


# ----- the protocol -------------------------------------------------------------------------------------------

def toy_latency():
    def row(n, length):
        ms = 100.0 if (n, length) == (10, 128) else 5_000.0
        stage = {"n": 10, "p50_ms": ms, "p95_ms": ms, "max_ms": ms}
        return {"candidates": n, "max_length": length, "queries": 10, "embed_ms": stage, "retrieve_ms": stage,
                "rerank_ms": stage, "total_ms": stage}
    rows = [row(n, length) for n in er.CANDIDATES for length in er.LENGTHS]
    return {"machine": {"platform": "test", "cpus": 1}, "torch_threads": 1,
            "models": {"minilm": {"datasets": {name: {"rows": rows} for name in SOURCES}}}}


def test_every_grid_setting_gets_the_worst_p95_over_the_datasets():
    grid = er.rerank_grid()
    p95 = er.budget_p95s(toy_latency(), "minilm", grid, list(SOURCES))
    assert len(p95) == len(grid)
    assert all(p == (100.0 if (c.candidates, c.max_length) == (10, 128) else 5_000.0) for c, p in zip(grid, p95))


def test_an_unmeasured_setting_stops_the_choice_and_is_named():
    latency = toy_latency()
    fiqa = latency["models"]["minilm"]["datasets"]["fiqa"]
    fiqa["rows"] = [r for r in fiqa["rows"] if (r["candidates"], r["max_length"]) != (50, 512)]
    with pytest.raises(ValueError, match="1 setting") as err:
        er.budget_p95s(latency, "minilm", er.rerank_grid(), list(SOURCES))
    assert "fiqa: top 50 at 512 tokens" in str(err.value)
    del latency["models"]["minilm"]["datasets"]["nfcorpus"]  # a dataset never benched at all
    with pytest.raises(ValueError, match="13 setting") as err:
        er.budget_p95s(latency, "minilm", er.rerank_grid(), list(SOURCES))
    assert "nfcorpus: top 10 at 128 tokens" in str(err.value) and "1 more" in str(err.value)


def test_main_refuses_an_incomplete_bench_before_scoring_anything(monkeypatch, tmp_path):
    def incomplete():
        latency = toy_latency()
        rows = latency["models"]["minilm"]["datasets"]["scifact"]["rows"]
        rows.pop()
        return latency

    def never(*args, **kwargs):
        raise AssertionError("nothing should be built or scored before the latencies are complete")

    monkeypatch.setattr(er, "load_latency", incomplete)
    monkeypatch.setattr(er, "build_splits", never)
    monkeypatch.setattr(er, "reranker_scores", never)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["evaluate_rerank", "--dataset", "all"])
    with pytest.raises(ValueError, match="scifact: top 50 at 512 tokens"):
        er.main()
    assert not (tmp_path / "reports").exists()


def test_main_reranks_no_test_query_before_every_choice_is_fixed(monkeypatch, tmp_path):
    splits = {name: (toy_split("dev", name), toy_split("test", name)) for name in SOURCES}
    log, decided = [], []

    def scores(split, spec, length, depth, root=None, *, progress="", shard_size=4096):
        log.append(split.dataset.split)
        return oracle_scores(split, depth)

    real_choose, real_weight = er.choose, er.choose_weight

    def choose(*args):
        decided.append(len(log))
        return real_choose(*args)

    def choose_weight(*args):
        decided.append(len(log))
        return real_weight(*args)

    monkeypatch.setattr(er, "build_splits", lambda name, root, cache_root: splits[name])
    monkeypatch.setattr(er, "reranker_scores", scores)
    monkeypatch.setattr(er, "load_latency", toy_latency)
    monkeypatch.setattr(er, "choose", choose)
    monkeypatch.setattr(er, "choose_weight", choose_weight)
    monkeypatch.setattr(er, "chart", lambda *args: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["evaluate_rerank", "--dataset", "all"])
    er.main()

    first_test = log.index("test")
    assert len(decided) == 2 and max(decided) <= first_test  # both choices made before any test query is scored
    assert "dev" not in log[first_test:]  # and nothing learned from development queries after
    report = (tmp_path / "reports/phase4/rerank_scifact.json").read_text()
    assert '"chosen_on": [' in report and (tmp_path / "reports/phase4/rerank.md").exists()


def test_shipped_setting_is_the_one_the_reports_chose():
    # rerank.SHIPPED names the Phase 4 choice once; if a re-run chooses differently, this fails until it is updated.
    report = Path(__file__).resolve().parents[1] / "reports" / "phase4" / "rerank_scifact.json"
    chosen = json.loads(report.read_text())["chosen"]["budgeted"]
    assert (chosen["candidates"], chosen["max_length"], chosen["weight"]) == \
        (SHIPPED.candidates, SHIPPED.max_length, SHIPPED.weight)
