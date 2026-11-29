"""Rerank the hybrid's best candidates with a cross-encoder; choose how on development queries, test once.

    uv run python -m memret.bench_rerank --dataset all      # first, on the machine that will serve queries
    uv run python -m memret.evaluate_rerank --dataset all

For each dataset, the Phase 3 hybrid (hybrid.SHIPPED) ranks every query and its
top 100 are kept. The small reranker (rerank.MINILM_L6) scores each query's
top 50 at three pair lengths, 128, 256 and 512 tokens. Scores are cached, so
the first run is slow (hours on four CPUs; --score-only can split it across
machines) and later runs take a minute or two.

Three things are chosen on development queries, before any test query is
reranked: how many candidates to reread, how many tokens of each, and how much
weight the reranker's score gets against the fused score. Only settings whose
95th-percentile end-to-end latency, measured on this machine by bench_rerank,
fits rerank.BUDGET_MS can be chosen; weight 0 (no reranking) always can. The
best setting with no budget is recorded too, to show what the budget costs.
The larger reranker (rerank.GTE_RERANKER) gets its own weight, chosen the same
way at the chosen candidate count and length.

Test queries are then scored once: the chosen setting against the hybrid, with
paired tests; the ceiling a perfect reranker of the same candidates would
reach; every candidate count and length, for the chart; Phase 3's hard
queries; and the larger reranker.

Development queries are a fixed random sample of up to 200 per dataset, drawn
before anything was scored, to keep the reranking affordable.

Writes reports/phase4/rerank_<dataset>.json, losers_<dataset>.md and, when run
on all datasets, rerank.md and rerank.svg. With --held-out arguana, runs the
shipped setting unchanged on a dataset nothing was chosen on.
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .cache import EmbeddingCache
from .datasets import DEFAULT_ROOT, DEV_SPLIT, HELD_OUT, SOURCES, Dataset, load
from .embed import BGE_SMALL
from .evaluate_dense import CACHE_ROOT
from .evaluate_hybrid import Prepared, _encode, build, first_relevant_rank, holm, prepare, snippet
from .dense import ExactIndex
from .experiment import index_corpus, write_json
from .hybrid import SHIPPED as SHIPPED_FUSION
from .hybrid import HybridSearcher, fuse_scored
from .metrics import evaluate, ndcg_at_k, oracle_ndcg_at_k, recall_at_k
from .rerank import (BUDGET_MS, GTE_RERANKER, MINILM_L6, SHIPPED, CrossEncoder, PairScoreCache, RerankConfig,
                     RerankerSpec, rerank)
from .stats import compare
from .text import DEFAULT

SCORE_ROOT = Path("data/cache/rerank")
LATENCY_FILE = Path("reports/phase4/latency.json")
KEEP = 100  # fused candidates kept per query: the ceiling is reported up to here
DEPTH = 50  # the most candidates the reranker rereads; Phase 0 planned 50
CANDIDATES = (10, 20, 30, 50)
CEILING_AT = (10, 20, 30, 50, 100)
LENGTHS = (128, 256, 512)
WEIGHTS = tuple(round(i * 0.1, 1) for i in range(11))
DEV_SAMPLE = 200
SEED = 0
MODELS = {"minilm": MINILM_L6, "gte": GTE_RERANKER}
LOSERS = 10


@dataclass
class Split:
    """One split's queries, each with the hybrid's top KEEP documents and their fused scores, best first.

    A document whose id equals the query's id is dropped before the cut, the
    convention every phase has followed.
    """

    dataset: Dataset
    query_ids: list[str]
    docs: list[np.ndarray]
    fused: list[np.ndarray]

    def pairs(self, depth: int) -> list[tuple[str, str]]:
        """Every (query, document) pair the reranker reads at this depth, query by query."""
        ds = self.dataset
        return [(ds.queries[q], ds.docs[d]) for q, docs in zip(self.query_ids, self.docs) for d in docs[:depth]]

    def split_scores(self, flat: np.ndarray, depth: int) -> list[np.ndarray]:
        out, at = [], 0
        for docs in self.docs:
            n = min(depth, len(docs))
            out.append(flat[at:at + n])
            at += n
        if at != len(flat):
            raise ValueError(f"{len(flat)} scores for {at} pairs")
        return out


@dataclass
class Scored:
    """A split with reranker scores for each query's top candidates, by pair length."""

    split: Split
    scores: dict[int, list[np.ndarray]]


def dev_sample(query_ids: list[str], size: int = DEV_SAMPLE, seed: int = SEED) -> list[str]:
    """A fixed random sample of development queries, sorted. All of them when there are no more than size."""
    ids = sorted(query_ids)
    if len(ids) <= size:
        return ids
    rng = np.random.default_rng(seed)
    return sorted(ids[i] for i in rng.choice(len(ids), size=size, replace=False))


def to_split(p: Prepared, query_ids: list[str] | None = None) -> Split:
    """The hybrid's ranking of each query, from Phase 3's candidates."""
    keep = set(p.query_ids if query_ids is None else query_ids)
    ds, ids = p.dataset, p.dataset.doc_ids
    out_q, out_docs, out_fused = [], [], []
    for q, c in zip(p.query_ids, p.by_depth[SHIPPED_FUSION.depth]):
        if q not in keep:
            continue
        docs, fused = fuse_scored(c, SHIPPED_FUSION, KEEP + 1)
        mine = np.array([ids[d] != q for d in docs], dtype=bool)
        out_q.append(q)
        out_docs.append(docs[mine][:KEEP])
        out_fused.append(fused[mine][:KEEP])
    qrels = {q: ds.qrels[q] for q in out_q}
    queries = {q: ds.queries[q] for q in out_q}
    return Split(replace(ds, queries=queries, qrels=qrels), out_q, out_docs, out_fused)


@functools.cache
def _encoder(spec: RerankerSpec, length: int) -> CrossEncoder:
    return CrossEncoder(spec, length, batch_size=16)


def reranker_scores(split: Split, spec: RerankerSpec, length: int, depth: int, root: Path = SCORE_ROOT,
                    *, progress: str = "", shard_size: int = 4096) -> list[np.ndarray]:
    """Each query's reranker scores for its top `depth` documents, through the cache."""
    cache = PairScoreCache(spec.fingerprint(length), root, shard_size=shard_size)
    pairs = split.pairs(depth)
    start, done = time.perf_counter(), [0]

    def compute(part: list[tuple[str, str]]) -> np.ndarray:
        scores = _encoder(spec, length).score(part)
        done[0] += len(part)
        if progress:
            rate = done[0] / (time.perf_counter() - start)
            print(f"{progress}: {done[0]} new pairs scored, {rate:.1f} per second", flush=True)
        return scores

    return split.split_scores(cache.scores(pairs, compute), depth)


def build_splits(name: str, root: Path, cache_root: Path) -> tuple[Split, Split]:
    built = build(name, root, cache_root)
    return to_split(built.dev, dev_sample(built.dev.query_ids)), to_split(built.test)


def score_split(split: Split, spec: RerankerSpec, lengths, depth: int, root: Path, label: str) -> Scored:
    return Scored(split, {length: reranker_scores(split, spec, length, depth, root, progress=f"{label} {length}")
                          for length in lengths})


# ----- turning scores into rankings -------------------------------------------------------------------------

def ranked(s: Scored, config: RerankConfig, k: int = KEEP) -> dict[str, list[str]]:
    """Every query's ranking under one setting, as document ids. Weight 0 is the hybrid's own ranking."""
    ids, run = s.split.dataset.doc_ids, {}
    per_query = s.scores[config.max_length] if config.weight > 0 else None
    for i, (q, docs, fused) in enumerate(zip(s.split.query_ids, s.split.docs, s.split.fused)):
        if per_query is None:
            order = docs
        else:
            if len(per_query[i]) < min(config.candidates, len(docs)):
                raise ValueError(f"{q}: {len(per_query[i])} scores, setting rereads {config.candidates}")
            order = rerank(docs, fused, per_query[i][:config.candidates], config.weight)
        run[q] = [ids[d] for d in order[:k]]
    return run


def hybrid_run(split: Split) -> dict[str, list[str]]:
    return {q: [split.dataset.doc_ids[d] for d in docs] for q, docs in zip(split.query_ids, split.docs)}


def mean_ndcg(run: dict[str, list[str]], qrels) -> float:
    """Mean nDCG@10 over the judged queries with a relevant document, like metrics.evaluate, but only nDCG."""
    queries = [q for q, judged in qrels.items() if any(r > 0 for r in judged.values())]
    return float(np.mean([ndcg_at_k(run.get(q, ()), qrels[q], 10) for q in queries]))


def dev_ndcg(s: Scored, config: RerankConfig) -> float:
    return mean_ndcg(ranked(s, config, 10), s.split.dataset.qrels)


def rerank_grid() -> list[RerankConfig]:
    """Every setting tried on development queries, in the order ties are broken: fewer candidates,
    then shorter pairs, then less weight on the reranker. Weight 0 is the hybrid itself."""
    return [RerankConfig(n, length, w) for n in CANDIDATES for length in LENGTHS for w in WEIGHTS]


# ----- latency, measured by bench_rerank on the serving machine ---------------------------------------------

def load_latency(path: Path = LATENCY_FILE) -> dict:
    """bench_rerank's measurements. Missing is an error: without them nothing can be checked against the budget."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `uv run python -m memret.bench_rerank --dataset all` "
                                "on the machine that will serve queries first")
    return json.loads(path.read_text())


def latency_row(latency: dict, model: str, dataset: str, candidates: int, max_length: int) -> dict | None:
    d = latency.get("models", {}).get(model, {}).get("datasets", {}).get(dataset)
    if d is None:
        return None
    return next((r for r in d["rows"] if r["candidates"] == candidates and r["max_length"] == max_length), None)


def p95_total(latency: dict, model: str, candidates: int, max_length: int,
              datasets: list[str] | None = None) -> float | None:
    """The worst 95th-percentile end-to-end latency over the datasets, or None unless all were measured."""
    datasets = datasets or list(latency.get("models", {}).get(model, {}).get("datasets", {}))
    rows = [latency_row(latency, model, d, candidates, max_length) for d in datasets]
    if not rows or any(r is None for r in rows):
        return None
    return max(r["total_ms"]["p95_ms"] for r in rows)


def unmeasured(latency: dict, model: str, grid: list[RerankConfig], datasets: list[str]) -> list[str]:
    """Every (dataset, setting) the choice needs a latency for and latency.json lacks, as readable lines."""
    settings = sorted({(c.candidates, c.max_length) for c in grid if c.weight > 0})
    return [f"{d}: top {n} at {length} tokens" for d in datasets for n, length in settings
            if latency_row(latency, model, d, n, length) is None]


def budget_p95s(latency: dict, model: str, grid: list[RerankConfig], datasets: list[str]) -> list[float]:
    """The worst p95 over the datasets for every grid setting; refuses if any setting the choice needs is unmeasured.

    An unmeasured setting would otherwise count as not fitting the budget, so an
    interrupted or partial bench would change the choice without anyone being told.
    """
    missing = unmeasured(latency, model, grid, datasets)
    if missing:
        shown = "\n  ".join(missing[:12]) + (f"\n  ... and {len(missing) - 12} more" if len(missing) > 12 else "")
        raise ValueError(f"{LATENCY_FILE} has no measurement for {len(missing)} setting(s) the choice needs:\n  "
                         f"{shown}\nMeasure them on the serving machine (`uv run python -m memret.bench_rerank "
                         f"--dataset <name>`) before choosing; an unmeasured setting would silently count as "
                         f"not fitting the budget.")
    return [p95_total(latency, model, c.candidates, c.max_length, datasets) for c in grid]


# ----- the choice ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Choice:
    """What the development queries decided, fixed before any test query is reranked."""

    grid: list[RerankConfig]
    dev_scores: dict[str, np.ndarray]  # per dataset, dev nDCG@10 per grid setting
    p95_ms: list[float | None]  # per grid setting: worst p95 end-to-end latency over the datasets
    budgeted: RerankConfig  # best average among settings that fit the budget: what ships
    unbudgeted: RerankConfig  # best average with no budget

    def average(self) -> np.ndarray:
        return np.mean(list(self.dev_scores.values()), axis=0)

    def fits(self, config: RerankConfig) -> bool:
        p = self.p95_ms[self.grid.index(config)]
        return config.weight == 0 or (p is not None and p <= BUDGET_MS)


def choose(dev: dict[str, Scored], grid: list[RerankConfig], p95_ms: list[float | None]) -> Choice:
    """Score every setting on development queries and fix both choices.

    It receives development data only, so nothing from a test split can reach
    the decision. On a tie the earlier setting in the grid wins.
    """
    unknown = [c.label() for c, p in zip(grid, p95_ms) if c.weight > 0 and p is None]
    if unknown:
        raise ValueError(f"no latency for {len(unknown)} reranking setting(s), e.g. {unknown[0]}; refusing to "
                         "choose, since an unmeasured setting would silently count as not fitting the budget")
    scores = {name: np.array([dev_ndcg(s, c) for c in grid]) for name, s in dev.items()}
    average = np.mean(list(scores.values()), axis=0)
    fits = np.array([c.weight == 0 or p <= BUDGET_MS for c, p in zip(grid, p95_ms)])
    allowed = np.flatnonzero(fits)
    return Choice(grid, scores, p95_ms, budgeted=grid[int(allowed[np.argmax(average[allowed])])],
                  unbudgeted=grid[int(np.argmax(average))])


def choose_weight(dev: dict[str, Scored], at: RerankConfig) -> tuple[RerankConfig, dict[str, list[float]]]:
    """The best weight at a fixed candidate count and length, by average development nDCG@10; ties to the lower."""
    configs = [replace(at, weight=w) for w in WEIGHTS]
    scores = {name: [dev_ndcg(s, c) for c in configs] for name, s in dev.items()}
    average = np.mean(list(scores.values()), axis=0)
    return configs[int(np.argmax(average))], scores


def best_weight_per_setting(choice: Choice) -> dict[tuple[int, int], RerankConfig]:
    """For each (candidates, length), the weight the development queries prefer: one point per setting on the chart."""
    average, best = choice.average(), {}
    for c, a in zip(choice.grid, average):
        key = (c.candidates, c.max_length)
        if key not in best or a > average[choice.grid.index(best[key])]:
            best[key] = c
    return best


# ----- test, once -----------------------------------------------------------------------------------------

def ceilings(split: Split) -> dict[str, dict[str, float]]:
    """What a perfect reranker of the top N would reach (nDCG@10), and the share of relevant documents in the top N."""
    qrels = split.dataset.qrels
    queries = [(q, docs) for q, docs in zip(split.query_ids, split.docs)
               if any(r > 0 for r in qrels[q].values())]
    ids = split.dataset.doc_ids
    out = {}
    for n in CEILING_AT:
        top = [(q, [ids[d] for d in docs[:n]]) for q, docs in queries]
        out[str(n)] = {"oracle_nDCG@10": float(np.mean([oracle_ndcg_at_k(t, qrels[q], 10) for q, t in top])),
                       f"R@{n}": float(np.mean([recall_at_k(t, qrels[q], n) for q, t in top]))}
    return out


def evaluate_test(name: str, test: Scored, choice: Choice, larger: Scored | None,
                  larger_config: RerankConfig | None, hard_phase3: dict | None) -> tuple[dict, dict]:
    """Rerank test queries once, with every setting already fixed by `choose`."""
    shipped = choice.budgeted
    alone = replace(shipped, weight=1.0) if shipped.weight > 0 else replace(choice.unbudgeted, weight=1.0)
    configs = {"Reranked": shipped, "Reranked, no budget": choice.unbudgeted, "Reranker alone": alone}
    runs = {"Hybrid": hybrid_run(test.split), **{s: ranked(test, c) for s, c in configs.items()}}
    if larger is not None and larger_config is not None:
        runs["Larger reranker"] = ranked(larger, larger_config)
    qrels = test.split.dataset.qrels
    evals = {s: evaluate(r, qrels) for s, r in runs.items()}
    query_ids = evals["Hybrid"].query_ids
    ndcg = {s: e.per_query["nDCG@10"] for s, e in evals.items()}

    def vs(a: str, b: str) -> dict:
        return {m: asdict(compare(evals[a].per_query[m], evals[b].per_query[m])) for m in ("nDCG@10", "MRR@10")}

    comparisons = {"Reranked vs Hybrid": vs("Reranked", "Hybrid"),
                   "Reranked, no budget vs Hybrid": vs("Reranked, no budget", "Hybrid"),
                   "Reranker alone vs Hybrid": vs("Reranker alone", "Hybrid")}
    if "Larger reranker" in runs:
        comparisons["Larger reranker vs Reranked"] = vs("Larger reranker", "Reranked")
        comparisons["Larger reranker vs Hybrid"] = vs("Larger reranker", "Hybrid")

    # Every candidate count and length, each with the weight development queries preferred for it.
    sweep = []
    for (n, length), c in sorted(best_weight_per_setting(choice).items()):
        sweep.append({"candidates": n, "max_length": length, "weight": c.weight,
                      "test_nDCG@10": mean_ndcg(ranked(test, c, 10), qrels),
                      "test_nDCG@10_reranker_alone": mean_ndcg(ranked(test, replace(c, weight=1.0), 10), qrels)})

    delta = ndcg["Reranked"] - ndcg["Hybrid"]
    loser_idx = [i for i in np.argsort(delta, kind="stable")[:LOSERS] if delta[i] < 0]
    index_of = {q: i for i, q in enumerate(query_ids)}
    hard = None
    if hard_phase3 is not None:
        fused_rank = {q: first_relevant_rank(runs["Hybrid"][q], qrels[q]) for q in query_ids}
        ranking = [h["query_id"] for h in hard_phase3.get("ranking", []) if h["query_id"] in index_of]
        deep = best_weight_per_setting(choice).get((DEPTH, max(LENGTHS)), replace(choice.unbudgeted, weight=1.0))
        probes = {"Reranked": shipped, f"Reranked, top {deep.candidates}, {deep.max_length} tokens": deep,
                  f"Reranker alone, top {deep.candidates}, {deep.max_length} tokens": replace(deep, weight=1.0)}
        hard = {"ranking_failures": len(ranking), "recall_failures": len(hard_phase3.get("recall", [])),
                "reachable": {str(n): sum(1 for q in ranking if (fused_rank[q] or KEEP + 1) <= n) for n in CEILING_AT},
                "settings": {}}
        for label, c in probes.items():
            top10 = ndcg["Reranked"] if c == shipped else np.array(
                [ndcg_at_k(r, qrels[q], 10) for q, r in sorted(ranked(test, c, 10).items())])
            hard["settings"][label] = {"setting": c.label(),
                                       "fixed": sum(1 for q in ranking if top10[index_of[q]] > 0),
                                       "broken": int(np.sum((ndcg["Hybrid"] > 0) & (top10 == 0)))}
    result = {
        "dataset": name,
        "dev_split": DEV_SPLIT.get(name, "test"),
        "test_queries": len(query_ids),
        "fusion": SHIPPED_FUSION.label(),
        "reranker": {"name": MINILM_L6.name, "revision": MINILM_L6.revision},
        "larger_reranker": None if larger_config is None else {"name": GTE_RERANKER.name,
                                                                "revision": GTE_RERANKER.revision,
                                                                "setting": larger_config.label()},
        "budget_ms": BUDGET_MS,
        "chosen": {"budgeted": {**asdict(shipped), "label": shipped.label()},
                   "unbudgeted": {**asdict(choice.unbudgeted), "label": choice.unbudgeted.label()},
                   "chosen_on": list(choice.dev_scores)},
        "dev_grid": [{**asdict(c), "dev_nDCG@10": float(v), "p95_ms": p, "fits_budget": choice.fits(c)}
                     for c, v, p in zip(choice.grid, choice.dev_scores[name], choice.p95_ms)],
        "systems": {"Hybrid": SHIPPED_FUSION.label(), **{s: c.label() for s, c in configs.items()},
                    **({"Larger reranker": larger_config.label()} if larger_config else {})},
        "test_metrics": {s: e.mean() for s, e in evals.items()},
        "comparisons": comparisons,
        "ceilings": ceilings(test.split),
        "sweep": sweep,
        "queries_vs_hybrid": {"above": int((delta > 0).sum()), "equal": int((delta == 0).sum()),
                              "below": int((delta < 0).sum())},
        "hard_queries": hard,
        "losers": [query_ids[i] for i in loser_idx],
    }
    return result, {"runs": runs, "ndcg": ndcg, "query_ids": query_ids, "loser_idx": loser_idx}


def losers_markdown(name: str, result: dict, details: dict, dataset: Dataset) -> str:
    pos = {d: i for i, d in enumerate(dataset.doc_ids)}
    ndcg, runs, qids = details["ndcg"], details["runs"], details["query_ids"]
    lines = [f"# {name}: where reranking hurts most", "",
             f"Test queries, nDCG@10. Reranked is {result['chosen']['budgeted']['label']}, on top of the hybrid "
             f"({result['fusion']}). For each query: the relevant documents, both top threes, and where each put "
             "its first relevant document. ✓ marks a document judged relevant.", ""]
    for n, i in enumerate(details["loser_idx"], start=1):
        q = qids[i]
        judged = dataset.qrels[q]
        relevant = sorted((d for d, g in judged.items() if g > 0), key=lambda d: (-judged[d], d))
        ranks = {s: first_relevant_rank(runs[s][q], judged) for s in ("Hybrid", "Reranked")}
        lines += [f"## {n}. Query {q}: {snippet(dataset.queries[q], 200)}", "",
                  "nDCG@10: hybrid {:.3f}, reranked {:.3f}. First relevant at rank: hybrid {}, reranked {}.".format(
                      ndcg["Hybrid"][i], ndcg["Reranked"][i],
                      *(ranks[s] or f"none in {KEEP}" for s in ("Hybrid", "Reranked"))), "",
                  f"Relevant ({len(relevant)} judged): `{relevant[0]}` (grade {judged[relevant[0]]}) "
                  f"{snippet(dataset.docs[pos[relevant[0]]], 300)}", ""]
        for system in ("Hybrid", "Reranked"):
            lines += [f"**{system}**", ""]
            for rank, d in enumerate(runs[system][q][:3], start=1):
                mark = "✓ " if judged.get(d, 0) > 0 else ""
                lines.append(f"{rank}. {mark}`{d}` {snippet(dataset.docs[pos[d]], 140)}")
            lines.append("")
    return "\n".join(lines)


# ----- the report -----------------------------------------------------------------------------------------

def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _ms(v: float | None) -> str:
    return "not measured" if v is None else f"{v:,.0f} ms"


def summary_markdown(results: dict[str, dict], choice: Choice, latency: dict) -> str:
    names = [n for n in SOURCES if n in results]
    first = results[names[0]]
    b, u = choice.budgeted, choice.unbudgeted
    systems = list(first["test_metrics"])
    lines = [
        "# Phase 4: reranking",
        "",
        f"Test queries. **Hybrid** is Phase 3's ranking ({first['fusion']}). The reranker is "
        f"{MINILM_L6.name} ({MINILM_L6.params_millions}M parameters). It rereads the hybrid's top N, each pair cut "
        "to a token budget, and its score is blended with the fused score (weight 1 is its order alone). Settings "
        "were chosen on development queries (up to 200 per dataset) by average nDCG@10. **Reranked** is the best "
        f"setting whose 95th-percentile end-to-end latency on the serving machine fits {BUDGET_MS:g} ms: "
        f"**{b.label()}**. **Reranked, no budget** is the best setting regardless of latency: **{u.label()}**. "
        "**Reranker alone** is the shipped candidates and length with weight 1. **Larger reranker** is "
        f"{GTE_RERANKER.name} ({GTE_RERANKER.params_millions}M) at the shipped candidates and length, with its own "
        "weight chosen the same way. **Ceiling** is a perfect reranker of the same candidates: every judged "
        "document in the top N moved to the top, in grade order.",
        "",
        "## nDCG@10",
        "",
        "| Dataset | " + " | ".join(systems) + f" | Ceiling, top {b.candidates} |",
        "| --- |" + " --- |" * (len(systems) + 1),
    ]
    for n in names:
        m = results[n]["test_metrics"]
        ceiling = results[n]["ceilings"].get(str(b.candidates), {}).get("oracle_nDCG@10", float("nan"))
        lines.append(f"| {n} | " + " | ".join(f"{m[s]['nDCG@10']:.4f}" for s in systems) + f" | {ceiling:.4f} |")

    family = [(n, "Reranked vs Hybrid") for n in names]
    adjusted = dict(zip(family, holm([results[n]["comparisons"][c]["nDCG@10"]["p_value"] for n, c in family])))
    lines += ["", "## Paired comparisons", "",
              "Differences in mean over the same test queries, with 95% bootstrap intervals and two-sided randomization "
              "p-values. The three shipped-setting-against-hybrid nDCG@10 tests are one family, so their p-values are "
              "also given after Holm's correction. The other rows are secondary.", "",
              "| Dataset | Comparison | nDCG@10 difference | 95% interval | p | Holm p | MRR@10 difference | 95% interval |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n in names:
        for label, c in results[n]["comparisons"].items():
            a, r = c["nDCG@10"], c["MRR@10"]
            hp = _p(adjusted[(n, label)]) if (n, label) in adjusted else ""
            lines.append(f"| {n} | {label} | {a['difference']:+.4f} | {a['ci_low']:+.4f} to {a['ci_high']:+.4f} "
                         f"| {_p(a['p_value'])} | {hp} | {r['difference']:+.4f} | {r['ci_low']:+.4f} to {r['ci_high']:+.4f} |")

    lines += ["", "## Candidates, ceiling and latency", "", "![quality and latency against candidates](rerank.svg)", "",
              "Test nDCG@10 for each number of candidates reread and pair length, each with the weight development "
              "queries preferred for it, against the ceiling for the same candidates. **R@N** is the share of "
              "relevant documents in the top N: what retrieval found. It is not on nDCG's scale, so it is no ceiling "
              "for nDCG; the perfect-reranker nDCG is.", ""]
    for n in names:
        r = results[n]
        lines += [f"**{n}**", "", "| | " + " | ".join(f"top {c}" for c in CEILING_AT) + " |",
                  "| --- |" + " --- |" * len(CEILING_AT)]
        sweep = {(s["candidates"], s["max_length"]): s for s in r["sweep"]}
        for length in LENGTHS:
            cells = [f"{sweep[(c, length)]['test_nDCG@10']:.4f} (w {sweep[(c, length)]['weight']:g})"
                     if (c, length) in sweep else "" for c in CEILING_AT]
            lines.append(f"| Reranked, {length} tokens | " + " | ".join(cells) + " |")
        lines.append("| Ceiling (perfect reranker) | " + " | ".join(f"{r['ceilings'][str(c)]['oracle_nDCG@10']:.4f}"
                                                                    for c in CEILING_AT) + " |")
        lines.append("| R@N | " + " | ".join(f"{r['ceilings'][str(c)][f'R@{c}']:.4f}" for c in CEILING_AT) + " |")
        lines.append(f"| Hybrid, no reranking | {r['test_metrics']['Hybrid']['nDCG@10']:.4f} |" + " |" * (len(CEILING_AT) - 1))
        lines.append("")

    average = choice.average()
    best = best_weight_per_setting(choice)
    lines += ["## Settings on development queries", "",
              "For each number of candidates and pair length: the weight development queries preferred, the average "
              "development nDCG@10 there, and the 95th-percentile end-to-end latency (the worst of the three datasets) "
              f"from reports/phase4/latency.json. Hybrid alone averages {average[0]:.4f}.", "",  # grid[0] has weight 0
              "| Candidates | Tokens | Best weight | Dev nDCG@10 | p95 latency | Fits the budget |",
              "| --- | --- | --- | --- | --- | --- |"]
    for (n, length), c in sorted(best.items()):
        i = choice.grid.index(c)
        p = choice.p95_ms[choice.grid.index(replace(c, weight=1.0))]
        lines.append(f"| {n} | {length} | {c.weight:g} | {average[i]:.4f} | {_ms(p)} "
                     f"| {'yes' if p is not None and p <= BUDGET_MS else 'no'} |")

    lines += ["", "## Query by query", "",
              "Against the hybrid, test nDCG@10: queries where the shipped setting scores above, equal to and below it.",
              "", "| Dataset | Above | Equal | Below |", "| --- | --- | --- | --- |"]
    for n in names:
        c = results[n]["queries_vs_hybrid"]
        lines.append(f"| {n} | {c['above']} | {c['equal']} | {c['below']} |")
    lines += ["", "Phase 3's hard queries had nothing relevant in the hybrid's top 10. A ranking failure had something "
              "relevant in its top 100, a recall failure nothing. A reranker of the top N can only fix a ranking failure "
              "whose first relevant document is within the top N (**reachable**). **Fixed**: now something relevant in "
              "the top 10. **Broken**: any test query the hybrid had something relevant for in its top 10, and the "
              "setting has nothing.", ""]
    first_hard = next((results[n]["hard_queries"] for n in names if results[n]["hard_queries"]), None)
    if first_hard:
        labels = list(first_hard["settings"])
        lines += ["| Dataset | Ranking failures | Recall failures | Reachable in top " + " / ".join(map(str, CEILING_AT))
                  + " | " + " | ".join(f"{label}: fixed, broken" for label in labels) + " |",
                  "| --- | --- | --- | --- |" + " --- |" * len(labels)]
        for n in names:
            h = results[n]["hard_queries"]
            reach = " / ".join(str(h["reachable"][str(c)]) for c in CEILING_AT)
            cells = " | ".join(f"{h['settings'][label]['fixed']}, {h['settings'][label]['broken']}" for label in labels)
            lines.append(f"| {n} | {h['ranking_failures']} | {h['recall_failures']} | {reach} | {cells} |")
    lines += ["", "The ten worst losses per dataset: " + ", ".join(f"[{n}](losers_{n}.md)" for n in names) + ".", ""]

    lines += ["## Cost", "", f"End to end, one query at a time, on the serving machine; {BUDGET_MS:g} ms is the budget. "
              "Stages: embedding the query (bge-small, live), both retrievers and fusion, reranking.", "",
              "| Dataset | Setting | Embed p95 | Retrieve p95 | Rerank p50 | Rerank p95 | Total p95 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for n in names:
        for model, label, c in (("minilm", "Reranked", b if b.weight > 0 else u),
                                ("gte", "Larger reranker", b if b.weight > 0 else u)):
            row = latency_row(latency, model, n, c.candidates, c.max_length)
            if row:
                lines.append(f"| {n} | {label}, top {c.candidates}, {c.max_length} tokens | "
                             f"{row['embed_ms']['p95_ms']:.1f} ms | {row['retrieve_ms']['p95_ms']:.1f} ms | "
                             f"{row['rerank_ms']['p50_ms']:,.0f} ms | {row['rerank_ms']['p95_ms']:,.0f} ms | "
                             f"{row['total_ms']['p95_ms']:,.0f} ms |")
    mach = latency.get("machine", {})
    lines += ["", f"Machine: {mach.get('platform', '?')}, {mach.get('cpus', '?')} CPUs, "
                  f"torch threads {latency.get('torch_threads', '?')}.", ""]
    return "\n".join(lines)


DISPLAY = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA-2018"}


def chart(results: dict[str, dict], choice: Choice, latency: dict, path: Path,
          larger_config: RerankConfig | None = None) -> None:
    """One column per dataset. Top: test nDCG@10 against candidates reread, with the ceiling. Middle: the same,
    minus the hybrid, to see the small differences. Bottom: 95th-percentile end-to-end latency, with the budget."""
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed; skipping the chart", flush=True)
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    plt.rcParams.update({"svg.hashsalt": "memret-phase4", "font.size": 9, "axes.edgecolor": "#c2c2c2",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                         "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False})
    ink, secondary, grid, orange = "#191919", "#666666", "#e7e7e7", "#f47230"
    blues = {128: "#84b9f3", 256: "#257de0", 512: "#0f4a96"}  # one hue, light to dark: longer pairs read darker
    names = [n for n in SOURCES if n in results]
    fig, axes = plt.subplots(3, len(names), figsize=(3.7 * len(names), 8.6), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [1.15, 1, 1]})
    b = choice.budgeted
    for j, n in enumerate(names):
        r, top, gain, bottom = results[n], axes[0][j], axes[1][j], axes[2][j]
        sweep = {(s["candidates"], s["max_length"]): s for s in r["sweep"]}
        hybrid = r["test_metrics"]["Hybrid"]["nDCG@10"]
        top.plot(CEILING_AT, [r["ceilings"][str(c)]["oracle_nDCG@10"] for c in CEILING_AT], color=ink, lw=2,
                 marker="o", ms=4, label="Ceiling: a perfect reranker of the same candidates")
        for length in LENGTHS:
            xs = [c for c in CANDIDATES if (c, length) in sweep]
            ys = [sweep[(c, length)]["test_nDCG@10"] for c in xs]
            top.plot(xs, ys, color=blues[length], lw=2, marker="o", ms=4, label=f"Small reranker, {length} tokens")
            gain.plot(xs, [y - hybrid for y in ys], color=blues[length], lw=2, marker="o", ms=4)
        top.axhline(hybrid, color=secondary, lw=1.2, ls="--", label="Hybrid, no reranking")
        gain.axhline(0, color=secondary, lw=1.2, ls="--")
        if larger_config is not None and "Larger reranker" in r["test_metrics"]:
            y = r["test_metrics"]["Larger reranker"]["nDCG@10"]
            label = f"Larger reranker, {larger_config.max_length} tokens"
            top.plot([larger_config.candidates], [y], marker="D", ms=7, color=orange, ls="none", label=label)
            gain.plot([larger_config.candidates], [y - hybrid], marker="D", ms=7, color=orange, ls="none")
        if b.weight > 0:
            y = r["test_metrics"]["Reranked"]["nDCG@10"]
            for ax, value in ((top, y), (gain, y - hybrid)):
                ax.plot([b.candidates], [value], marker="o", ms=11, mfc="none", mec=ink, mew=1.5, ls="none",
                        label="Shipped setting" if ax is top else None)
        top.set_title(DISPLAY.get(n, n), color=ink, fontsize=10, loc="left")
        for length in LENGTHS:
            row = [latency_row(latency, "minilm", n, c, length) for c in CANDIDATES]
            xs = [c for c, x in zip(CANDIDATES, row) if x]
            bottom.plot(xs, [x["total_ms"]["p95_ms"] for x in row if x], color=blues[length], lw=2, marker="o", ms=4)
        if larger_config is not None:
            row = latency_row(latency, "gte", n, larger_config.candidates, larger_config.max_length)
            if row:
                bottom.plot([larger_config.candidates], [row["total_ms"]["p95_ms"]], marker="D", ms=7, color=orange,
                            ls="none")
        bottom.axhline(BUDGET_MS, color=secondary, lw=1.2, ls="--")
        bottom.text(CEILING_AT[-1], BUDGET_MS * 1.08, f"budget {BUDGET_MS:g} ms", ha="right", va="bottom",
                    color=secondary, fontsize=8)
        bottom.set_yscale("log")
        ticks = [100, 250, 500, 1000, 2500]
        bottom.yaxis.set_major_locator(FixedLocator(ticks))
        bottom.yaxis.set_minor_locator(NullLocator())
        bottom.set_yticklabels([f"{t:,}" for t in ticks])
        bottom.set_xlabel("candidates reread")
        for ax in (top, gain, bottom):
            ax.grid(True, color=grid, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xticks(CEILING_AT)
        if j == 0:
            top.set_ylabel("test nDCG@10")
            gain.set_ylabel("nDCG@10 minus the hybrid's")
            bottom.set_ylabel("p95 end-to-end latency, ms (log)")
    low = min(min(ax.get_ylim()[0] for ax in axes[1]), -0.002)
    high = max(ax.get_ylim()[1] for ax in axes[1])
    for ax in axes[1]:
        ax.set_ylim(low, high)  # one scale for the row, so gains compare across datasets
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


# ----- a dataset nothing was chosen on ------------------------------------------------------------------------

def held_out(name: str, root: Path, cache_root: Path, score_root: Path, out: Path) -> dict:
    """The shipped hybrid and the shipped reranker, unchanged, on a held-out dataset (BM25 untuned, as in Phase 3)."""
    ds = load(name, "test", root)
    index, _ = index_corpus(ds.docs, DEFAULT)
    cache = EmbeddingCache(BGE_SMALL.fingerprint, BGE_SMALL.dim, cache_root)
    searcher = HybridSearcher(BM25(index), DEFAULT, ExactIndex(cache.get_many(list(ds.docs), _encode)))
    qids = sorted(ds.queries)
    p = prepare(ds, searcher, cache.get_many([BGE_SMALL.query_prefix + ds.queries[q] for q in qids], _encode))
    split = to_split(p)
    s = Scored(split, {SHIPPED.max_length: reranker_scores(split, MINILM_L6, SHIPPED.max_length, SHIPPED.candidates,
                                                           score_root, progress=f"{name} test")})
    runs = {"Hybrid": hybrid_run(split), "Reranked": ranked(s, SHIPPED),
            "Reranker alone": ranked(s, replace(SHIPPED, weight=1.0))}
    evals = {k: evaluate(r, ds.qrels) for k, r in runs.items()}
    tests = {f"{a} vs Hybrid": {m: asdict(compare(evals[a].per_query[m], evals["Hybrid"].per_query[m]))
                                for m in ("nDCG@10", "MRR@10")} for a in ("Reranked", "Reranker alone")}
    result = {"dataset": name, "split": "test", "queries": len(evals["Hybrid"].query_ids),
              "note": "Nothing was chosen on this dataset. BM25 uses Phase 1's default k1 and b, as in Phase 3.",
              "setting": SHIPPED.label(), "test_metrics": {k: e.mean() for k, e in evals.items()},
              "comparisons": tests, "ceiling": ceilings(split).get(str(SHIPPED.candidates))}
    write_json(out / f"transfer_{name}.json", result)
    m, c = result["test_metrics"], tests["Reranked vs Hybrid"]["nDCG@10"]
    lines = [f"# Phase 4: the shipped reranker on {name}, held out", "",
             f"{result['queries']} test queries. Nothing was chosen on {name}: the hybrid is hybrid.SHIPPED with "
             f"BM25's default k1 and b (as in Phase 3), and the reranker setting is rerank.SHIPPED ({SHIPPED.label()}).",
             "", "| System | nDCG@10 | MRR@10 |", "| --- | --- | --- |"]
    lines += [f"| {k} | {v['nDCG@10']:.4f} | {v['MRR@10']:.4f} |" for k, v in m.items()]
    lines += ["", f"Reranked minus hybrid, nDCG@10: {c['difference']:+.4f} (95% interval {c['ci_low']:+.4f} to "
                  f"{c['ci_high']:+.4f}, p {_p(c['p_value'])}). Reranker alone minus hybrid: "
                  f"{tests['Reranker alone vs Hybrid']['nDCG@10']['difference']:+.4f}. Ceiling for the top "
                  f"{SHIPPED.candidates}: {result['ceiling']['oracle_nDCG@10']:.4f}.", ""]
    (out / f"transfer_{name}.md").write_text("\n".join(lines))
    print(f"{name:9} test nDCG@10: hybrid {m['Hybrid']['nDCG@10']:.4f}  reranked {m['Reranked']['nDCG@10']:.4f}  "
          f"reranker alone {m['Reranker alone']['nDCG@10']:.4f}", flush=True)
    return result


def score_only(names: list[str], model: str, lengths: list[int], splits: list[str], depth: int,
               root: Path, cache_root: Path, score_root: Path, shard_size: int = 4096) -> None:
    """Fill the score cache, for running the slow part on several machines at once."""
    spec = MODELS[model]
    for name in names:
        dev, test = build_splits(name, root, cache_root)
        for split_name, split in (("dev", dev), ("test", test)):
            if split_name not in splits:
                continue
            for length in lengths:
                t = time.perf_counter()
                reranker_scores(split, spec, length, depth, score_root, shard_size=shard_size,
                                progress=f"{name} {split_name} {model} {length} tokens")
                print(f"{name} {split_name} {model} {length} tokens: {len(split.query_ids)} queries × top {depth} "
                      f"in {time.perf_counter() - t:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="all", choices=[*SOURCES, "all"])
    parser.add_argument("--held-out", choices=sorted(HELD_OUT), help="run the shipped setting on a held-out dataset")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_ROOT)
    parser.add_argument("--score-dir", type=Path, default=SCORE_ROOT)
    parser.add_argument("--out", type=Path, default=Path("reports/phase4"))
    parser.add_argument("--score-only", action="store_true", help="only fill the score cache, then stop")
    parser.add_argument("--model", default="minilm", choices=sorted(MODELS))
    parser.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    parser.add_argument("--splits", default="dev,test")
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--shard-size", type=int, default=4096,
                        help="with --score-only: pairs per saved shard; smaller saves progress more often")
    args = parser.parse_args()

    names = list(SOURCES) if args.dataset == "all" else [args.dataset]
    if args.score_only:
        score_only(names, args.model, [int(x) for x in args.lengths.split(",")], args.splits.split(","),
                   args.depth, args.data_dir, args.cache_dir, args.score_dir, args.shard_size)
        return
    if args.held_out:
        held_out(args.held_out, args.data_dir, args.cache_dir, args.score_dir, args.out)
        return

    latency = load_latency()
    grid = rerank_grid()
    p95s = budget_p95s(latency, "minilm", grid, names)  # before any scoring: an incomplete bench stops here
    start = time.perf_counter()
    splits = {name: build_splits(name, args.data_dir, args.cache_dir) for name in names}

    # The protocol: every choice on development queries first; only then touch test.
    dev = {name: score_split(d, MINILM_L6, LENGTHS, DEPTH, args.score_dir, f"{name} dev")
           for name, (d, _) in splits.items()}
    choice = choose(dev, grid, p95s)
    b, u = choice.budgeted, choice.unbudgeted
    average = choice.average()
    print(f"hybrid    average dev nDCG@10 {average[0]:.4f}", flush=True)
    print(f"budgeted  {b.label()}: {average[grid.index(b)]:.4f}", flush=True)
    print(f"no budget {u.label()}: {average[grid.index(u)]:.4f}", flush=True)
    if b != SHIPPED and names == list(SOURCES):
        print(f"note      this differs from rerank.SHIPPED ({SHIPPED.label()}); update it if the change is intended",
              flush=True)
    at = b if b.weight > 0 else u
    larger_dev = {name: Scored(d, {at.max_length: reranker_scores(d, GTE_RERANKER, at.max_length, at.candidates,
                                                                  args.score_dir, progress=f"{name} dev larger")})
                  for name, (d, _) in splits.items()}
    larger_config, larger_dev_scores = choose_weight(larger_dev, at)
    print(f"larger    {larger_config.label()} (chosen in {time.perf_counter() - start:.0f} s)", flush=True)

    hard_path = Path("reports/phase3/hard_queries.json")
    hard = json.loads(hard_path.read_text()) if hard_path.exists() else {}
    results = {}
    for name in names:
        test_split = splits[name][1]
        test = score_split(test_split, MINILM_L6, LENGTHS, DEPTH, args.score_dir, f"{name} test")
        larger = Scored(test_split, {at.max_length: reranker_scores(test_split, GTE_RERANKER, at.max_length,
                                                                    at.candidates, args.score_dir,
                                                                    progress=f"{name} test larger")})
        result, details = evaluate_test(name, test, choice, larger, larger_config, hard.get(name))
        result["larger_dev_nDCG@10_by_weight"] = dict(zip(map(str, WEIGHTS), larger_dev_scores[name]))
        write_json(args.out / f"rerank_{name}.json", result)
        (args.out / f"losers_{name}.md").write_text(losers_markdown(name, result, details, test_split.dataset))
        results[name] = result
        m = result["test_metrics"]
        print(f"{name:9} test nDCG@10: hybrid {m['Hybrid']['nDCG@10']:.4f}  reranked {m['Reranked']['nDCG@10']:.4f}  "
              f"no budget {m['Reranked, no budget']['nDCG@10']:.4f}  larger {m['Larger reranker']['nDCG@10']:.4f}  "
              f"ceiling {result['ceilings'][str(b.candidates)]['oracle_nDCG@10']:.4f}", flush=True)
    if names == list(SOURCES):
        (args.out / "rerank.md").write_text(summary_markdown(results, choice, latency))
        chart(results, choice, latency, args.out / "rerank.svg", larger_config)


if __name__ == "__main__":
    main()
