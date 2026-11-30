"""Measure what reranking costs on this machine, then check the time budget holds.

    uv run python -m memret.bench_rerank --dataset all            # before evaluate_rerank
    uv run python -m memret.bench_rerank --check --dataset all    # after it has chosen

Sweep: for each dataset, 100 of the development queries evaluate_rerank
chooses on, one at a time, end to end and with no budget: embed the query with
bge-small (live, not from the cache), retrieve and fuse as Phase 3 does, then
rerank N candidates at each pair length. Every stage is timed. A cost model per
pair length (milliseconds per token, fitted on real candidates) is saved with
the timings in reports/phase4/latency.json. evaluate_rerank reads that file to
know which settings fit the budget on this machine: the setting you can ship
depends on the hardware you serve from, so the measurement is an input to the
choice, not a footnote to it.

Check: every test query through the shipped setting (rerank.SHIPPED), budget
on. Reports how many queries were fully reranked, partly, or not at all, the
latency, and nDCG@10 as served. Writes reports/phase4/budget.json and budget.md.

Both modes need torch and the models, and should run on a quiet machine:
anything else using the CPU shows up in the timings.
"""

from __future__ import annotations

import os

# NumPy's OpenBLAS and torch each keep their own pool of worker threads, one per
# core. After a matrix product, OpenBLAS's workers keep spinning for a while in
# case more work arrives, and that spinning takes the cores torch needs next: on
# a 4-CPU machine, a cross-encoder batch that takes 101 ms alone took 173 ms
# straight after the dense search's matrix product. One BLAS thread removes the
# fight; the dense search is a single matrix-vector product per query, which one
# core does in a few milliseconds. It must be set before NumPy is first imported.
# An explicit setting in the environment wins, so the slow case can be reproduced.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from collections.abc import Callable  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from .bm25 import BM25  # noqa: E402
from .cache import EmbeddingCache  # noqa: E402
from .datasets import DEFAULT_ROOT, DEV_SPLIT, SOURCES, load  # noqa: E402
from .dense import ExactIndex  # noqa: E402
from .embed import BGE_SMALL, Embedder  # noqa: E402
from .evaluate_dense import CACHE_ROOT  # noqa: E402
from .evaluate_hybrid import _encode  # noqa: E402
from .evaluate_rerank import CANDIDATES, LATENCY_FILE, LENGTHS, MODELS, dev_sample  # noqa: E402
from .experiment import index_corpus, latency_summary, machine, tuned_bm25, write_json  # noqa: E402
from .hybrid import SHIPPED as SHIPPED_FUSION  # noqa: E402
from .hybrid import HybridSearcher  # noqa: E402
from .metrics import evaluate  # noqa: E402
from .rerank import (BUDGET_MS, SHIPPED, CrossEncoder, RerankConfig, RerankedSearcher,  # noqa: E402
                     fit_cost_model)
from .text import DEFAULT  # noqa: E402

BATCH = 10  # candidates per forward pass in the served path; the budget is checked between batches


def _embedder() -> tuple[Embedder, Callable[[str], np.ndarray]]:
    embedder = Embedder(BGE_SMALL)
    return embedder, lambda text: embedder.encode([embedder.query_text(text)])[0]


def searcher_for(name: str, split: str, root: Path, cache_root: Path):
    """Phase 3's hybrid searcher over one dataset, and the queries of one split. Builds only what serving needs."""
    ds = load(name, split, root)
    k1, b = tuned_bm25(name)
    index, _ = index_corpus(ds.docs, DEFAULT)
    vectors = EmbeddingCache(BGE_SMALL.fingerprint, BGE_SMALL.dim, cache_root).get_many(list(ds.docs), _encode)
    return HybridSearcher(BM25(index, k1=k1, b=b), DEFAULT, ExactIndex(vectors)), ds


def sweep(name: str, model: str, lengths: list[int], candidates: list[int], queries: int, warmup: int,
          root: Path, cache_root: Path, on_row: Callable[[dict], None] | None = None, slow_queries: int = 40) -> dict:
    """Time every (candidates, length) setting; on_row is called with the result so far after each one."""
    hybrid, ds = searcher_for(name, DEV_SPLIT[name], root, cache_root)
    qids = dev_sample(list(ds.queries))[:queries]
    _, embed = _embedder()
    spec = MODELS[model]
    rows, costs = [], {}

    def result() -> dict:
        return {"split": DEV_SPLIT[name], "warmup": warmup, "batch": BATCH, "rows": list(rows),
                "cost_models": dict(costs)}

    for length in lengths:
        encoder = CrossEncoder(spec, length, batch_size=BATCH)
        pairs = []
        for q in qids[:6]:
            top = hybrid.search(ds.queries[q], embed(ds.queries[q]), SHIPPED_FUSION, 10)
            pairs += [(ds.queries[q], ds.docs[d]) for d in top]
        costs[str(length)] = asdict(fit_cost_model(encoder, pairs))
        for n in candidates:
            searcher = RerankedSearcher(hybrid, ds.docs, encoder, RerankConfig(n, length), embed=embed)
            warm = [searcher.search(ds.queries[q]).timings_ms["total_ms"] for q in qids[:warmup]]
            # A setting far over the budget needs no precise p95 to be ruled out: time fewer queries.
            timed = qids[:slow_queries] if warm and np.mean(warm) > 2 * BUDGET_MS else qids
            timings = defaultdict(list)
            for q in timed:
                t = searcher.search(ds.queries[q]).timings_ms
                for key, value in t.items():
                    timings[key].append(value)
                timings["before_rerank_ms"].append(t["embed_ms"] + t["retrieve_ms"])
            row = {"candidates": n, "max_length": length, "queries": len(timed),
                   **{key: latency_summary(np.array(v)) for key, v in timings.items()}}
            rows.append(row)
            stages = ", ".join(f"{k.removesuffix('_ms')} {row[k]['p50_ms']:.1f}"
                               for k in ("embed_ms", "retrieve_ms", "rerank_ms"))
            print(f"{name:9} {model} top {n:3} at {length} tokens, {len(timed)} queries: total p50 "
                  f"{row['total_ms']['p50_ms']:7.1f} ms, p95 {row['total_ms']['p95_ms']:7.1f} ms ({stages})", flush=True)
            if on_row is not None:
                on_row(result())
    return result()


def check(name: str, root: Path, cache_root: Path, part: tuple[int, int] = (1, 1)) -> dict:
    """Every test query (or part i of n of them) through the shipped setting with the budget on.

    The cost model is fitted at start-up on this machine, as a server would on
    boot: the warm-up queries' candidates are timed through the reranker.
    """
    hybrid, ds = searcher_for(name, "test", root, cache_root)
    _, embed = _embedder()
    model = "minilm"
    encoder = CrossEncoder(MODELS[model], SHIPPED.max_length, batch_size=BATCH)
    every = sorted(ds.queries)
    pairs = []
    for q in every[:6]:
        top = hybrid.search(ds.queries[q], embed(ds.queries[q]), SHIPPED_FUSION, SHIPPED.candidates)
        pairs += [(ds.queries[q], ds.docs[d]) for d in top]
    cost = fit_cost_model(encoder, pairs)
    searcher = RerankedSearcher(hybrid, ds.docs, encoder, SHIPPED, embed=embed, cost=cost)
    i, n = part
    qids = every[(i - 1) * len(every) // n: i * len(every) // n]
    for q in qids[:10]:  # warm-up
        searcher.search(ds.queries[q], budget_ms=BUDGET_MS)
    run, statuses, timings, reranked = {}, defaultdict(int), defaultdict(list), []
    for q in qids:
        res = searcher.search(ds.queries[q], k=11, budget_ms=BUDGET_MS)
        run[q] = [d for d in (ds.doc_ids[p] for p in res.docs) if d != q][:10]
        statuses[res.status] += 1
        reranked.append(res.reranked)
        for key, value in res.timings_ms.items():
            timings[key].append(value)
    print(f"{name:9} part {i} of {n}: {len(qids)} queries, {dict(statuses)}", flush=True)
    return {"queries": qids, "run": run, "reranked": reranked, "statuses": dict(statuses), "timings": dict(timings),
            "config": SHIPPED.label(), "cost_model": asdict(cost)}


def _part_number(path: Path) -> int:
    """i from a part file named <dataset>-part<i>of<n>.json, so part 10 sorts after part 9."""
    return int(path.stem.rsplit("-part", 1)[1].split("of")[0])


def check_summary(name: str, parts: list[dict], qrels) -> dict:
    """Pool the parts of one dataset's check into its served quality and latency.

    Each part is its own process and fits its own cost model at start-up, so
    every part's model is reported, in part order, with how many queries it served.
    """
    run = {q: docs for p in parts for q, docs in p["run"].items()}
    statuses, timings, reranked = defaultdict(int), defaultdict(list), []
    for p in parts:
        for key, v in p["statuses"].items():
            statuses[key] += v
        for key, v in p["timings"].items():
            timings[key] += v
        reranked += p["reranked"]
    ndcg = float(evaluate(run, qrels).mean()["nDCG@10"])
    out = {"dataset": name, "queries": len(run), "config": parts[0]["config"], "budget_ms": BUDGET_MS,
           "cost_models": [{"part": f"{k} of {len(parts)}", "queries": len(p["queries"]), **p["cost_model"]}
                           for k, p in enumerate(parts, 1)],
           "statuses": dict(statuses),
           "reranked_candidates": {"mean": float(np.mean(reranked)), "min": int(np.min(reranked))},
           "over_budget": int(np.sum(np.array(timings["total_ms"]) > BUDGET_MS)),
           **{key: latency_summary(np.array(v)) for key, v in timings.items()}, "served_nDCG@10": ndcg}
    t = out["total_ms"]
    print(f"{name:9} {dict(statuses)}; total p50 {t['p50_ms']:.1f} ms, p95 {t['p95_ms']:.1f} ms, "
          f"max {t['max_ms']:.1f} ms; nDCG@10 as served {ndcg:.4f}", flush=True)
    return out


def _model_text(m: dict, several: bool) -> str:
    text = (f"{m['per_token_ms']:.4f} ms a token" if m["fixed_ms"] == 0
            else f"{m['fixed_ms']:.1f} ms + {m['per_token_ms']:.4f} ms a token")
    return text + (f" (part {m['part']})" if several else "")


def budget_markdown(results: dict, offline: dict[str, float]) -> str:
    first = next(iter(results.values()))
    lines = ["# Phase 4: the time budget, checked", "",
             f"Every test query, one at a time, through the shipped setting ({first['config']}) with a budget of "
             f"{first['budget_ms']:g} ms for the whole search: embedding the query, both retrievers, fusion and "
             "reranking. Before each batch of candidates, the cost model predicts whether it fits in the time left; "
             "if not, only the candidates already scored are reordered. **As served** is nDCG@10 of what users got; "
             "**offline** is the same setting with every candidate scored, from rerank.md.", "",
             "| Dataset | Queries | Fully reranked | Partly | Not reranked | Over budget | p50 | p95 | max | nDCG@10 as served | Offline |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in results.items():
        s = r["statuses"]
        lines.append(f"| {name} | {r['queries']} | {s.get('reranked', 0)} | {s.get('partial', 0)} "
                     f"| {s.get('not_reranked', 0)} | {r['over_budget']} | {r['total_ms']['p50_ms']:.1f} ms | {r['total_ms']['p95_ms']:.1f} ms "
                     f"| {r['total_ms']['max_ms']:.1f} ms | {r['served_nDCG@10']:.4f} "
                     f"| {offline.get(name, float('nan')):.4f} |")
    mach = first.get("machine", {})
    models = "; ".join(f"{name} " + ", ".join(_model_text(m, len(r["cost_models"]) > 1) for m in r["cost_models"])
                       for name, r in results.items())
    lines += ["", f"Machine: {mach.get('platform', '?')}, {mach.get('cpus', '?')} CPUs.", "",
              f"Cost models, fitted at start-up by each part of the check: {models}.", ""]
    return "\n".join(lines)


def merge_sweep(old: dict | None, new: dict) -> dict:
    """Add a sweep's rows and cost models to what was measured before; a re-measured setting replaces the old one."""
    if old is None:
        return new
    rows = {(r["candidates"], r["max_length"]): r for r in old["rows"]}
    rows.update({(r["candidates"], r["max_length"]): r for r in new["rows"]})
    return {**old, **{k: v for k, v in new.items() if k not in ("rows", "cost_models")},
            "rows": [rows[key] for key in sorted(rows)], "cost_models": {**old["cost_models"], **new["cost_models"]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="all", choices=[*SOURCES, "all"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_ROOT)
    parser.add_argument("--check", action="store_true", help="check the budget with the shipped setting")
    parser.add_argument("--part", default="1/1", help="with --check: run part i of n of the test queries, as i/n")
    parser.add_argument("--model", default="minilm", choices=sorted(MODELS))
    parser.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    parser.add_argument("--candidates", default=",".join(map(str, CANDIDATES)))
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--slow-queries", type=int, default=40,
                        help="queries timed for a setting whose warm-up averages over twice the budget")
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    import torch

    names = list(SOURCES) if args.dataset == "all" else [args.dataset]
    if args.check:
        i, n = (int(x) for x in args.part.split("/"))
        parts_dir = Path("runs/budget")
        for name in names:
            write_json(parts_dir / f"{name}-part{i}of{n}.json", check(name, args.data_dir, args.cache_dir, (i, n)))
        results = {}
        for name in SOURCES:  # pool every dataset whose parts are all present
            found = sorted(parts_dir.glob(f"{name}-part*of*.json"), key=_part_number)
            if not found:
                continue
            total = int(found[0].stem.rsplit("of", 1)[1])
            parts = [json.loads(f.read_text()) for f in found if f.stem.endswith(f"of{total}")]
            if len(parts) == total:
                results[name] = {**check_summary(name, parts, load(name, "test", args.data_dir).qrels),
                                 "machine": machine(), "torch_threads": torch.get_num_threads(),
                                 "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS")}
        if results:
            write_json(Path("reports/phase4/budget.json"), results)
            offline = {}
            for name in results:
                path = Path("reports/phase4") / f"rerank_{name}.json"
                if path.exists():
                    offline[name] = json.loads(path.read_text())["test_metrics"]["Reranked"]["nDCG@10"]
            Path("reports/phase4/budget.md").write_text(budget_markdown(results, offline))
        return

    latency = json.loads(LATENCY_FILE.read_text()) if LATENCY_FILE.exists() else {"models": {}}
    entry = latency["models"].setdefault(args.model, {"datasets": {}})
    spec = MODELS[args.model]
    entry["model"] = {"name": spec.name, "revision": spec.revision, "params_millions": spec.params_millions}
    latency.update({"budget_ms": BUDGET_MS, "machine": machine(), "torch_threads": torch.get_num_threads(),
                    "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS")})
    for name in names:
        before = entry["datasets"].get(name)

        def save(so_far: dict, name: str = name, before: dict | None = before) -> None:
            entry["datasets"][name] = merge_sweep(before, so_far)
            write_json(LATENCY_FILE, latency)  # after every setting, so a long or interrupted sweep keeps its rows

        start = time.perf_counter()
        sweep(name, args.model, [int(x) for x in args.lengths.split(",")],
              [int(x) for x in args.candidates.split(",")], args.queries, args.warmup,
              args.data_dir, args.cache_dir, on_row=save, slow_queries=args.slow_queries)
        print(f"{name:9} swept in {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
