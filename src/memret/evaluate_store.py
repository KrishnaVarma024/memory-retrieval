"""Load each benchmark into the SQLite store, check it ranks exactly as Phase 3 did, and time it.

    uv run python -m memret.evaluate_store --dataset all

Rankings. For each dataset the test corpus goes into a fresh store with Phase
2's cached vectors, one chunk per document in corpus order, so chunk id =
position + 1 and ties break the same way as Phase 3 (to the lower position).
Phase 3's in-memory HybridSearcher is built from the same corpus and vectors.
Every test query then runs through both, with the shipped fusion, and the
whole candidate set is compared: the same candidates, the same BM25 and cosine
score for each (bit for bit), the same ranks, and so the same fused top 10.
The store's nDCG@10 is also checked against reports/phase3. The gate is no
difference at all.

Timings, on the machine this runs on:
- ingest: documents a second through the store (analyze, postings, vectors,
  outbox), then building the vector index from the outbox;
- search: per query, the store against Phase 3's in-memory searcher;
- one document written or forgotten, per transaction, at synchronous NORMAL,
  FULL, and FULL with F_FULLFSYNC (the one that survives a power cut on macOS;
  Linux ignores it), and once more with the WAL's automatic checkpoint off, to
  show where the slow commits come from;
- recovery when reopening: the index file current, 200 writes behind, or gone.

Writes reports/phase5/store.json and store.md. On a machine that limits how
long one command may run, do it a part at a time:

    for part in parity writes recovery; do
        uv run python -m memret.evaluate_store --dataset fiqa --part $part
    done   # and the same for scifact and nfcorpus
    uv run python -m memret.evaluate_store --part report
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .cache import EmbeddingCache
from .datasets import DEFAULT_ROOT, SOURCES, load
from .dense import ExactIndex
from .embed import BGE_SMALL
from .engine import Engine, ingest_corpus
from .evaluate_dense import CACHE_ROOT
from .experiment import index_corpus, latency_summary, machine, tuned_bm25, write_json
from .hybrid import SHIPPED, HybridSearcher, fuse_scored
from .metrics import evaluate
from .store import NewDocument
from .text import DEFAULT

REPORTS = Path("reports/phase5")
PHASE3 = Path("reports/phase3")
K = 10
WRITES = 200  # documents written, then forgotten, per durability setting
# (synchronous, F_FULLFSYNC, WAL auto-checkpoint every N pages; 1000 is SQLite's default, 0 turns it off)
MODES = (("NORMAL", False, 1000), ("FULL", False, 1000), ("FULL", True, 1000), ("FULL", True, 0))


def _no_embed(texts: list[str]) -> np.ndarray:
    raise AssertionError("everything here comes with its vector; nothing should be embedded")


def _size(db: Path) -> tuple[float, dict[str, float]]:
    """A closed database's size in MB once its WAL is folded in, and the MB each table and index takes."""
    con = sqlite3.connect(db)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    try:  # dbstat is compiled into most builds of SQLite, not all
        tables = {name: mb for name, mb in con.execute(
            "SELECT name, sum(pgsize) / 1048576.0 FROM dbstat GROUP BY name ORDER BY 2 DESC")}
    except sqlite3.OperationalError:
        tables = {}
    con.close()
    return db.stat().st_size / 2**20, tables


def _fresh(*paths: Path) -> None:
    for p in paths:
        for q in (p, Path(f"{p}-wal"), Path(f"{p}-shm")):
            q.unlink(missing_ok=True)


def _copy_db(src: Path, dst: Path) -> None:
    """Copy a closed database: fold the WAL into the main file first, so one file is the whole database."""
    con = sqlite3.connect(src)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()
    _fresh(dst)
    shutil.copyfile(src, dst)


def parity(name: str, root: Path, cache_root: Path, work: Path) -> dict:
    """Both searchers over one test corpus: compare every query's candidates, then time both."""
    test = load(name, "test", root)
    k1, b = tuned_bm25(name)
    cache = EmbeddingCache(BGE_SMALL.fingerprint, BGE_SMALL.dim, cache_root)
    doc_vectors = cache.get_many(list(test.docs), _no_embed)
    query_ids = sorted(test.queries)
    query_vectors = cache.get_many([BGE_SMALL.query_prefix + test.queries[q] for q in query_ids], _no_embed)

    index, _ = index_corpus(test.docs, DEFAULT)
    phase3 = HybridSearcher(BM25(index, k1=k1, b=b), DEFAULT, ExactIndex(doc_vectors))

    db, index_path = work / f"{name}.sqlite", work / f"{name}.index"
    _fresh(db, index_path)
    engine = Engine.open(db, index_path, BGE_SMALL, _no_embed, k1=k1, b=b)
    owner = engine.store.owner("benchmark")
    ingest_s = ingest_corpus(engine, owner, test.doc_ids, test.docs, doc_vectors)
    start = time.perf_counter()
    engine.checkpoint()
    index_build_s = time.perf_counter() - start
    if engine.index.ids.tolist() != list(range(1, len(test.docs) + 1)):
        raise RuntimeError("chunk ids are not corpus positions + 1, so ties would break differently")

    same_candidates = same_scores = same_ranks = same_top = 0
    worst = 0.0
    run: dict[str, list[str]] = {}
    ms_store, ms_memory = [], []
    for q, vector in zip(query_ids, query_vectors):
        text = test.queries[q]
        t0 = time.perf_counter()
        theirs = phase3.candidates(text, vector, SHIPPED.depth)
        top3, _ = fuse_scored(theirs, SHIPPED, K + 1)
        t1 = time.perf_counter()
        ours = engine.candidates(text, vector, SHIPPED.depth)
        top5, _ = fuse_scored(ours, SHIPPED, K + 1)
        stored = engine.store.chunks(top5.tolist())
        t2 = time.perf_counter()
        ms_memory.append((t1 - t0) * 1e3)
        ms_store.append((t2 - t1) * 1e3)

        if np.array_equal(ours.docs - 1, theirs.docs):
            same_candidates += 1
            same_scores += bool(np.array_equal(ours.scores, theirs.scores))
            same_ranks += bool(np.array_equal(ours.ranks, theirs.ranks))
            worst = max(worst, float(np.abs(ours.scores - theirs.scores).max(initial=0.0)))
        mine = [stored[int(c)].external_id for c in top5]
        same_top += mine == [test.doc_ids[i] for i in top3]
        run[q] = [d for d in mine if d != q][:K]  # Phase 3's convention: drop a hit whose id is the query's

    ndcg = float(evaluate(run, test.qrels).mean()["nDCG@10"])
    reported = json.loads((PHASE3 / f"hybrid_{name}.json").read_text())["test_metrics"]["Hybrid"]["nDCG@10"]
    postings = engine.store.con.execute("SELECT count(*) FROM postings").fetchone()[0]
    terms = engine.store.con.execute("SELECT count(*) FROM terms").fetchone()[0]
    engine.close()
    database_mb, tables = _size(db)
    return {
        "documents": len(test.docs), "queries": len(query_ids), "bm25": {"k1": k1, "b": b},
        "fusion": SHIPPED.label(),
        "same_candidates": same_candidates, "same_scores": same_scores, "same_ranks": same_ranks,
        "same_top_10": same_top, "largest_score_difference": worst,
        "nDCG@10": ndcg, "nDCG@10_phase3_report": reported, "matches_report": round(ndcg, 6) == reported,
        "ingest": {"seconds": ingest_s, "docs_per_s": len(test.docs) / ingest_s, "index_build_s": index_build_s},
        "size": {"database_mb": database_mb, "tables_mb": tables, "index_file_mb": index_path.stat().st_size / 2**20,
                 "corpus_text_mb": sum(len(d.encode()) for d in test.docs) / 2**20,
                 "postings": postings, "terms": terms},
        "search_ms": {"store": latency_summary(np.array(ms_store)), "in_memory": latency_summary(np.array(ms_memory))},
    }


def writes(name: str, root: Path, cache_root: Path, work: Path) -> dict:
    """Write, then forget, WRITES documents one transaction each, under each durability setting.

    Each setting starts from a copy of the loaded store. The texts are the corpus's own first WRITES
    documents stored again under new ids, so they come with vectors and match real document lengths.
    """
    test = load(name, "test", root)
    k1, b = tuned_bm25(name)
    cache = EmbeddingCache(BGE_SMALL.fingerprint, BGE_SMALL.dim, cache_root)
    texts = test.docs[:WRITES]
    vectors = cache.get_many(texts, _no_embed)
    out = {}
    for synchronous, full, autocheckpoint in MODES:
        label = f"{synchronous}{' + F_FULLFSYNC' if full else ''}{', no auto-checkpoint' if not autocheckpoint else ''}"
        db, index_path = work / f"{name}-write.sqlite", work / f"{name}-write.index"
        _copy_db(work / f"{name}.sqlite", db)
        shutil.copyfile(work / f"{name}.index", index_path)
        engine = Engine.open(db, index_path, BGE_SMALL, _no_embed, k1=k1, b=b, synchronous=synchronous, fullfsync=full)
        engine.store.con.execute(f"PRAGMA wal_autocheckpoint = {autocheckpoint}")
        owner = engine.store.owner("writer")
        put_ms, forget_ms = [], []
        for i, (t, v) in enumerate(zip(texts, vectors)):
            start = time.perf_counter()
            engine.store.put_document(NewDocument(owner, "memory", f"new-{i}", t, [(0, len(t))], v[None, :]))
            put_ms.append((time.perf_counter() - start) * 1e3)
        for i in range(len(texts)):
            start = time.perf_counter()
            engine.forget(owner, "memory", f"new-{i}")
            forget_ms.append((time.perf_counter() - start) * 1e3)
        start = time.perf_counter()
        applied = engine.checkpoint()
        out[label] = {"put_ms": latency_summary(np.array(put_ms)), "forget_ms": latency_summary(np.array(forget_ms)),
                      "checkpoint": {"outbox_rows": applied, "seconds": time.perf_counter() - start}}
        engine.close()
        _fresh(db, index_path)
    return out


def recovery(name: str, root: Path, cache_root: Path, work: Path) -> dict:
    """Time Engine.open when the index file is current, WRITES writes behind, and missing."""
    test = load(name, "test", root)
    k1, b = tuned_bm25(name)
    cache = EmbeddingCache(BGE_SMALL.fingerprint, BGE_SMALL.dim, cache_root)
    db, index_path = work / f"{name}-recovery.sqlite", work / f"{name}-recovery.index"
    _copy_db(work / f"{name}.sqlite", db)
    shutil.copyfile(work / f"{name}.index", index_path)

    def reopen() -> tuple[float, Engine]:
        start = time.perf_counter()
        engine = Engine.open(db, index_path, BGE_SMALL, _no_embed, k1=k1, b=b)
        return time.perf_counter() - start, engine

    current_s, engine = reopen()
    current = engine.recovery
    texts = test.docs[:WRITES]
    owner = engine.store.owner("writer")
    for i, (t, v) in enumerate(zip(texts, cache.get_many(texts, _no_embed))):
        engine.store.put_document(NewDocument(owner, "memory", f"new-{i}", t, [(0, len(t))], v[None, :]))
    engine.close()  # no checkpoint: the index file is now WRITES outbox rows behind
    behind_s, engine = reopen()
    behind = engine.recovery
    engine.close()
    index_path.unlink()
    missing_s, engine = reopen()
    missing = engine.recovery
    engine.close()
    _fresh(db, index_path)
    return {"index_current": {"seconds": current_s, "how": current.how, "replayed": current.replayed},
            f"index_{WRITES}_behind": {"seconds": behind_s, "how": behind.how, "replayed": behind.replayed},
            "index_missing": {"seconds": missing_s, "how": missing.how, "replayed": missing.replayed}}


def markdown(report: dict) -> str:
    r = report["datasets"]
    lines = ["# Phase 5: the store against Phase 3", "",
             f"Machine: {report['machine']['platform']}, {report['machine']['cpus']} CPUs.", "",
             "## Rankings", "",
             f"Every test query through the SQLite store and through Phase 3's in-memory searcher, fusion "
             f"`{SHIPPED.label()}`. A candidate set matches when it has the same documents with bit-identical "
             f"BM25 and cosine scores and the same ranks.", "",
             "| Dataset | Documents | Queries | Same candidates | Same scores | Same ranks | Same top 10 | nDCG@10 | Phase 3 report |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, d in r.items():
        p = d["parity"]
        lines.append(f"| {name} | {p['documents']:,} | {p['queries']} | {p['same_candidates']} | {p['same_scores']} | "
                     f"{p['same_ranks']} | {p['same_top_10']} | {p['nDCG@10']:.6f} | {p['nDCG@10_phase3_report']:.6f} |")
    lines += ["", "## Loading and size", "",
              "| Dataset | Ingest (docs/s) | Vector index built from the outbox (s) | Database (MB) | Index file (MB) | Corpus text (MB) | Postings |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, d in r.items():
        p = d["parity"]
        lines.append(f"| {name} | {p['ingest']['docs_per_s']:,.0f} | {p['ingest']['index_build_s']:.2f} | "
                     f"{p['size']['database_mb']:.1f} | {p['size']['index_file_mb']:.1f} | "
                     f"{p['size']['corpus_text_mb']:.1f} | {p['size']['postings']:,} |")
    lines += ["", "Where the database's bytes go (MB):", "",
              "| Dataset | Vectors (embedding_cache) | Chunk text (chunks) | Postings | Postings by chunk (index) | Everything else |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, d in r.items():
        t = dict(d["parity"]["size"]["tables_mb"])
        if t:
            big = [t.pop(k, 0.0) for k in ("embedding_cache", "chunks", "postings", "postings_chunk")]
            lines.append(f"| {name} | " + " | ".join(f"{v:.1f}" for v in big) + f" | {sum(t.values()):.1f} |")
    lines += ["", "## Search latency", "", "Per query, candidates plus fusion (and, for the store, reading the 11 chunks back).", "",
              "| Dataset | Store p50 (ms) | Store p95 (ms) | In memory p50 (ms) | In memory p95 (ms) |",
              "| --- | --- | --- | --- | --- |"]
    for name, d in r.items():
        s, m = d["parity"]["search_ms"]["store"], d["parity"]["search_ms"]["in_memory"]
        lines.append(f"| {name} | {s['p50_ms']:.1f} | {s['p95_ms']:.1f} | {m['p50_ms']:.1f} | {m['p95_ms']:.1f} |")
    lines += ["", f"## One write per transaction ({WRITES} puts, then {WRITES} forgets)", "",
              "| Dataset | Setting | Put p50 (ms) | Put p95 (ms) | Forget p50 (ms) | Forget p95 (ms) | Checkpoint (s) |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, d in r.items():
        for label, w in d["writes"].items():
            lines.append(f"| {name} | {label} | {w['put_ms']['p50_ms']:.2f} | {w['put_ms']['p95_ms']:.2f} | "
                         f"{w['forget_ms']['p50_ms']:.2f} | {w['forget_ms']['p95_ms']:.2f} | {w['checkpoint']['seconds']:.2f} |")
    lines += ["", "## Reopening (recovery)", "", "| Dataset | Index file | How | Outbox rows replayed | Seconds |",
              "| --- | --- | --- | --- | --- |"]
    for name, d in r.items():
        for label, v in d["recovery"].items():
            lines.append(f"| {name} | {label.removeprefix('index_').replace('_', ' ')} | {v['how']} | {v['replayed']} | {v['seconds']:.2f} |")
    return "\n".join(lines + [""])


PARTS = {"parity": parity, "writes": writes, "recovery": recovery}  # in this order: each needs the store parity built


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default="all", help=f"one of {sorted(SOURCES)} or 'all'")
    parser.add_argument("--part", default="all", choices=["all", *PARTS, "report"],
                        help="run one part at a time (each keeps its result in --work), then 'report' to write the reports")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cache", type=Path, default=CACHE_ROOT)
    parser.add_argument("--work", type=Path, default=Path("runs/store"), help="where the stores are built")
    parser.add_argument("--report", type=Path, default=REPORTS)
    args = parser.parse_args()
    names = ["scifact", "nfcorpus", "fiqa"] if args.dataset == "all" else [args.dataset]
    args.work.mkdir(parents=True, exist_ok=True)
    for name in names:
        for part in (list(PARTS) if args.part == "all" else [args.part] if args.part in PARTS else []):
            result = PARTS[part](name, args.root, args.cache, args.work)
            write_json(args.work / f"{name}.{part}.json", {"machine": machine(), "result": result})
            if part == "parity":
                print(f"{name}: top 10 same for {result['same_top_10']}/{result['queries']}, candidates "
                      f"{result['same_candidates']}, nDCG@10 {result['nDCG@10']:.6f} "
                      f"(report {result['nDCG@10_phase3_report']:.6f})", flush=True)
    if args.part not in ("all", "report"):
        return
    report = {"machine": machine(), "sqlite": sqlite3.sqlite_version, "datasets": {}}
    for name in names:
        report["datasets"][name] = {}
        for part in PARTS:
            saved = json.loads((args.work / f"{name}.{part}.json").read_text())
            if saved["machine"] != report["machine"]:
                raise RuntimeError(f"{name} {part} was measured on another machine: {saved['machine']}")
            report["datasets"][name][part] = saved["result"]
        _fresh(args.work / f"{name}.sqlite", args.work / f"{name}.index")
    write_json(args.report / ("store.json" if args.dataset == "all" else f"store_{args.dataset}.json"), report)
    if args.dataset == "all":
        (args.report / "store.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
