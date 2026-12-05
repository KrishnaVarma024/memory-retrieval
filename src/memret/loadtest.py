"""Phase 7's load test: 100,000 chat turns, the service's real read path, latency percentiles, back-pressure.

Phase 0's targets, on the machine that serves (BENCH.md says which):

    search, full pipeline (embed, both retrievers, fusion, small reranker)   p95 under 250 ms
    search without the reranker                                             p95 under 50 ms
    both at 100,000 chunks

The corpus is real agent memory: the first 100,000 distinct chat turns of
LongMemEval_S (Phase 6's benchmark), one turn per chunk, in one owner's memory
(every search ranks all 100,000). The queries are LongMemEval's 500 questions.
Vectors come from Phase 2's on-disk embedding cache, so the slow part (about
an hour and a half on 2 CPUs) happens once per machine.

    uv run python -m memret.loadtest embed      # fill the embedding cache (resumable)
    uv run python -m memret.loadtest run        # build the store, measure, write reports/phase7/bench-<machine>.json
    uv run python -m memret.loadtest report     # BENCH.md from every reports/phase7/bench-*.json

`run` measures, in order:

1. startup: opening the store (recovery loads the index) and loading the models;
2. the read path in-process, one query at a time, per stage: no reranker;
   reranker within the 250 ms budget; reranker with no budget (what it would cost);
3. the HTTP service under closed-loop load at rising concurrency: throughput,
   latency percentiles, how many requests were refused (503) and how fast;
4. the same overload without back-pressure (a queue with no bound), to show
   what the bound buys;
5. writes: remembering a turn, and forgetting one with erase (which saves the
   vector index file, the expensive part), each timed alone;
6. a backup and the restore drill at full size.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path("data")
REPORTS = Path("reports/phase7")
N_CHUNKS = 100_000


@dataclass(frozen=True)
class CorpusTurn:
    session_id: str
    position: int
    role: str
    text: str
    occurred_at: str


def corpus(n: int = N_CHUNKS, path: Path | None = None) -> tuple[list[CorpusTurn], list[str]]:
    """The first n distinct turns of LongMemEval_S, questions and their sessions in file order; and the questions."""
    from . import longmemeval
    path = longmemeval.download(path or longmemeval.DEFAULT_PATH)
    raw = json.loads(Path(path).read_text())
    turns: dict[tuple[str, int], CorpusTurn] = {}
    for q in raw:
        for sid, date, session in zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"]):
            for i, t in enumerate(session):
                if (sid, i) not in turns and len(turns) < n:
                    turns[(sid, i)] = CorpusTurn(sid, i, t["role"], t["content"], longmemeval.parse_date(date))
    return list(turns.values()), [q["question"] for q in raw]


def embed_corpus(texts: list[str], *, root: Path = DATA / "cache", progress=True) -> np.ndarray:
    """bge-small vectors for every text, through Phase 2's on-disk cache: computed once per machine."""
    from .cache import EmbeddingCache
    from .embed import BGE_SMALL, Embedder
    cache = EmbeddingCache(BGE_SMALL.fingerprint, BGE_SMALL.dim, root)
    todo = sum(t not in cache for t in texts)
    if progress:
        print(f"{len(texts) - todo} of {len(texts)} vectors cached; embedding {todo}", flush=True)
    embedder = Embedder(BGE_SMALL) if todo else None
    done, start = [0], time.perf_counter()

    def compute(batch: list[str]) -> np.ndarray:
        out = embedder.encode(batch)
        done[0] += len(batch)
        if progress:
            rate = done[0] / (time.perf_counter() - start)
            print(f"  {done[0]}/{todo} embedded, {rate:.0f}/s, {(todo - done[0]) / rate / 60:.0f} min left", flush=True)
        return out
    return cache.get_many(texts, compute)


def machine() -> dict:
    """What the numbers were measured on: they mean nothing without it."""
    info = {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
            "cpus": os.cpu_count(), "sqlite": sqlite3.sqlite_version}
    try:
        if sys.platform == "darwin":
            info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                         text=True).stdout.strip()
            info["memory_gb"] = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                                         text=True).stdout) / 2**30)
        else:
            cpu = [line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name")]
            info["cpu"] = cpu[0] if cpu else platform.processor()
            mem = [line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal")]
            info["memory_gb"] = round(int(mem[0].split()[1]) / 2**20) if mem else None
    except (OSError, ValueError):
        pass
    try:
        import torch
        info["torch"], info["torch_threads"] = torch.__version__, torch.get_num_threads()
    except ImportError:
        pass
    return info


def pct(values, qs=(50, 95, 99)) -> dict:
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {}
    return {**{f"p{q}": round(float(np.percentile(a, q)), 2) for q in qs}, "mean": round(float(a.mean()), 2),
            "n": int(len(a))}


def build_store(home: Path, turns: list[CorpusTurn], vectors: np.ndarray, owner: str = "load") -> dict:
    """Bulk-load the turns as one owner's chat memory, 1,000 per transaction, then save the vector index.
    Each turn is stored exactly as the service's remember stores it (a 'chat' document, one chunk, a turns row),
    without queuing extraction: the load test measures the store, not a language model."""
    from .embed import BGE_SMALL
    from .engine import Engine
    from .store import NewDocument
    home.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    engine = Engine.open(home / "memory.sqlite", home / "memory.index", BGE_SMALL, lambda texts: None,
                         synchronous="NORMAL")
    try:
        o = engine.store.owner(owner)
        con = engine.store.con
        for start in range(0, len(turns), 1000):
            with engine.store.transaction("loadtest.build"):
                for t_, v in zip(turns[start:start + 1000], vectors[start:start + 1000]):
                    put = engine.store.put_in_transaction(NewDocument(
                        o, "chat", f"{t_.session_id}#{t_.position}", t_.text, [(0, len(t_.text))], v[None, :]))
                    con.execute("INSERT INTO turns(document_id, owner_id, session_id, position, role, text, occurred_at) "
                                "VALUES (?, ?, ?, ?, ?, ?, ?)", (put.document_id, o, t_.session_id, t_.position,
                                                                 t_.role, t_.text, t_.occurred_at))
        engine.checkpoint()
        engine.store.checkpoint_wal()
        chunks = engine.store.stats()["chunks"]
    finally:
        engine.close()
    return {"chunks": chunks, "seconds": round(time.perf_counter() - t, 1),
            "db_mb": round((home / "memory.sqlite").stat().st_size / 2**20, 1),
            "index_mb": round((home / "memory.index").stat().st_size / 2**20, 1)}


def bench_keyword(home: Path, queries: list[str], owner: str = "load", n: int = 200) -> dict:
    """Keyword search two ways on the same store: postings read from SQLite per query (Phase 5) and from the
    in-memory copy (postings.py). The same BM25 and owner check; the scores must be identical."""
    from .embed import BGE_SMALL
    from .store import Store
    from .text import DEFAULT
    out, results = {}, {}
    for name, in_memory in (("sqlite", False), ("memory", True)):
        t = time.perf_counter()
        store = Store(home / "memory.sqlite", BGE_SMALL, postings_in_memory=in_memory)
        opened = time.perf_counter() - t
        try:
            owner_id = store.owner_id(owner)
            times, got = [], []
            for q in queries[:n]:
                t = time.perf_counter()
                ids, scores = store.bm25_arrays(DEFAULT(q), 0.9, 0.4)
                mine = store.live_mask(ids, owner_id)
                times.append((time.perf_counter() - t) * 1000)
                got.append((ids[mine], scores[mine]))
        finally:
            store.close()
        results[name] = got
        out[name] = {"open_seconds": round(opened, 2), "latency_ms": pct(times)}
    out["identical"] = all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                           for a, b in zip(results["sqlite"], results["memory"]))
    out["queries"] = min(n, len(queries))
    print(f"  keyword: sqlite p95 {out['sqlite']['latency_ms']['p95']} ms, memory p95 "
          f"{out['memory']['latency_ms']['p95']} ms, identical {out['identical']}", flush=True)
    return out


def bench_pipeline(home: Path, models, queries: list[str], owner: str = "load", warmup: int = 10) -> dict:
    """The read path in this process, one query at a time: each stage's latency, in three modes."""
    from . import pipeline
    from .embed import BGE_SMALL
    from .engine import Engine
    from .hybrid import SHIPPED
    from .rerank import BUDGET_MS, SHIPPED as RERANK
    engine = Engine.open(home / "memory.sqlite", home / "memory.index", BGE_SMALL, models.embed)
    out = {}
    try:
        owner_id = engine.store.owner_id(owner)
        sample = [t for (t,) in engine.store.con.execute(
            "SELECT text FROM chunks WHERE id IN (SELECT id FROM chunks ORDER BY random() LIMIT 40)")]
        cost = models.calibrate(sample)  # as the service does at start: alone, on the store's own chunks
        out["cost_model"] = {"fixed_ms": round(cost.fixed_ms, 3), "per_token_ms": round(cost.per_token_ms, 5),
                             "margin": round(cost.margin, 3)}
        modes = {"no_rerank": {}, "rerank_within_budget": dict(encoder=models.encoder, rerank=RERANK, cost=models.cost,
                                                               budget_ms=BUDGET_MS),
                 "rerank_unbounded": dict(encoder=models.encoder, rerank=RERANK)}
        for mode, kw in modes.items():
            for q in queries[:warmup]:
                pipeline.search(engine, models.embed_query, q, fusion=SHIPPED, owner_id=owner_id, **kw)
            stages: dict[str, list[float]] = {}
            degraded: dict[str, int] = {}
            reranked = []
            for q in queries:
                o = pipeline.search(engine, models.embed_query, q, fusion=SHIPPED, owner_id=owner_id, **kw)
                for stage, ms in o.timings_ms.items():
                    stages.setdefault(stage, []).append(ms)
                for flag in o.degraded:
                    degraded[flag] = degraded.get(flag, 0) + 1
                reranked.append(o.reranked)
            out[mode] = {"stages": {k: pct(v) for k, v in stages.items()}, "degraded": degraded,
                         "mean_reranked": round(float(np.mean(reranked)), 2), "queries": len(queries)}
            print(f"  {mode}: total p95 {out[mode]['stages']['total_ms']['p95']} ms", flush=True)
    finally:
        engine.close()
    return out


async def _closed_loop(url: str, queries: list[str], concurrency: int, seconds: float, body: dict) -> dict:
    """`concurrency` clients, each sending its next search as soon as the last answer arrives, or Retry-After
    seconds after a 503, as a well-behaved client does."""
    import httpx
    stop = time.perf_counter() + seconds
    ok, refused, other, degraded, server_queue = [], [], [], 0, []
    kinds: dict[str, int] = {}

    async def client(i: int, http: httpx.AsyncClient):
        nonlocal degraded
        n = i
        while time.perf_counter() < stop:
            q = queries[n % len(queries)]
            n += concurrency
            t = time.perf_counter()
            r = await http.post(url, json=dict(body, query=q))
            ms = (time.perf_counter() - t) * 1000
            if r.status_code == 200:
                ok.append(ms)
                j = r.json()
                degraded += bool(j["degraded"])
                server_queue.append(j["timings_ms"].get("queue_ms", 0.0))
            elif r.status_code == 503:
                refused.append(ms)
                kinds[r.json().get("error", "?")] = kinds.get(r.json().get("error", "?"), 0) + 1
                # A well-behaved client waits as told before trying again; one that doesn't is a different test.
                await asyncio.sleep(float(r.headers.get("retry-after", "1")))
            else:
                other.append(r.status_code)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=120, limits=limits) as http:
        start = time.perf_counter()
        await asyncio.gather(*[client(i, http) for i in range(concurrency)])
        elapsed = time.perf_counter() - start
    return {"concurrency": concurrency, "seconds": round(elapsed, 1), "answered": len(ok),
            "throughput_per_s": round(len(ok) / elapsed, 2), "latency_ms": pct(ok),
            "refused": len(refused), "refused_latency_ms": pct(refused), "refused_why": kinds, "errors": len(other),
            "degraded": degraded, "server_queue_ms": pct(server_queue)}


def bench_http(home: Path, queries: list[str], *, levels=(1, 2, 4, 8, 16, 32, 64), seconds: float = 20,
               owner: str = "load", log_dir: Path | None = None) -> dict:
    """The service over HTTP under closed-loop load, the server in a process of its own (`memret.serve`, as an
    agent would run it), the clients in this one; then the same overload with an unbounded queue."""
    import asyncio as aio
    import socket
    import urllib.request

    def serve(args: list[str], name: str):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        log = (log_dir or home.parent) / f"requests-{name}.log"
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        t = time.perf_counter()
        proc = subprocess.Popen([sys.executable, "-m", "memret.serve", "--home", str(home), "--port", str(port),
                                 "--log-file", str(log), *args], env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"the service exited with {proc.returncode}; see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.05)
        return proc, port, time.perf_counter() - t

    out: dict = {}
    for name, args, body, lv in [
            ("search_no_rerank", ["--no-rerank"], {"owner": owner, "rerank": False}, levels),
            ("search_full", [], {"owner": owner}, levels),
            ("search_full_unbounded_queue", ["--max-waiting", "1000000", "--timeout", "3600"], {"owner": owner},
             (levels[-1],))]:
        proc, port, ready_s = serve(args, name)
        try:
            rows = []
            for c in lv:
                row = aio.run(_closed_loop(f"http://127.0.0.1:{port}/v1/search", queries, c, seconds, body))
                rows.append(row)
                print(f"  {name} x{c}: {row['throughput_per_s']}/s, p95 {row['latency_ms'].get('p95')} ms, "
                      f"refused {row['refused']} (p95 {row['refused_latency_ms'].get('p95')} ms)", flush=True)
            out[name] = {"levels": rows, "start_to_ready_seconds": round(ready_s, 2)}
        finally:
            proc.terminate()
            proc.wait(60)
    return out


def bench_writes(home: Path, models, turns: list[CorpusTurn], owner: str = "load", n: int = 30) -> dict:
    """Remembering a turn and forgetting one (with and without erase), each alone, through the service."""
    import asyncio as aio

    from .service import Service, Settings

    async def go():
        service = Service(Settings(home=home, rerank=None, maintain_every_s=3600), models)
        await service.start()
        try:
            remember, forget, erase = [], [], []
            for i in range(n):
                t = time.perf_counter()
                await service.remember(owner, "loadtest", i, "user", f"a new turn {i}: " + turns[i].text[:500],
                                       "2026-12-01T00:00:00Z")
                remember.append((time.perf_counter() - t) * 1000)
            await service._store(service.engine.checkpoint)
            for i in range(n):
                t = time.perf_counter()
                await service.forget_turn(owner, "loadtest", i, erase=i % 2 == 1)
                (erase if i % 2 else forget).append((time.perf_counter() - t) * 1000)
            return {"remember_ms": pct(remember), "forget_ms": pct(forget), "forget_with_erase_ms": pct(erase)}
        finally:
            await service.stop()
    return aio.run(go())


def bench_backup(home: Path, models, queries: list[str], owner: str = "load") -> dict:
    import shutil
    import tempfile

    from .backup import drill
    from .embed import BGE_SMALL
    scratch = Path(tempfile.mkdtemp(dir=home.parent, prefix="drill-"))
    try:
        r = drill(home, scratch, BGE_SMALL, models.embed, queries[:20], owner=owner)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {"backup_seconds": r.backup_seconds, "restore_seconds": r.restore_seconds,
            "open_seconds_rebuilding_index": r.open_seconds, "backup_mb": round(r.backup_bytes / 2**20, 1),
            "counts_match": r.counts_match, "searches_ok": f"{r.searches_ok}/{r.searches}", "passed": r.passed}


def run(n: int, out_dir: Path, *, seconds: float, levels, max_queries: int | None = None) -> Path:
    import shutil
    import tempfile

    from .models import LocalModels
    print("corpus ...", flush=True)
    turns, questions = corpus(n)
    questions = questions[:max_queries] if max_queries else questions
    vectors = embed_corpus([t.text for t in turns])
    result: dict = {"machine": machine(), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "corpus": {"source": "LongMemEval_S, first distinct turns", "chunks": len(turns),
                               "owners": 1, "queries": len(questions)}}
    work = Path(tempfile.mkdtemp(prefix="memret-load-"))
    home = work / "home"
    try:
        print("building the store ...", flush=True)
        result["build"] = build_store(home, turns, vectors)
        print(f"  {result['build']}", flush=True)
        print("loading models ...", flush=True)
        t = time.perf_counter()
        models = LocalModels()
        models.load()
        result["startup"] = {"models_seconds": round(time.perf_counter() - t, 1)}
        print("keyword search, SQLite and in memory ...", flush=True)
        result["keyword"] = bench_keyword(home, questions)
        print("in-process read path ...", flush=True)
        result["pipeline"] = bench_pipeline(home, models, questions)
        print("HTTP under load ...", flush=True)
        result["http"] = bench_http(home, questions, seconds=seconds, levels=levels, log_dir=work)
        result["startup"]["process_start_to_ready_seconds"] = result["http"]["search_full"]["start_to_ready_seconds"]
        print("writes ...", flush=True)
        result["writes"] = bench_writes(home, models, turns)
        print("backup and restore drill ...", flush=True)
        result["backup"] = bench_backup(home, models, questions)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "".join(ch if ch.isalnum() else "-" for ch in f"{result['machine']['system']}-{result['machine']['cpu']}")
    path = out_dir / f"bench-{name.lower()[:60].strip('-')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed", help="fill the embedding cache for the corpus (resumable)")
    e.add_argument("-n", type=int, default=N_CHUNKS)
    r = sub.add_parser("run", help="build the store and measure; writes reports/phase7/bench-<machine>.json")
    r.add_argument("-n", type=int, default=N_CHUNKS)
    r.add_argument("--seconds", type=float, default=20.0, help="per concurrency level")
    r.add_argument("--levels", default="1,2,4,8,16,32,64")
    r.add_argument("--out", type=Path, default=REPORTS)
    r.add_argument("--queries", type=int, help="use only the first N questions (a quick check, not a result)")
    rep = sub.add_parser("report", help="write BENCH.md from every reports/phase7/bench-*.json")
    rep.add_argument("--out", type=Path, default=Path("BENCH.md"))
    args = p.parse_args()
    if args.cmd == "embed":
        turns, _ = corpus(args.n)
        vectors = embed_corpus([t.text for t in turns])
        print(f"done: {len(vectors)} vectors")
    elif args.cmd == "run":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        run(args.n, args.out, seconds=args.seconds, levels=tuple(int(x) for x in args.levels.split(",")),
            max_queries=args.queries)
    else:
        from .bench_report import write_bench
        write_bench(sorted(REPORTS.glob("bench-*.json")), args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
