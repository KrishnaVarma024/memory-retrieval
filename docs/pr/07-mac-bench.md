# Phase 7 gate: the MacBook run, both latency targets met

## Summary

Phase 0 judges Phase 7's latency on "your MacBook". This adds that run (Apple M2, 8 CPUs, 16 GB) as the second machine in BENCH.md and rewrites the README and the design note around it. Both targets are met, and the full pipeline meets its target with the reranker reading every candidate, not by skipping it as the 2-CPU machine had to.

## Results

| Search, p95 over HTTP at one client, 100,000 chunks | Apple M2 | 2 CPUs | Target |
| --- | --- | --- | --- |
| Full pipeline | 160 ms, all 10 candidates reranked | 186 ms, 1.4 of 10 reranked | 250 ms: **met** on both |
| No reranker | 22.8 ms | 58.3 ms | 50 ms: **met** on the M2, missed on 2 CPUs |

Phase 0's gate, all three parts: latency targets met on the MacBook; the marker-string deletion test passes; README and BENCH complete.

## What the M2 run showed

- **The service sheds quality before requests.** The rerank budget's clock starts when a request arrives, so time spent queued spends it. No answer degraded at 1 client; all 1,049 at 16, while throughput rose from 7.0 to 51.9 a second. BENCH.md now says so instead of leaving the jump unexplained.
- **Throughput is flat at 46.7 to 52.9 searches a second from 1 client to 64** (no reranker). The engine and models threads should overlap work across requests and barely do; Python's GIL is the likely reason, not yet measured. Written down in the design note.
- **Work that is mostly SQLite's own is slower on the M2** while everything else is faster: backup 37.6 s against 12.5 s, fetching texts 1.8 ms against 0.3 ms at p95. Not investigated; the two runs used different Python builds, so the load test now records the SQLite version for the next comparison.

## What changed

| File | Change |
| --- | --- |
| `reports/phase7/bench-darwin-apple-m2.json` | The MacBook run, as `memret.loadtest run` wrote it |
| `BENCH.md` | Both machines, from `memret.loadtest report` |
| `src/memret/bench_report.py` | "all 10 candidates" when the reranker read them all; why load sheds reranking; SQLite's version on the machine line |
| `src/memret/loadtest.py` | Records `sqlite3.sqlite_version` with the machine |
| `README.md`, `docs/design/07-service.md` | Results from both machines, the MacBook first; the two findings above under Results and Limits |
| `tests/test_loadtest.py` | The new report wording and an older JSON without the SQLite field (fails without the change) |

## Test plan

```bash
uv sync --locked --extra dense --extra service
uv run pytest -q                              # 439 passed
uv run python -m memret.loadtest report       # BENCH.md from both JSON files, byte for byte
```

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
