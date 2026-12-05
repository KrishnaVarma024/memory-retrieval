# Phase 7: the memory service, with deletion you can prove

## Summary

The engine becomes a service an agent can use: an HTTP API and MCP tools over
one process that keeps every promise Phase 0 asked of it.

- **It answers when something breaks.** Each stage of a search can fail alone
  and the answer says so (`keyword_only`, `vector_only`, `not_reranked`,
  `partially_reranked`); a disk error is a 503 with the request id, never a
  half-true answer.
- **It stays fast when it is busy.** 4 requests run, 32 wait, and the next is
  refused at once with 503 and Retry-After. Every request has a deadline, and
  every write is idempotent, so a client that timed out can retry.
- **Forget means forgotten,** proven by Phase 0's marker-string test: the marker
  is looked for in the API, every table, both indexes, the cache, every file's
  raw bytes and the logs, and the test fails on three deliberately broken
  versions of deletion.
- **Backups while serving,** and a drill that restores one and checks it.
- **The embedding model can change without downtime:** backfill, compare, switch
  in one step, roll back.
- **Measured at 100,000 chat turns** (BENCH.md), which found keyword search
  taking 285 ms at p95 and cut it to 4.7 ms.

## Results

On the build machine, 2 CPUs (Intel(R) Xeon(R) Processor @ 2.10GHz), no GPU, at
100,000 chunks (BENCH.md has every table):

| Search, p95 over HTTP at one client | Measured | Target | |
| --- | --- | --- | --- |
| Full pipeline | 186 ms | 250 ms | met, but the reranker read 1.4 of its 10 candidates a query: on 2 CPUs the budget has little room left after embedding and retrieval |
| No reranker | 58.3 ms | 50 ms | missed: embedding the query alone takes 36.0 ms at p95 here |

The read path in-process, p95: embed 36.0 ms, keyword 8.8 ms, vector 17.0 ms,
fusion 0.5 ms, fetching the texts 0.3 ms. Keyword search reading its postings
from SQLite took 285 ms at p95 on the same store, from the in-memory copy
4.7 ms, with identical scores on every query.

Under load it answers about 21.5 searches a second without the reranker; there
is one models thread, so that is what 2 CPUs can embed. At 64 clients on the
full pipeline the bound keeps the median at 2.0 s (Little's law: 36 inside /
17.9 a second), where an unbounded queue gives 3.4 s (64 / 18.7); 560 requests
were refused, the 28 clients beyond the bound each told about once a second to
come back. A refusal does no work, yet took 98.1 ms at p95: with both CPUs busy
with inference, the event loop waits for CPU too.

Writes: remembering a turn 64.8 ms median, forgetting one 15.3 ms, forgetting
with erase 710 ms (it rewrites the 147 MB vector index file). A backup took
12.5 s for 689 MB, a restore 11.8 s, reopening the restored store (rebuilding its
vector index) 5.7 s; the drill passed: table counts matched and every search
answered. A service process goes from start to ready in 16.7 s.

Phase 0 judges the targets on the MacBook. Its run is the second machine in
BENCH.md once made (`uv run python -m memret.loadtest run`, then `report`).

## Why

Phase 0's last phase: "FastAPI and MCP interface, degraded modes, tracing, load
test, model migration, provable deletion, backup drill". Gate: latency targets
met or honestly missed; marker-string deletion test passes; README and BENCH
complete.

## What changed

| File | Change |
| --- | --- |
| `src/memret/pipeline.py` | The read path in stages (embed, retrieve, rerank, assemble), each timed and able to fail alone; every result explained (keyword rank and score, vector rank and cosine, fused, reranker) |
| `src/memret/service.py` | One engine thread for SQLite, one models thread; admission with a bound; deadlines; startup in the background (503 until ready); maintenance; extraction off the engine thread; migration control |
| `src/memret/api.py` | FastAPI: documents, turns, search, recall, facts, history, forget (document, turn, fact, owner), backup, migration, health; 422 naming the field; request ids; one JSON log line per request |
| `src/memret/mcp_tools.py` | `search`, `remember`, `recall`, `store_document`, `forget` as MCP tools, at `/mcp/` or over stdio; failures an agent can act on come back readable |
| `src/memret/models.py`, `serve.py` | The real models, loaded offline, warmed, the reranker's cost model fitted at start; `python -m memret.serve` |
| `src/memret/backup.py` | Online backup through its own connection; restore (refused while running, or from a damaged backup); the drill |
| `src/memret/migrate.py` | Backfill, candidate index from one snapshot, compare, switch in one step, roll back, retire |
| `src/memret/postings.py` | The keyword index's postings and chunk owners, a derived copy in memory, changed only after COMMIT |
| `src/memret/loadtest.py`, `bench_report.py` | The 100,000-turn load test and BENCH.md |
| `src/memret/engine.py`, `store.py`, `memory.py`, `vector_store.py` | Work split by what touches the store; owner lookup without creating; forget an owner; models with statuses; two bug fixes (below) |
| `tests/` | Pipeline, service, MCP, deletion, backup, migration, postings, load test: 70 new tests |
| `BENCH.md`, `reports/phase7/` | The load test's results, one JSON per machine |
| `docs/design/07-service.md`, `README.md` | The write-up; the README's service quickstart, Phase 7 results, decisions, limits |

## Two bugs found in Phase 5's code

- Opening a store with an embedding model other than its active one registered a
  second active model, and search ran over only the chunks written since: wrong
  answers, no error. Now refused.
- `catch_up` reported success when every outbox row after an index's position
  had been pruned, leaving the index missing chunks. The live index can't get
  there; a migration's candidate can. Now `OutboxGap`.

## How the tests were checked

A test that never failed proves little, so the important ones were run against
broken code:

| Test | Broken how | Caught |
| --- | --- | --- |
| Marker-string deletion | forget without erase; `secure_delete` off; erase without saving the vector index | all three, both modes (the third only after the test also checked files right after the forget: a clean shutdown had been saving the index for it) |
| Postings copy | a rollback reaching the copy; removals skipped; a score off by 10^-15 | all three (the first version of the test compared SQLite with itself) |
| Migration | no hold on outbox pruning | yes, which is how the silent gap in `catch_up` was found |

## Test plan

```bash
uv sync --locked --extra dense --extra service
uv run pytest -q                                   # 438 passed
uv run python -m memret.loadtest embed             # once per machine: 100,000 turns through bge-small
uv run python -m memret.loadtest run               # about 30 minutes; writes reports/phase7/bench-<machine>.json
uv run python -m memret.loadtest report            # BENCH.md from every machine's JSON
```

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
