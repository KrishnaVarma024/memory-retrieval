# Add a crash-safe SQLite store with a transactional outbox, deletes, and a 1,000-kill crash test

## Summary

Documents, chunks, keyword postings and embeddings now live in one SQLite
file, written one transaction per document. The in-memory vector index is
derived from it through an outbox that the same transaction appends to, and
recovery replays the outbox on start-up. A search never returns a chunk SQLite
no longer has, even before the index catches up. Phase 0's gate is met on both
halves: a writer killed 1,000 times at random and 100 times at ten named points,
with zero problems found after recovery; and on SciFact, NFCorpus and FiQA
every test query's candidates, scores and ranks are bit-identical to Phase 3's.
The cost is keyword search speed: nine times slower than in memory on FiQA.

## Why

Phases 1 to 4 rebuilt every index from fixed files on each run. An agent's
memory changes one document at a time, must forget on request, and lives in a
process that can die at any moment. A deleted document has copies in rows,
keyword postings, the vector index and SQLite's log, and a crash can land
between any two; this phase makes that safe and proves it by killing the
process.

## What changed

| File | What it does | Worth a close look |
| --- | --- | --- |
| `store.py` | Schema, `put_document(s)`, `forget`, content-addressed embeddings with reference counts, the outbox, BM25 over the postings table | `bm25_arrays`: the same floating-point additions in the same order as Phase 1, which is what makes the scores bit-identical. `_remove_chunks`: frequencies and reference counts go down, and a term or vector at zero is deleted |
| `vector_store.py` | `VectorIndex` (exact, rows in chunk-id order), atomic save with checksum, `recover`, `catch_up`, `checkpoint`, `dense_candidates` | Replay is idempotent; recovery rebuilds when the file is missing, damaged, from another model, or ahead of the database |
| `engine.py` | `Engine.open` (runs recovery), `put`, `forget`, `checkpoint`, Phase 3's hybrid search over the store | `candidates`: dead vector hits skipped before fusion; chunks newer than the index scored from SQLite's copy of their vector |
| `crashpoints.py`, `crash.py` | Named crash points; the harness: seeded operations in a child, SIGKILL, recover, recount everything | `check`: what "lost" and "resurrected" mean, exactly |
| `fts5_check.py` | FTS5 against our BM25, four ways | Why Phase 0's FTS5 plan was dropped |
| `evaluate_store.py` | The store against Phase 3 on three datasets; ingest, size, search, write and recovery costs | Runs in parts (`--part`) where a command's time is limited |
| `tests/` | 74 new tests | `test_the_checks_catch_*` (the crash checker is not vacuous); `test_forgotten_text_leaves_the_files_only_with_secure_delete` (with a control) |

About 2,000 lines of code and 630 of tests. `reports/` and `docs/` are generated or prose.

## Results

Crash tests (`reports/phase5/crash.md`):

| Kills | Last named point the process passed before dying | Problems after recovery |
| --- | --- | --- |
| 1,000 at random moments, 238,454 operations acknowledged in between | inside or just after a put: 585; a forget: 132; the vector index's apply and save: 131; recovery: 83; start-up: 69 | 0 |
| 100 aimed, 10 at each of 10 points | between writing and committing, just after committing (puts and forgets); after applying outbox rows; between writing the index file and renaming it; after renaming; inside recovery | 0 |

Fifteen minutes on a 2-CPU x86 container.

Rankings and cost, on the 4-CPU ARM VM (`reports/phase5/store.md`):

| Dataset | Same candidates as Phase 3 | nDCG@10, store = Phase 3 | Database | Search p50 / p95, store | In memory |
| --- | --- | --- | --- | --- | --- |
| SciFact | 300 of 300 | 0.741351 | 36.5 MB | 2.5 / 4.9 ms | 0.3 / 0.4 ms |
| NFCorpus | 323 of 323 | 0.371551 | 26.8 MB | 0.5 / 1.7 ms | 0.2 / 0.2 ms |
| FiQA | 648 of 648 | 0.418359 | 291.8 MB | 23.7 / 55.3 ms | 2.7 / 3.4 ms |

- FTS5's top 10 equals our BM25's for 16/300 SciFact, 69/323 NFCorpus and
  1/648 FiQA queries; its nDCG is not worse.
- One document per transaction: `synchronous=FULL` adds about 1.7 ms at the
  median. The ~20 ms p95 in every mode is the WAL's automatic checkpoint; with
  it off, p95 is under 5 ms.
- Reopening FiQA: 0.10 s with a current index file, 0.26 s 200 writes behind,
  0.27 s rebuilding with no file.
- The database is 5 to 7 times the corpus text: vectors, text, postings, and an
  index on postings by chunk used only by deletes.

Write-up: `docs/design/05-storage.md`.

## Decisions a reviewer may question

- **Our own postings, not FTS5.** FTS5 would give one less thing to maintain,
  and it ranks as well. But the gate is Phase 3's rankings, and it can't
  produce them. We maintain document frequencies and statistics in the same
  transaction instead, and a crash-test check recounts them every round.
- **Exact NumPy search, not FAISS.** Phase 2 shipped exact search; at this size
  it is a few milliseconds and never wrong, and a delete really removes a
  vector. HNSW comes back when a collection nears a million chunks.
- **One live version per document.** Phase 0's schema kept every text as a new
  row. Old versions as searchable history is Phase 6's question.
- **The keyword path is slow.** One row per posting, read through Python's
  sqlite3. Packed posting lists would fix it and are the next change; this PR
  is about correctness, and the parity check pins the behaviour any faster
  version must keep.
- **Global BM25 statistics.** All owners share idf and average length, so one
  owner's data shifts another's scores slightly. Deciding that belongs with
  multi-tenant serving (Phase 7) or memory semantics (Phase 6).

## Alternatives considered

- **Write SQLite and the vector index separately.** The bug the outbox exists to prevent.
- **sqlite-vec, so vectors live in SQLite too.** One store and one transaction,
  and no outbox for vectors. Not measured here; it is the obvious experiment if
  the outbox's complexity ever outweighs exact search in memory.
- **A vector database (Qdrant and similar).** A second system to keep
  consistent; the outbox would still be needed.

## Test plan

```
uv run pytest -q                                   # 259 passed
uv run python -m memret.evaluate_store             # parity on three datasets, then costs
uv run python -m memret.crash --kills 1000         # the gate
```

- Bit-identical candidates against Phase 3 on 1,271 test queries; nDCG@10 equal to `reports/phase3`.
- BM25 over the store equal to Phase 1's to the last bit after inserts, replaces and deletes.
- Crash checker shown to catch a lost posting, a resurrected vector and a lost document.
- Deterministic crash at five named points in the test suite; ten at each of ten points in the run.
- A forgotten marker's bytes absent from the database and its log (present with `secure_delete` off).
- Phase 5 tests and the full suite run on the ARM VM and in the x86 container.

## Limitations

- SIGKILL is not a power cut; power-loss testing (LazyFS) is not done.
- One writer process per store; concurrent readers untested.
- The outbox is never pruned; restore detection only catches an index ahead of its database.
- The crash run was in an x86 container; the timings are from the ARM VM.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
