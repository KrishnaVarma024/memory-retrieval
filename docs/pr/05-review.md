# Phase 5 review fixes: erase really erases, recovery checks the index's history, the outbox is pruned

## Summary

The code review of Phase 5 found that the two promises a user of the store
cares about most each had a hole, plus a handful of guards that were stated in
the design note but not enforced by the code. This PR fixes all of them, with a
test for each that fails without its fix, and re-runs the crash gate on the
result.

- **Erasure.** `forget` left the forgotten vector in the index file on disk
  until the next save, and the WAL truncation behind `forget(checkpoint=True)`
  could fail silently when another connection was reading. Now
  `Engine.forget(erase=True)` removes every copy the store controls before
  returning, and a blocked truncation raises `CheckpointBlocked`.
- **Recovery.** An index file from a different history of the same database
  (a backup restored, then written to) was loaded and replayed onto, leaving
  vectors under chunk ids that now name different text. Every outbox row now
  has a random nonce, the index file records the id and nonce of its last row,
  and recovery rebuilds when they don't match.
- **The outbox** was never pruned. Rows the saved file includes are now deleted
  after each save, and recovery rebuilds when an index needs rows that are gone
  or would replay across a gap.
- **Guards:** one engine per store (an `flock`), WAL mode confirmed rather than
  assumed, the real error kept when a transaction fails, the folder flushed with
  `F_FULLFSYNC` after a rename, and a failed open that releases what it took.
- **The crash harness** now checks the index file and the outbox, not just the
  recovered index in memory, varies the markers it samples, and exercises erase
  and pruning, with two more aimed crash points.
- **The design note** described the chunk-id hazard wrongly (as permanent; it
  heals once the index catches up). Corrected, with the case that *is*
  permanent: ids reused across a restore, which is what the nonce catches.

Schema version 2, migrated from version 1 on open.

## Findings and commits

| Finding | Severity | Commit |
| --- | --- | --- |
| M3 recovery loads an index from a different history; M4 the outbox grows forever | Must fix | Pin the index file to its outbox history, and prune the outbox behind it |
| M2 `forget(checkpoint=True)` can fail silently | Must fix | Raise when the WAL checkpoint after a forget can't truncate the log |
| M1 a forgotten vector stays in the index file | Must fix | Add forget(erase=True) |
| S1 nothing enforces one writer; S4 a failed open leaks | Should fix | Refuse a second engine on the same store, and release it when open fails |
| S2 WAL mode unconfirmed; S3 `ROLLBACK` hides the real error; S5 the folder flush isn't full on macOS | Should fix | Confirm WAL mode, keep the real error, flush the folder fully |
| H1 the checker never looks at the index file; H2 the same markers sampled every round; H3 the workload never runs the new paths | Harness | Crash harness: check the index file and the outbox, vary the sampled markers, run erase and pruning |
| Re-run of the gate | | Re-run the crash gate on the review fixes |
| M5 the design note's chunk-id scenario | Must fix | Correct the design note and document erasure, history checks and pruning |

## What changed

| File | What it does now | Worth a close look |
| --- | --- | --- |
| `store.py` | Schema 2: outbox rows with nonces, `outbox_pruned`, no `done_at`; `MIGRATE_1_TO_2`; `history_nonce`, `pruned_through`, `prune_outbox`; `checkpoint_wal` raises `CheckpointBlocked` | The migration rebuilds the outbox table and carries its `AUTOINCREMENT` counter over by hand (dropping a table drops its `sqlite_sequence` row) |
| `vector_store.py` | The header records `nonce`; `_check_history`; `catch_up` refuses a gap; `saved` tracks what the file on disk includes; `checkpoint` and `recover` prune behind the saved file | `checkpoint` saves whenever the file is behind memory, not only when it applied rows, so a failed save is retried and never pruned past |
| `engine.py` | `forget(erase=True)`; the store lock (`StoreInUse`); a failed open releases the store | Erase runs even when the document is already gone, so a retry finishes an interrupted erase |
| `crash.py` | File and outbox checks; per-round seeded sampling; erase in the workload; twelve aimed points | `check`, section "The index file on disk, and the outbox around it" |
| `tests/` | 18 new tests, 2 changed; `tests/fixtures/store_schema_v1.sql` is the version-1 schema exactly as it shipped | `test_recover_rebuilds_an_index_from_a_different_history` (built with SQLite's backup API); `test_erase_takes_the_vector_out_of_the_index_file_and_the_log` (with a control) |

## Results

The crash gate, re-run on this branch (`reports/phase5/crash.md`): 1,000
random kills, 216,043 operations acknowledged, and 10 kills aimed at each of
twelve points (two new: inside and just after an outbox prune). **Rounds with
any problem: 0 of 1,000 random, 0 of 120 aimed.** 105 random kills landed in a
window that didn't exist before, between an erase's index save and its log
truncation. Fifteen minutes on a 2-CPU x86 container.

277 tests pass (259 before).

Not re-run: `reports/phase5/store.md`, the benchmark on the ARM VM. Search and
BM25 are untouched. A put now also writes one 16-character nonce into its
outbox row. The writes benchmark's forgets run without `erase`, as before. The
parity runs' final checkpoint now prunes the outbox, which shrinks the database
by those rows, a few hundred at most. Those numbers stand as measured at
534757a.

## How to check it

```
uv run pytest -q                                    # 277 tests
uv run python -m memret.crash --kills 1000          # the gate, about 15 minutes on 2 CPUs
```

## Deferred

Packed posting lists (search speed, the Phase 4 budget): the next PR.
Per-owner BM25 statistics and deduplication: Phase 6 or 7. A background WAL
checkpointer with backpressure: Phase 7. A power-loss test with LazyFS: before
claiming durability beyond process crashes. The review doc lists the rest with
reasons.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
