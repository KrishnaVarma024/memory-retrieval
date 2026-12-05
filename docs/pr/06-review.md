# Phase 6 review: five fixes, the flaky test found, CI

## Summary

A senior review of Phase 6 (agent memory) found five problems. Each one is fixed here, and each has
a test that fails on the old code:

- **Memory contradicted itself.** When the model gave a fact a slot we don't have, the parser
  turned it into a standalone fact. A standalone fact can never be superseded, so it stayed true
  for good, next to the real slot's newer value. The fact is now dropped.
- **`recall` crashed at scale.** It bound every valid memory's id as an SQL parameter, and SQLite
  caps that at 32,766 a statement. It now uses one join and binds three values.
- **A cut-off reply was retried.** A reply cut off at `max_tokens` will be cut off again, so
  retrying it spent 5 calls over 15 minutes of backoff. The turn is now given up at once.
- **`Retry-After` was ignored.** A 429 or 5xx now waits at least what the API asks, up to a minute.
- **The flaky test.** `test_outbox_times_are_read_as_utc_whatever_the_local_time_zone` failed 2 times
  in about 60 runs. `time.gmtime()` with no argument reads a coarser clock than `time.time()`, so it
  could stamp a row a second before a `time.time()` taken earlier. Every timestamp now comes from one
  clock.

There was also no CI; GitHub Actions now runs the suite on every push to `main` and every pull
request. No schema change and no change to any result.

## Why

Phase 6 merged with 58/58 on the temporal suite and real extraction numbers. The review asked a
different question: what breaks with a real user, a real API and a big store? Two of the answers
corrupt or crash (the invented slot, the parameter limit). Two waste the API budget the extractor is
built to protect. The flaky test had already shown up once during the README PR without a name.

## What changed

| File | Change |
| --- | --- |
| `src/memret/extract.py` | `parse_facts` drops a fact with a slot we don't have instead of keeping it as a standalone fact. `ExtractionFailed(retry=False)` for a reply cut off at `max_tokens`. `_retry_after` reads the header (seconds; a date or junk counts as 0). The wait is `max(min(retry_after, 60), jitter)`. |
| `src/memret/memory.py` | `extract_pending` gives up at once on `retry=False`. `recall` is one query joining memories, beliefs and chunks, with no id list. `utc_now` reads `time.time()`. |
| `src/memret/store.py` | `_now` reads `time.time()`, with a comment on why. |
| `tests/test_extract.py` | An invented slot is dropped, not made permanent; a 429 waits as long as `Retry-After` asks, capped at a minute; a cut-off reply isn't retried. |
| `tests/test_memory.py` | A turn that fails for good is given up after one call; `recall` works with 32,800 memories. |
| `tests/test_store.py` | Timestamps agree with `time.time()` pinned 4 ms past a second. |
| `.github/workflows/tests.yml` | `uv sync --locked --extra dense`, then `pytest`. Read-only token, one run per branch at a time, 20-minute timeout. |
| `README.md` | Tests badge; the extraction bullet; 368 tests; a new limitation: dates are UTC days. |
| `docs/design/06-memory.md` | The three kinds of extraction failure, and why an invented slot is dropped. |
| `docs/pr/06-review.md` | This description. |

## How the flaky test was found

Running the suite 16 times under three CPU-burning processes caught it again, this time with a name:
the stored time was `1796409429` and `time.time()` before the write was `1796409430.0043`. A loop
comparing the two clocks for 8 seconds found 33,938 pairs where `time.gmtime()` read an earlier second
than a `time.time()` taken just before it, up to 6.4 ms past the boundary. With
`time.gmtime(time.time())` it found none. CPython's `gmtime()` with no argument calls C `time(NULL)`,
which on Linux reads the kernel's coarse clock. That clock only advances once per timer tick.

## Left as is

- The model reads chat text, so a message can try to steer extraction. These are the user's own
  messages about themselves, so the risk is low; noted in the review.
- `_rebuild` is quadratic in the assertions for one slot, and `recall`'s `np.isin` is linear in the
  index. Both are fine at personal-memory sizes.
- `search_chats` asks for k×4 hits, then filters, so it can return fewer than k.
- `current()` raises `AssertionError` if two values of one slot ever hold at once. Only a derivation
  bug can do that, and `verify()` would catch it, but a named exception would say so more clearly.
- The other id list, the Phase 5 `store.live`, was checked: it already binds 500 ids at a time.

## Test plan

```bash
uv run pytest -q          # 368 passed, at every commit in this PR
```

CI runs the same thing on this PR; the badge on the README goes green once it merges.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
