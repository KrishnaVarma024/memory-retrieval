# Three tests that passed when they should have failed

## Summary

Breaking the code on purpose and running the tests found three gaps. In each case the bug passes a test
that exists to catch it:

- **Deletion: another logger.** A forget-test leak through any logger but `memret.requests` passed all
  457 tests. The test only raised that one logger to INFO, so an INFO record from `memret.service`
  was dropped before the test saw it. The service runs with INFO logging, so in production the line
  *is* written. The test now captures every logger at DEBUG.
- **Deletion: a shared embedding that wasn't shared.** The test's docstring says Bob's passage shares
  a cached embedding with one of Alice's chunks. It never did: Alice's note is cut into 12-word chunks
  and none of them equals the passage, so its reference count was 1 before the forget. The check on
  Bob's cache row then held whatever the forget did. Alice now stores the passage as a document of its
  own, the test asserts the count is 2 before forgetting, and it forgets that document too.
- **BM25: the order of addition.** Adding a chunk's terms in the opposite order in *both* scoring paths
  (in-memory and SQLite) passed all 457 tests. The parity test compares the two paths with each
  other, so a change made to both keeps them agreeing. The Phase 1 comparison has too few, too short
  queries for one chunk to match three terms, which is the only case where the order shows. A new test
  checks both paths against Phase 1's BM25, exactly, over 200 random queries on a random collection.

The deletion test also checks the in-memory postings now: removals skipped there passed it, though
the postings test caught them. Test changes only; no code under `src/` changes and no result moves.

## Each check, against the break it's for

Every check passes on `main` and fails on its break:

| Break | Before | After |
| --- | --- | --- |
| `log.info(f"search {query!r}")` in `Service.search`, on `memret.service` | 457 passed | `test_deletion.py` fails at the log check |
| `ref_count - ?` made `ref_count - 0 * ?` in `Store`'s forget | `test_deletion.py` passed (caught only by `test_store.py`) | `test_deletion.py` fails: `assert (2,) == (1,)` |
| Both `for chunk_ids, w in parts:` loops in `bm25_arrays` reversed | 457 passed | `test_postings.py` fails at `['mu', 'xi', 'omicron', 'pi', 'xi']` |
| Removals skipped in `Postings.apply` | `test_deletion.py` passed (caught only by `test_postings.py`) | `test_deletion.py` fails at `postings_problems()` |

The four breaks the deletion test already caught still fail it: no WAL checkpoint, `secure_delete`
off, no index checkpoint, and the query logged through `memret.requests`. So does a fifth: a term's
row kept after its last chunk goes. That makes eight in all, which the README now says.

## What changed

| File | Change |
| --- | --- |
| `tests/test_deletion.py` | `caplog.set_level(logging.DEBUG)`; Alice stores the shared passage as `notes/shared.md` and forgets it; the reference count is asserted 2 before and 1 after; `postings_problems()` is empty after the forget; the docstring says what is checked. |
| `tests/test_postings.py` | `test_both_paths_score_exactly_as_phase_1_does`. |
| `docs/design/07-service.md` | The deletion section: what the test checks now, and the three breaks that passed. The postings paragraph: the order-of-addition break. |
| `README.md` | 458 tests; "eight broken versions of deletion"; "every log record". |
| `docs/pr/07-test-gaps.md` | This description. |

## Left as is

- MCP tool calls log as `POST /mcp/` with empty `timings_ms`: no tool name, no stage timings. Worth
  fixing, but it changes the service, not a test.
- The NotReady hint over MCP says "try again in a second"; startup takes about 12 s on the MacBook and
  33.6 s on a cold Fly machine.

## Test plan

```bash
uv run pytest -q          # 458 passed
```

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
