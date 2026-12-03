# README for a reader with five minutes, and a quickstart that runs

## Summary

The README is rebuilt around the reader a project like this gets judged by: a senior engineer
skimming it. The first screen now says what it is, shows seven headline results with links to the
reports that produced them, draws the architecture, and gives a quickstart. Everything that was in
the old README is still there, word for word, folded one phase at a time below that. The quickstart
is a real file, `examples/quickstart.py`, and the test suite runs it and checks the README shows it
unchanged.

## Why

The old README was 667 lines in phase order, newest first. Its content was right, but the results
were scattered across six sections, there was no picture of how the parts fit, and nothing showed
how to use the engine.

## What changed

| File | Change |
| --- | --- |
| `README.md` | New first screen: one-paragraph pitch, results at a glance (one row per layer, each linked to its report), a Mermaid architecture diagram, the quickstart, how it was built, where to start reading. Each phase's "How it works" and "Results" are merged into one folded block, unchanged. Six key design decisions shown, all 34 folded. |
| `examples/quickstart.py` | Two messages through a real store and embedder with Claude extracting: the memory answers for now, for the past, and for what it believed; `recall` can't return the superseded city; a forget undoes it exactly. |
| `tests/test_quickstart.py` | Runs the quickstart with a fake Messages API and a fake embedder (no network) and checks its five printed lines; checks the README contains the script's code as it is. |
| `docs/pr/readme.md` | This description. |

## Checks

- Every number in the new first screen is copied from the old README or a committed report; none
  is new.
- The Mermaid diagram was parsed with Mermaid 11's own parser before committing; a deliberately
  broken diagram fails the same check.
- The quickstart ran end to end with the real embedding model and a fake API in the container.
- One full test run out of 37 had a single failure that didn't recur in the other 36 (four of them
  under extra CPU load), and its name wasn't captured. Something in the suite fails rarely; it's
  worth chasing, and it isn't this change, which adds two tests that touch nothing shared.

## Test plan

```bash
uv run pytest -q                                                 # 362 passed
ANTHROPIC_API_KEY=... uv run python examples/quickstart.py       # prints atlanta, boston, boston, ['Lives in Atlanta'...], boston
```

With a real model the recalled memory's text is the model's own sentence, so the fourth line may
read differently; the other four are slot values and should match.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
