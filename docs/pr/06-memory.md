# Add agent memory: facts from chat turns that stay correct as they change

## Summary

Chat turns are stored as searchable documents and queued for fact
extraction. A fact that fills a slot ("lives in Atlanta": `home_city`)
supersedes the old value without deleting it; a fact said twice is one memory
with more evidence. Memories are derived from an immutable log of assertions
(what was said, when it became true, when we heard it), so they can be asked
about any moment as known at any moment, and forgetting a turn is exact.
Phase 0's gate is met: the temporal suite passes 58 of 58 checks over 17
scenarios, with every memory equal to a fresh derivation. LongMemEval_S
retrieval is reported: BM25 over turns finds a right session in the top 5 for
95.3% of 470 questions; on a 60-question sample, dense and hybrid find one
for all 60, and hybrid beats BM25 question by question. With
claude-haiku-5-5 extracting the facts instead of the written ones, the suite
passes 57 of 58 (the miss is the same fact in other words) and finds 95% of
the written facts.

## Why

Phase 5's store never loses or resurrects a document, but an agent's memory
is about facts, and facts change. "Where does the user live?" must say
Atlanta after the move, "where did they live in February?" must still say
Boston, and "what did you believe when you booked that hotel?" must have an
answer. A late message about the past, a correction and a "forget that" must
all leave the memory as if things had been said right the first time.

## What changed

| File | What it does | Worth a close look |
| --- | --- | --- |
| `timeline.py` | Pure: a slot's assertions in, its periods and every belief about them out | `standing`: corrections resolved at derivation time. `beliefs`: replays the timeline once per record time, opening and closing rows |
| `extract.py` | `Fact`, the slot vocabulary, `ScriptedExtractor`, `ClaudeExtractor`, `parse_facts`, `same_day` | `_call`: what is retried, what stops the run, the call budget counted before each attempt. `parse_facts`: repairs in order of faithfulness |
| `memory.py` | `Memory`: remember, extract through a queue, forget, and reads at (as of, known at) | `_apply`: the model is called outside the transaction, and a turn forgotten meanwhile is dropped. `_rebuild`: derive, compare, write only what changed |
| `store.py` | Schema 3 (five tables), migration from 1 and 2, `transaction`, `put_in_transaction`, `forget_in_transaction` | Memory writes join the store's transactions, with the same named crash points |
| `engine.py`, `vector_store.py` | `search(..., allowed=)`, `refresh()` | The allowed set is applied inside both retrievers, so neither spends a candidate place on an excluded chunk |
| `temporal.py`, `temporal_suite.json` | The suite and its runner | Each scenario's facts are what a perfect extractor would find, written by hand |
| `longmemeval.py`, `evaluate_memory.py` | LongMemEval_S at a pinned commit; the command with four parts | Turns ranked, a session ranked at its best turn, abstention questions left out |
| `tests/` | 80 new tests in six files; the store's migration test now expects version 3; the lag test's bounds now come from the clock | `test_memory_crash.py`: a child killed at 15 points, and a control run |
| `docs/design/06-memory.md`, `README.md` | The write-up and results | |

## Results

| Check | Result |
| --- | --- |
| Temporal suite (written facts, no model) | 58 of 58 checks, 17 scenarios; 0 memories differ from a fresh derivation |
| The suite with each of the five timeline rules, or the same-day rule, broken | At least one scenario fails each time |
| Process killed inside remember, extract, forget and erase | 15 points; consistent store and exact final answers after each |
| LongMemEval_S, BM25, all 470 questions | Top-5 session 0.953, top-10 0.979, all sessions in top 10 0.909, session nDCG@10 0.889, top-10 turn 0.857 |
| LongMemEval_S, 60-question sample (10 per type) | Top-5 session: BM25 0.933, dense 1.000, hybrid 1.000. Top-10 turn: 0.800, 0.917, 0.967 |
| The same sample, question by question | Hybrid over BM25: nDCG@10 better on 16, worse on 3 (sign test p = 0.004); turn in top 10 better on 10, worse on 0 (p = 0.002). Hybrid over dense: 6 against 4 (p = 0.75) |
| The suite with claude-haiku-5-5 extracting | 57 of 58 checks exactly, 58 of 58 allowing a slot value in other words; recall 95.2% (40 of 42 facts), precision 93.0% (40 of 43); 43 calls, 46 s |

Reports: `reports/phase6/temporal.md`, `reports/phase6/extraction.md`, `reports/phase6/longmemeval-bm25-all.md`,
`reports/phase6/longmemeval-bm25-dense-hybrid-sample10.md` and its `-paired.md`.

Building the real extractor found a bug the written facts hid: the suite's
correction scenario gave the correction the wrong statement's exact
timestamp, which no model can know. With only a day, "sorry, I meant
Atlanta" would start at midnight, before the mistake, and leave the mistake
current. Corrections now name the value they correct (timeline rule 0), and a
date-only fact on the turn's own day starts at the turn. Both have scenarios
that fail without them.

The first runs with a real key found two more, both mine: the extractor sent
`temperature`, which claude-haiku-5-5 rejects (the fake API in the tests
accepted it), and the extraction report lost each turn's facts to a key clash
with its counts. Both fixed, with tests. In the final run the model marked both
corrections as corrections, and didn't mark an update that only sounds like
one ("Acme fell through, it's Initech, same start date").

## Decisions a reviewer may question

- **Nothing is edited; memories are derived.** Phase 0 planned rows with
  `valid_to` and `superseded_by`, edited in place. Derivation costs a
  recomputation per changed slot (quadratic in one slot's assertions) and buys
  late news, past beliefs and exact forgetting with one mechanism, plus a
  `verify()` that can check the stored memories against a rebuild at any time.
- **A fixed slot vocabulary of 20.** Free-form slots would let the model name
  the same attribute two ways, and then nothing supersedes. New kinds of
  changing attribute need a code change.
- **Extraction has its own queue, not the index's outbox.** The outbox is
  pruned behind the saved index file, which knows nothing of extraction, and
  extraction needs attempts and backoff.
- **Standalone facts are deduplicated on exact normalised text only.** Phase 0
  said near-identical. Slots cover the facts that change; near-duplicates of
  the rest need a similarity threshold measured on labelled pairs, which this
  phase doesn't have.
- **No supersession effect on LongMemEval.** Retrieval already finds every
  knowledge-update question's session; supersession improves the answer, which
  would need extraction over about 90,000 user turns and a judge.
- **Plain JSON from the model, not forced tool use.** The reply is parsed and
  checked fact by fact; a bad fact is repaired or dropped instead of failing
  the turn.

## Alternatives considered

| Instead of | We could have | Why not |
| --- | --- | --- |
| Assertions and derived beliefs | In-place rows with `valid_to` and `superseded_by` | Can't answer "what did we believe then" after an edit, and undoing an edit for a forget means knowing every earlier state |
| Exact derivation on every change | Incremental derivation from the last record time | Correct first; it's the fix when one slot gets thousands of assertions |
| Corrections resolved at derivation | Copy the corrected statement's time at write time | Forgetting the corrected turn would leave the correction pointing at nothing |
| A model per turn, after the write | Extraction inside `remember` | A slow or failing model would block or fail the write; the turn must be searchable at once |
| Retrieval on LongMemEval | End-to-end answers with a judge | Cost; listed as the next measurement |

## Test plan

```bash
uv run pytest -q                                              # 360 passed
uv run python -m memret.evaluate_memory --part temporal       # 58 of 58, 0 derivation problems
uv run python -m memret.evaluate_memory --part longmemeval --retrievers bm25
uv run python -m memret.evaluate_memory --part longmemeval --retrievers bm25,dense,hybrid --per-type 10
ANTHROPIC_API_KEY=... uv run python -m memret.evaluate_memory --part extraction   # at most 200 calls
```

- Every timeline rule has unit tests, and the suite was run with each broken.
- `ClaudeExtractor` is tested against a fake transport: retries, stops, the
  budget, the API's error message, repairs. No test uses the network.
- The crash tests kill a real child process with SIGKILL at each named point.

## Limitations

- Extraction with a real model is measured on 43 messages of our own suite,
  one run. Slot values are the model's words, so a restatement worded
  differently would supersede a fact with itself.
- Standalone facts are never superseded and only exactly deduplicated.
- A correction must name the wrong value as it was said; a correction of a
  date isn't recognised as one.
- LongMemEval is retrieval only, on S, and dense and hybrid only on a sample of
  60: a full dense run embeds 180,646 turns.
- The suite uses a fake embedder, so it checks which memories `recall` may
  return, not how well it ranks them.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01Jyjdgap7o32HDKVcXjMdP5
