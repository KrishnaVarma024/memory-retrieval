# Phase 6: memory that stays correct as facts change

## Goal

Phase 5 built a store that never loses or resurrects a document. An agent's
memory needs more than that: it hears "I live in Boston" in January and "I
moved to Atlanta" in March, and from then on "where does the user live?" must
say Atlanta, while "where did they live in February?" must still say Boston.
It hears the same fact ten times and should hold it once. It is told "forget
that" and must answer, from then on, as if it had never been told. And it
must find the conversation where something was said.

Phase 0 set the gate: **100% on our own temporal suite, and LongMemEval
retrieval reported.** No public benchmark checks the time logic directly, so
the suite is ours: scripted conversations with the right answer written down
at each date, for "now", for the past, and for what we believed in the past.

The short answer: the suite passes 58 of 58 checks over 17 scenarios, and
every memory equals a fresh derivation at the end of each. On LongMemEval_S,
BM25 over chat turns finds a right session in the top five for 95.3% of the
470 questions; on a sample of 60, dense and hybrid find one in the top five
for all 60, and hybrid ranks turns reliably better than BM25. With
claude-haiku-5-5 extracting the facts instead of the written ones, the suite
passes 57 of 58, and the one miss is the same fact in other words.

## What was built

| Part | File | Notes |
| --- | --- | --- |
| Timeline | `timeline.py` | Pure functions, no storage. From the assertions about one slot, `periods()` gives its history and `beliefs()` gives that history as believed at every moment. Five rules, below. |
| Extraction | `extract.py` | A fact is a sentence, plus a slot and value when it fills a single-valued attribute (`home_city`, `employer`, `deadline:thesis`). 20 slots. `ScriptedExtractor` for the suite; `ClaudeExtractor` calls the Messages API with the standard library, with retries, a call budget and a reply parser that repairs or drops a bad fact instead of failing the turn. |
| Memory | `memory.py` | `remember` (store a turn, queue it), `extract_pending`, `forget_turn`, `forget_memory`; reads `current`, `history`, `facts`, `recall` at any (as of, known at); `search_chats` in a time window; `verify`. |
| Store | `store.py` | Schema 3: `turns`, `extraction_queue`, `assertions`, `memories`, `memory_beliefs`. `transaction(label)` so memory's rows and the store's documents commit together. |
| Engine | `engine.py`, `vector_store.py` | `search(..., allowed=ids)`: rank only those chunks, inside both retrievers. `refresh()`: catch the index up in memory without saving. |
| Measurements | `temporal.py`, `temporal_suite.json`, `longmemeval.py`, `evaluate_memory.py` | The suite and its runner; LongMemEval_S at a pinned commit; one command with four parts (the suite, extraction, LongMemEval, paired comparison). |

## The design

```
remember:  turn ─ BEGIN ─ chat document (searchable now), turns row, extraction_queue row ─ COMMIT
extract:   due rows, oldest said first ─ extractor (no transaction open) ─
           BEGIN ─ assertions ─ derive the affected slots again ─ delete the queue row ─ COMMIT
           failed: attempts + 1, retry after 60 s × 2^(attempts−1) (at most a day); after 5, give up
forget:    BEGIN ─ the turn's assertions out ─ derive again ─ queue row, turn, chat document out ─ COMMIT
read:      memory_beliefs where recorded_from ≤ known_at < recorded_to and valid_from ≤ as_of < valid_to
recall:    the chunk ids of memories that hold ─ hybrid search inside that set ─ top k
chats:     the chunk ids of turns said in [since, until) ─ hybrid search inside that set ─ one hit per turn
```

### Assertions are the log; memories are derived

Phase 0's schema had one `memories` row per fact with `valid_from`, `valid_to`
and `superseded_by`, edited in place as news arrives. That works until three
things happen that a real conversation produces:

- **Late news.** "I forgot to tell you, I moved to Atlanta back in February",
  said in April. The edit has to cut Boston's row in February, not April.
- **"What did we believe then?"** In March, the agent told the user something
  based on Boston. To explain that later, it needs what it believed in March,
  which the in-place edit just overwrote.
- **Forgetting.** "Forget I said I moved." Undoing an edit means knowing what
  the row looked like before it, and before every edit since.

So nothing is edited. Extraction writes *assertions*: (slot, value, text,
valid_from, recorded_at), one per fact per turn, never changed. Memories and
their validity are a pure function of the assertions (`timeline.beliefs`),
recomputed for the affected slot inside the same transaction that changed
them, and stored only so that reads are plain SQL. `verify()` derives
everything again from scratch and compares; the suite and the crash tests run
it.

This is Phase 5's idea again. There, SQLite is the truth and the vector index
is derived through the outbox; here, assertions are the truth and memories are
derived from them. A derived thing can always be rebuilt, and a test can
always check it against a rebuild.

### Two clocks

Every belief row has two intervals:

- **Valid time** (`as_of`): when the fact was true in the world.
- **Record time** (`known_at`): when we believed it.

Boston said on 10 January; on 20 March, "I've been in Atlanta since 1
February". Three rows result:

| Value | Valid from | Valid to | Believed from | Believed to |
| --- | --- | --- | --- | --- |
| Boston | 10 Jan | (still) | 10 Jan | 20 Mar |
| Boston | 10 Jan | 1 Feb | 20 Mar | (still) |
| Atlanta | 1 Feb | (still) | 20 Mar | (still) |

"Where did they live on 15 February?" asked today matches the third row:
Atlanta. The same question as we'd have answered on 1 March matches the
first: Boston. A query is one `WHERE` over these four columns, and at most one
row of a slot can match it; `current()` raises if two ever do.

### Five rules

The timeline (`timeline.py`) is five rules, applied in order:

0. **A correction voids what it corrects.** "Sorry, I meant Atlanta, not
   Austin" names the value it says was wrong. The latest standing run of
   Austin is voided and Atlanta takes its start: Austin was never true. (We
   did believe it for ten minutes, and record time says so.)
1. **Place by valid time, not arrival.** Late news goes into the past.
2. **Same instant, later recorded wins.**
3. **Equal neighbours merge.** Saying the same thing again is one period with
   more evidence: this is deduplication.
4. **A period ends where the next one starts.** Nothing expires on its own.

Each rule has unit tests, and the suite was run with each one broken: every
time, at least one scenario fails. (Rule 2 failed none at first; the scenario
"two reports about the same day" was added for it.)

### One memory per fact

A memory is unique on (owner, slot, value). For a slot, a new value supersedes
the old one by rule 4: the old memory stays, its validity closed, so "as of
February" still finds it. For a fact without a slot ("likes jazz"), the value
is its normalised text, so saying it again adds evidence instead of a second
memory. Each memory is a document (source `memory`) in the Phase 5 store,
searchable by keyword and vector, showing the text of its earliest assertion.

Slots come from a fixed list of 20, qualified when a user has several of a
kind (`deadline:thesis`, `deadline:visa`). A free-form slot name would let the
model call the same attribute `city` one day and `home_city` the next, and
then nothing would ever be superseded.

### Extraction is a second consumer, with its own queue

The turn is the evidence, so it is stored first and is searchable whether or
not extraction ever succeeds. Facts are extra. This turns Phase 0's "use a
language model if enabled, otherwise store the turn" around: storing the turn
is not a fallback, it is always done.

`remember` writes the turn and a queue row in one transaction: the outbox
pattern again. `extract_pending` calls the model with no transaction open (a
call takes seconds; holding the write lock that long would block every other
write), then writes the facts and deletes the queue row in one. A crash
between the two leaves the row queued, and the turn is extracted again; the
facts are written in the same transaction that deletes the row, so they can't
be written twice. If the turn was forgotten while the model was thinking, the
queue row is gone and the result is dropped.

Phase 0 planned an `extract` operation in the shared outbox. It is a separate
table because the two consumers want different things: the vector index's rows
are pruned up to the index file's saved position, which knows nothing about
extraction; and extraction needs attempts, backoff and giving up, which the
index never does. A turn that fails five times stays in the queue, marked,
counted by `pending()`, and still searchable.

`ClaudeExtractor` separates three kinds of failure. `ExtractionFailed` (a
timeout, a 429 or 5xx after three retries with full jitter, each waiting at
least what the API's `Retry-After` asks, up to a minute; a reply that isn't `{"facts": [...]}`) fails this
turn: retry later. A reply cut off at `max_tokens` fails it for good: the
same message would be cut off again, so the turn is given up at once instead
of spending four more attempts. `ExtractionStopped` (no key, a rejected key
or model, the call budget spent) stops the run: retrying the same request
can't help, and the run reports the API's own error message. A single bad
fact inside a good reply is repaired (an unparseable date becomes "from the
message") or dropped (an empty text, or a slot that isn't one of ours), and
noted. A fact with an invented slot is dropped rather than kept as a
standalone fact: the model gave it a slot because it changes, and a
standalone fact never does, so "Lives in Atlanta" would sit beside
`home_city = boston` for good. (Found in the Phase 6 review; the first
version kept it.)

### Days, not times

Building the extractor found a bug the suite couldn't. The suite's
correction scenario used to give the correction the wrong statement's exact
timestamp (09:00:00), so rule 2 did the work. No model can produce that: it
sees "sorry, I meant Atlanta" and a date. Given a day, the correction would
start at midnight, *before* Austin at 09:00, and Austin would stay current.
The written facts were doing the test's job. Two changes:

- A correction names the value it corrects (`corrects: "Austin"`), and rule 0
  resolves it at derivation time. The scenario now uses that, as a model must.
- A date with no time on the day the turn was said means "from this message".
  "Moved to Atlanta today" at 18:00 otherwise sorts before "I'm in Boston" at
  09:00 the same day. Memory applies this to every extractor, so the suite
  tests it (scenario "moving the same day").

### Forgetting

`forget_turn` deletes the turn's assertions, derives the affected slots again,
and deletes the turn, its queue row and its chat document, in one transaction.
Because memories are derived, the result is exact: every answer, including
"what did we believe on 20 March", is what it would have been had the turn
never been said. A memory no assertion supports any more is deleted, with its
document. With `erase=True` the Phase 5 erase follows: the index is saved
without the vectors and the write-ahead log is truncated.

A fact can't be forgotten on its own: the turns that said it would still say
it, and the next extraction would bring it back. `forget_memory` forgets every
turn that is evidence for the fact (and so every other fact from those turns,
which it reports).

Corrections stay exact under forgetting because rule 0 runs at derivation
time. Forget "I start at Stripe on 1 June" and "sorry, not Stripe: Square"
has no Stripe to void, so it stands at its own time: exactly what extracting
it would give if Stripe had never been said. The scenario "correcting a plan,
then forgetting the mistake" checks this.

### Recall only what holds

`recall(query, as_of, known_at)` first finds the memories that hold at that
time, then searches only their chunks. The filter runs inside both
retrievers (`allowed`), not on the fused list: filtering afterwards would
return fewer than k results whenever the best matches were superseded, and a
superseded value could take a candidate place from a valid one. So after the
move, "where does the user live?" can't return Boston, however well Boston
matches. `search_chats` does the same with the turns said in a time window,
and returns one hit per turn however many chunks a long turn has.

## The temporal suite

`temporal_suite.json`: 17 scenarios, 58 checks. Each is a conversation with
the facts a perfect extractor would find written next to each turn, and
checks at chosen dates: a slot's value (at any as-of and known-at), its whole
history, the number of facts, what `recall` returns and must not return, what
`search_chats` returns and must not return. After the last step `verify()`
derives every memory again and compares.

| Scenario | Checks |
| --- | --- |
| moving city | 5 |
| restating is not repeating | 3 |
| changing back | 4 |
| late news about the past | 4 |
| future plans | 4 |
| a correction | 3 |
| two reports about the same day | 3 |
| correcting a plan, then forgetting the mistake | 5 |
| moving the same day | 3 |
| an earlier start, learned later | 3 |
| forgetting the change | 4 |
| forgetting a standalone fact | 4 |
| evidence from two turns | 3 |
| two deadlines | 3 |
| nothing to remember | 2 |
| the assistant's words aren't the user's facts | 2 |
| before we knew anything | 3 |

**Result: 58 of 58; memories that differ from a fresh derivation: 0.**
(`reports/phase6/temporal.md`.)

A suite that passes is only as good as its power to fail. Breaking any of
the five timeline rules, or the same-day rule, makes at least one scenario
fail.

## Crash tests

`tests/test_memory_crash.py` kills a child process at 15 named points, every
visit of: between writing and committing, and just after committing, a
`remember` (three turns), an `extract` (three turns) and a `forget`; and
between saving the index and truncating the log in an erase. After each kill
the parent reopens the store and checks `verify()`, finishes the work, checks
`verify()` again, and requires the final answers of a control run that wasn't
killed. All 15 pass. This is narrower than Phase 5's 1,000 random kills: the
memory layer adds no new files, only rows written inside the store's own
transactions, so the named points between its writes are where something new
could go wrong.

## Past-chat search on LongMemEval_S

LongMemEval (Wu et al., ICLR 2025) gives each question its own chat history,
in the S version about 47 sessions and 490 turns, and labels the sessions and
turns that hold the answer. Only retrieval is measured here: does the right
session come back near the top? Reading the turns and answering is the job of
the model that uses the memory, and judging its answers needs another model.

Each question is its own collection. Turns (both roles) are ranked, and a
session ranks where its best turn does. The 30 abstention questions ask about
things never said, so they have no right session and are left out, as in the
benchmark's own retrieval script. BM25 uses Phase 1's settings (k1 0.9,
b 0.4), dense Phase 2's model (bge-small-en-v1.5), hybrid Phase 3's shipped
fusion. The searchers are Phase 1 to 3's in-memory ones, which Phase 5 showed
give bit-identical rankings to the store.

All 470 questions, BM25 (`reports/phase6/longmemeval-bm25-all.md`, 22 s):

| Metric | BM25 |
| --- | --- |
| A right session in the top 5 | 0.953 |
| A right session in the top 10 | 0.979 |
| All right sessions in the top 10 | 0.909 |
| Session nDCG@10 | 0.889 |
| A right turn in the top 10 turns | 0.857 |

By question type, a right session in the top 5: knowledge-update 1.000,
single-session-assistant 1.000, single-session-user 0.984, multi-session
0.983, temporal-reasoning 0.937, single-session-preference 0.633.

Dense needs every turn embedded: 180,646 distinct turns across the 470
histories, hours on this container's two CPUs. So all three retrievers ran on
a fixed sample, 10 questions of each type (seed 0), which took 1,813 s, almost
all of it embedding (`reports/phase6/longmemeval-bm25-dense-hybrid-sample10.md`):

| Metric | BM25 | Dense | Hybrid |
| --- | --- | --- | --- |
| A right session in the top 5 | 0.933 | 1.000 | 1.000 |
| All right sessions in the top 10 | 0.950 | 1.000 | 1.000 |
| Session nDCG@10 | 0.872 | 0.936 | 0.958 |
| A right turn in the top 10 turns | 0.800 | 0.917 | 0.967 |

BM25's four misses in the top 5 are three of the ten preference questions and
one multi-session question; dense and hybrid find all four. On the sample,
BM25's scores are its full-run scores for the same questions, to the last
digit.

Sixty questions can't separate means that differ by 0.02, so the retrievers
are also compared question by question (`...-sample10-paired.md`, a
two-sided sign test over the questions where two differ). Hybrid beats BM25
reliably: better session nDCG@10 on 16 questions, worse on 3 (p = 0.004), and
a right turn in the top 10 on 10 more questions, fewer on none (p = 0.002).
Dense against BM25 leans the same way without reaching it (15 against 6,
p = 0.08). Hybrid against dense: 6 against 4 on nDCG (p = 0.75), no
difference this sample can see. That is Phase 3's result again, in a
different domain: fusion is never worse than its better half, and better than
BM25.

Three things to take from this.

- **Finding the session is mostly solved at this scale.** About 50 sessions
  per question is a small haystack; the paper's own retrieval experiments use
  the M version, about 500 sessions per question. The numbers here don't
  transfer to M.
- **Preference questions are the weak spot.** They ask for a recommendation,
  and the session that answers them is one where the user mentioned a taste in
  other words. That's a vocabulary gap, which is what dense retrieval is for.
- **Supersession can't show up in this metric.** Phase 0 hoped knowledge-update
  questions would "improve with supersession". On retrieval they can't: BM25
  already finds a right session for every one. What supersession fixes is the
  answer: the reader gets "lives in Atlanta, since March" instead of two
  sessions that disagree. Measuring that needs extraction over every history
  (89,540 distinct user turns, 16,719 in the knowledge-update questions alone,
  one model call each; counted in the BM25 report) plus an answering model
  and a judge. Not done; it is
  the honest gap in this phase.

Third-party reports of LongMemEval_S retrieval exist, but they index whole
sessions or user turns only, score at different cut-offs, and some add query
expansion, so they don't line up with these numbers.

## Extraction with Claude

`evaluate_memory --part extraction` runs the same suite with Claude extracting
the facts instead of the written ones, and compares what it found with what
was written: recall and precision, strict (same slot and value) and lenient
(one value contains the other). 43 user turns, so 43 calls plus retries,
capped by `--max-calls` (default 200).

It needs an API key, so it runs on the owner's machine with the key in the
environment, never in the repository or a log. The first real call was
rejected: claude-haiku-5-5 refuses `temperature` ("deprecated for this
model"), which the fake API in the tests had happily accepted. The extractor
now sends none unless asked, so two runs can differ. The stop-with-the-API's-
message change paid for itself on that call. The next run found a bug in the
report: it was meant to keep each turn's extracted facts, but the per-turn
counts, sharing the keys `written` and `extracted`, replaced them. Fixed, with
a test, and the run repeated.

```bash
ANTHROPIC_API_KEY=... uv run python -m memret.evaluate_memory --part extraction
```

Result, claude-haiku-5-5 (`reports/phase6/extraction.md`; 43 calls, 32,673
input and 3,770 output tokens, 46 s):

| Check | Result |
| --- | --- |
| Suite checks | 57 of 58 exactly; 58 of 58 counting a slot value worded differently (half its words shared) |
| Recall: written facts found | 95.2% (40 of 42), strict and lenient alike |
| Precision: extracted facts that were written | 93.0% (40 of 43) |
| Facts the parser had to repair or drop | 0 |

The report lists every message where the model and the written facts differ.
There are three:

| Message | Written | Extracted | Verdict |
| --- | --- | --- | --- |
| I have a golden retriever called Maple. | pet = golden retriever called maple | pet = golden retriever named maple | Same fact, other words. The one failed check |
| I've started learning the cello. | Is learning the cello | Has recently started learning the cello. | Same fact; 3 of 7 words shared, under the 0.5 threshold, so it scores as a miss and an extra |
| Stripe wasn't for me, I'm back at Acme now. | employer = acme | employer = acme; No longer works at Stripe. | A real extra: the slot change already says it, and the sentence would sit in memory as its own fact |

So two of the three differences are the scoring, not the extraction. The
threshold wasn't loosened after seeing them: changing the marking scheme after
reading the answers would make the number mean nothing.

What the model got right matters more. It marked both corrections (`corrects:
austin`, `corrects: stripe`) and did *not* mark "Acme fell through, it's
Initech, same start date", which is an update that rule 2 handles. It dated
the late news (15 February), the future start (1 June) and the earlier start
(10 February) correctly, and gave "moved to Atlanta today" no date, as asked.

This is one run over 43 messages: a check that the pipeline works with a real
model, not a measurement of extraction quality at scale. Without temperature,
another run can differ by a fact or two.

One risk the run makes concrete: slot values are free text. "Named" and
"called" are different values, so a restatement in other words would
supersede a fact with itself. The model is told which slots are known but not
their values; telling it the values, and asking it to reuse their wording, is
the obvious fix.

## Where this departs from Phase 0

| Phase 0 planned | Built | Why |
| --- | --- | --- |
| A `memories` row per fact with `valid_from`, `valid_to`, `recorded_at`, `superseded_by`, edited as news arrives | Assertions never change; memories and `memory_beliefs` are derived from them | Late news, "what did we believe then" and exact forgetting all need the history of beliefs, which edits destroy |
| `superseded_by`, a pointer to the replacement | None: a period ends where the next starts | A chain of pointers breaks when the middle link is forgotten |
| `evidence_chunk_id`: one turn per memory | Every assertion keeps its turn | A fact said twice has two pieces of evidence; forgetting one turn mustn't forget the fact |
| An `extract` operation in the shared outbox | Its own `extraction_queue` | The index's outbox is pruned behind the saved index file, which knows nothing of extraction; extraction needs attempts and backoff |
| `chunks.occurred_at` | `turns.occurred_at`, with session and position | Only chat turns have a time, and a turn needs its session to give the model context |
| A language model if enabled, otherwise store the turn | Always store the turn; facts are extra | A failed or disabled extractor loses nothing |
| "Deduplicate near-identical memories" | Slots for changing attributes; standalone facts only on exact normalised text | "Likes jazz" and "Enjoys jazz" are still two memories. See the limits |
| Knowledge-update questions "improve with supersession" | Not measured | Retrieval already finds them all; the answer is what improves, and measuring it needs ~90,000 extraction calls and an answering model |

## The four questions

**What breaks at 100 times the data?** Derivation, first. A slot is derived
again from all its assertions on every change, and `beliefs()` replays the
timeline once per record time: quadratic in the assertions of one slot. A
handful of values per slot costs nothing; a user who mentions their city in
every message for a year makes each new message slower. The fix is
incremental: derive from the last record time only, which the rules allow
because they only look backwards from a new assertion. Second, `recall` builds
its allowed set from every memory that holds, then scans the index for those
ids: linear in the index per query. Per-owner indexes, or a bitmap of valid
chunks kept with the beliefs, fix it. Third, the model: one call per user
turn. Batching a session's turns into one call is the obvious saving, at the
cost of a longer prompt.

**What happens on failure?** The model down or slow: turns are stored and
searchable, extraction retries with exponential backoff and gives up after
five attempts, visibly. A bad key or a retired model: the run stops with the
API's own message, nothing half-written. A malformed reply: the turn is
retried; one bad fact in a good reply is repaired or dropped and noted. A
crash anywhere: everything is written in the store's transactions, and the
crash tests check 15 points. A forget during extraction: the result is
dropped.

**How do we know it is correct?** The suite, 58 of 58, with `verify()` after
every scenario, and shown to fail when each rule is broken. Unit tests for
every rule of the timeline, the parser's repairs, the retry and stop logic
against a fake API, and the memory API. 15 crash points. 360 tests in all.
With a real model: 57 of 58, and 95% of the written facts found, on 43
messages. What we don't know: extraction quality at scale, and whether
supersession improves answers.

**What would we change?** Give the model the known slot values, so a
restatement reuses their wording. Near-duplicate standalone facts, by
embedding similarity with a threshold measured on labelled pairs. Contradictions without
a slot ("I don't like jazz any more" should end "likes jazz"). Incremental
derivation. And the end-to-end measurement: extract a sample of LongMemEval
histories, answer with a model, judge, with and without supersession.

## Limits

- Extraction with a real model is measured on our suite only: 43 messages,
  one run.
- Slot values are the model's words: a restatement worded differently ("named"
  for "called") would supersede the fact with itself.
- Standalone facts are deduplicated only when their normalised text is equal,
  and never superseded: only slots change.
- A correction must name the wrong value as it was said; if the model names it
  differently ("Austin, TX" for "Austin") the correction stands at its own
  time, which leaves the wrong value true for the minutes between.
- A correction of a date ("I meant 1 July, not 1 June") isn't a correction of
  a value; the model would report a new start and the old one would survive.
- The slot vocabulary is fixed and English; a new kind of changing attribute
  needs a code change.
- Days, not times: two dated facts on the same past day are ordered by when
  they were recorded.
- Days are UTC days. The model resolves "yesterday" or "next Monday" against
  the UTC date, which for a user in India after 18:30 UTC is already the next
  local day, so a fact's start can be up to a day off. The user's time zone
  would have to reach the prompt.
- LongMemEval is retrieval only, on S (about 50 sessions per question);
  dense and hybrid on a sample of 60 questions, where hybrid's lead over
  dense isn't significant.
- The suite uses a fake embedder: it tests which memories `recall` may return,
  not how well it ranks them.

## Reading

- Snodgrass and Ahn, "Temporal Databases", *IEEE Computer*, 1986; and
  Fowler, [Bitemporal History](https://martinfowler.com/articles/bitemporal-history.html).
  Valid time and record time.
- Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term
  Interactive Memory", ICLR 2025 ([arXiv:2410.10813](https://arxiv.org/abs/2410.10813)).
- Packer et al., "MemGPT: Towards LLMs as Operating Systems", 2023
  ([arXiv:2310.08560](https://arxiv.org/abs/2310.08560)). Memory as tiers the
  model pages between.
- Park et al., "Generative Agents: Interactive Simulacra of Human Behavior",
  UIST 2023 ([arXiv:2304.03442](https://arxiv.org/abs/2304.03442)). A memory
  stream scored by recency, importance and relevance.
- Kleppmann, *Designing Data-Intensive Applications*, chapter 11: event logs
  and derived state.
