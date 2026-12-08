# Phase 7: a service you can trust

## Goal

Phases 1 to 6 built an engine that is right: it ranks well, survives crashes,
and keeps facts straight as they change. An agent can't call a library in
another process, though. Phase 7 puts the engine behind a front door, HTTP and
MCP, and makes the promises a service has to keep:

- **It answers, even when something breaks.** A model that won't load, a
  reranker that runs out of time, a keyword query that fails: each costs part
  of the answer, says so, and never a silent partial result or a 500.
- **It stays fast when it is busy.** A burst beyond what it can serve is
  refused at once, not queued until everyone's request is slow.
- **Forget means forgotten.** Proven by a test that plants a marker and then
  looks for it everywhere, down to the bytes of every file.
- **Its data outlives a bad day.** Backups taken while it serves, and a drill
  that restores one and checks it.
- **It can change its embedding model without stopping.**

Phase 0's gate: latency targets met or honestly missed, the marker-string
deletion test passing, README and BENCH complete.

## What was built

| Part | File | What it does |
| --- | --- | --- |
| Read path in stages | `pipeline.py` | embed, retrieve (keyword, vector, fuse, fetch), rerank, assemble: each timed, each able to fail alone; every result explained |
| The service | `service.py` | one engine thread for SQLite, one models thread, admission control, deadlines, background startup, maintenance, extraction |
| HTTP API | `api.py` | FastAPI: documents, turns, search, recall, facts, history, four kinds of forget, backup, migration, health |
| MCP tools | `mcp_tools.py` | search, remember, recall, store_document, forget; at `/mcp/` or over stdio |
| Real models | `models.py` | the embedder and reranker, loaded offline, warmed, the reranker's cost model fitted at start |
| Backups | `backup.py` | online backup, restore, and the drill |
| Model migration | `migrate.py` | backfill, compare, switch in one step, roll back, retire |
| Postings in memory | `postings.py` | the keyword index's postings and each chunk's owner, a derived copy kept in step with SQLite's commits |
| Load test | `loadtest.py`, `bench_report.py` | 100,000 chat turns, per-stage latency, the load curve, BENCH.md |
| Running it | `serve.py` | `python -m memret.serve --home DIR` (HTTP) or `--stdio` (MCP) |

## The design

### Two threads, on purpose

A SQLite connection belongs to the thread that opened it, and the store has
one writer (Phase 5's lock). So every store call runs on one thread, the
**engine thread**. That isn't a limitation worked around: SQLite enforces it
(a call from another thread raises `ProgrammingError`), so every test that
passes is also a test that no store call ran on the wrong thread.

Model inference is slow and CPU-bound. If it ran on the engine thread, one
search's 20 ms of embedding would hold up every other request's 2 ms SQLite
read. So it runs on a **models thread**, and every operation that needs both
hops between them:

```
search    embed the query (models) → refresh, filters, keyword, vector, fuse, fetch (engine) → rerank (models)
remember  plan: chunk, look up cached vectors (engine) → embed what's new (models) → commit (engine)
extract   due turns (engine) → the language model (io) → apply (engine)
backup    a connection of its own (io): one read snapshot, never blocking the writer
```

Why one models thread and not a pool: torch already uses every core inside
one forward pass, and a Hugging Face tokenizer isn't safe to call from two
threads at once. Two inferences at once would only make each slower. The
pool exists to keep inference *off the engine thread*, not to parallelise it.

A few writes embed while holding the engine thread: a fact's text when
extraction applies it, the replacement text when a forget rebuilds a memory.
They call the models thread and wait, so the model is still only ever used
by one thread. They are short texts, and rare.

### Every stage can fail alone

| Failure | What the service does | What the caller sees |
| --- | --- | --- |
| The query can't be embedded (model not loaded, out of memory) | BM25 alone | results, `degraded: ["keyword_only"]` |
| Keyword search raises | vector search alone | results, `degraded: ["vector_only"]` |
| The reranker is out of time before its first batch, or raises | the fused order | results, `degraded: ["not_reranked"]` |
| The reranker is out of time after some batches | the fused top m reordered | results, `degraded: ["partially_reranked"]` |
| A chunk is deleted between scoring and fetching | dropped | normal results |
| SQLite reports a disk or I/O error | stop; nothing half-true is returned | 503 with the request id, Retry-After 5 |
| Neither retriever can run | stop | 503 `no_retriever` |

Phase 0's F4, FTS5 rejecting quotes, hyphens or `NOT`, can't happen: Phase 5
chose our own postings table over FTS5, and the analyzer only tokenizes. A
test sends FTS5 syntax and SQL injection; nothing degrades and the table is
intact.

Every result explains itself: its keyword rank and BM25 score, its vector
rank and cosine, its fused score, its reranker score if it was reread. When
a result is wrong, that says which stage put it there.

### Back-pressure and deadlines

At most `max_running` requests (4) are worked on at once and at most
`max_waiting` (32) wait behind them. One more is refused at once with 503 and
Retry-After: 1. The alternative, a queue without a bound, is how a service
dies: a burst fills the queue, every request in it waits for every one
ahead, latency climbs past every client's timeout, clients retry, the queue
grows. Refusing early keeps the latency of the requests that are admitted
bounded, and tells the client something useful (busy, try again) instead of
nothing (a hang). BENCH.md measures the same overload with and without the
bound.

Every request has a deadline (10 s), waiting included. Past it, 503. Work
already handed to a thread can't be cancelled (Python threads can't be
interrupted), so it finishes in the background. That is safe only because
**every write is idempotent**: storing the same document or the same turn
again answers "unchanged", and forgetting twice finds nothing the second
time. A client that timed out retries; a test proves a commit that finished
after its client gave up is found done by the retry.

The search budget (250 ms) is separate and softer: it is the latency target,
and the reranker uses Phase 4's cost model to stop in time to meet it,
degrading to fewer candidates rather than missing it.

### Startup and readiness

Startup runs in the background, so the server answers at once: until the
store is open and its vector index recovered (outbox replayed), the models
loaded and warmed, and the reranker's cost model fitted on this machine,
`/health` and every route say 503 with Retry-After: 1. A client never sees the
slow first call or an index that is still catching up. The two halves run in
parallel, on their own threads.

An agent over MCP gets no header, only the error's text, so that text carries
the wait instead: not ready, starting can take up to a minute, nothing was read
or changed, wait 10 seconds and repeat the call. It first said "try again in a
second", which an agent takes literally; startup takes about 12 s on the
MacBook and 33.6 s on a stopped Fly machine.

### Forget means forgotten

`DELETE` defaults to `erase=true`: the delete commits (search can't return
it from that moment), then the vector index file is saved without it and the
write-ahead log is folded in and truncated. `secure_delete` (Phase 5) has
already zeroed the deleted rows. If a backup is reading the log at that
moment, truncating it would break the backup's snapshot, so the forget
answers `erased: false` and maintenance truncates once the backup is done.

The proof is `tests/test_deletion.py`. It plants a unique marker in a
document, a chat turn, and the fact extracted from it. Both owners store
the same passage word for word, so the two share one cached embedding, and
the test checks that they do (two references) before going on. Then it
forgets, through the API, piece by piece and as a whole owner, and looks for
the marker:

- in the API's answers: search by keyword and by each forgotten chunk's exact
  text (so its vector is the query), recall, facts;
- in every row of every table, the keyword index's terms, the vector index in
  memory, and the in-memory copy of the postings (it must still equal SQLite's);
- in every file in the store's folder, byte for byte, the moment the forget
  returns and again after shutdown. The needles are the marker, every term
  the analyzer makes of it, the exact bytes of each forgotten vector, each
  cache key and each content hash;
- in every log record, from every logger at every level.

The other owner's copy must survive, found by both retrievers, its cache row
one reference lighter.

A test that has never failed proves little, so deletion was broken three ways
and the test run against each: forget without erase, `secure_delete` off, and
an erase that doesn't save the vector index. All three fail. The third first
passed: the test only checked files after shutdown, and a clean shutdown
saves the index anyway. A crash right after the forget would have left the
vectors on disk. The files are now checked the moment the forget returns.

Five more breaks came later. Two were caught as they stood: the query logged
through the request logger, and a term's row kept after its last chunk goes.
Three passed:

- **A query logged through `memret.service`.** The test only raised
  `memret.requests` to INFO, so another logger's INFO record never reached it.
  The service logs at INFO in production, so that line would have been
  written. All 457 tests passed. The test now captures every logger at DEBUG.
- **Removals skipped in the in-memory postings.** The chunks are gone from
  SQLite and their owner is cleared, so no answer shows them; only the
  postings test noticed. The deletion test now checks the copy too.
- **A forget that leaves the shared cache row's count alone.** The "shared"
  passage was never shared: Alice's note is cut into 12-word chunks and none
  of them equals it, so its count was 1 from the start and the check on Bob's
  row held whatever the forget did. Alice now stores the passage as a
  document of its own, and the test asserts the count is 2 before forgetting.

### Backups, and the drill

`backup_database` copies the live database through a connection of its own
in a single step of SQLite's online backup API. One step is one read
transaction, so the copy is one consistent moment; in WAL mode a reader never
blocks the writer, so the service keeps taking writes (a test commits while a
backup runs and checks every document in the copy is whole). The copy is
integrity-checked and renamed into place only when complete.

The vector index isn't backed up: it is derived. A restore deletes it and
opening the store rebuilds it. Had it been kept, recovery would have rebuilt
it anyway, because its outbox history no longer matches the database's, which
is what Phase 5's outbox nonces exist for. `restore` takes the store's lock,
so it is refused while the service runs, and refuses a damaged backup before
touching anything.

The drill backs a store up, restores the copy elsewhere, opens it and checks
integrity, the memory's derived tables (`Memory.verify`), every table's row
count against the backup, and a search per sample query. BENCH.md has its
times at 100,000 chunks.

### Changing the embedding model without downtime

The schema was ready for this since Phase 5: vectors are keyed by (chunk,
model), and each model has a status. A migration:

1. **Begins**: the new model is registered (`backfilling`) and loaded on an
   io thread, so loading never stalls query embedding.
2. **Backfills**: chunks without a new vector, a batch at a time, read and
   stored on the engine thread, embedded on the models thread. Requests run
   between batches, and search uses the old model throughout. Writes store
   only the old model's vectors and pay nothing extra: the backfill comes
   back for them.
3. **Builds** a candidate index from one read snapshot, on a connection of its
   own, taken only when that snapshot has no chunk left to backfill. From
   then the outbox isn't pruned, so the candidate can catch up.
4. **Compares** the same queries through both models: nDCG and recall with
   judged queries, top-k overlap without.
5. **Switches** in one step on the engine thread: embeds the chunks written
   since the snapshot (the loop converges however busy writes are, because
   nothing else runs on that thread meanwhile), catches the candidate up on
   the outbox, marks the model active in one transaction, swaps index and
   embedder. The index file is saved by the next checkpoint; a crash before
   then rebuilds it at open.
6. **Rolls back** the same way: the old model's vectors were kept, so only
   chunks written after the switch need embedding.
7. **Finishes** by retiring the old model's vectors, a batch per transaction.

Two races are closed rather than hoped away. A search whose query the old
model embedded, retrieved after the switch, would compare vectors from two
models: the service compares fingerprints and answers that one request
keyword-only. A write planned and embedded under one model and committed
under the other would mix two models' vectors in one document: documents
carry the fingerprint they were planned under, the store refuses a mismatch
(`ModelChanged`), and the service plans the write again.

### Two bugs the migration exposed

Both were Phase 5's, and both are fixed with tests that fail on the old code:

- Opening a store with an embedding model other than its active one
  registered a second "active" model. Search then compared the new model's
  query vectors with an index of only the chunks written since: wrong answers,
  no error. The store now refuses (`ModelMismatch`).
- `catch_up`, when every outbox row after an index's position had been
  pruned, read nothing and reported success. The live index can't get there,
  but a migration's candidate can. It now raises `OutboxGap`. This was found
  by removing the pruning hold to check that the migration test notices:
  it did, but only later and indirectly, which is how the silent gap showed.

### Keyword search at 100,000 chunks

The first measurement at full size found the problem the targets would have
missed by a long way: keyword search alone took well over the 50 ms a whole
search may take. A LongMemEval question shares a word with most of the
100,000 turns. SQLite returned each posting as a Python tuple, term after
term, and the owner check asked SQLite again, 500 ids at a time.

The fix keeps SQLite as the only source of truth and adds a derived copy, as
the vector index already is: every term's chunk ids and frequencies, every
chunk's owner and length, in numpy arrays (`postings.py`, 16 bytes a
posting). It is built when the store opens and changes only after a write's
COMMIT has returned: the store buffers what a transaction adds and removes
and applies it then, and a rollback discards the buffer. So the copy is never
ahead of the database, and a crash loses nothing: there is nothing to
recover, only to rebuild. BM25 then adds each term's weights into an array
indexed by chunk id, instead of sorting the union of every posting to find
the matching chunks.

The load test measures both on the same store and the same 200 questions:
reading postings from SQLite, 163 ms median and 285 ms
p95; from the copy, 2.9 and 4.7. Opening the store, which
builds the copy, takes 4.2 s instead of 0.0 s. Scores
are unchanged to the last bit (each chunk still starts at 0.0 and gets each
term's weight in the same order): the load test compares every question's
ids and scores (identical: True), and a test does the same after 400
random writes, replacements, forgets and rolled-back transactions. That test
also caught its own first version: `bm25_arrays` runs inside a read
transaction, which set the flag meant for write transactions, so the copy
was never used and the test compared SQLite with itself. A score off by one
part in 10^15 now fails it.

### Privacy by construction

Phase 0: nothing leaves the machine unless a language-model feature is
switched on. The service binds 127.0.0.1. Models load with `HF_HUB_OFFLINE`
set before any Hugging Face import, so loading never even checks the hub for
a newer revision; `--download-models` is the one explicit step that touches
the network. Extraction (`--extract`) is off by default. A test blocks every
socket connection and DNS lookup and runs a whole session (startup, store,
remember, search, forget an owner): nothing tries. Request logs carry ids,
statuses and timings, never text; the deletion test checks the log for the
marker too. Every MCP call arrives as `POST /mcp/`, so its line also names the
tool, and the tool's stage timings go into the same line as an HTTP route's
do (the request's trace reaches the tool through a context variable).

## Results

The numbers are in [BENCH.md](../../BENCH.md), all written by
`uv run python -m memret.loadtest run` and laid out by `... report`. Two
machines ran it at 100,000 chunks: the MacBook Phase 0 names, Apple M2 (8 CPUs, 16 GB),
and the build machine, 2 CPUs (Intel(R) Xeon(R) Processor @ 2.10GHz), no GPU.

| Search, p95 over HTTP at one client | Apple M2 | 2 CPUs | Target |
| --- | --- | --- | --- |
| Full pipeline | 160 ms, all 10 candidates reranked | 186 ms, 1.4 of 10 candidates reranked | 250 ms: met on both |
| No reranker | 22.8 ms | 58.3 ms | 50 ms: met on the M2; missed on 2 CPUs, where embedding the query alone takes 36.0 ms at p95 |

Phase 0's gate is the MacBook, and both targets are met there, the full
pipeline with the reranker reading every candidate it planned to. The 2-CPU
machine meets the 250 ms target only by reranking 1.4 of 10
candidates: the budget did its job, and the answer is worse for it.

The read path in-process on the M2, p95: embed 15.7 ms, keyword
4.3 ms, vector 4.4 ms, fusion 0.2 ms, fetching
the texts 1.8 ms, reranking 10 candidates
143 ms. Keyword search reading
its postings from SQLite took 197 ms at p95 on the same store
(285 ms on 2 CPUs), from the in-memory copy
2.1 ms (4.7 ms), with identical scores on
every query.

Under load the M2 answers about 46.7 to 52.9 searches a second
without the reranker whether 1 client asks or 64: one request at a time
already keeps the service as busy as it gets, so more clients only wait
longer. The two threads should let one query's embedding overlap another's
retrieval; they barely do. The likely reason is Python's GIL, which the
models thread and the engine thread share; it isn't measured yet.

The full pipeline sheds reranking as the queue fills, because the budget's
clock starts when a request arrives and waiting in the queue spends it: no
answer degraded at one client, 78 of 185 at two, all 1,049 at sixteen, while
throughput climbs from 7.0 to 51.9 a second. The service
gives up quality before it gives up requests. At 64 clients the bound keeps
the median at 0.7 s (Little's law: 36 inside / 49.6 a second),
where an unbounded queue gives 1.2 s (64 / 51.1); 560
requests were refused, the 28 clients beyond the bound each told about once a
second to come back. A refusal does no work, yet took
57.0 ms at p95 (98.1 ms on 2 CPUs): the event loop that
refuses waits its turn too.

Writes on the M2: remembering a turn 24.2 ms median, forgetting one
18.1 ms, forgetting with erase 226 ms (it rewrites the
147 MB vector index file). A backup took 37.6 s for
689 MB, a restore 15.9 s, reopening the restored store (rebuilding its
vector index) 11.6 s; the drill passed: table counts matched and every search
answered. A service process goes from start to ready in
12.1 s.

Work that is mostly SQLite's own is the exception: slower on the M2 than on
2 CPUs, where everything else is faster. Per query, fetching the texts
(1.8 ms at p95 against 0.3 ms) and forgetting a turn (18.1 ms median against
15.3 ms); in bulk, the backup (37.6 s against 12.5 s), reopening the
restored store (11.6 s against 5.7 s) and loading the postings into memory
(7.9 s against 4.2 s). Not investigated. The machines run different Python builds
(3.12.0 and 3.13.18), so possibly different SQLite libraries; the
load test now records the SQLite version, so the next run can tell.

## Where this departs from Phase 0

| Phase 0 planned | Built | Why |
| --- | --- | --- |
| Five routes: ingest, remember, search, forget, health | Twelve, plus admin routes for backup and migration | Recall, facts and history are Phase 6's reads; forgetting comes in four sizes (document, turn, fact, owner) |
| F4: FTS5 query syntax, escaped, else vector only | No query language to escape; a keyword failure of any kind degrades to vector only | Phase 5 chose our own postings table over FTS5 |
| The worker as a background thread | Maintenance as a task that runs on the engine thread | The store has one thread; maintenance takes turns with requests instead of locking against them |
| L1: an extraction failure adds an outbox row | Phase 6's own extraction queue, run by the service's extraction loop | As Phase 6 decided |
| "Tracing" | A request id, per-stage timings in every response and one JSON log line per request | Phase 0's "our own timing records"; OpenTelemetry would add a collector to run |
| Latency on "your MacBook" | Measured on the MacBook (Apple M2) and on the 2-CPU build machine; the MacBook is the gate | The same command writes a JSON per machine; BENCH.md shows each |

## The four questions

**What breaks at 100 times the data?** Ten million chunks. Memory first: the
postings copy is 16 bytes a posting, and a chat turn has a few dozen distinct
terms, so on the order of 10 GB; the exact vector index is 15 GB. The vector side has its answer already (Phase 2's HNSW);
the postings need a snapshot file loaded with mmap instead of a rebuild from
SQLite at every start, which at that size would take minutes. Second, BM25
accumulates into an array the size of the largest chunk id, per query: 80 MB
at ten million. Top-k pruning (MaxScore or WAND) would score only what can
reach the top 100. Third, forgetting with erase rewrites the whole vector index
file; at 15 GB that is minutes per forget, so the file needs to become a log
of changes with periodic compaction. Fourth, the single engine thread is the
throughput ceiling; searches only read, so they could run on a pool of
read-only connections (WAL allows any number of readers), with the in-memory
indexes shared between them.

**What happens on failure?** Every stage's failure is in the table above, and
each has a test that forces it: the model failing, the reranker failing and
running out of time, keyword search raising, the disk reporting an error, a
request past its deadline, a burst past the queue, a request before startup
finishes, a backup blocking an erase, a model switch mid-search and
mid-write, a crash right after a switch. The process dying is Phase 5's:
the crash tests still pass with the new code paths, and the in-memory postings
are rebuilt, not recovered, so there is nothing of theirs to get wrong.

**How do we know it is correct?** The service, MCP, deletion, backup,
migration, postings and pipeline tests, with fake models so they run in
seconds; and the real models end to end (HTTP, MCP over HTTP and over stdio).
Three of the tests were checked by breaking the code they guard: deletion
three ways, the postings copy three ways (a rollback reaching it, removals
skipped, a score one part in 10^15 off), and migration's pruning hold. Later,
adding a chunk's terms in the opposite order in *both* BM25 paths passed
every test: the paths still agreed with each other, and the Phase 1
comparison's few short queries never let one chunk match three terms. Both
paths are now also checked against Phase 1 over a random collection. Every
one of them failed as it should, and two of those checks found real gaps in
the tests themselves. Phase 5's parity tests (rankings equal Phase 3's, score
for score) pass with the postings in memory.

**What would we change?** Searches on a pool of read connections, to use more
than one core. A postings snapshot file, so starting doesn't rebuild them. An
index file that takes changes as a log, so an erase costs what it deletes,
not the whole index. Admission limits that adapt to measured latency (a
gradient limiter) instead of fixed numbers, and per-owner fairness, so one
agent's burst can't take every slot. Authentication and TLS, if it ever
listens beyond this machine. OpenTelemetry spans instead of our own timing
records, once there is a collector to send them to.

## Limits

- The latency targets are Phase 0's "on your MacBook": met there. BENCH.md also
  has the build machine's numbers (2 CPUs, no GPU), which miss the no-reranker
  target and meet the full one only by skipping most of the reranking.
- Work that is mostly SQLite's own (fetching texts, forgetting, backup, reopening,
  loading the postings) ran slower on the M2 than on 2 CPUs, unexplained (see Results).
- The load generator is closed-loop and runs on the same machine as the
  service. A closed loop waits for each answer before sending the next
  request, so when the service slows down, the clients slow down with it, and
  the latency they record understates what a fixed arrival rate would see
  (coordinated omission). The overload rows show the effect of the queue, not
  the latency an open stream of agents would get.
- One owner with all 100,000 chunks: the worst case for each search, but
  per-owner fairness and many small owners aren't measured.
- The admission limits (4 running, 32 waiting) and the 10 s deadline are
  fixed defaults, not tuned per machine.
- No authentication; it listens on 127.0.0.1 only.
- Model migration is tested with fake models; migrating 100,000 chunks to a
  real second model (re-embedding them) isn't measured.
- The postings copy costs memory in proportion to the store, 16 bytes a
  posting, and is rebuilt at every start.
- Forgetting with erase rewrites the whole vector index file (BENCH.md has its
  cost at 100,000 chunks).
- A backup taken before a forget still holds what was forgotten. Restoring it
  undoes every forget since.
- MCP is tested in-process, over HTTP and over stdio with the real models, not
  with a live agent in CI.

## Reading

- Nygard, *Release It!* (2nd ed.), chapters 4 and 5: timeouts, circuit
  breakers, bulkheads, back-pressure, fail fast.
- Dean and Barroso, "The Tail at Scale", *Communications of the ACM*, 2013:
  why p99 matters more than the mean once requests fan out.
- Google SRE book, chapters 21 and 22: handling overload and cascading
  failures ([sre.google/sre-book](https://sre.google/sre-book/handling-overload/)).
- SQLite, [The online backup API](https://www.sqlite.org/backup.html) and
  [Write-ahead logging](https://www.sqlite.org/wal.html).
- The [Model Context Protocol specification](https://modelcontextprotocol.io).
