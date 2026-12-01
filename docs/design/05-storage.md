# Phase 5: a crash-safe store

## Goal

Phases 1 to 4 rebuilt every index in memory on each run, from files that never
changed. An agent's memory is the opposite: documents arrive one at a time,
change, and must be forgotten on request, and the process holding them can die
at any moment. Phase 0 set the gate: **the process killed at random points
1,000 times with no lost or resurrected data, and rankings that match Phase 3.**

"Lost" means an operation the store said had succeeded is not in effect after
recovery. "Resurrected" means something that was deleted or replaced comes back:
in a table, in either index, or in a search result. The second is the harder
one, because a deleted document has copies in five places (rows, keyword
postings, the vector index in memory, the vector index's file, SQLite's
write-ahead log) and a crash can land between any two of them.

The short answer: both halves of the gate are met. 1,000 random kills and 120
kills aimed at the twelve most dangerous moments, zero problems (re-run after
the code review's fixes; the first run, before them, was also clean); and on all three
datasets every test query's candidates, scores and ranks are bit-identical to
Phase 3's. The price is search speed: on FiQA the store is about nine times
slower than Phase 3's in-memory searcher (24 ms against 2.7 at the median).

## What was built

| Part | File | Notes |
| --- | --- | --- |
| Store | `store.py` | One SQLite file, the only source of truth: owners, documents, chunks, our own keyword postings, content-addressed embeddings with reference counts, and an outbox of work for the vector index, each row with a random nonce. `put_document`, `put_documents`, `forget`, `prune_outbox`, and BM25 scoring over the postings in Phase 1's exact order of operations. Schema version 2, migrated from 1 on open. |
| Vector index | `vector_store.py` | Exact search in memory, rows in chunk-id order; saved atomically with a checksum; `recover` checks the file's history against the outbox, replays the rows after the last one it includes, or rebuilds it from SQLite. |
| Engine | `engine.py` | The two together: `open` (takes the store's lock, runs recovery), `put`, `forget` (with `erase=True`: every copy on disk), `checkpoint`, and Phase 3's hybrid search with SQLite as the source. |
| Crash tests | `crashpoints.py`, `crash.py` | Named points in the code where a crash can be forced; a harness that kills a writer 1,000 times, recovers and checks everything after every kill. |
| Measurements | `fts5_check.py`, `evaluate_store.py` | FTS5 against our BM25; the store against Phase 3 on three datasets, and what it costs. |

## The design

```
write:   chunk + embed (no lock held)
         BEGIN IMMEDIATE ─ document ─ chunks ─ postings ─ embeddings ─ outbox("index", ids) ─ COMMIT
                                                                                              │
worker:  read outbox rows after the index's last ─ apply to the in-memory index ─ save file ─ prune those rows
                                                                                              │
search:  BM25 over postings (SQLite) ─┐                                                       │
         cosine over the index ───────┼─ drop chunks SQLite no longer has ─ union ─ fuse ─ top k
         (chunks newer than the index: cosine from the vector stored in SQLite)

open:    lock ─ load index file ─ check its history ─ replay outbox rows after its id ─ save ─ prune
         (missing, damaged, other model, ahead, another history, needs pruned rows: rebuild from SQLite)
```

### SQLite is the truth; the vector index is derived

Two stores can't commit together. If a write went to SQLite and then to the
vector index, a crash between the two leaves them disagreeing, and nothing
records which one is right. So only SQLite is written in the transaction, and
the same transaction appends an outbox row saying what the vector index must
do. The outbox is the vector index's to-do list, committed atomically with the
data it describes ([the transactional outbox pattern](https://microservices.io/patterns/data/transactional-outbox.html)).

The index file records the id of the last outbox row it includes (and that
row's nonce; see below). Recovery replays every row after that. A crash after some rows were applied in
memory but before the file was saved means those rows are applied again, so
applying must be idempotent: "index" adds only chunks not already present (an
exact index would otherwise hold a vector twice and return duplicates), and
"unindex" removes whatever of its chunks is present.

Between a commit and the worker catching up, the index is behind. That gap is
made safe on the read side, not closed:

- **A deleted chunk's vector is still in the index.** Every vector hit is looked
  up in SQLite before fusion, and dead ones are skipped, so a forgotten
  document can't be returned and can't take a live candidate's place in the
  top 100 either (the search looks further down until it has 100 live ones).
- **A new chunk isn't in the index yet.** BM25 can still find it, and its
  cosine is computed from the vector stored with it in SQLite, so its fused
  score is exactly what it will be once the index catches up. It can be missed
  only when BM25 doesn't find it either.

`Engine.lag()` puts a number on the gap: how many outbox rows the in-memory
index hasn't applied, and how long ago the oldest of them was written. Alert on
the age, not the count. A big ingest makes the count large, and that's fine; an
oldest row minutes old means nothing is applying, and then a new chunk with no
keyword overlap stays invisible, the one thing the read side can't cover.

### Chunk ids are never reused

Without `AUTOINCREMENT`, SQLite gives a new row the largest rowid plus one, so
deleting the newest row frees its id for the next insert. Delete the newest
chunk, 812, and insert a new one before the worker runs: the new chunk gets 812
again. Until the index catches up it still holds the old document's vector
under 812, and because 812 is now alive in SQLite and present in the index,
search scores the new text with the old vector, so a query that matches the
deleted document can surface the new one. It heals: the outbox holds 'unindex
812' before 'index 812', and replay applies them in that order. The harm is
confined to the gap, but it is real, and `AUTOINCREMENT` closes it for the
cost of a lookup in `sqlite_sequence` per insert.

(An earlier version of this note said the new chunk's add would be skipped for
good. It wouldn't; ordered replay repairs it. Ids *are* reused for good in one
case, which `AUTOINCREMENT` can't prevent: a database restored from a backup,
because the restore rewinds `sqlite_sequence` too. That case is the next
section's.)

The outbox's ids are never reused either, for a stronger reason: the index
records "every row up to this id", so a new row with an old id would never be
applied.

### The index file names its history, not just its position

Back up the database when its outbox is at row 100. Keep writing to 120 and
save the index. Restore the backup and write rows 101 to 130, different work,
with chunk ids handed out again from where the backup left off. The old index
file says it includes row 120, and the database has a row 120, so position
alone says "behind by 10, replay". Replaying onto it would leave vectors from
the other timeline under chunk ids that now name different text, and no
replay would ever remove them.

So every outbox row carries a random 64-bit nonce, and the index file records
the id *and* the nonce of the last row it includes. Recovery looks the row up:
a different nonce means a different history, and the file is rebuilt from
SQLite instead. Two timelines share every row up to the backup and none after
it, so if they differ anywhere before the file's last row, they differ at that
row too; one comparison is enough.

### The outbox is pruned behind the saved file

After each save, the rows the file includes are deleted, along with what they
recorded (chunk ids and timestamps of deleted documents among them), and the
id and nonce of the last one go into a one-row table. "The rows the file
includes" means the id recorded *in the file on disk*, never the in-memory
index's: a crash loses memory, and rows pruned past the file would be gone for
good. If a save fails (a full disk), nothing is pruned and the next checkpoint
saves again even with no new rows.

That makes two more reasons for recovery to rebuild: a file whose last row is
before the pruned point needs rows that no longer exist (an old index file
restored on its own, say), and a gap between consecutive outbox ids means work
went missing some other way. Ids are contiguous by construction: a rolled-back
insert gives its `AUTOINCREMENT` id back, and only pruning deletes rows.

### The index file is replaced, never edited

Written whole to a temporary name, flushed to disk, renamed over the old one,
and the folder flushed so the rename itself survives (both with `F_FULLFSYNC`
on macOS). A file is therefore the old version or the new one, never half of
each; a checksum at the end catches any other damage. Recovery rebuilds from
SQLite when the file is missing, damaged, built with another model, claims
outbox rows this database never issued, comes from a different history of this
database (above), needs rows already pruned, or would replay across a gap. It
also deletes temporary files left by a save that was killed before its rename.

### Our own postings table, not FTS5

Phase 0 planned SQLite's FTS5 for the keyword index. FTS5's `bm25()` has k1 and
b fixed at 1.2 and 0.75, a slightly different idf, and its own tokenizer, while
Phase 1 tuned k1 and b per dataset over a Lucene-style analyzer. Measured
before deciding (`reports/phase5/fts5.md`):

| Dataset | FTS5, Phase 0's plan | Same top 10 as our BM25 | FTS5 on our terms | Our BM25 at FTS5's k1, b | Our BM25, tuned |
| --- | --- | --- | --- | --- | --- |
| SciFact | 0.6824 | 16 of 300 | 0.6825 | 0.6830 | 0.6830 |
| NFCorpus | 0.3216 | 69 of 323 | 0.3221 | 0.3217 | 0.3259 |
| FiQA | 0.2481 | 1 of 648 | 0.2531 | 0.2526 | 0.2499 |

FTS5 doesn't rank worse; on FiQA it ranks slightly better, because Phase 1's
tuned parameters don't transfer to FiQA's test queries. It was rejected because
the gate asks for Phase 3's rankings, and FTS5 can't produce them: it agrees on
the top 10 for 1 of 648 FiQA queries. Our postings table, scored with Phase 1's
formula in Phase 1's order of floating-point operations, gives the same scores
to the last bit. The cost is that we maintain document frequencies and
collection statistics ourselves, inside the same transaction.

### Content-addressed embeddings

A vector is stored once per (model, text), keyed as Phase 2's file cache keys
it, with a count of the chunks using it; it is deleted when the count reaches
zero. Re-putting the same text, or two documents sharing a paragraph, embeds
nothing. The table is a rowid table on purpose: a 384-dimension vector is
1.5 KB, more than a `WITHOUT ROWID` row can keep inline in a 4 KB page, so in
such a table each row spills into an overflow page of its own (SQLite's
documentation advises `WITHOUT ROWID` only for small rows).

### Durability settings

WAL mode with `synchronous=FULL`: a commit returns after the log is flushed.
The store checks that SQLite actually switched to WAL (some file systems can't
support it, and it says so only in the pragma's result). `fullfsync` on top,
because on macOS `fsync()` only hands data to the drive, whose cache a power
cut empties; `F_FULLFSYNC` flushes the cache too. Linux ignores it.

Embedding runs before `BEGIN`, never inside: a transaction holds SQLite's one
write lock, and a slow model call inside it would block every other writer.

### Forgetting, and erasing

`forget` deletes a document and everything derived from it in one transaction,
and search never returns it afterwards. Copies remain on disk for a while: the
vector in the index file until the next checkpoint, old pages in the
write-ahead log until the next WAL checkpoint, the outbox row naming its chunks
until pruned. `secure_delete` makes sure the database file itself keeps no
bytes of deleted rows.

`Engine.forget(..., erase=True)` removes the rest before returning: the index
catches up and is saved, so the vector leaves the file; the outbox is pruned;
the log is folded into the database and truncated. If another connection is
reading the log, SQLite can't truncate it and reports that in the checkpoint's
result, so the store raises `CheckpointBlocked` instead of returning as if the
log were empty. Erase runs even when the document is already gone, so retrying
an erase that was interrupted finishes it. It isn't the default because it
rewrites the whole index file, which bulk deletes shouldn't pay for per
document.

Two tests show it, each with a control that proves the test can see leftovers:
a marker's bytes are in neither database file after a checkpointed forget, and
found with `secure_delete` off; a forgotten vector's bytes are in no file after
an erase, and found in the index file without it. Beyond this store's reach:
backups, and blocks the file system freed when a file was replaced. The answer
to those is per-tenant encryption keys (deleting the key erases every copy),
which belongs with the service in Phase 7.

### One writer, enforced

Two processes on one store would each keep and save their own vector index, and
with pruning one could delete outbox rows the other still needs. `Engine.open`
takes an exclusive `flock` on `<index path>.lock` and raises `StoreInUse` if
another engine holds it; the OS releases it when a process dies, so a crash
never leaves a stale lock.

## The crash tests

```
parent                                     child (a fresh process each round)
  │  start child, random delay 0–1.5 s ──►   open store (recovery runs)
  │                                          op 0, ack 0, op 1, ack 1, …   each ack fsynced after the op returns
  │  SIGKILL ─────────────────────────────►  ✗ (in a transaction, an index save, recovery, anywhere)
  │  reopen (recovery runs), check everything
  └─ next round resumes at the first unacked op, so the op in flight is retried
```

The operations are a fixed, seeded sequence over 24 documents: put a new
version (55%), put the current version again (10%), forget (20%; every other
one with `erase=True`), checkpoint the vector index and prune the outbox (15%).
Every version of every document carries a unique marker
word, so "this text is gone" can be checked by searching for it. The embedder
is a hash of the text: crash safety doesn't depend on what vectors mean, and
loading the model 1,000 times would take hours.

After every kill the parent checks:

1. SQLite's `integrity_check` and `foreign_key_check`.
2. **Nothing lost**: the documents are exactly the acked state, or the acked
   state plus the one operation in flight (which may or may not have committed
   when the signal arrived). Nothing else is allowed.
3. **Nothing resurrected**: no forgotten or replaced version is in the
   documents, the chunks, the keyword index, the vector index, or a search
   result for its marker.
4. **Derived data is exact**: postings, document frequencies and collection
   statistics equal a recount from the chunk text; embedding reference counts
   equal the chunks using them; the vector index holds exactly SQLite's chunks,
   each with its own vector; every live document is found first by its marker.
5. **The file matches**: the index file on disk equals the recovered index
   (ids, vectors, and the outbox row it includes, id and nonce), and the outbox
   holds exactly the rows after the pruned point.

The search-result checks look for eight dead and eight live markers per round,
drawn by a generator seeded per round, so the sample is reproducible and
differs across rounds; the keyword and vector checks are full recounts.

A checker that never complains proves nothing, so four tests break the store
on purpose (a lost posting, a vector for a chunk that doesn't exist, a lost
document, a recovery whose save writes nothing) and require the checker to say
so.

Random kills land mostly in the common states. To cover the rare ones, the
code calls `crashpoints.hit("name")` at the twelve moments where a crash is most
dangerous: between writing rows and committing, right after committing (before
the caller hears of it), between applying outbox rows and saving the index,
between writing the temporary file and renaming it, after renaming, between
deleting outbox rows and committing the prune, right after the prune, and
inside recovery itself. `MEMRET_CRASH_AT=name:n` makes the
process kill itself the n-th time it gets there; each point was hit ten times,
each time in a fresh store with 40 operations of history.

### Results

`reports/phase5/crash.md`, re-run after the code review's fixes (erasing,
pruning, the history check, and the harness's own new checks):

1,000 random kills on one store that lived through all of them, 216,043
operations acknowledged along the way, fifteen minutes on a 2-CPU x86
container. **Rounds with any problem: 0 of 1,000.** Where the kills landed, by
the last named point the process had passed:

| Last point passed | Kills |
| --- | --- |
| `store.put.written` (rows written, not yet committed) | 199 |
| `store.put.begin` (preparing or inside a put's transaction) | 172 |
| `store.put.committed` (committed, not yet acknowledged) | 133 |
| `engine.erase.saved` (an erase saved the index, the log not yet truncated) | 105 |
| `recover.replayed` (recovery done, before the first operation) | 72 |
| none yet (starting up) | 58 |
| `store.forget.committed` / `.written` / `.begin` | 49 / 47 / 23 |
| `worker.applied` / `.saved` | 47 / 2 |
| `index.save.replaced` / `.tmp_written` | 28 / 18 |
| `store.prune.written` / `.committed` | 24 / 22 |
| `recover.begin` | 1 |

The rare moments got few random kills (18 between writing the index file and
renaming it, 2 between saving it and pruning), which is what the aimed kills
are for:

| Point | Kills | Died there | With problems |
| --- | --- | --- | --- |
| `store.put.written` | 10 | 10 | 0 |
| `store.put.committed` | 10 | 10 | 0 |
| `store.forget.written` | 10 | 10 | 0 |
| `store.forget.committed` | 10 | 10 | 0 |
| `worker.applied` | 10 | 10 | 0 |
| `index.save.tmp_written` | 10 | 10 | 0 |
| `index.save.replaced` | 10 | 10 | 0 |
| `worker.saved` | 10 | 10 | 0 |
| `store.prune.written` | 10 | 10 | 0 |
| `store.prune.committed` | 10 | 10 | 0 |
| `recover.loaded` | 10 | 10 | 0 |
| `recover.replayed` | 10 | 10 | 0 |

The first run, on the code as first merged (534757a), was also clean: 1,000
random kills with 238,454 operations acknowledged, and 10 aimed at each of the
ten points it had then. It acknowledged more operations in the same time
because nothing erased.

Before the first run, the harness found two bugs, both in itself: the dead-text
check matched `mk15x1` inside the live marker `mk15x12` (it now matches whole
words), and the aimed kills at recovery points asked for the second visit to a
point recovery passes only once. The code review then found three blind spots:
it never compared the index file with the recovered index, its sampled markers
were the same few every round, and its workload never exercised erasing or
pruning. All three are fixed in the run above.

### What SIGKILL tests and what it doesn't

A killed process loses what it hadn't yet handed to the operating system:
exactly the application's responsibility, and what these tests cover. It
doesn't lose what the OS had accepted but not yet written to disk; a power cut
or a kernel panic does. Testing that needs fault injection below the file
system: LazyFS (a FUSE file system that drops unsynced writes on command) or
dm-flakey. `synchronous=FULL` with `fullfsync` is the setting that covers it in
principle; nothing here demonstrates it in practice.

## Rankings match Phase 3

Every test query through both searchers (`reports/phase5/store.md`):

| Dataset | Documents | Queries | Same candidates, scores and ranks | nDCG@10, store | Phase 3 |
| --- | --- | --- | --- | --- | --- |
| SciFact | 5,183 | 300 | 300 | 0.741351 | 0.741351 |
| NFCorpus | 3,633 | 323 | 323 | 0.371551 | 0.371551 |
| FiQA | 57,638 | 648 | 648 | 0.418359 | 0.418359 |

Bit-identical, not merely close, because three things were made to match:

- **BM25 arithmetic.** Each chunk's score starts at 0.0 and gets each query
  term's weight added in the same order, each weight computed by the same
  expression from the same integers. Floating-point addition isn't
  associative, so summing in SQL, or in another order, would differ in the last
  bits, and a last-bit difference can swap two documents.
- **Tie order.** The corpus is loaded in its original order, so chunk id is
  position + 1, and ties break toward the lower id exactly as they broke toward
  the lower position.
- **Cosine.** The same float32 vectors in the same row order, through the same
  matrix product.

## What it costs

Measured on the 4-CPU ARM VM (`reports/phase5/store.md`).

| Dataset | Ingest | Database | Corpus text | Index file | Search p50, store | p95 | p50 in memory | p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SciFact | 2,007 docs/s | 36.5 MB | 7.4 MB | 7.6 MB | 2.5 ms | 4.9 ms | 0.3 ms | 0.4 ms |
| NFCorpus | 2,024 docs/s | 26.8 MB | 5.5 MB | 5.3 MB | 0.5 ms | 1.7 ms | 0.2 ms | 0.2 ms |
| FiQA | 1,783 docs/s | 291.8 MB | 42.2 MB | 84.9 MB | 23.7 ms | 55.3 ms | 2.7 ms | 3.4 ms |

**Size.** The database is five to seven times the text. On FiQA: vectors 113 MB,
chunk text 55, postings 56, and 42 for the index on postings by chunk, which
only deletes use (to find a chunk's postings without re-analysing its text).
Dropping that index and re-analysing the text on delete would save 14% of the file.

**Search.** The store reads every posting of every query term as a row and
turns each into a Python tuple; Phase 3 indexes into arrays already in memory.
Profiling FiQA queries puts most of the time in fetching those rows into
Python, not in SQLite's lookups. It matters for Phase 4: the
reranker's budget of 250 ms was already 235 to 249 ms at p95 with in-memory
retrieval, so with the store as the source the shipped reranking no longer fits
on FiQA as is. The budgeted searcher degrades by reranking less; the real fix
is a faster keyword path (below).

**Writes.** One document per transaction:

| Setting | Put p50 | Put p95 | Forget p95 |
| --- | --- | --- | --- |
| NORMAL | 0.49 to 0.72 ms | 20 to 27 ms | 19 to 21 ms |
| FULL (+ F_FULLFSYNC) | 2.1 to 2.5 ms | 18 to 24 ms | 17 to 20 ms |
| FULL + F_FULLFSYNC, WAL auto-checkpoint off | 2.3 to 2.5 ms | 4.2 to 4.8 ms | 4.0 to 4.8 ms |

`FULL` costs one flush per commit, about 1.7 ms here. The slow tail isn't the
commit: it is SQLite's automatic checkpoint, which every 1,000 log pages copies
the log into the database and flushes it, inside whichever commit crosses the
line. With it off the p95 falls from about 20 ms to under 5. The log then grows
until something checkpoints it, so a service would run checkpoints from a
background connection instead of turning them off. `F_FULLFSYNC` makes no
difference on Linux, which ignores it; on macOS it is the expensive one.

**Recovery.** Opening with a current index file: 0.10 s on FiQA (reading an
85 MB file). 200 writes behind: 0.26 s (replay, then the whole file saved
again). File missing: 0.27 s to rebuild from SQLite. Rebuilding is cheap enough
that a damaged file is never a problem, only a slower start.

## Where this departs from Phase 0

| Phase 0 planned | Built | Why |
| --- | --- | --- |
| An FTS5 external-content table, `porter unicode61` | Our own postings table | FTS5 can't reproduce Phase 3's rankings (above) |
| FAISS, exact then HNSW, updated by the worker | Exact search in NumPy | Phase 2 shipped exact search: 57,638 vectors in a few ms, never wrong, and a delete is a real removal, not an HNSW tombstone filtered at query time |
| Documents unique on (owner, source, id, content hash): every new text a new row | One live version per (owner, source, id), replaced atomically | Keeping old versions searchable is Phase 6's facts-over-time question, with its own semantics |
| `INTEGER PRIMARY KEY` ids | `AUTOINCREMENT` for chunks and the outbox | A reused chunk id lets the vector index score new text with a deleted text's vector until it catches up; a reused outbox id would never be applied (above) |
| Chunks removed by `ON DELETE CASCADE` | Explicit deletes, in order | A cascade would leave document frequencies, statistics and reference counts wrong |
| Sources: file, chat, memory | Plus `corpus`, for benchmark collections | The parity runs load whole corpora |
| A memories table, `chunks.occurred_at`, an `extract` outbox operation | Deferred to Phase 6 | Nothing extracts facts yet; unused schema is untested schema |
| Owner filtering before or after search, "a trade-off we will measure" | After scoring, in both retrievers; not measured | The benchmarks have one owner. BM25's idf and average length are global, so one owner's data shifts another's scores slightly; per-owner statistics are a Phase 6 or 7 decision |

## The four questions

**What breaks at 100 times the data?** Search first. A hundred FiQAs is 5.8
million chunks: each query would read a hundred times more postings rows, the
exact cosine would be a 9 GB matrix product, and every checkpoint would rewrite
an 8 GB index file. The fixes are known ones: posting lists stored as packed
blocks per term (Lucene's segments, with deletes as tombstones and periodic
merges) instead of one row per posting; HNSW past a million vectors, as Phase
2 measured; and an index saved as a base file plus a log of changes. Writes
scale already: one transaction per document, cost independent of collection
size apart from the WAL checkpoint.

**What happens on failure?** A crash anywhere is recovered on the next open: a
transaction either committed or didn't, and the index is replayed or rebuilt. A
damaged or foreign index file is rebuilt from SQLite, and so is one from a
different history of the same database (a restore from backup) or one that
needs outbox rows already pruned. A failed write (disk full, a constraint)
rolls back whole, the original error reaches the caller, and the store's cache
of term ids forgets what the failed transaction created; a test checks that. A
failed index save prunes nothing and is retried at the next checkpoint. An
erase that can't truncate the log says so. A second process opening the store
is refused by a lock; Phase 7's service runs one writer.

**How do we know it is correct?** 1,000 random kills and 120 aimed ones, each
followed by a full recount of everything derived and a comparison of the index
file with the recovered index; a checker shown to catch four kinds of damage;
bit-identical candidates against Phase 3 on 1,271 test queries; BM25 compared
with Phase 1's to the last bit after inserts, replaces and deletes; a deleted
marker's bytes and a forgotten vector's bytes searched for in the files, each
with a control; the restore-then-diverge scenario replayed with SQLite's backup
API. 280 tests.

**What would we change?** Packed posting lists, for search speed. A background
checkpoint for the write-ahead log, with backpressure. Per-owner statistics and
deduplication, so tenants can't learn about each other through scores or
timing. And a power-loss test with LazyFS before claiming durability beyond
process crashes. (The code review after this phase added outbox pruning, the
history check, erasure and the writer lock: the section above describes them.)

## Limits

- SIGKILL is not a power cut. Nothing here tests data the OS had accepted but
  not written.
- The crash run used an x86 container; the timings, the 4-CPU ARM VM. That VM's
  disk is virtual, so what its flushes guarantee depends on the host.
- One writer process, enforced by a lock. Concurrent readers are possible with
  WAL but untested.
- Erasure reaches this store's files only: not backups, and not blocks the file
  system freed when a file was replaced.
- BM25 statistics and content-addressed vectors are shared by every owner in a
  store, so one owner's data can shift, or reveal itself in, another's results.
- `put` decides "unchanged" by the text's hash, so re-putting the same text with
  a different chunker keeps the old chunks.
- The crash tests use synthetic documents and a fake embedder.

## Reading

- SQLite: [Atomic Commit In SQLite](https://www.sqlite.org/atomiccommit.html),
  [Write-Ahead Logging](https://www.sqlite.org/wal.html),
  [PRAGMA synchronous and fullfsync](https://www.sqlite.org/pragma.html#pragma_synchronous),
  [The WITHOUT ROWID optimization](https://www.sqlite.org/withoutrowid.html),
  [How To Corrupt An SQLite Database File](https://www.sqlite.org/howtocorrupt.html).
- Pillai et al., "All File Systems Are Not Created Equal: On the Complexity of
  Crafting Crash-Consistent Applications", OSDI 2014. Why rename-and-fsync is
  subtler than it looks.
- Ramos et al., "When Amnesia Strikes: Understanding and Reproducing Data Loss
  Bugs with Fault Injection", PVLDB 17(11), 2024. LazyFS, the power-loss test
  this phase doesn't have.
- Kleppmann, *Designing Data-Intensive Applications*, chapters 3 (storage and
  indexes) and 11 (derived data).
- Richardson, [Pattern: Transactional outbox](https://microservices.io/patterns/data/transactional-outbox.html).
