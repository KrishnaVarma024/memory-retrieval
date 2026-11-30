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
one, because a deleted document has copies in four places (rows, keyword
postings, the vector index, SQLite's write-ahead log) and a crash can land
between any two of them.

The short answer: both halves of the gate are met. 1,000 random kills and 100
kills aimed at the ten most dangerous moments, zero problems; and on all three
datasets every test query's candidates, scores and ranks are bit-identical to
Phase 3's. The price is search speed: on FiQA the store is about nine times
slower than Phase 3's in-memory searcher (24 ms against 2.7 at the median).

## What was built

| Part | File | Notes |
| --- | --- | --- |
| Store | `store.py` | One SQLite file, the only source of truth: owners, documents, chunks, our own keyword postings, content-addressed embeddings with reference counts, and an outbox of work for the vector index. `put_document`, `put_documents`, `forget`, and BM25 scoring over the postings in Phase 1's exact order of operations. |
| Vector index | `vector_store.py` | Exact search in memory, rows in chunk-id order; saved atomically with a checksum; `recover` loads it and replays the outbox after the last row it includes, or rebuilds it from SQLite. |
| Engine | `engine.py` | The two together: `open` (runs recovery), `put`, `forget`, `checkpoint`, and Phase 3's hybrid search with SQLite as the source. |
| Crash tests | `crashpoints.py`, `crash.py` | Named points in the code where a crash can be forced; a harness that kills a writer 1,000 times, recovers and checks everything after every kill. |
| Measurements | `fts5_check.py`, `evaluate_store.py` | FTS5 against our BM25; the store against Phase 3 on three datasets, and what it costs. |

## The design

```
write:   chunk + embed (no lock held)
         BEGIN IMMEDIATE ─ document ─ chunks ─ postings ─ embeddings ─ outbox("index", ids) ─ COMMIT
                                                                                              │
worker:  read outbox rows after the index's last ─ apply to the in-memory index ─ save file ─ mark done
                                                                                              │
search:  BM25 over postings (SQLite) ─┐                                                       │
         cosine over the index ───────┼─ drop chunks SQLite no longer has ─ union ─ fuse ─ top k
         (chunks newer than the index: cosine from the vector stored in SQLite)

open:    load index file ─ replay outbox rows after its id ─ save   (missing, damaged, foreign: rebuild from SQLite)
```

### SQLite is the truth; the vector index is derived

Two stores can't commit together. If a write went to SQLite and then to the
vector index, a crash between the two leaves them disagreeing, and nothing
records which one is right. So only SQLite is written in the transaction, and
the same transaction appends an outbox row saying what the vector index must
do. The outbox is the vector index's to-do list, committed atomically with the
data it describes ([the transactional outbox pattern](https://microservices.io/patterns/data/transactional-outbox.html)).

The index file records one number: the id of the last outbox row it includes.
Recovery replays every row after that. A crash after some rows were applied in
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

### Chunk ids are never reused

Without `AUTOINCREMENT`, SQLite gives a new row the largest rowid plus one, so
deleting the newest row frees its id for the next insert. Delete the newest
chunk, 812; crash before the worker removes its vector; insert a new chunk,
which gets 812 again; the index
already "has" 812, so the new chunk's add is skipped as a duplicate, and the
old document's vector now answers for the new text. AUTOINCREMENT costs a
lookup in `sqlite_sequence` per insert and closes that door.

### The index file is replaced, never edited

Written whole to a temporary name, flushed to disk, renamed over the old one,
and the folder flushed so the rename itself survives. A file is therefore the
old version or the new one, never half of each; a checksum at the end catches
any other damage. Recovery rebuilds from SQLite when the file is missing,
damaged, built with another model, or claims outbox rows this database never
issued (a database restored from a backup, for example). It also deletes
temporary files left by a save that was killed before its rename.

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
`fullfsync` on top, because on macOS `fsync()` only hands data to the drive,
whose cache a power cut empties; `F_FULLFSYNC` flushes the cache too. Linux
ignores it. `secure_delete` overwrites deleted rows' bytes instead of only
unlinking them, and `forget(checkpoint=True)` folds the write-ahead log into
the database and truncates it, because the log keeps old copies of pages. A
test writes a marker, forgets it, and checks the bytes are in neither file;
the same test with `secure_delete` off finds them, which shows it can.

Embedding runs before `BEGIN`, never inside: a transaction holds SQLite's one
write lock, and a slow model call inside it would block every other writer.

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
version (55%), put the current version again (10%), forget (20%), checkpoint
the vector index (15%). Every version of every document carries a unique marker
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

A checker that never complains proves nothing, so three tests break a store on
purpose (a lost posting, a vector for a chunk that doesn't exist, a lost
document) and require the checker to say so.

Random kills land mostly in the common states. To cover the rare ones, the
code calls `crashpoints.hit("name")` at the ten moments where a crash is most
dangerous: between writing rows and committing, right after committing (before
the caller hears of it), between applying outbox rows and saving the index,
between writing the temporary file and renaming it, after renaming but before
recording it, and inside recovery itself. `MEMRET_CRASH_AT=name:n` makes the
process kill itself the n-th time it gets there; each point was hit ten times,
each time in a fresh store with 40 operations of history.

### Results

`reports/phase5/crash.md`:

1,000 random kills on one store that lived through all of them, 238,454
operations acknowledged along the way, fifteen minutes on a 2-CPU x86
container. **Rounds with any problem: 0 of 1,000.** Where the kills landed, by
the last named point the process had passed:

| Last point passed | Kills |
| --- | --- |
| `store.put.begin` (preparing or inside a put's transaction) | 222 |
| `store.put.written` (rows written, not yet committed) | 183 |
| `store.put.committed` (committed, not yet acknowledged) | 180 |
| `recover.replayed` (recovery done, before the first operation) | 83 |
| none yet (starting up) | 69 |
| `store.forget.written` / `.committed` / `.begin` | 56 / 49 / 27 |
| `worker.applied` / `.marked` / `.saved` | 42 / 32 / 26 |
| `index.save.replaced` / `.tmp_written` | 16 / 15 |

The rare moments got few random kills (15 between writing the index file and
renaming it), which is what the aimed kills are for:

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
| `recover.loaded` | 10 | 10 | 0 |
| `recover.replayed` | 10 | 10 | 0 |

Before these numbers, the harness found two bugs, both in itself: the dead-text
check matched `mk15x1` inside the live marker `mk15x12` (it now matches whole
words), and the aimed kills at recovery points asked for the second visit to a
point recovery passes only once.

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
| `INTEGER PRIMARY KEY` ids | `AUTOINCREMENT` for chunks and the outbox | A reused chunk id can make the vector index serve a deleted text's vector (above) |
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
damaged or foreign index file is rebuilt from SQLite. A failed write (disk full,
a constraint) rolls back whole, and the store's cache of term ids forgets what
the failed transaction created; a test checks that. Two processes writing one
store are not supported: SQLite would serialise their transactions, but both
would maintain and save the vector index. Phase 7's service runs one writer.

**How do we know it is correct?** 1,000 random kills and 100 aimed ones, each
followed by a full recount of everything derived; a checker shown to catch
three kinds of damage; bit-identical candidates against Phase 3 on 1,271 test
queries; BM25 compared with Phase 1's to the last bit after inserts, replaces
and deletes; a deleted marker's bytes searched for in the files. 259 tests.

**What would we change?** Packed posting lists, for search speed. A background
checkpoint for the write-ahead log. Pruning outbox rows the index has saved
(today the outbox grows forever). A database identity in the index file's
header, so a backup restored after more writes is detected, not only one that
is behind. And a power-loss test with LazyFS before claiming durability beyond
process crashes.

## Limits

- SIGKILL is not a power cut. Nothing here tests data the OS had accepted but
  not written.
- The crash run used an x86 container; the timings, the 4-CPU ARM VM. That VM's
  disk is virtual, so what its flushes guarantee depends on the host.
- One writer process. Concurrent readers are possible with WAL but untested.
- The outbox is never pruned.
- Restore detection catches an index ahead of its database, not one from a
  different history with a lower id.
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
