# BENCH

Every number below is written by `uv run python -m memret.loadtest run`, one JSON file per machine in
[reports/phase7/](reports/phase7/), and laid out here by `uv run python -m memret.loadtest report`.
None is typed by hand. The corpus is the first 100,000 distinct chat turns of LongMemEval_S, one turn
per chunk, all in one owner's memory, so every search ranks all of them; the queries are LongMemEval's
500 questions. Method and caveats are in [docs/design/07-service.md](docs/design/07-service.md).

## Phase 0's latency targets

Judged on what one client sees: the HTTP service at concurrency 1, p95 over 20 seconds of back-to-back
searches. The in-process number beside it is the read path alone, one query at a time, all 500 questions.

| Target | Apple M2 (Darwin) | Intel(R) Xeon(R) Processor @ 2.10GHz (Linux) |
| --- | --- | --- |
| Search, full pipeline (embed, both retrievers, fusion, small reranker): p95 under 250 ms at 100,000 chunks | p95 160 ms over HTTP, 167 ms in-process: **met**; the reranker read all 10 candidates every query | p95 186 ms over HTTP, 193 ms in-process: **met**; the reranker read 1.4 of 10 candidates a query (the budget cut it short: see below) |
| Search without the reranker: p95 under 50 ms at 100,000 chunks | p95 22.8 ms over HTTP, 24.6 ms in-process: **met** | p95 58.3 ms over HTTP, 61.4 ms in-process: **missed** |

## Apple M2 (Darwin)

Apple M2, 8 logical CPUs, 16 GB RAM, Darwin arm64, Python 3.12.0, torch 2.15.0 (4 threads). Measured 2026-12-05T18:29:17Z.

### The store

100,000 chunks loaded in 89.7 s (vectors from the embedding cache). Database 689 MB, vector index file 147 MB. Loading and warming the embedder and reranker took 2.5 s; a service process went from start to ready (models loaded and warm, store open and its indexes loaded, then the reranker's cost model fitted alone) in 12.1 s.

### The read path, stage by stage

In-process, one query at a time, LongMemEval's 500 questions, after 10 warm-up queries. Milliseconds.

| Stage | No reranker, p50 / p95 | Reranker within 250 ms, p50 / p95 | Reranker, no budget, p50 / p95 |
| --- | --- | --- | --- |
| embed | 14.5 / 15.7 | 14.2 / 15.2 | 14.5 / 15.6 |
| keyword | 2.4 / 4.3 | 2.9 / 4.9 | 2.9 / 4.9 |
| vector | 4.0 / 4.4 | 4.2 / 5.2 | 4.3 / 5.2 |
| fuse | 0.1 / 0.2 | 0.1 / 0.2 | 0.1 / 0.2 |
| fetch | 0.9 / 1.8 | 1.7 / 2.8 | 1.7 / 2.9 |
| rerank | – | 139 / 143 | 140 / 144 |
| total | 22.1 / 24.6 | 162 / 167 | 164 / 169 |

Within the budget the reranker read 10.0 candidates a query on average (of 10 planned, in batches of 5); degraded answers: none. Without a budget it always reads 10. The cost model it plans with, fitted at start on 40 of the store's own chunks: (3.04 ms + 0.05071 ms a token) × 1.109, the margin that covers 95% of the batches it timed.

### Keyword search: SQLite, or the in-memory copy

BM25 and the owner check for 200 questions over the same store, postings read from SQLite per query (Phase 5) or from the copy kept in memory (Phase 7). Milliseconds.

| Postings read from | Opening the store | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| SQLite | 0.0 s | 117 | 197 | 235 |
| memory | 7.9 s | 1.2 | 2.1 | 2.4 |

Scores and ids identical for every question: yes.

### Under load

`memret.serve` in a process of its own on 127.0.0.1, the clients in another; closed loop: each client sends its next search when the last answer arrives (or, after a 503, when Retry-After says), for 20 seconds per row. 4 requests run at once and 32 wait (the service's defaults); beyond that a request is refused at once with 503 `overloaded`; one that waits past its 10 s deadline gets 503 `timeout`. Milliseconds.

**No reranker**

| Clients | Answered/s | p50 | p95 | p99 | Refused (503): overloaded / timeout | Refused in (p95) | Degraded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 48.4 | 20.4 | 22.8 | 24.7 | 0 / 0 | – | 0 |
| 2 | 52.9 | 37.1 | 47.5 | 50.1 | 0 / 0 | – | 0 |
| 4 | 46.7 | 80.5 | 104 | 141 | 0 / 0 | – | 0 |
| 8 | 50.1 | 158 | 170 | 199 | 0 / 0 | – | 0 |
| 16 | 49.5 | 320 | 347 | 363 | 0 / 0 | – | 0 |
| 32 | 48.4 | 652 | 705 | 844 | 0 / 0 | – | 0 |
| 64 | 47.2 | 742 | 867 | 903 | 560 / 0 | 44.1 ms | 0 |

**Full pipeline**

| Clients | Answered/s | p50 | p95 | p99 | Refused (503): overloaded / timeout | Refused in (p95) | Degraded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 7.0 | 155 | 160 | 174 | 0 / 0 | – | 0 |
| 2 | 9.2 | 228 | 242 | 245 | 0 / 0 | – | 78 |
| 4 | 17.9 | 224 | 250 | 261 | 0 / 0 | – | 306 |
| 8 | 33.2 | 239 | 286 | 340 | 0 / 0 | – | 657 |
| 16 | 51.9 | 292 | 356 | 402 | 0 / 0 | – | 1049 |
| 32 | 49.5 | 645 | 697 | 742 | 0 / 0 | – | 1020 |
| 64 | 49.6 | 698 | 850 | 881 | 560 / 0 | 57.0 ms | 1020 |

On the full pipeline, a degraded answer is almost always the reranker reading fewer than its 10 candidates (`partially_reranked` or `not_reranked`), because the budget had no room for more. The budget's clock starts when a request arrives, so time spent waiting in the queue counts against it: the more clients, the less reranking, and throughput climbs toward the no-reranker rate. Under load the service sheds quality before it sheds requests.

### What the bound on the queue buys

The same overload, 64 clients on the full pipeline, with the queue bounded (32) and unbounded:

| Queue | Answered/s | p50 | p95 | p99 | Refused |
| --- | --- | --- | --- | --- | --- |
| bounded | 49.6 | 698 | 850 | 881 | 560 |
| unbounded | 51.1 | 1,192 | 1,504 | 1,573 | 0 |

Both serve what the machine can, about 49.6 a second. What differs is how long a request waits, and Little's law predicts it: time inside = requests inside / throughput. Bounded, at most 36 are inside: 36 / 49.6 = 0.7 s, against a measured median of 0.7 s. Unbounded, all 64 are: 64 / 51.1 = 1.3 s, against 1.2 s. Without the bound, every extra client adds to everyone's wait; with it, the extra clients are told at once to come back.

### Writes

Each alone, through the service, 15 to 30 of each. Milliseconds.

| Operation | p50 | p95 |
| --- | --- | --- |
| Remember a turn (embed, commit) | 24.2 | 34.6 |
| Forget a turn | 18.1 | 90.8 |
| Forget a turn with erase (saves the vector index file, truncates the log) | 226 | 316 |

### Backup and the restore drill

Online backup 37.6 s (689 MB); restore 15.9 s; opening the restored store, which rebuilds the vector index, 11.6 s. Row counts match: yes; searches answered from live chunks: 20/20; drill passed: yes.

## Intel(R) Xeon(R) Processor @ 2.10GHz (Linux)

Intel(R) Xeon(R) Processor @ 2.10GHz, 2 logical CPUs, 8 GB RAM, Linux x86_64, Python 3.13.18, torch 2.15.0+cpu (2 threads). Measured 2026-12-05T15:07:54Z.

### The store

100,000 chunks loaded in 119 s (vectors from the embedding cache). Database 689 MB, vector index file 147 MB. Loading and warming the embedder and reranker took 15.9 s; a service process went from start to ready (models loaded and warm, store open and its indexes loaded, then the reranker's cost model fitted alone) in 16.7 s.

### The read path, stage by stage

In-process, one query at a time, LongMemEval's 500 questions, after 10 warm-up queries. Milliseconds.

| Stage | No reranker, p50 / p95 | Reranker within 250 ms, p50 / p95 | Reranker, no budget, p50 / p95 |
| --- | --- | --- | --- |
| embed | 25.6 / 36.0 | 23.6 / 34.6 | 23.1 / 31.7 |
| keyword | 4.5 / 8.8 | 4.4 / 8.6 | 4.6 / 8.0 |
| vector | 14.8 / 17.0 | 14.0 / 16.7 | 13.4 / 16.7 |
| fuse | 0.4 / 0.5 | 0.4 / 0.5 | 0.4 / 0.5 |
| fetch | 0.2 / 0.3 | 0.2 / 0.3 | 0.2 / 0.2 |
| rerank | – | 4.1 / 146 | 317 / 415 |
| total | 46.4 / 61.4 | 49.9 / 193 | 360 / 459 |

Within the budget the reranker read 1.35 candidates a query on average (of 10 planned, in batches of 5); degraded answers: not_reranked 388, partially_reranked 89. Without a budget it always reads 10. The cost model it plans with, fitted at start on 40 of the store's own chunks: (5.367 ms + 0.14312 ms a token) × 1.235, the margin that covers 95% of the batches it timed.

### Keyword search: SQLite, or the in-memory copy

BM25 and the owner check for 200 questions over the same store, postings read from SQLite per query (Phase 5) or from the copy kept in memory (Phase 7). Milliseconds.

| Postings read from | Opening the store | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| SQLite | 0.0 s | 163 | 285 | 356 |
| memory | 4.2 s | 2.9 | 4.7 | 5.8 |

Scores and ids identical for every question: yes.

### Under load

`memret.serve` in a process of its own on 127.0.0.1, the clients in another; closed loop: each client sends its next search when the last answer arrives (or, after a 503, when Retry-After says), for 20 seconds per row. 4 requests run at once and 32 wait (the service's defaults); beyond that a request is refused at once with 503 `overloaded`; one that waits past its 10 s deadline gets 503 `timeout`. Milliseconds.

**No reranker**

| Clients | Answered/s | p50 | p95 | p99 | Refused (503): overloaded / timeout | Refused in (p95) | Degraded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 21.3 | 45.2 | 58.3 | 69.5 | 0 / 0 | – | 0 |
| 2 | 20.6 | 97.5 | 122 | 133 | 0 / 0 | – | 0 |
| 4 | 19.9 | 200 | 240 | 265 | 0 / 0 | – | 0 |
| 8 | 21.5 | 370 | 419 | 439 | 0 / 0 | – | 0 |
| 16 | 20.8 | 761 | 895 | 920 | 0 / 0 | – | 0 |
| 32 | 20.4 | 1,573 | 1,721 | 1,785 | 0 / 0 | – | 0 |
| 64 | 19.2 | 1,880 | 2,045 | 2,068 | 560 / 0 | 73.5 ms | 0 |

**Full pipeline**

| Clients | Answered/s | p50 | p95 | p99 | Refused (503): overloaded / timeout | Refused in (p95) | Degraded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 13.6 | 51.6 | 186 | 209 | 0 / 0 | – | 260 |
| 2 | 15.5 | 113 | 218 | 263 | 0 / 0 | – | 309 |
| 4 | 18.9 | 209 | 295 | 325 | 0 / 0 | – | 382 |
| 8 | 18.3 | 434 | 531 | 570 | 0 / 0 | – | 371 |
| 16 | 19.9 | 817 | 925 | 967 | 0 / 0 | – | 409 |
| 32 | 20.0 | 1,588 | 1,750 | 1,824 | 0 / 0 | – | 427 |
| 64 | 17.9 | 1,985 | 2,364 | 2,415 | 560 / 0 | 98.1 ms | 391 |

On the full pipeline, a degraded answer is almost always the reranker reading fewer than its 10 candidates (`partially_reranked` or `not_reranked`), because the budget had no room for more. The budget's clock starts when a request arrives, so time spent waiting in the queue counts against it: the more clients, the less reranking, and throughput climbs toward the no-reranker rate. Under load the service sheds quality before it sheds requests.

### What the bound on the queue buys

The same overload, 64 clients on the full pipeline, with the queue bounded (32) and unbounded:

| Queue | Answered/s | p50 | p95 | p99 | Refused |
| --- | --- | --- | --- | --- | --- |
| bounded | 17.9 | 1,985 | 2,364 | 2,415 | 560 |
| unbounded | 18.7 | 3,409 | 3,810 | 3,915 | 0 |

Both serve what the machine can, about 17.9 a second. What differs is how long a request waits, and Little's law predicts it: time inside = requests inside / throughput. Bounded, at most 36 are inside: 36 / 17.9 = 2.0 s, against a measured median of 2.0 s. Unbounded, all 64 are: 64 / 18.7 = 3.4 s, against 3.4 s. Without the bound, every extra client adds to everyone's wait; with it, the extra clients are told at once to come back.

### Writes

Each alone, through the service, 15 to 30 of each. Milliseconds.

| Operation | p50 | p95 |
| --- | --- | --- |
| Remember a turn (embed, commit) | 64.8 | 80.1 |
| Forget a turn | 15.3 | 22.6 |
| Forget a turn with erase (saves the vector index file, truncates the log) | 710 | 759 |

### Backup and the restore drill

Online backup 12.5 s (689 MB); restore 11.8 s; opening the restored store, which rebuilds the vector index, 5.7 s. Row counts match: yes; searches answered from live chunks: 20/20; drill passed: yes.
