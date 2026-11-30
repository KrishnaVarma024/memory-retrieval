# Phase 5: the store against Phase 3

Machine: Linux-6.8.0-149-generic-aarch64-with-glibc2.35, 4 CPUs.

## Rankings

Every test query through the SQLite store and through Phase 3's in-memory searcher, fusion `convex tmm, alpha 0.95, depth 100`. A candidate set matches when it has the same documents with bit-identical BM25 and cosine scores and the same ranks.

| Dataset | Documents | Queries | Same candidates | Same scores | Same ranks | Same top 10 | nDCG@10 | Phase 3 report |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | 5,183 | 300 | 300 | 300 | 300 | 300 | 0.741351 | 0.741351 |
| nfcorpus | 3,633 | 323 | 323 | 323 | 323 | 323 | 0.371551 | 0.371551 |
| fiqa | 57,638 | 648 | 648 | 648 | 648 | 648 | 0.418359 | 0.418359 |

## Loading and size

| Dataset | Ingest (docs/s) | Vector index built from the outbox (s) | Database (MB) | Index file (MB) | Corpus text (MB) | Postings |
| --- | --- | --- | --- | --- | --- | --- |
| scifact | 2,007 | 0.06 | 36.5 | 7.6 | 7.4 | 511,061 |
| nfcorpus | 2,024 | 0.03 | 26.8 | 5.3 | 5.5 | 390,817 |
| fiqa | 1,783 | 0.61 | 291.8 | 84.9 | 42.2 | 3,701,607 |

Where the database's bytes go (MB):

| Dataset | Vectors (embedding_cache) | Chunk text (chunks) | Postings | Postings by chunk (index) | Everything else |
| --- | --- | --- | --- | --- | --- |
| scifact | 10.2 | 10.0 | 7.7 | 5.5 | 3.1 |
| nfcorpus | 7.0 | 7.4 | 5.9 | 4.2 | 2.3 |
| fiqa | 112.8 | 55.3 | 55.9 | 41.6 | 26.4 |

## Search latency

Per query, candidates plus fusion (and, for the store, reading the 11 chunks back).

| Dataset | Store p50 (ms) | Store p95 (ms) | In memory p50 (ms) | In memory p95 (ms) |
| --- | --- | --- | --- | --- |
| scifact | 2.5 | 4.9 | 0.3 | 0.4 |
| nfcorpus | 0.5 | 1.7 | 0.2 | 0.2 |
| fiqa | 23.7 | 55.3 | 2.7 | 3.4 |

## One write per transaction (200 puts, then 200 forgets)

| Dataset | Setting | Put p50 (ms) | Put p95 (ms) | Forget p50 (ms) | Forget p95 (ms) | Checkpoint (s) |
| --- | --- | --- | --- | --- | --- | --- |
| scifact | NORMAL | 0.64 | 20.61 | 0.56 | 20.32 | 0.04 |
| scifact | FULL | 2.39 | 18.97 | 2.01 | 18.55 | 0.02 |
| scifact | FULL + F_FULLFSYNC | 2.24 | 19.11 | 2.06 | 18.74 | 0.02 |
| scifact | FULL + F_FULLFSYNC, no auto-checkpoint | 2.49 | 4.21 | 2.34 | 4.82 | 0.03 |
| nfcorpus | NORMAL | 0.72 | 20.27 | 0.59 | 19.17 | 0.02 |
| nfcorpus | FULL | 2.47 | 17.97 | 2.14 | 17.22 | 0.02 |
| nfcorpus | FULL + F_FULLFSYNC | 2.41 | 18.35 | 2.15 | 17.60 | 0.02 |
| nfcorpus | FULL + F_FULLFSYNC, no auto-checkpoint | 2.39 | 4.22 | 2.46 | 4.42 | 0.02 |
| fiqa | NORMAL | 0.49 | 26.74 | 0.41 | 20.86 | 0.16 |
| fiqa | FULL | 2.15 | 23.28 | 1.80 | 20.32 | 0.16 |
| fiqa | FULL + F_FULLFSYNC | 2.20 | 24.28 | 1.84 | 20.15 | 0.16 |
| fiqa | FULL + F_FULLFSYNC, no auto-checkpoint | 2.30 | 4.81 | 2.00 | 3.98 | 0.16 |

## Reopening (recovery)

| Dataset | Index file | How | Outbox rows replayed | Seconds |
| --- | --- | --- | --- | --- |
| scifact | current | loaded | 0 | 0.01 |
| scifact | 200 behind | loaded | 200 | 0.03 |
| scifact | missing | rebuilt: no index file | 0 | 0.03 |
| nfcorpus | current | loaded | 0 | 0.01 |
| nfcorpus | 200 behind | loaded | 200 | 0.03 |
| nfcorpus | missing | rebuilt: no index file | 0 | 0.02 |
| fiqa | current | loaded | 0 | 0.10 |
| fiqa | 200 behind | loaded | 200 | 0.26 |
| fiqa | missing | rebuilt: no index file | 0 | 0.27 |
