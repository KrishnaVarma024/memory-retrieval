# Phase 5: can FTS5 replace our BM25?

Test queries; nDCG@10, and how many queries get exactly the top 10 that Phase 3's BM25 returns.

| Dataset | Variant | nDCG@10 | Same top 10 as ours |
| --- | --- | --- | --- |
| scifact | FTS5, porter unicode61 (Phase 0's plan) | 0.6824 | 16 of 300 |
| scifact | FTS5 on our analyzer's terms | 0.6825 | 51 of 300 |
| scifact | Our BM25 at k1 1.2, b 0.75 | 0.6830 | 300 of 300 |
| scifact | Our BM25, Phase 1's tuned k1 and b | 0.6830 | 300 of 300 |
| nfcorpus | FTS5, porter unicode61 (Phase 0's plan) | 0.3216 | 69 of 323 |
| nfcorpus | FTS5 on our analyzer's terms | 0.3221 | 85 of 323 |
| nfcorpus | Our BM25 at k1 1.2, b 0.75 | 0.3217 | 87 of 323 |
| nfcorpus | Our BM25, Phase 1's tuned k1 and b | 0.3259 | 323 of 323 |
| fiqa | FTS5, porter unicode61 (Phase 0's plan) | 0.2481 | 1 of 648 |
| fiqa | FTS5 on our analyzer's terms | 0.2531 | 6 of 648 |
| fiqa | Our BM25 at k1 1.2, b 0.75 | 0.2526 | 13 of 648 |
| fiqa | Our BM25, Phase 1's tuned k1 and b | 0.2499 | 648 of 648 |
