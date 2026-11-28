# Phase 4: reranking

Test queries. **Hybrid** is Phase 3's ranking (convex tmm, alpha 0.95, depth 100). The reranker is cross-encoder/ms-marco-MiniLM-L6-v2 (23M parameters). It rereads the hybrid's top N, each pair cut to a token budget, and its score is blended with the fused score (weight 1 is its order alone). Settings were chosen on development queries (up to 200 per dataset) by average nDCG@10. **Reranked** is the best setting whose 95th-percentile end-to-end latency on the serving machine fits 250 ms: **top 10, 256 tokens, reranker weight 0.3**. **Reranked, no budget** is the best setting regardless of latency: **top 10, 512 tokens, reranker weight 0.4**. **Reranker alone** is the shipped candidates and length with weight 1. **Larger reranker** is Alibaba-NLP/gte-reranker-modernbert-base (150M) at the shipped candidates and length, with its own weight chosen the same way. **Ceiling** is a perfect reranker of the same candidates: every judged document in the top N moved to the top, in grade order.

## nDCG@10

| Dataset | Hybrid | Reranked | Reranked, no budget | Reranker alone | Larger reranker | Ceiling, top 10 |
| --- | --- | --- | --- | --- | --- | --- |
| scifact | 0.7414 | 0.7450 | 0.7452 | 0.7103 | 0.7610 | 0.8742 |
| nfcorpus | 0.3716 | 0.3735 | 0.3725 | 0.3689 | 0.3760 | 0.4266 |
| fiqa | 0.4184 | 0.4211 | 0.4255 | 0.3966 | 0.4391 | 0.5308 |

## Paired comparisons

Differences in mean over the same test queries, with 95% bootstrap intervals and two-sided randomization p-values. The three shipped-setting-against-hybrid nDCG@10 tests are one family, so their p-values are also given after Holm's correction. The other rows are secondary.

| Dataset | Comparison | nDCG@10 difference | 95% interval | p | Holm p | MRR@10 difference | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | Reranked vs Hybrid | +0.0037 | -0.0056 to +0.0132 | 0.465 | 0.484 | +0.0080 | -0.0047 to +0.0213 |
| scifact | Reranked, no budget vs Hybrid | +0.0038 | -0.0058 to +0.0138 | 0.454 |  | +0.0071 | -0.0061 to +0.0204 |
| scifact | Reranker alone vs Hybrid | -0.0310 | -0.0545 to -0.0080 | 0.009 |  | -0.0387 | -0.0708 to -0.0073 |
| scifact | Larger reranker vs Reranked | +0.0160 | +0.0009 to +0.0312 | 0.040 |  | +0.0200 | -0.0009 to +0.0412 |
| scifact | Larger reranker vs Hybrid | +0.0196 | +0.0022 to +0.0370 | 0.026 |  | +0.0280 | +0.0041 to +0.0523 |
| nfcorpus | Reranked vs Hybrid | +0.0020 | -0.0005 to +0.0050 | 0.161 | 0.484 | +0.0019 | -0.0072 to +0.0107 |
| nfcorpus | Reranked, no budget vs Hybrid | +0.0009 | -0.0029 to +0.0047 | 0.638 |  | +0.0009 | -0.0099 to +0.0113 |
| nfcorpus | Reranker alone vs Hybrid | -0.0026 | -0.0112 to +0.0055 | 0.555 |  | +0.0133 | -0.0128 to +0.0388 |
| nfcorpus | Larger reranker vs Reranked | +0.0025 | -0.0027 to +0.0074 | 0.335 |  | +0.0153 | -0.0041 to +0.0347 |
| nfcorpus | Larger reranker vs Hybrid | +0.0045 | -0.0003 to +0.0093 | 0.064 |  | +0.0172 | -0.0024 to +0.0370 |
| fiqa | Reranked vs Hybrid | +0.0027 | -0.0013 to +0.0068 | 0.191 | 0.484 | +0.0070 | -0.0005 to +0.0148 |
| fiqa | Reranked, no budget vs Hybrid | +0.0071 | +0.0027 to +0.0117 | 0.003 |  | +0.0122 | +0.0038 to +0.0212 |
| fiqa | Reranker alone vs Hybrid | -0.0217 | -0.0315 to -0.0116 | < 0.001 |  | -0.0383 | -0.0573 to -0.0189 |
| fiqa | Larger reranker vs Reranked | +0.0180 | +0.0078 to +0.0286 | 0.001 |  | +0.0240 | +0.0047 to +0.0432 |
| fiqa | Larger reranker vs Hybrid | +0.0208 | +0.0104 to +0.0310 | < 0.001 |  | +0.0309 | +0.0119 to +0.0502 |

## Candidates, ceiling and latency

![quality and latency against candidates](rerank.svg)

Test nDCG@10 for each number of candidates reread and pair length, each with the weight development queries preferred for it, against the ceiling for the same candidates. **R@N** is the share of relevant documents in the top N: what retrieval found. It is not on nDCG's scale, so it is no ceiling for nDCG; the perfect-reranker nDCG is.

**scifact**

| | top 10 | top 20 | top 30 | top 50 | top 100 |
| --- | --- | --- | --- | --- | --- |
| Reranked, 128 tokens | 0.7413 (w 0.1) | 0.7413 (w 0.1) | 0.7412 (w 0.1) | 0.7414 (w 0) |  |
| Reranked, 256 tokens | 0.7450 (w 0.3) | 0.7422 (w 0.3) | 0.7414 (w 0) | 0.7452 (w 0.3) |  |
| Reranked, 512 tokens | 0.7452 (w 0.4) | 0.7435 (w 0.4) | 0.7432 (w 0.3) | 0.7447 (w 0.3) |  |
| Ceiling (perfect reranker) | 0.8742 | 0.9135 | 0.9357 | 0.9541 | 0.9720 |
| R@N | 0.8712 | 0.9113 | 0.9343 | 0.9533 | 0.9717 |
| Hybrid, no reranking | 0.7414 | | | | |

**nfcorpus**

| | top 10 | top 20 | top 30 | top 50 | top 100 |
| --- | --- | --- | --- | --- | --- |
| Reranked, 128 tokens | 0.3717 (w 0.1) | 0.3740 (w 0.1) | 0.3742 (w 0.1) | 0.3716 (w 0) |  |
| Reranked, 256 tokens | 0.3735 (w 0.3) | 0.3760 (w 0.3) | 0.3716 (w 0) | 0.3768 (w 0.3) |  |
| Reranked, 512 tokens | 0.3725 (w 0.4) | 0.3744 (w 0.4) | 0.3754 (w 0.3) | 0.3757 (w 0.3) |  |
| Ceiling (perfect reranker) | 0.4266 | 0.5019 | 0.5353 | 0.5801 | 0.6403 |
| R@N | 0.1724 | 0.2108 | 0.2336 | 0.2662 | 0.3190 |
| Hybrid, no reranking | 0.3716 | | | | |

**fiqa**

| | top 10 | top 20 | top 30 | top 50 | top 100 |
| --- | --- | --- | --- | --- | --- |
| Reranked, 128 tokens | 0.4188 (w 0.1) | 0.4209 (w 0.1) | 0.4207 (w 0.1) | 0.4184 (w 0) |  |
| Reranked, 256 tokens | 0.4211 (w 0.3) | 0.4254 (w 0.3) | 0.4184 (w 0) | 0.4243 (w 0.3) |  |
| Reranked, 512 tokens | 0.4255 (w 0.4) | 0.4249 (w 0.4) | 0.4249 (w 0.3) | 0.4253 (w 0.3) |  |
| Ceiling (perfect reranker) | 0.5308 | 0.6081 | 0.6414 | 0.6831 | 0.7474 |
| R@N | 0.4820 | 0.5605 | 0.5946 | 0.6385 | 0.7070 |
| Hybrid, no reranking | 0.4184 | | | | |

## Settings on development queries

For each number of candidates and pair length: the weight development queries preferred, the average development nDCG@10 there, and the 95th-percentile end-to-end latency (the worst of the three datasets) from reports/phase4/latency.json. Hybrid alone averages 0.5414.

| Candidates | Tokens | Best weight | Dev nDCG@10 | p95 latency | Fits the budget |
| --- | --- | --- | --- | --- | --- |
| 10 | 128 | 0.1 | 0.5415 | 120 ms | yes |
| 10 | 256 | 0.3 | 0.5433 | 241 ms | yes |
| 10 | 512 | 0.4 | 0.5446 | 569 ms | no |
| 20 | 128 | 0.1 | 0.5414 | 223 ms | yes |
| 20 | 256 | 0.3 | 0.5414 | 470 ms | no |
| 20 | 512 | 0.4 | 0.5432 | 1,139 ms | no |
| 30 | 128 | 0.1 | 0.5416 | 331 ms | no |
| 30 | 256 | 0 | 0.5414 | 699 ms | no |
| 30 | 512 | 0.3 | 0.5431 | 1,680 ms | no |
| 50 | 128 | 0 | 0.5414 | 544 ms | no |
| 50 | 256 | 0.3 | 0.5418 | 1,131 ms | no |
| 50 | 512 | 0.3 | 0.5436 | 2,792 ms | no |

## Query by query

Against the hybrid, test nDCG@10: queries where the shipped setting scores above, equal to and below it.

| Dataset | Above | Equal | Below |
| --- | --- | --- | --- |
| scifact | 25 | 252 | 23 |
| nfcorpus | 64 | 209 | 50 |
| fiqa | 101 | 470 | 77 |

Phase 3's hard queries had nothing relevant in the hybrid's top 10. A ranking failure had something relevant in its top 100, a recall failure nothing. A reranker of the top N can only fix a ranking failure whose first relevant document is within the top N (**reachable**). **Fixed**: now something relevant in the top 10. **Broken**: any test query the hybrid had something relevant for in its top 10, and the setting has nothing.

| Dataset | Ranking failures | Recall failures | Reachable in top 10 / 20 / 30 / 50 / 100 | Reranked: fixed, broken | Reranked, top 50, 512 tokens: fixed, broken | Reranker alone, top 50, 512 tokens: fixed, broken |
| --- | --- | --- | --- | --- | --- | --- |
| scifact | 27 | 8 | 0 / 11 / 17 / 22 / 27 | 0, 0 | 3, 4 | 9, 20 |
| nfcorpus | 39 | 48 | 0 / 15 / 20 / 29 / 39 | 0, 0 | 3, 2 | 11, 9 |
| fiqa | 114 | 87 | 0 / 44 / 62 / 82 / 114 | 0, 0 | 9, 8 | 24, 40 |

The ten worst losses per dataset: [scifact](losers_scifact.md), [nfcorpus](losers_nfcorpus.md), [fiqa](losers_fiqa.md).

## Cost

End to end, one query at a time, on the serving machine; 250 ms is the budget. Stages: embedding the query (bge-small, live), both retrievers and fusion, reranking.

| Dataset | Setting | Embed p95 | Retrieve p95 | Rerank p50 | Rerank p95 | Total p95 |
| --- | --- | --- | --- | --- | --- | --- |
| scifact | Reranked, top 10, 256 tokens | 12.6 ms | 0.6 ms | 217 ms | 225 ms | 236 ms |
| scifact | Larger reranker, top 10, 256 tokens | 24.7 ms | 2.9 ms | 2,446 ms | 2,622 ms | 2,644 ms |
| nfcorpus | Reranked, top 10, 256 tokens | 9.1 ms | 0.5 ms | 214 ms | 220 ms | 228 ms |
| nfcorpus | Larger reranker, top 10, 256 tokens | 13.3 ms | 0.7 ms | 2,438 ms | 2,505 ms | 2,517 ms |
| fiqa | Reranked, top 10, 256 tokens | 10.9 ms | 4.1 ms | 218 ms | 226 ms | 241 ms |
| fiqa | Larger reranker, top 10, 256 tokens | 16.6 ms | 5.1 ms | 2,462 ms | 2,494 ms | 2,514 ms |

Machine: Linux-6.8.0-149-generic-aarch64-with-glibc2.35, 4 CPUs, torch threads 4.
