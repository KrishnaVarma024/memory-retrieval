# Phase 4: the shipped reranker on arguana, held out

1406 test queries. Nothing was chosen on arguana: the hybrid is hybrid.SHIPPED with BM25's default k1 and b (as in Phase 3), and the reranker setting is rerank.SHIPPED (top 10, 256 tokens, reranker weight 0.3).

| System | nDCG@10 | MRR@10 |
| --- | --- | --- |
| Hybrid | 0.6063 | 0.5226 |
| Reranked | 0.6103 | 0.5273 |
| Reranker alone | 0.5371 | 0.4333 |

Reranked minus hybrid, nDCG@10: +0.0040 (95% interval -0.0013 to +0.0093, p 0.140). Reranker alone minus hybrid: -0.0692. Ceiling for the top 10: 0.8720.
