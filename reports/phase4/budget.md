# Phase 4: the time budget, checked

Every test query, one at a time, through the shipped setting (top 10, 256 tokens, reranker weight 0.3) with a budget of 250 ms for the whole search: embedding the query, both retrievers, fusion and reranking. Before each batch of candidates, the cost model predicts whether it fits in the time left; if not, only the candidates already scored are reordered. **As served** is nDCG@10 of what users got; **offline** is the same setting with every candidate scored, from rerank.md.

| Dataset | Queries | Fully reranked | Partly | Not reranked | Over budget | p50 | p95 | max | nDCG@10 as served | Offline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | 300 | 299 | 0 | 1 | 7 | 228.8 ms | 237.5 ms | 342.0 ms | 0.7450 | 0.7450 |
| nfcorpus | 323 | 323 | 0 | 0 | 2 | 226.0 ms | 235.3 ms | 272.0 ms | 0.3735 | 0.3735 |
| fiqa | 648 | 648 | 0 | 0 | 32 | 235.0 ms | 249.0 ms | 306.8 ms | 0.4211 | 0.4211 |

Machine: Linux-6.8.0-149-generic-aarch64-with-glibc2.35, 4 CPUs.

Cost models, fitted at start-up by each part of the check: scifact 0.0830 ms a token; nfcorpus 0.0819 ms a token; fiqa 0.0839 ms a token (part 1 of 2), 0.0847 ms a token (part 2 of 2).
