# Phase 6: LongMemEval_S, retrievers compared question by question

From `longmemeval-bm25-dense-hybrid-sample10.json` (60 questions). Two-sided sign test over the questions where the two differ.

| Comparison | Metric | Questions where the second is better | Worse | Tied | Sign test p |
| --- | --- | --- | --- | --- | --- |
| dense vs bm25 | session_any@5 | 4 | 0 | 56 | 0.125 |
| dense vs bm25 | session_all@10 | 3 | 0 | 57 | 0.250 |
| dense vs bm25 | session_ndcg@10 | 15 | 6 | 39 | 0.078 |
| dense vs bm25 | turn_any@10 | 10 | 3 | 47 | 0.092 |
| hybrid vs bm25 | session_any@5 | 4 | 0 | 56 | 0.125 |
| hybrid vs bm25 | session_all@10 | 3 | 0 | 57 | 0.250 |
| hybrid vs bm25 | session_ndcg@10 | 16 | 3 | 41 | 0.004 |
| hybrid vs bm25 | turn_any@10 | 10 | 0 | 50 | 0.002 |
| hybrid vs dense | session_any@5 | 0 | 0 | 60 | 1.000 |
| hybrid vs dense | session_all@10 | 0 | 0 | 60 | 1.000 |
| hybrid vs dense | session_ndcg@10 | 6 | 4 | 50 | 0.754 |
| hybrid vs dense | turn_any@10 | 3 | 0 | 57 | 0.250 |
