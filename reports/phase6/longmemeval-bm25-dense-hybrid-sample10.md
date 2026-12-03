# Phase 6: LongMemEval_S retrieval (bm25, dense, hybrid)

60 questions (10 per type, seed 0), each searched over its own history of about 50 sessions. Turns are ranked; a session ranks at its best turn. Machine: Linux-6.18.44-fc-v1045-x86_64-with-glibc2.39, 2 CPUs; 1813 s.

| Retriever | session_any@5 | session_any@10 | session_all@10 | session_ndcg@10 | turn_any@10 |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.933 | 1.000 | 0.950 | 0.872 | 0.800 |
| dense | 1.000 | 1.000 | 1.000 | 0.936 | 0.917 |
| hybrid | 1.000 | 1.000 | 1.000 | 0.958 | 0.967 |

| Question type | n | bm25 session_any@5 | dense session_any@5 | hybrid session_any@5 |
| --- | --- | --- | --- | --- |
| knowledge-update | 10 | 1.000 | 1.000 | 1.000 |
| multi-session | 10 | 0.900 | 1.000 | 1.000 |
| single-session-assistant | 10 | 1.000 | 1.000 | 1.000 |
| single-session-preference | 10 | 0.700 | 1.000 | 1.000 |
| single-session-user | 10 | 1.000 | 1.000 | 1.000 |
| temporal-reasoning | 10 | 1.000 | 1.000 | 1.000 |

session_any@k: at least one right session in the top k. session_all@k: all of them. turn_any@10: a turn labelled as holding the answer in the top 10 turns.
