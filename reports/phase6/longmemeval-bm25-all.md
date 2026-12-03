# Phase 6: LongMemEval_S retrieval (bm25)

470 questions (all non-abstention), each searched over its own history of about 50 sessions. Turns are ranked; a session ranks at its best turn. Machine: Linux-6.18.44-fc-v1045-x86_64-with-glibc2.39, 2 CPUs; 22 s.

| Retriever | session_any@5 | session_any@10 | session_all@10 | session_ndcg@10 | turn_any@10 |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.953 | 0.979 | 0.909 | 0.889 | 0.857 |

| Question type | n | bm25 session_any@5 |
| --- | --- | --- |
| knowledge-update | 72 | 1.000 |
| multi-session | 121 | 0.983 |
| single-session-assistant | 56 | 1.000 |
| single-session-preference | 30 | 0.633 |
| single-session-user | 64 | 0.984 |
| temporal-reasoning | 127 | 0.937 |

session_any@k: at least one right session in the top k. session_all@k: all of them. turn_any@10: a turn labelled as holding the answer in the top 10 turns.

Distinct turns in these histories: 180,646 (what dense embeds). Distinct user turns: 89,540 (what fact extraction would read, one model call each), of which 16,719 in the knowledge-update questions.
