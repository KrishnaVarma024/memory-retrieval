# Add cross-encoder reranking under a latency budget, chosen on development queries with the serving machine's timings

## Summary

A cross-encoder rereads the hybrid's best candidates, reading query and
document together. Every setting (10 to 50 candidates, 128 to 512 tokens per
pair, the reranker's weight against the fused score) is timed end to end on
the serving machine, and only those whose p95 fits Phase 0's budget of 250 ms
can be chosen. The chosen setting, the top 10 at 256 tokens with weight 0.3,
doesn't measurably beat the hybrid on any of three datasets: Phase 0's gate
claim is not met within the budget, and the README says so. A seven-times
larger reranker does beat it, by 0.020 on SciFact and 0.021 on FiQA, at
eleven times the cost. The budget is enforced per query and checked live on
every test query.

## Why

Phase 3 left a strong hybrid and a clear ceiling: a perfect reordering of its
own top 10 would add 0.06 to 0.13 nDCG@10. A cross-encoder is the standard
way to chase that, and Phase 0 planned one with a budget. The question was
never only "does it help" but "does it help at a cost this machine can serve".

## What changed

| File | What it does | Worth a close look |
| --- | --- | --- |
| `rerank.py` | `CrossEncoder` (pairs through a sequence classifier, one logit each), `PairScoreCache`, `rerank` (blend and reorder the top N), `CostModel` and `fit_cost_model`, `RerankedSearcher` (embed, retrieve, fuse, rerank within a budget) | The budget check runs between batches in fused order, so running out of time means "rerank fewer", and the result says how many |
| `bench_rerank.py` | Times every setting end to end on this machine and writes `latency.json`; `--check` runs every test query with the budget on | Pins NumPy to one BLAS thread before import: its spinning workers made the reranker 70% slower |
| `evaluate_rerank.py` | Scores candidates once through the cache, chooses on development queries among settings that fit the budget, tests once, ceilings, hard queries, the larger reranker, the held-out dataset, the chart | Reads `latency.json`; refuses to run without it |
| `hybrid.py`, `metrics.py` | `fuse_scored` (fused order with scores); `oracle_ndcg_at_k` (the perfect-reranker ceiling) | `fuse` now calls `fuse_scored`; Phase 3's reports are unchanged |
| `tests/` | 29 new tests: blending and reordering by hand, the cache key, the cost model and budget with a fake encoder and a fake clock, a tiny random cross-encoder, the ceiling, the protocol | `test_main_reranks_no_test_query_before_every_choice_is_fixed` |
| `pyproject.toml` | matplotlib in the dev group, for the chart | |

About 1,370 lines of code and 410 of tests. `reports/` and `docs/` are generated or prose.

## Results

Reranked: the top 10, 256 tokens, reranker weight 0.3 (`rerank.SHIPPED`).

| Dataset | Hybrid | Reranked | Reranked minus hybrid (95% interval) | Holm p | Larger reranker | Ceiling, top 10 |
| --- | --- | --- | --- | --- | --- | --- |
| SciFact | 0.7414 | 0.7450 | +0.004 (−0.006 to +0.013) | 0.48 | 0.7610 | 0.8742 |
| NFCorpus | 0.3716 | 0.3735 | +0.002 (−0.001 to +0.005) | 0.48 | 0.3760 | 0.4266 |
| FiQA-2018 | 0.4184 | 0.4211 | +0.003 (−0.001 to +0.007) | 0.48 | 0.4391 | 0.5308 |

- Cost on 4 CPUs: about 10 ms per pair at 128 tokens, 22 at 256, 53 at 512.
  Three of twelve candidate-and-length settings fit 250 ms. Phase 0's top 50 at
  full length takes 2.8 s.
- The small reranker alone is worse than the hybrid: −0.031 SciFact, −0.022
  FiQA, −0.069 on held-out ArguAna. Blended, it is +0.004 on ArguAna.
- gte-reranker-modernbert-base: +0.020 SciFact (interval +0.002 to +0.037),
  +0.021 FiQA (+0.010 to +0.031), +0.005 NFCorpus (n.s.); p95 2.5 s.
- Rereading more candidates raises the ceiling (0.954 on SciFact at 50) but not
  the small reranker's score. Recall@N is not a ceiling for nDCG; the
  perfect-reranker nDCG is, and Phase 0's plan is corrected.
- Of Phase 3's 180 ranking failures, a top-10 reranker can reach none; at the
  top 50, the reranker alone fixes 44 and breaks 69 other queries.
- Budget, live, every test query: p95 235 to 249 ms, served nDCG@10 equal to
  offline; 41 of 1,271 queries over by up to 92 ms.

Tables: `reports/phase4/rerank.md`; budget: `reports/phase4/budget.md`;
write-up: `docs/design/04-rerank.md`.

## Decisions a reviewer may question

- **Shipping a reranker that doesn't measurably help.** The rule chose it on
  development queries before test was looked at, and changing the rule now
  would be choosing on test. It costs 230 ms a query. Turning it off
  (`weight=0`) is one line, and the write-up says when to.
- **Blending instead of the reranker's order alone.** Alone it loses to the
  hybrid everywhere; the weight was chosen on development queries like
  everything else, and 0 (no reranking) was on the grid.
- **200 development queries per dataset.** Scoring all of them at every length
  would have added about half again to three hours of CPU. The best settings
  differ by less than the noise either way.
- **The latency file is an input.** The choice depends on the hardware; a run
  on a faster machine may choose differently, and a test then fails until
  `rerank.SHIPPED` is updated.
- **A p95 budget, not a hard deadline.** One batch of ten can't be interrupted;
  3% of queries ran over. Smaller batches or a margin would tighten it.

## Alternatives considered

- **ColBERT-style late interaction.** Most of a cross-encoder's accuracy with
  document-side work done ahead of time; a different index, out of scope here.
- **An LLM as reranker.** Better on these datasets in published work, and far
  slower: a non-starter on this CPU budget.
- **8-bit quantisation.** 1.45 times faster in a quick test with near-identical
  scores, but PyTorch's quantisation API is being deprecated and its kernels
  differ by CPU, so scores would differ between machines. Left as an exercise.

## Test plan

```
uv sync --extra dense
uv run pytest -q                                          # 180 passed
uv run python -m memret.evaluate_rerank --dataset all     # a minute with the score cache
```

- Searcher with no budget equals the offline ranking from the same scores;
  budget too small for a batch returns the fused order; budget for one batch
  reranks exactly that batch.
- A reranker given the judgements reaches the oracle ceiling exactly; weight 0
  returns the hybrid unchanged.
- Protocol test: no test query is scored before both choices.
- `evaluate_rerank` run twice: reports byte-identical.
- Phase 3's hybrid reproduced exactly (0.7414, 0.3716, 0.4184; ArguAna 0.6063).
- Budget checked live on the ARM VM; served nDCG@10 equals offline on all three datasets.

## Limitations

- The choice belongs to one machine, a 4-CPU Linux VM on an Apple-silicon MacBook.
- The larger reranker was measured at one setting.
- Scores were computed on two machines (x86 and ARM); each pair has one cached score.
