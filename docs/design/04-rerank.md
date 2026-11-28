# Phase 4: reranking

## Goal

Phase 3's hybrid ranks well but reads every document through a summary: a
BM25 score and a 384-number vector computed without seeing the query. A
cross-encoder reads the query and a document together, and Phase 0 planned to
let one reread the hybrid's top 50 within a latency budget of 250 ms for the
whole search. This phase measures four things: what reranking buys over the
hybrid, with intervals; what it costs, per candidate and per token, on the
machine that serves; which setting fits the budget; and how far the result is
from the best any reranker of the same candidates could do.

The short answer: on this hardware, the reranking that fits the budget doesn't
measurably help, and the reranking that helps doesn't fit the budget.

## What was built

| Part | File | Notes |
| --- | --- | --- |
| Reranker | `rerank.py` | `CrossEncoder`: (query, document) pairs through a sequence-classification model, one logit each, batched. `PairScoreCache`: Phase 2's content-addressed cache with one number per pair. `rerank`: blends the reranker's score with the fused score and reorders the top N. `CostModel` and `fit_cost_model`: milliseconds per token, fitted on the serving machine. `RerankedSearcher`: the read path end to end, embed, retrieve, fuse, rerank, inside a time budget. |
| Hybrid | `hybrid.py` | `fuse_scored`: the fused order with its scores; `fuse` now calls it. |
| Metric | `metrics.py` | `oracle_ndcg_at_k`: the nDCG@10 of the best reordering of a candidate list. |
| Commands | `bench_rerank.py`, `evaluate_rerank.py` | The bench times every setting on the serving machine and checks the budget with live queries; the evaluation chooses on development queries and tests once. |

## How a cross-encoder works, and what it costs

```
query ─ hybrid (Phase 3) ─ top N, fused order ─ cross-encoder: N forward passes ─ blend with fused score ─ top 10
                                                [CLS] query [SEP] document [SEP]
```

A bi-encoder (Phase 2's bge-small) turns query and document into vectors
separately, so documents are encoded once, ahead of time, and a query costs one
encoding plus dot products. A cross-encoder puts both texts into one sequence,
so every query token attends to every document token in every layer. Nothing
can be computed ahead of time: each (query, document) pair is a full forward
pass at query time. That is why it rereads a short list and never searches.

On a CPU the cost of a forward pass is close to proportional to the tokens in
the batch, padding included. Measured on the 4-CPU VM, the small reranker
(`cross-encoder/ms-marco-MiniLM-L6-v2`, 6 layers, 23M parameters) costs:

| Pair length | Per token | Ten pairs | Notes |
| --- | --- | --- | --- |
| 128 tokens | 0.078 ms | about 103 ms | |
| 256 tokens | 0.085 to 0.10 ms | about 217 ms | |
| 512 tokens | 0.112 to 0.115 ms | about 535 ms | per token rises with length: attention grows with its square |

Two knobs therefore set the price: how many candidates (N) and how many tokens
of each. Doubling either doubles the cost, roughly. The larger reranker
(`Alibaba-NLP/gte-reranker-modernbert-base`, 22 layers, 150M) costs about 11
times as much: ten pairs at 256 tokens take 2.4 to 2.5 seconds.

Embedding the query (bge-small, live) takes 8 to 11 ms and both retrievers with
fusion 0.4 to 3.4 ms, so of a 250 ms budget about 235 ms is left for reranking.

### Two runtimes fighting over four cores

The first timing run was 70% slower than it should have been: ten pairs at 128
tokens took 174 ms inside the search but 101 ms on their own. The cause was
NumPy's BLAS library (OpenBLAS). After the dense search's matrix product, its
worker threads keep spinning for a while in case more work comes, and they
take the cores torch's threads need for the very next step:

| Before the reranker's forward pass | Forward pass, ten pairs at 128 tokens |
| --- | --- |
| nothing | 101 ms |
| bge-small embedding (torch) | 101 ms |
| the dense search's matrix product (NumPy) | 173 ms |
| the same, with `OPENBLAS_NUM_THREADS=1` | 101 ms |

`bench_rerank` sets one BLAS thread before NumPy is imported. The dense search
is one matrix-vector product per query, which one core does in 3 ms on FiQA,
so nothing is lost. Any process that mixes NumPy and torch on the same cores
needs the same care; Phase 7's service will.

## The budget, and what fits

Every setting was timed end to end on 100 development queries per dataset (40
for settings far over the budget), one query at a time, warm:

| Candidates | 128 tokens | 256 tokens | 512 tokens |
| --- | --- | --- | --- |
| 10 | 120 ms | 241 ms | 569 ms |
| 20 | 223 ms | 470 ms | 1,139 ms |
| 30 | 331 ms | 699 ms | 1,680 ms |
| 50 | 544 ms | 1,131 ms | 2,792 ms |

95th-percentile end-to-end latency, the worst of the three datasets. Three
settings fit 250 ms: 10 or 20 candidates at 128 tokens, and 10 at 256. Phase
0's plan, the top 50 at full length, would take 2.8 seconds here: 11 times the
budget. The plan assumed a reranker is cheap; on four CPU cores it is the whole
cost of a search.

A budget then needs enforcing per query, because some queries cost more than
others. Candidates are scored in batches, in fused order. Before each batch,
a cost model predicts its time from its token count (fitted at start-up on the
serving machine, as a server would on boot), and if it won't fit in the time
left, reranking stops there and only the candidates already scored are
reordered. Since they are the fused top m, that is exactly "rerank fewer
candidates": a step down, not a fall off a cliff. The result says how many
candidates were reread, so the caller can tell.

## Protocol

Three choices, all on development queries: how many candidates (10, 20, 30,
50), how many tokens per pair (128, 256, 512), and the reranker's weight
against the fused score (0 to 1 in steps of 0.1; each min-max normalised over
the reranked candidates). That is 132 settings. The rule, fixed before any
test query was reranked: the best average development nDCG@10 among settings
whose measured p95 fits the budget; weight 0, which is the hybrid unchanged,
always fits. On a tie the fewer candidates, shorter pairs and lower weight win.
The best setting with no budget is recorded too. The larger reranker gets its
own weight, chosen the same way, at the chosen candidates and length.

Development queries are a fixed random sample of 200 per dataset (seed 0,
drawn before anything was scored), to keep the reranking affordable: scoring
every pair took about four hours of CPU across two machines. A test runs the
whole evaluation on toy data and fails if any test query is scored before both
choices are made.

## Results

Chosen within the budget: **the top 10, 256 tokens, reranker weight 0.3**.
Without the budget: the top 10, 512 tokens, weight 0.4. Test nDCG@10:

| Dataset | Hybrid | Reranked | No budget | Reranker alone | Larger reranker | Ceiling, top 10 |
| --- | --- | --- | --- | --- | --- | --- |
| SciFact | 0.7414 | 0.7450 | 0.7452 | 0.7103 | **0.7610** | 0.8742 |
| NFCorpus | 0.3716 | 0.3735 | 0.3725 | 0.3689 | **0.3760** | 0.4266 |
| FiQA-2018 | 0.4184 | 0.4211 | 0.4255 | 0.3966 | **0.4391** | 0.5308 |

| Dataset | Reranked minus hybrid (95% interval) | Holm p | Larger reranker minus hybrid (95% interval) | p |
| --- | --- | --- | --- | --- |
| SciFact | +0.004 (−0.006 to +0.013) | 0.48 | +0.020 (+0.002 to +0.037) | 0.026 |
| NFCorpus | +0.002 (−0.001 to +0.005) | 0.48 | +0.005 (−0.000 to +0.009) | 0.064 |
| FiQA-2018 | +0.003 (−0.001 to +0.007) | 0.48 | +0.021 (+0.010 to +0.031) | < 0.001 |

1. **The shipped reranker doesn't measurably beat the hybrid.** Gains of 0.002
   to 0.004, every interval including zero. Phase 0's gate claim, "reranking
   beats hybrid; intervals exclude zero", is not met within the budget. Phase 0
   committed to reporting this, and the README does.
2. **Alone, the small reranker is worse than the hybrid**: −0.031 on SciFact and
   −0.022 on FiQA, both significant. It is a model trained on MS MARCO's web
   questions, and on these collections its judgement is weaker than the
   hybrid's: given the hybrid's top 50, it puts a relevant document first
   less often than the hybrid does (SciFact development queries: 64% against
   70% at 256 tokens). Blending at a weight
   of 0.3 keeps most of the hybrid's order and adds a little.
3. **Rereading more candidates doesn't help.** At every length, development
   nDCG@10 is flat from 10 to 50 candidates, and with the reranker alone it
   falls: 0.491 at 10 candidates to 0.443 at 50 (128 tokens). Each extra
   candidate is another chance to promote a wrong document.
4. **Longer pairs help a little.** The reranker's ability to tell relevant from
   irrelevant candidates (AUC) rises from 0.88 to 0.91 on SciFact between 128
   and 256 tokens, and the best setting at 512 tokens beats the best at 128 on
   development queries (0.5446 against 0.5416). Truncation costs evidence;
   abstracts often state the finding late.
5. **A better reranker helps, at eleven times the cost.** gte-reranker-modernbert-base
   adds 0.020 on SciFact and 0.021 on FiQA; it closes 15% and 19% of the
   gap to the ceiling where the small one closes 3%. After Holm's correction
   over the three datasets, only FiQA's gain holds (adjusted p 0.052 for
   SciFact). Its p95 is 2.5 seconds per search here.
6. **Most of the room is in the reranker, not in retrieval.** A perfect reranker
   of the same top 10 would reach 0.874, 0.427 and 0.531: the hybrid already has
   relevant documents in its top 10 that it ranks too low. The chart shows the
   ceiling rising steeply with more candidates (0.954 on SciFact at 50) while
   the small reranker stays flat on the hybrid's line.

![quality and latency against candidates](../../reports/phase4/rerank.svg)

### The ceiling, and why Recall@50 isn't one

Phase 0 planned to show reranked nDCG@10 "below the ceiling set by Recall@50".
That isn't a ceiling: recall counts the share of relevant documents found,
nDCG@10 compares the top 10 with the best possible top 10, and the two aren't
on one scale. NFCorpus shows it: its queries have many relevant documents each,
so the hybrid's Recall@50 is 0.27 while its nDCG@10 is already 0.37. The true
ceiling for reranking N candidates is the oracle: move every judged document in
the top N to the top, in grade order, and compute nDCG@10 (`oracle_ndcg_at_k`).
A test checks that a reranker given the judgements reaches it exactly.

### The time budget, live

Every test query through the shipped setting, budget on (`reports/phase4/budget.md`):

| Dataset | Queries | Fully reranked | Not reranked | Over 250 ms | p95 | Max | Served nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SciFact | 300 | 299 | 1 | 7 | 237 ms | 342 ms | 0.7450 |
| NFCorpus | 323 | 323 | 0 | 2 | 235 ms | 272 ms | 0.3735 |
| FiQA-2018 | 648 | 648 | 0 | 32 | 249 ms | 307 ms | 0.4211 |

The p95 holds on all three, and served quality equals the offline evaluation.
But 41 of 1,271 queries (3%) ran over, by up to 92 ms. With ten candidates in
batches of ten, there is one batch: the cost model either lets it start or
not, and a batch that starts slow can't be stopped halfway. A hard deadline
would need smaller batches (each a little less efficient) or a safety margin
on the prediction. The budget as built is a p95 target, which is what Phase 0
asked for, not a hard limit.

## Hard queries

Phase 3 left 180 ranking failures: test queries with nothing relevant in the
hybrid's top 10 but something in its top 100. A reranker of the top 10 can fix
none of them, by construction: their relevant documents sit at rank 11 or
lower. Rereading more reaches more (70 within the top 20, 133 within the top
50), but reaching isn't fixing:

| Setting | Ranking failures fixed | Queries broken |
| --- | --- | --- |
| Shipped: top 10, 256 tokens, weight 0.3 | 0 | 0 |
| Top 50, 512 tokens, weight 0.3 | 15 | 14 |
| Top 50, 512 tokens, reranker alone | 44 | 69 |

"Broken" counts test queries the hybrid had something relevant for in its top
10 and the setting has nothing. The reranker alone rescues 44 hard queries and
loses 69 easy ones: its judgements differ from the hybrid's more than they
improve on them. Blended, it rescues and loses about equally.

## Reading the losers

`reports/phase4/losers_<dataset>.md` holds, for each dataset, the ten test
queries where the shipped setting falls furthest below the hybrid. In each, a
relevant document moves down a few places, often from first to second; none
leaves the top 10, since only the top 10 are reordered. Three patterns recur:

- **Topic over evidence (SciFact).** For "A total of 1,000 people in the UK are
  asymptomatic carriers of vCJD infection", the reranker prefers a study of
  Creutzfeldt-Jakob transmission through transfusion over the appendix survey
  that measured carriers. It reads the topic; the claim needs the finding.
- **Form over subject.** For "Ivermectin is used to treat onchocerciasis", it
  puts first a trial of ondansetron for nausea after surgery: a drug treating a
  condition, like the claim, but about neither. The judged document, a policy
  paper on controlling neglected tropical diseases together, never names the
  drug.
- **Different, maybe relevant, unjudged (FiQA).** For "Has the likelihood of
  getting a lower interest rate by calling & asking been reduced by recent
  credit card regulations?", its new first result begins "The best way I know
  of to get the interest rate lowered is to call the credit card company and
  simply ask". A reader might call that relevant; nobody judged it. FiQA's
  judgements are sparse, so a reranker that finds different good answers is
  scored as wrong.

One reader skimmed these; the labels are impressions, not a count.

## Held out: ArguAna

The shipped setting, unchanged, on ArguAna's 1,406 test queries, where nothing
was chosen (BM25 untuned, as in Phase 3; `reports/phase4/transfer_arguana.md`):

| System | nDCG@10 | MRR@10 |
| --- | --- | --- |
| Hybrid | 0.6063 | 0.5226 |
| Reranked | 0.6103 | 0.5273 |
| Reranker alone | 0.5371 | 0.4333 |

The hybrid reproduces Phase 3's number. Reranking adds 0.004 (interval −0.001
to +0.009, p 0.14): the same small, unproven gain as on the three datasets. The
reranker alone loses 0.069. ArguAna's relevant document is the best
counter-argument to the query, a kind of relevance MS MARCO's question-answer
training data doesn't contain. At a weight of 0.3 the hybrid's judgement stays
in charge, which is the case for blending at all: on unfamiliar data, a
reranker's mistakes are bounded by how much say it gets.

## The four questions

**What breaks at 100 times the data?** Not the reranker: its cost is per query,
N pairs, whatever the collection's size. What breaks is throughput. One search
keeps all four cores busy for about 230 ms, so a machine serves about four
searches a second. At 100 times the traffic the options are, in order of cost:
rerank fewer or shorter (already at the floor), quantise the model to 8-bit
integers (in a quick test on the x86 container, 1.45 times faster at 512
tokens, with scores correlated 0.986 with full precision; but PyTorch's API for
it is being deprecated and the kernels differ by CPU), batch candidates from
several queries into one forward pass, or a GPU.

**What happens on failure?** A query whose reranking won't fit returns the
fused order and says so (`status`, `reranked`). If the model can't load, the
hybrid's order is the degraded mode; switching to it belongs to Phase 7's
service layer. A missing latency file stops the evaluation, because without it
nothing can be checked against the budget, and the choice would silently stop
depending on the hardware it serves from.

**How do we know it is correct?** The searcher's ranking with no budget equals
the offline ranking from the same scores; a budget too small for one batch
returns the fused order; a budget for one batch reranks exactly the first batch
(a fake encoder and a fake clock make these exact). Weight 0 returns the
hybrid's ranking unchanged. A reranker given the judgements reaches the oracle
ceiling exactly. The score cache can't confuse ("ab", "c") with ("a", "bc").
The protocol test fails if a test query is scored before the choices. 180
tests.

**What would we change?** Rerank passages, not the first 256 tokens of a
document: the best-matching chunk from Phase 2's chunker would put the evidence
inside the window. Use smaller batches for a gradual step down. Distil the
larger reranker into the small one on these domains' development queries, the
one change that attacks the real gap: the small model's judgement. And measure
on a GPU before concluding that a better reranker can't be afforded.

## Limits

- Development queries are 200 per dataset. The best settings differ by 0.001 to
  0.003 there, inside the noise, so the choice among near-ties is close to
  arbitrary. The conclusion doesn't depend on which won: none clears the
  hybrid by a measurable margin on test.
- The latency numbers, and so the choice, belong to one machine: a 4-CPU Linux
  VM on an Apple-silicon MacBook. On a faster CPU, more settings fit; on a GPU,
  the larger reranker would.
- Settings far over the budget were timed on 40 queries, not 100. Their p95 is
  noisier, and irrelevant to the choice.
- Two machines scored pairs (an x86 container and the ARM VM); the cache is
  keyed by text, so each pair has one score, from whichever machine computed
  it first.
- The larger reranker was measured at one setting only, the shipped one.

## Reading

- Nogueira and Cho, "Passage re-ranking with BERT", 2019. The cross-encoder
  reranker on MS MARCO.
- Reimers and Gurevych, "Sentence-BERT", EMNLP 2019. Bi-encoders, and why they
  are fast where cross-encoders are accurate.
- Thakur et al., "BEIR", NeurIPS 2021 Datasets and Benchmarks. Reranking BM25's
  top 100 with a cross-encoder across these datasets, and how unevenly MS
  MARCO-trained models transfer.
- Khattab and Zaharia, "ColBERT", SIGIR 2020. Late interaction: most of a
  cross-encoder's accuracy at a fraction of its cost.
