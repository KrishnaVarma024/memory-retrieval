# memory-retrieval

[![tests](https://github.com/KrishnaVarma024/memory-retrieval/actions/workflows/tests.yml/badge.svg)](https://github.com/KrishnaVarma024/memory-retrieval/actions/workflows/tests.yml)

**A retrieval and long-term memory engine for AI agents, built from first principles.** Keyword and
vector search, rank fusion, reranking under a latency budget, a crash-safe store, and a memory that
stays correct as facts change and can say what it believed when. Every number in this README is
produced by a command in this repository. The first layers reproduce published baselines, the store
reproduces the in-memory rankings to the last bit, and every later layer is checked against the one
below it or its own test suite before anything is built on top.

**Status:** complete: all eight phases built, tested and merged. Phase 7 put the engine behind HTTP and MCP and met both of Phase 0's latency targets on the MacBook (see BENCH.md); Phase 8 packaged it as a Docker image with API keys and deployed it to Fly.io, where it passes its smoke test.

## Results at a glance

| Layer | Result | Evidence |
| --- | --- | --- |
| BM25, written from scratch | Matches Lucene (Anserini's published baseline) within 0.0013 nDCG@10 on SciFact, NFCorpus and FiQA; reproduces SciFact exactly once Lucene's one-byte document lengths are emulated | [phase 1](reports/phase1/bm25.md) |
| Dense retrieval | The embedding pipeline reproduces bge-small-en-v1.5's published nDCG@10 within 0.0001 on SciFact and FiQA; beats tuned BM25 by +0.154 on FiQA | [phase 2](reports/phase2/dense.md) |
| Hybrid fusion | Beats both retrievers on all three datasets, six comparisons holding after Holm's correction; matches dense on ArguAna, held out from every choice; costs about 1 ms | [phase 3](reports/phase3/hybrid.md) |
| Reranking, 250 ms p95 budget | Inside the budget a cross-encoder adds +0.002 to +0.004 nDCG@10, every interval including zero: reported as a negative result. A 150M reranker adds +0.020 on SciFact and +0.021 on FiQA, at eleven times the cost | [phase 4](reports/phase4/rerank.md) |
| Crash-safe store | A writer killed 1,000 times at random and 120 times at twelve named points: 0 documents lost or resurrected. Rankings equal Phase 3's, score for score, on 1,271 queries | [phase 5](reports/phase5/crash.md) |
| Bitemporal memory | 58 of 58 checks of what is true now, what was true then and what was believed then; switching off any timeline rule fails a scenario. With claude-haiku-5-5 extracting the facts: 57 of 58 | [phase 6](reports/phase6/temporal.md), [extraction](reports/phase6/extraction.md) |
| Past-chat search, LongMemEval_S | A right session in the top 5 for 95.3% of 470 questions with BM25 over turns; on a 60-question sample, hybrid finds a right turn for 10 more questions than BM25 and none fewer (p = 0.002) | [phase 6](reports/phase6/longmemeval-bm25-all.md) |
| Service at 100,000 chunks | HTTP and MCP over one process. On the MacBook (Apple M2): full search p95 160 ms with all 10 candidates reranked (target 250 ms), without the reranker 22.8 ms (target 50 ms): both met. Under 64 clients a bounded queue holds the median at 0.7 s where an unbounded one gives 1.2 s | [BENCH.md](BENCH.md) |
| Keyword search at 100,000 chunks | 285 ms p95 reading postings from SQLite, 4.7 ms from an in-memory copy kept in step with every commit; scores identical to the last bit | [BENCH.md](BENCH.md) |
| Deletion you can prove | A planted marker is gone from every answer, table, index, cache, file byte and log the moment `forget` returns; the test fails on eight broken versions of deletion | [test_deletion.py](tests/test_deletion.py) |
| Deployed | Running on Fly.io in Singapore behind API keys bound to owners; every smoke check passes from Bengaluru, warm and after a cold start (33.6 s). The image is built and smoke-tested in CI on every pull request | [phase 8](docs/design/08-production.md) |

## Architecture

```mermaid
flowchart TB
    agent(["Agent"])
    subgraph service_layer["Service (Phase 7): one process"]
        front["HTTP API and MCP tools<br/>admission: 4 running, 32 waiting, then 503"]
        threads["engine thread: every SQLite call<br/>models thread: embed, rerank"]
    end
    subgraph memory_layer["Memory (Phase 6)"]
        mem["remember / recall / forget<br/>facts with valid time and record time"]
        llm["Claude extractor<br/>queue, retries, call budget, repair"]
    end
    subgraph search_layer["Search (Phases 1-4)"]
        bm25["BM25 over postings"]
        dense["Dense: bge-small, exact or HNSW"]
        fuse["Fusion, then rerank<br/>within a 250 ms p95 budget"]
    end
    subgraph store["SQLite store (Phase 5): the only source of truth"]
        docs[("documents, chunks,<br/>postings, embeddings")]
        log[("assertions:<br/>append-only log")]
        beliefs[("memories and belief rows:<br/>derived, verified")]
        outbox[("outbox")]
    end
    vindex[("vector index file:<br/>derived, replayed")]

    agent -->|HTTP or MCP| front
    front --> threads
    threads --> mem
    threads -->|search| fuse
    mem -->|turn queued| llm
    llm -->|facts| log
    log -->|timeline rules| beliefs
    mem -->|recall: only what holds| fuse
    bm25 --> fuse
    dense --> fuse
    bm25 --- docs
    dense --- vindex
    docs --> outbox
    outbox -->|idempotent replay| vindex
```

An agent talks to one service process over HTTP or MCP. It admits a bounded number of requests and
refuses the rest at once; inside, every SQLite call runs on one thread and every model call on
another, so inference never holds the store up. SQLite holds everything that is true; the vector
index, the keyword index's in-memory copy and the memories are derived from it and can always be
rebuilt and checked. Search runs BM25 and dense retrieval over the same chunks, fuses them
and reranks inside a time budget. Memory stores every chat turn at once, extracts facts through a
queue, keeps them as an append-only log of assertions, and derives what holds at any time from it.

## Quickstart

```bash
uv sync --extra dense
ANTHROPIC_API_KEY=... uv run python examples/quickstart.py
```

```python
import shutil
import tempfile
from pathlib import Path

from memret.embed import BGE_SMALL, Embedder
from memret.engine import Engine
from memret.extract import ClaudeExtractor, Turn
from memret.memory import Memory

home = Path(tempfile.mkdtemp())
embedder = Embedder(BGE_SMALL)                       # bge-small-en-v1.5, pinned to one commit
engine = Engine.open(home / "memory.sqlite", home / "memory.index", BGE_SMALL, embedder.encode)
now = ["2026-01-10T09:00:00Z"]                       # the clock is injectable; here it replays two months
memory = Memory(engine, ClaudeExtractor(), clock=lambda: now[0],
                embed_query=lambda q: embedder.encode([embedder.query_text(q)])[0])
me = engine.store.owner("demo-user")

memory.remember(me, Turn("s1", 0, "user", "I live in Boston.", now[0]))
memory.extract_pending()
now[0] = "2026-03-20T09:00:00Z"
memory.remember(me, Turn("s2", 0, "user", "Forgot to say: I moved to Atlanta on 1 February.", now[0]))
memory.extract_pending()

print(memory.current(me, "home_city").value)                                             # atlanta
print(memory.current(me, "home_city", as_of="2026-01-20").value)                         # boston
print(memory.current(me, "home_city", as_of="2026-02-15", known_at="2026-03-01").value)  # boston: believed then
print([h.memory.text for h in memory.recall(me, "Where does the user live?")])          # Atlanta only
memory.forget_turn(me, "s2", 0)                                                          # as if never said
print(memory.current(me, "home_city").value)                                             # boston
engine.close()
shutil.rmtree(home)
```

Two messages, two model calls. The memory answers for now, for the past, and for what it believed in
the past; `recall` can't return the superseded city; forgetting the second message leaves the answers
it would have given had the message never been sent. This exact code runs in the test suite against
a fake API ([tests/test_quickstart.py](tests/test_quickstart.py)).

### Run it as a service

```bash
uv sync --extra dense --extra service
uv run python -m memret.serve --download-models    # once: the pinned weights; after this it runs offline
uv run python -m memret.serve --home ~/.memret      # HTTP on 127.0.0.1:8000, MCP at /mcp/
```

```bash
curl -s localhost:8000/v1/turns -H 'content-type: application/json' -d '{"owner": "me", "session_id": "s1",
  "position": 0, "role": "user", "text": "Flight to Lisbon on 12 March.", "occurred_at": "2026-02-01T09:00:00Z"}'
curl -s localhost:8000/v1/search -H 'content-type: application/json' \
  -d '{"owner": "me", "query": "when do I fly to Portugal?"}'
# {"results": [{"text": "Flight to Lisbon on 12 March.", "score": ..., "provenance": {"source": "chat",
#   "session_id": "s1", ...}, "explanation": {"keyword_rank": ..., "vector_rank": 1, ...}}],
#  "degraded": [], "timings_ms": {"queue_ms": ..., "embed_ms": ..., ...}, "request_id": "..."}

claude mcp add --transport http memret http://127.0.0.1:8000/mcp/          # Claude Code, over HTTP
claude mcp add --transport stdio memret -- uv run python -m memret.serve --home ~/.memret --stdio
```

The agent gets five tools: `search`, `remember`, `recall`, `store_document` and `forget`. Every
answer says whether it is degraded and how; every response carries a request id and per-stage timings.

### Deploy it

Over a network every request needs an API key, and a key names the owners it may use. Without keys the
service refuses any address but loopback.

```bash
uv run python -m memret.auth new --name laptop --owner me --into keys.json   # prints the key once
docker build -t memret .
docker run -p 8000:8000 -v memret-data:/data -e MEMRET_KEYS="$(cat keys.json)" memret

export MEMRET_KEY=<the key>                                                  # your shell only
curl -s localhost:8000/v1/search -H "Authorization: Bearer $MEMRET_KEY" -H 'content-type: application/json' \
  -d '{"owner": "me", "query": "when do I fly to Portugal?"}'
uv run python -m memret.smoke --url http://localhost:8000 --owner me        # the deploy's acceptance test
claude mcp add --transport http memret http://localhost:8000/mcp/ --header "Authorization: Bearer $MEMRET_KEY"
```

On Fly.io, `fly.toml` runs one 1 GB machine in Singapore with a volume that stops when idle; the steps are in
[docs/design/08-production.md](docs/design/08-production.md#deploying-to-flyio).

## How it was built

- **Reproduce before improving.** BM25 against Anserini, the embedding pipeline against the model
  card, the store against Phase 3's in-memory rankings bit for bit. A metric bug or a tokenizer
  difference found later would have shifted every comparison after it.
- **Choose on development queries, test once.** Every tuned setting (k1 and b, the fusion weight, the
  reranker's depth and weight) was picked on development queries and evaluated on test queries once.
- **A difference is not a result until a paired test says so.** Per-query values, paired bootstrap
  intervals, randomization tests, Holm's correction across datasets, sign tests on small samples.
- **Derived state is always rebuilt and compared.** The vector index against SQLite after every crash;
  memories against a fresh derivation from their assertions after every scenario.
- **Break it on purpose.** 1,120 process kills; every timeline rule switched off in turn to prove
  the suite catches it (when one wasn't caught, a scenario was added for it).
- **Measure the system you ship, then fix what the measurement shows.** The 100,000-turn load test
  found keyword search alone over a whole search's 50 ms budget (285 ms at p95 reading
  postings from SQLite); an in-memory copy, kept in step with SQLite's commits, brought it to
  4.7 ms with scores equal to the last bit.
- **Report what didn't pan out.** Reranking inside the budget, SQLite's FTS5 (it couldn't reproduce
  the rankings), and the effect of supersession on answers, which isn't measured and says so.

## Where to start reading

1. [`src/memret/timeline.py`](src/memret/timeline.py): bitemporal derivation in 161 lines of pure
   functions. Five rules turn a log of what was said into what was true and what was believed.
2. [`docs/design/05-storage.md`](docs/design/05-storage.md): the transactional outbox, recovery from
   any crash point, and the harness that killed the writer 1,120 times to prove them.
3. [`reports/phase4/rerank.md`](reports/phase4/rerank.md): a negative result, measured properly. Why
   reranking doesn't pay inside the budget, and the ceiling that shows where the room is.
4. [`docs/design/06-memory.md`](docs/design/06-memory.md): what one real model call broke that the
   tests' fake API didn't, and how the suite's own test data was hiding a bug.
5. [`tests/test_deletion.py`](tests/test_deletion.py): "forget" proven down to the bytes of every file,
   and the eight broken versions of deletion it was checked against.
6. [`docs/design/07-service.md`](docs/design/07-service.md): two threads on purpose, a queue with a
   bound, and changing the embedding model while the service keeps answering.
7. [`src/memret/stats.py`](src/memret/stats.py): the paired tests behind every "better" in this file.

## Results by phase

Each phase has a write-up in [`docs/design/`](docs/design/) and its full tables in
[`reports/`](reports/). Expand a phase for how it works and everything it measured.

<details>
<summary><strong>Phase 1: Evaluation harness and BM25 from scratch</strong>: matches Lucene within 0.0013 nDCG@10</summary>

#### How it works

```
BEIR files ──► Analyzer ──► Inverted index ──► BM25 scorer ──► top k ──► metrics per query ──► paired tests
pinned,        tokenise,     term → (doc, tf)    weights         ties go    nDCG@10, MRR@10,      bootstrap interval,
SHA-256        lowercase,    in flat arrays      precomputed     to the     R@100, R@1000         randomization p
checked        33 stopwords, (CSR layout)        per posting     earlier
               Porter stem                                       document
```

- **Analyzer** (`text.py`): copies the pipeline Anserini uses, so the comparison
  above tests BM25 rather than two different tokenizers.
- **Inverted index** (`bm25.py`): every term's postings sit end to end in two
  arrays with an offsets array, built by sorting (term, document, frequency)
  triples. A query touches only its own terms' postings.
- **BM25** (`bm25.py`): everything except the query term count depends only on
  the document and the term, so it is computed once per posting at build time.
  A query is then a few vectorised additions. Changing k1 or b recomputes
  weights without re-indexing.
- **Metrics** (`metrics.py`): trec_eval's definitions, one value per query.
  Queries a system returns nothing for count as zero instead of disappearing.
- **Statistics** (`stats.py`): a paired bootstrap interval and a paired
  randomization test, both resampling queries.

#### Results

BM25 (k1 = 0.9, b = 0.4) on the test queries of three [BEIR](https://arxiv.org/abs/2104.08663)
datasets, against [Anserini](https://github.com/castorini/anserini)'s published
BM25 "flat" baseline, which runs on Lucene.

| Dataset | Documents | Test queries | nDCG@10, ours | nDCG@10, Anserini | R@100, ours | R@100, Anserini |
| --- | --- | --- | --- | --- | --- | --- |
| SciFact | 5,183 | 300 | 0.6776 | 0.6789 | 0.9253 | 0.9253 |
| NFCorpus | 3,633 | 323 | 0.3205 | 0.3218 | 0.2456 | 0.2457 |
| FiQA-2018 | 57,600 | 648 | 0.2354 | 0.2361 | 0.5418 | 0.5395 |

1. **The from-scratch BM25 matches Lucene to within 0.0013 nDCG@10.** Most of the
   gap is one storage detail: Lucene keeps each document's length in a single
   byte, so long documents are scored with a rounded length. Emulating that
   reproduces SciFact exactly (0.6789) and leaves gaps of 0.0004 and 0.0001 on
   the others. The rest is tokenisation: our regular-expression tokenizer
   produces 0.01% to 0.07% fewer terms than Lucene's.
2. **Stemming matters and stopword removal doesn't.** On development queries,
   turning off Porter stemming costs 0.020 to 0.030 nDCG@10 on every dataset,
   with 95% intervals excluding zero. Keeping stopwords changes nothing
   measurable, because BM25's idf already gives common words almost no weight.
3. **Tuning k1 and b helps on two of three datasets.** Chosen on development
   queries and checked once on test: +0.0054 on NFCorpus (p = 0.003), +0.0145 on
   FiQA (p = 0.003), and +0.0053 on SciFact, within noise (interval −0.0034 to +0.0140).
4. **It is fast enough to stay out of the way.** Median query latency is about
   1 ms on FiQA's 57,600 documents, single-threaded, including tokenisation.

Full tables: [reports/phase1/bm25.md](reports/phase1/bm25.md) and
[reports/phase1/tuning.md](reports/phase1/tuning.md). Write-up:
[docs/design/01-eval-bm25.md](docs/design/01-eval-bm25.md).

</details>
<details>
<summary><strong>Phase 2: Dense retrieval, an embedding cache, exact and HNSW search</strong>: reproduces the model's published scores within 0.0001</summary>

#### How it works

```
document ──► Chunker ──────────► Embedder ─────────────► Cache ──────────────► Exact or HNSW search ──► best chunk per document
             whole if it fits    tokenise, BERT encoder,  key = SHA-256 of      dot products of unit     a document scores as
             in 510 tokens,      [CLS] vector, unit       (model, revision,     vectors; HNSW walks a    its best chunk
             else windows at     length; queries get      pooling, text);       neighbour graph
             sentence breaks     an instruction prefix    shards on disk
```

- **Embedder** (`embed.py`): tokenisation, the encoder, [CLS] pooling and
  normalisation are each a visible line, not a library call. Batches are sorted
  by length, which made embedding three times faster by cutting padding.
- **Cache** (`cache.py`): content-addressed, so the same text under the same
  model is never embedded twice, whichever command asks. Shards are written to
  a temporary file and renamed, so a killed run leaves complete shards only.
- **Chunker** (`chunking.py`): documents that fit stay whole; longer ones split
  at sentence boundaries with a hard cap of 510 tokens and a 64-token overlap.
- **Search** (`dense.py`): exact search written in NumPy and checked against
  FAISS's exact index; HNSW from FAISS. Ties go to the earlier document, as in BM25.

#### Results

[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (33M parameters,
384 dimensions), pinned to one commit of its weights, on the same test queries.
BM25 here uses the k1 and b each dataset got from Phase 1's tuning.

| Dataset | nDCG@10, BM25 | nDCG@10, dense | nDCG@10, published | Dense minus BM25 (95% interval) | R@100, BM25 | R@100, dense |
| --- | --- | --- | --- | --- | --- | --- |
| SciFact | 0.6830 | 0.7127 | 0.7127 | +0.030 (−0.001 to +0.061), p = 0.06 | 0.9282 | 0.9417 |
| NFCorpus | 0.3259 | 0.3438 | 0.3431 | +0.018 (−0.003 to +0.038), p = 0.08 | 0.2461 | 0.3111 |
| FiQA-2018 | 0.2499 | 0.4035 | 0.4034 | +0.154 (+0.130 to +0.177), p < 0.001 | 0.5489 | 0.6963 |

1. **Our embedding pipeline reproduces the model's published numbers.** nDCG@10
   is within 0.0001 of the model card on SciFact and FiQA and 0.0007 on NFCorpus,
   so tokenisation, pooling and normalisation are right before anything is compared.
2. **Dense beats tuned BM25 clearly on one dataset of three.** On FiQA's forum
   questions, where wording rarely matches the answer's, it gains 0.154 nDCG@10.
   On SciFact and NFCorpus the gain is 0.018 to 0.030 and the intervals include
   zero. Recall@100 improves significantly on NFCorpus (+0.065) and FiQA (+0.147),
   which matters for Phase 4, where a reranker only sees the first stage's top 100.
3. **Exact search is fast enough far beyond our data.** Searching 57,638 vectors
   exactly takes 3.8 ms at the 95th percentile on one thread. Measured up to
   400,000 vectors (21 ms), it would cross the 50 ms budget at about 950,000.
4. **HNSW is about 18 times faster, for a small, measurable loss.** At
   ef_search = 40 it returns 95.6% of the exact top 10 in 0.21 ms (p95), costing
   0.008 nDCG@10; at ef_search = 640 it matches exact search's nDCG@10.
5. **Chunking long documents didn't help here**, on development queries of all
   three datasets (differences of −0.0015 to +0.0027, every interval spanning
   zero), because 91–96% of these documents fit the model's 512 tokens whole.
   Whole documents stay the default; the chunker is kept for longer text.
6. **The cache makes embedding a one-time cost.** Cold, the model embeds about
   4,200 tokens per second on four CPU cores, so FiQA takes 38 minutes. A cached
   vector comes back about 26,000 times faster, and switching to chunks reuses
   83–91% of the vectors a document run already computed.

Full tables: [reports/phase2/dense.md](reports/phase2/dense.md),
[reports/phase2/ann.md](reports/phase2/ann.md) and
[reports/phase2/cache.md](reports/phase2/cache.md). Write-up:
[docs/design/02-dense.md](docs/design/02-dense.md).

</details>
<details>
<summary><strong>Phase 3: Hybrid retrieval</strong>: beats both retrievers on all three datasets</summary>

#### How it works

```
query ─┬─ BM25 scores, every document ─── top 100 ─┐
       │                                          ├─ union ─► candidates with both scores ─► normalise ─► 0.05·BM25 + 0.95·dense ─► top k
       └─ dense scores, every document ── top 100 ─┘
```

- **Candidates** (`hybrid.py`): both searches are exact, so every candidate's
  BM25 and dense scores are both known, even for a document only one retriever
  returned. No missing score has to be guessed.
- **Fusion** (`fusion.py`): reciprocal rank fusion, Σ w / (k + rank), and convex
  combination of normalised scores. Theoretical min-max divides by the distance
  from each score's floor (0 for BM25, −1 for cosine).
- **Choosing the setting** (`evaluate_hybrid.py`): candidates are collected once
  per query, then all 206 settings are scored on development queries as array
  operations. Test queries are evaluated once, after the choice.
- **Checking it travels** (`evaluate_transfer.py`): the chosen setting is named
  once, as `hybrid.SHIPPED`, and a test fails if it disagrees with the choice in
  the committed report. It runs unchanged on a dataset held out from every choice.

#### Results

BM25 (tuned per dataset in Phase 1) and dense retrieval (Phase 2) fused into one
ranking. 206 fusion settings were scored on development queries; one setting
for all datasets was chosen there and tested once: **convex combination of
theoretical min-max-normalised scores, dense weight 0.95, top 100 from each
retriever**.

| Dataset | nDCG@10, BM25 | Dense | RRF, k=60 | Hybrid | Hybrid minus dense (95% interval) | Oracle |
| --- | --- | --- | --- | --- | --- | --- |
| SciFact | 0.6830 | 0.7127 | 0.7319 | 0.7414 | +0.029 (+0.010 to +0.048), Holm p = 0.006 | 0.7751 |
| NFCorpus | 0.3259 | 0.3438 | 0.3643 | 0.3716 | +0.028 (+0.016 to +0.041), Holm p < 0.001 | 0.3909 |
| FiQA-2018 | 0.2499 | 0.4035 | 0.3696 | 0.4184 | +0.015 (+0.004 to +0.026), Holm p = 0.009 | 0.4365 |

The oracle picks, per query, whichever single retriever did better.

1. **The hybrid beats both retrievers on all three datasets.** All six
   comparisons against a single retriever hold after Holm's correction for
   multiple tests. It closes 45–59% of the gap between dense and the oracle.
2. **On a fourth dataset nobody tuned on, it matches the better retriever.**
   ArguAna was held out from every choice. There the shipped setting scored
   0.6063 against dense's 0.6061 (+0.0002, interval −0.005 to +0.006) and beat
   untuned BM25 by 0.20. Across four datasets the hybrid was never worse than
   the better single retriever, and better on three.
3. **How you fuse matters more than whether you fuse.** Adding raw scores
   reproduces BM25 (0.6844 against 0.6830 on SciFact), because BM25 scores run
   into the tens while cosines sit near 0.5 to 0.8. Textbook reciprocal rank
   fusion falls below dense alone on FiQA and on ArguAna, by giving equal votes
   to a much weaker retriever.
4. **The settings agree on how much say dense gets.** Each dataset's best
   setting used a different normalisation and weight. Measured where it
   matters, among pairs in the fused top 20 that BM25 and dense order
   differently, every winner sides with dense in 54–60% of the disputes.
5. **One setting for every dataset is enough.** Tuning per dataset was identical
   on FiQA, +0.002 (within noise) on NFCorpus and −0.008 on SciFact, so a new
   user's data, which has no judgements, loses nothing measurable here.
6. **The hybrid's worst losses come from both directions.** Of 30 read by hand:
   11 are exact terms only BM25 sees (gene names, study names, verbatim claims),
   7 are paraphrases only dense bridges, 7 are near-ties, and 5 are unjudged or
   doubtfully judged documents. No single weight fixes both of the first two;
   a reranker that reads query and document together might (Phase 4).
7. **It costs about a millisecond.** On FiQA's 57,638 documents, fusion adds
   about 1 ms; both retrievers plus fusion take 3 to 5 ms at the 95th
   percentile across three runs, excluding query embedding.

Full tables: [reports/phase3/hybrid.md](reports/phase3/hybrid.md); the held-out
dataset: [reports/phase3/transfer_arguana.md](reports/phase3/transfer_arguana.md); the worst
losses with their documents: [SciFact](reports/phase3/losers_scifact.md),
[NFCorpus](reports/phase3/losers_nfcorpus.md), [FiQA](reports/phase3/losers_fiqa.md).
Write-up: [docs/design/03-hybrid.md](docs/design/03-hybrid.md).

</details>
<details>
<summary><strong>Phase 4: Reranking under a latency budget</strong>: inside 250 ms p95 it doesn't measurably help, and that's reported</summary>

#### How it works

```
query ─► embed ─► hybrid (Phase 3) ─► top 10, fused order ─► cross-encoder, in batches ─► 0.3·reranker + 0.7·fused ─► top k
         10 ms    1 to 3 ms                                  [CLS] query [SEP] doc [SEP]   each min-max normalised
                                                             about 22 ms per pair at 256 tokens
                                                             before each batch: will it fit the time left?
```

- **Cross-encoder** (`rerank.py`): one forward pass per (query, document) pair,
  the pair cut to a token budget, one logit out. Pinned to a commit of its
  weights, like the embedding model. Scores are cached under (model, revision,
  length, query, document), with each text's length hashed before it so no two
  pairs can share a key.
- **Blending** (`rerank.py`): the reranker's score and the fused score, each
  min-max normalised over the candidates, mixed by a weight. Weight 0 is the
  hybrid unchanged; ties keep the fused order.
- **Time budget** (`rerank.py`): candidates are scored in batches in fused
  order; before each batch, a cost model (milliseconds per token, fitted at
  start-up on the serving machine) predicts whether it fits in the time left.
  If not, only the candidates already scored are reordered, and the result
  says how many.
- **Measuring cost** (`bench_rerank.py`): every setting timed end to end on the
  serving machine, written to `reports/phase4/latency.json`; the evaluation
  reads it, so the choice can only pick what this machine can afford.
- **Choosing and testing** (`evaluate_rerank.py`): 132 settings on development
  queries, the best that fits the budget shipped as `rerank.SHIPPED`; test
  queries scored once, against the ceiling a perfect reranker of the same
  candidates would reach.

#### Results

A cross-encoder rereads the hybrid's best candidates, reading query and
document together. The small reranker, ms-marco-MiniLM-L6-v2 (23M parameters),
was tried at 132 settings: 10 to 50 candidates, 128 to 512 tokens per pair, and
its weight against the fused score. One was chosen on development queries
among those whose measured 95th-percentile latency fits Phase 0's budget of
250 ms for the whole search on a 4-CPU machine: **the top 10, 256 tokens,
reranker weight 0.3**.

![quality and latency against candidates reread](reports/phase4/rerank.svg)

| Dataset | nDCG@10, hybrid | Reranked | Reranked minus hybrid (95% interval) | Larger reranker | Ceiling, top 10 |
| --- | --- | --- | --- | --- | --- |
| SciFact | 0.7414 | 0.7450 | +0.004 (−0.006 to +0.013), Holm p = 0.48 | 0.7610 | 0.8742 |
| NFCorpus | 0.3716 | 0.3735 | +0.002 (−0.001 to +0.005), Holm p = 0.48 | 0.3760 | 0.4266 |
| FiQA-2018 | 0.4184 | 0.4211 | +0.003 (−0.001 to +0.007), Holm p = 0.48 | 0.4391 | 0.5308 |

The ceiling is a perfect reranker of the same ten candidates: every judged
document among them moved to the top, in grade order.

1. **Within the budget, reranking doesn't measurably help.** Gains of 0.002 to
   0.004, every interval including zero. Phase 0's claim that reranking would
   beat the hybrid is not met at a cost this machine can afford, and this
   README said it would report that.
2. **The budget is what binds.** Every (query, document) pair is a full forward
   pass at query time: about 10 ms at 128 tokens on four cores, twice that at
   256. Phase 0's plan, the top 50 at full length, takes 2.8 seconds here, 11
   times the budget. Three of the twelve candidate-and-length settings fit.
3. **A better reranker does help, at eleven times the cost.**
   gte-reranker-modernbert-base (150M) at the same setting adds 0.020 on SciFact
   and 0.021 on FiQA (interval +0.010 to +0.031), and 0.005 on NFCorpus. Its p95
   is 2.5 seconds.
4. **Alone, the small reranker is worse than the hybrid**: −0.031 on SciFact,
   −0.022 on FiQA, −0.069 on ArguAna, which was held out from every choice.
   Blending its score with the fused one bounds the damage: on ArguAna the
   shipped setting is +0.004, as elsewhere.
5. **The room is in the reranker's judgement, not in retrieval.** The hybrid's
   top 10 already holds relevant documents ranked too low: a perfect reranker
   of them would reach 0.874 on SciFact. Rereading more raises that ceiling
   (0.954 at 50 candidates), but the small reranker's score stays flat on the
   hybrid's line. Recall@N is not that ceiling; it isn't on nDCG's scale.
6. **The budget holds live.** Every test query through the shipped setting with
   the budget on: p95 235 to 249 ms, served quality equal to the offline
   evaluation. 41 of 1,271 queries (3%) ran over, by up to 92 ms: with one batch
   of ten, a batch that starts slow can't be stopped.
7. **Two runtimes fought over four cores.** After the dense search's matrix
   product, NumPy's BLAS threads keep spinning, and the reranker took 173 ms
   instead of 101 until NumPy was pinned to one thread.

Full tables: [reports/phase4/rerank.md](reports/phase4/rerank.md); the live
budget check: [reports/phase4/budget.md](reports/phase4/budget.md); latency of
every setting: [reports/phase4/latency.json](reports/phase4/latency.json); the
held-out dataset: [reports/phase4/transfer_arguana.md](reports/phase4/transfer_arguana.md);
the worst losses: [SciFact](reports/phase4/losers_scifact.md),
[NFCorpus](reports/phase4/losers_nfcorpus.md), [FiQA](reports/phase4/losers_fiqa.md).
Write-up: [docs/design/04-rerank.md](docs/design/04-rerank.md).

</details>
<details>
<summary><strong>Phase 5: A crash-safe store</strong>: killed 1,120 times; nothing lost, nothing resurrected</summary>

#### How it works

```
put:     chunk + embed (no lock) ─ BEGIN ─ document, chunks, postings, embeddings, outbox("index") ─ COMMIT
forget:  BEGIN ─ postings, embeddings (by reference count), chunks, document out; outbox("unindex") ─ COMMIT
worker:  outbox rows after the index's last one ─ apply in memory ─ save the file atomically ─ prune those rows
search:  BM25 over postings ─┐
         cosine over index ──┼─ skip chunks SQLite no longer has ─ union ─ fuse (Phase 3) ─ top k
open:    lock ─ load index file ─ check its history ─ replay the outbox after it ─ save ─ prune
         (missing, damaged, foreign, another history, needs pruned rows: rebuild from SQLite)
erase:   forget ─ index catches up and is saved ─ outbox pruned ─ WAL folded in and truncated (checked)
```

- **Store** (`store.py`): one SQLite file, the only source of truth. WAL mode,
  `synchronous=FULL` with `fullfsync`, foreign keys, `secure_delete`. One
  document per transaction; the same text again changes nothing; a new text
  replaces the old atomically. Embeddings are content-addressed with reference
  counts. Chunk and outbox ids are never reused; every outbox row carries a
  random nonce, and rows the saved index includes are pruned.
- **Keyword index** (`store.py`): our own postings table with document
  frequencies and collection statistics kept in the same transaction, scored
  with Phase 1's formula in Phase 1's order of operations.
- **Vector index** (`vector_store.py`): exact search in memory, rows in chunk-id
  order, saved by write-then-rename with a checksum. The file records the last
  outbox row it includes, by id and nonce; recovery checks that it belongs to
  this database's history and replays the rest. Replay is idempotent and
  ordered, and refuses to cross a gap.
- **Erasure** (`engine.py`): `forget(erase=True)` removes every copy this store
  controls before returning: the vector from the index file, the outbox row,
  and old pages from the write-ahead log. One engine per store, enforced by a
  lock.
- **Search** (`engine.py`): Phase 3's candidates and fusion over chunk ids. A
  vector hit whose chunk is gone is skipped before it can take a candidate's
  place; a chunk newer than the index gets its cosine from SQLite.
- **Crash tests** (`crashpoints.py`, `crash.py`): a child process works through
  a seeded sequence of puts, repeats, forgets and checkpoints, acknowledging
  each; the parent kills it, recovers, and recounts everything. Named crash
  points let a test die exactly between writing and committing, between
  writing and renaming the index file, inside recovery, and so on.

#### Results

Documents, chunks, the keyword index and embeddings now live in one SQLite
file, written one transaction per document. The vector index is derived from
it through a transactional outbox, and a search never returns a chunk SQLite no
longer has, even when the index hasn't caught up.

**The gate: a writer killed 1,000 times at random, and 120 times at the twelve
most dangerous points in the code. Problems found after recovery: 0.** (Re-run
after the code review's fixes; the first run, before them, was also clean.)

| Kills | Last named point the process passed before dying | Problems after recovery |
| --- | --- | --- |
| 1,000 at random moments, 216,043 operations acknowledged in between | inside or just after a put: 504; a forget: 119; an erase between saving the index and truncating the log: 105; the vector index's apply, save and prune: 141; recovery: 73; start-up: 58 | 0 |
| 120 aimed, 10 at each of 12 points | between writing and committing, just after committing (puts, forgets and outbox prunes); after applying outbox rows; between writing the index file and renaming it; after renaming; after saving; inside recovery | 0 |

| Dataset | Test queries | Same candidates, scores and ranks as Phase 3 | nDCG@10, store | Phase 3 | Search p50 / p95, store | In memory |
| --- | --- | --- | --- | --- | --- | --- |
| SciFact | 300 | 300 | 0.741351 | 0.741351 | 2.5 / 4.9 ms | 0.3 / 0.4 ms |
| NFCorpus | 323 | 323 | 0.371551 | 0.371551 | 0.5 / 1.7 ms | 0.2 / 0.2 ms |
| FiQA-2018 | 648 | 648 | 0.418359 | 0.418359 | 23.7 / 55.3 ms | 2.7 / 3.4 ms |

1. **Nothing lost, nothing resurrected.** After every kill the store is
   reopened and everything derived is recounted: the documents must be the
   acknowledged state (plus, at most, the one operation in flight), no
   forgotten text may be in a table, either index or a search result, and
   postings, frequencies, reference counts and the vector index must equal a
   recount from the chunk text, and the index file on disk must equal the
   recovered index. The checker is itself tested: four kinds of deliberate
   damage, each caught.
2. **Rankings match Phase 3 to the last bit**, not approximately: every
   candidate's BM25 and cosine score is identical on 1,271 test queries. That
   took computing BM25 in Phase 1's exact order of floating-point additions,
   and loading documents in corpus order so ties break the same way.
3. **FTS5 was measured and rejected.** Phase 0 planned SQLite's FTS5 for keyword
   search. Its top 10 equals our BM25's for 16 of 300 SciFact queries and 1 of
   648 FiQA queries: fixed k1 and b, another idf, another tokenizer. Its
   quality isn't worse; it just can't reproduce Phase 3. The store keeps its
   own postings table instead.
4. **The price is search speed.** On FiQA the store is nine times slower than
   the in-memory searcher, because it reads every posting of every query term
   as a row. Its 55 ms at p95 no longer leaves room for Phase 4's reranking
   inside the 250 ms budget on FiQA.
5. **Durability costs 1.7 ms a commit; the slow tail is the checkpoint.**
   `synchronous=FULL` takes a one-document put from 0.5–0.7 ms to 2.1–2.5 ms
   at the median. The p95 of about 20 ms, in every mode, is SQLite's automatic
   WAL checkpoint running inside whichever commit fills the log; with it off,
   p95 is under 5 ms.
6. **Deleted means deleted.** `secure_delete` overwrites a forgotten chunk's
   bytes, and `forget(checkpoint=True)` empties the write-ahead log; a test
   searches both files for the bytes and finds nothing (and finds them with
   `secure_delete` off).

Full tables: [reports/phase5/store.md](reports/phase5/store.md); crash tests:
[reports/phase5/crash.md](reports/phase5/crash.md); FTS5:
[reports/phase5/fts5.md](reports/phase5/fts5.md).
Write-up: [docs/design/05-storage.md](docs/design/05-storage.md).

</details>
<details>
<summary><strong>Phase 6: Agent memory that stays correct as facts change</strong>: 58 of 58 on the temporal suite; 57 of 58 with Claude extracting</summary>

#### How it works

```
remember:  BEGIN ─ chat document (searchable now), turn, extraction_queue row ─ COMMIT
extract:   due turns ─ model, no transaction open ─ BEGIN ─ assertions, derive affected slots, dequeue ─ COMMIT
           (failure: back off 60 s × 2^n, give up after 5 attempts, the turn still searchable)
forget:    BEGIN ─ the turn's assertions out, derive again, turn and its document out ─ COMMIT
read:      belief rows where recorded_from ≤ known_at < recorded_to and valid_from ≤ as_of < valid_to
recall:    memories that hold then ─ hybrid search restricted to their chunks ─ top k
```

- **Timeline** (`timeline.py`): from one slot's assertions, its periods and
  every belief about them. Five rules: a correction voids what it names; place
  by valid time; same instant, later heard wins; equal neighbours merge; a
  period ends where the next starts.
- **Extraction** (`extract.py`): a fact is a sentence, plus a slot from a fixed
  list of 20 and a value when it is a changing attribute. Claude through the
  Messages API, standard library only: retries with jitter on 429 and 5xx
  (honouring `Retry-After` up to a minute), a hard call budget, a parser that repairs
  or drops one bad fact instead of failing the turn, a turn given up at once
  when its reply can't fit, and a stop with the API's own message when a
  request is rejected.
- **Memory** (`memory.py`): one memory per (owner, slot, value), a document in
  the store. Extraction runs through its own queue, the outbox pattern again.
  `verify()` derives everything again and compares.
- **Measurements** (`temporal.py`, `longmemeval.py`, `evaluate_memory.py`): the
  suite; LongMemEval_S at a pinned commit, each question searched over its own
  history with Phase 1 to 3's searchers.

#### Results

Chat turns go into the store as searchable documents and are queued for fact
extraction. A fact that fills a slot ("lives in Atlanta": `home_city`)
supersedes the slot's old value without deleting it; a fact said twice is one
memory with two pieces of evidence. Every memory is derived from an immutable
log of what was said and when it was heard, so the memory can answer for any
moment, as known at any moment, and forgetting a turn is exact.

**The gate: our temporal suite, 17 scripted conversations with 58 checks of
what is true now, what was true then, and what we believed then. Passed: 58 of
58, and every memory equals a fresh derivation at the end of each.**

| Check | Result |
| --- | --- |
| Temporal suite (written facts, no model) | 58 of 58 checks, 17 scenarios; 0 memories differ from a fresh derivation |
| The suite with each timeline rule broken | Every rule's absence fails at least one scenario |
| Process killed inside remember, extract, forget and erase | 15 points, store consistent and the final answers exact after each |
| LongMemEval_S, BM25 over chat turns, 470 questions | A right session in the top 5 for 0.953, all right sessions in the top 10 for 0.909 |
| LongMemEval_S, 60-question sample, BM25 / dense / hybrid | A right session in the top 5: 0.933 / 1.000 / 1.000; a right turn in the top 10: 0.800 / 0.917 / 0.967. Hybrid finds a right turn for 10 more questions than BM25 and none fewer (sign test p = 0.002); against dense, no difference this sample can see |
| The suite with claude-haiku-5-5 extracting the facts | 57 of 58 checks; the miss is "named" for "called". 95.2% of written facts found, 93.0% of extracted facts were written; 43 calls |

1. **Nothing is edited, everything is derived.** Extraction writes assertions:
   slot, value, when it became true, when we heard it. Memories and their
   validity are a pure function of those, recomputed in the same transaction.
   That makes late news ("I moved back in February", said in April), "what did
   we believe in March" and forgetting all the same operation: derive again.
2. **Two clocks.** Valid time (when it was true) and record time (when we
   knew). "Where did they live on 15 February?" has one answer today and
   another as we'd have answered on 1 March, and both are kept.
3. **A superseded fact can't be recalled.** `recall` searches only the
   memories that hold at the time asked, inside both retrievers, so Boston
   can't come back after the move however well it matches.
4. **The real extractor found a bug the written facts hid.** The suite's
   correction used an exact timestamp no model can produce. Given only a day,
   "sorry, I meant Atlanta" started at midnight, before the wrong value, and
   left it current. Corrections now name the value they correct, and a
   date-only fact on the turn's own day starts at the turn. With Claude
   extracting, both corrections in the suite were marked as corrections, and
   an update that only sounds like one ("Acme fell through, it's Initech")
   wasn't.
5. **Finding the session is mostly solved at this size; preferences aren't.**
   BM25 finds a right session in the top five for every knowledge-update
   question and 63% of preference questions. Supersession improves the
   answer, not this retrieval number, and measuring the answer needs about
   90,000 extraction calls and a judge: not done.

Suite: [reports/phase6/temporal.md](reports/phase6/temporal.md); LongMemEval:
[reports/phase6/longmemeval-bm25-all.md](reports/phase6/longmemeval-bm25-all.md),
[the sample](reports/phase6/longmemeval-bm25-dense-hybrid-sample10.md) and
[question by question](reports/phase6/longmemeval-bm25-dense-hybrid-sample10-paired.md);
extraction: [reports/phase6/extraction.md](reports/phase6/extraction.md).
Write-up: [docs/design/06-memory.md](docs/design/06-memory.md).

</details>
<details>
<summary><strong>Phase 7: A service you can trust</strong>: full search p95 160 ms at 100,000 chunks on an Apple M2, both latency targets met; forget proven down to the bytes</summary>

#### How it works

```
request ─ admission: 4 running, 32 waiting, the next refused at once (503, Retry-After) ─ deadline 10 s
search    embed the query (models thread) ─ refresh, filters, BM25, cosine, fuse, fetch (engine thread)
          ─ rerank the top 10 in batches of 5 while the 250 ms budget allows (models thread) ─ explain each result
remember  chunk, cached vectors (engine) ─ embed what's new (models) ─ commit (engine)
forget    delete (engine) ─ save the vector index without it ─ fold in and truncate the log ─ answer
maintain  every 5 s on the engine thread: catch the vector index up, save it; finish an erase a backup blocked
```

- **Two threads** (`service.py`): every SQLite call on the engine thread (the connection belongs to
  it, and the store has one writer), every model call on the models thread, so a 20 ms embedding never
  holds up a 2 ms read. HTTP (`api.py`) and MCP (`mcp_tools.py`) are thin layers over the same
  `Service`, so both get the same validation, back-pressure, degraded modes and traces.
- **Degraded, and saying so** (`pipeline.py`): the query can't be embedded, keyword only; keyword
  search fails, vectors only; the reranker runs out of time or fails, the fused order (or its top 5
  reranked). A disk error stops the search: 503 with the request id, never a half-true answer.
- **Back-pressure and deadlines**: past 4 running and 32 waiting a request is refused at once. Work a
  deadline abandoned still finishes on its thread, so every write is idempotent and a retry finds it done.
- **Ready means ready**: 503 with Retry-After until the store is recovered, the models are loaded and
  warm, and the reranker's cost model is fitted on this machine.
- **Forget means forgotten** (`tests/test_deletion.py`): a planted marker is looked for in the API,
  every table, both indexes, the embedding cache, the bytes of every file (right after the forget and
  after shutdown) and every log record. Checked against eight broken versions of deletion.
- **Backups while serving** (`backup.py`): one read snapshot through a second connection, so writes
  continue; restore refuses a running store and a damaged backup; a drill restores, opens and checks.
- **A new embedding model without downtime** (`migrate.py`): backfill while search uses the old one,
  a candidate index from one snapshot, compare, switch in one step on the engine thread, roll back,
  retire the old vectors.
- **Keyword postings in memory** (`postings.py`): a derived copy of SQLite's postings, changed only
  after a write's COMMIT, so never ahead of the database; scores equal to the last bit.
- **Nothing leaves the machine by default**: 127.0.0.1 only, models loaded offline, extraction off. A
  test blocks every socket and runs a whole session.

#### Results

Measured at 100,000 chat turns on the MacBook Phase 0 names, Apple M2 (8 CPUs, 16 GB), and on the
build machine, 2 CPUs (Intel(R) Xeon(R) Processor @ 2.10GHz), no GPU. Every number is from [BENCH.md](BENCH.md), which the
load test writes.

| Search, p95 over HTTP at one client | Apple M2 | 2 CPUs | Target |
| --- | --- | --- | --- |
| Full pipeline (embed, both retrievers, fusion, reranker within 250 ms) | 160 ms, all 10 candidates reranked | 186 ms, 1.4 of 10 candidates reranked | 250 ms: met on both |
| Without the reranker | 22.8 ms | 58.3 ms | 50 ms: met on the M2, missed on 2 CPUs |

| Stage, in-process p95, milliseconds | Apple M2 | 2 CPUs |
| --- | --- | --- |
| Embed the query | 15.7 | 36.0 |
| Keyword (BM25 over 100,000 turns, the owner check) | 4.3 | 8.8 |
| Vector (exact cosine over 100,000) | 4.4 | 17.0 |
| Fuse | 0.2 | 0.5 |
| Fetch the texts | 1.8 | 0.3 |

On the M2:

- **Keyword search**: 197 ms p95 reading postings from SQLite,
  2.1 ms from the in-memory copy, identical scores.
- **Under load**: without the reranker, 46.7 to 52.9 searches a second whether 1 client asks or 64, so more
  clients only wait longer. The full pipeline sheds reranking as the queue fills: no answer degraded at
  one client, 78 of 185 at two, all 1,049 at sixteen. At 64 clients the bounded queue keeps the median at
  0.7 s and refuses 560 requests; unbounded, the median is
  1.2 s. Little's law predicts both.
- **Writes**: remember 24.2 ms, forget 18.1 ms, forget with erase
  226 ms (medians).
- **Backup and restore drill**: 37.6 s to back up 689 MB while serving,
  15.9 s to restore, 11.6 s to reopen; passed.
- **Deletion**: the marker-string test passes, and fails on eight broken versions of deletion.

Full tables: [BENCH.md](BENCH.md). Write-up: [docs/design/07-service.md](docs/design/07-service.md).
</details>
<details>
<summary><strong>Phase 8: Deployed</strong>: a Docker image smoke-tested in CI, API keys bound to owners on HTTP and MCP, running on Fly.io</summary>

#### How it works

```
request ─ Authorization: Bearer <key> ─ SHA-256, compared with every stored hash ─ 401 if none matches
        ─ /v1/admin/* needs an admin key (403) ─ the caller goes into a context variable
        ─ service: require_owner(owner) before any work (403), for HTTP routes and MCP tools alike
image   ─ uv sync --locked (CPU torch) ─ weights baked in, loaded offline ─ user memret ─ store on /data
deploy  ─ Fly.io: one 1 GB machine in sin, a volume, stopped when idle, started by the next request
```

- **Keys bound to owners** (`auth.py`): shown once, kept as SHA-256 in `MEMRET_KEYS`, compared with
  `hmac.compare_digest` across every entry. A key lists the owners it may use; admin keys add backups
  and migrations. The log names the key, never shows it.
- **One check for both front doors**: HTTP authenticates and passes the caller on; the service checks
  the owner, so MCP tools are covered by the same line of code. Tests fail when the service skips the
  check, when the caller isn't passed on, and when admin routes are open.
- **Safe by default**: no keys, no network. `serve --host 0.0.0.0` without `MEMRET_KEYS` exits, and
  the image's command binds 0.0.0.0, so it can't run open by accident (CI checks it refuses).
- **The image** (`Dockerfile`): two stages from `uv.lock`, CPU-only torch, the pinned weights baked in
  so a cold start never calls the Hugging Face hub; only the six files transformers loads, 214 MB
  instead of over 2 GB.
- **The acceptance test** (`smoke.py`): checks a running deploy from outside (401, 403, remember, find,
  forget, find nothing) and times startup and searches. CI runs it against the image on every pull request.

#### Results

Every smoke check passes on the image here and on Fly.io, from the MacBook in Bengaluru to a machine
in Singapore ([fly-sin.json](reports/phase8/fly-sin.json), [fly-sin-cold.json](reports/phase8/fly-sin-cold.json)):

| `memret.smoke` | Build machine (2 CPUs) | Fly.io, warm | Fly.io, after it stopped |
| --- | --- | --- | --- |
| Ready | 7.57 s | 0.4 s | 33.6 s (one held request, then 200) |
| Search p50 at the server | 40.1 ms | 44.1 ms | 43.2 ms |
| Search p50 at the client | 45.1 ms | 95.8 ms | 99.0 ms |

- **Auto-stop works**: idle, the machine stopped by itself and cost only its disk until the next request.
- **The cold start is the price**: 33.6 s for the first request after idle, held by Fly's proxy until
  the models were loaded. A client needs a timeout above that, or the machine stays on.
- **The trip to Singapore** costs about 50 ms a request from India; Mumbai isn't offered to new
  Fly organizations.
- These time the service and the network, not search over a real memory: the smoke test's store holds
  one turn, so the reranker has nothing to read. BENCH.md measures search, at 100,000 chunks.

Write-up: [docs/design/08-production.md](docs/design/08-production.md).
</details>

## Reproduce

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dense                         # Phase 1 alone needs only `uv sync`
uv run pytest -q                              # 460 tests, about a minute, no network
ANTHROPIC_API_KEY=... uv run python examples/quickstart.py   # the example above: two model calls
uv run python -m memret.evaluate --dataset all   # Phase 1: downloads 26 MB once; about 15 s after that
uv run python -m memret.tune --dataset all       # Phase 1: k1/b grid and analyzer ablation; about 45 s

uv run python -m memret.evaluate_dense --dataset all --mode both   # Phase 2: embeds once (see below), then a few minutes
uv run python -m memret.evaluate_dense --dataset all --choose-chunking
uv run python -m memret.ann --dataset fiqa       # recall-versus-latency curve and scaling; about 4 min
uv run python -m memret.bench_embed              # embedding throughput and cache hit rates; about 2 min

uv run python -m memret.evaluate_hybrid --dataset all   # Phase 3: needs Phase 1's tuning reports and Phase 2's vectors; under a minute
uv run python -m memret.evaluate_transfer --dataset arguana   # Phase 3, held out: embeds ArguAna on the first run, about 10 minutes

uv run python -m memret.bench_rerank --dataset all          # Phase 4: times every setting on this machine; about half an hour
uv run python -m memret.evaluate_rerank --dataset all       # scores candidates once (hours, see below), chooses, tests
uv run python -m memret.bench_rerank --check --dataset all  # every test query through the shipped setting, budget on
uv run python -m memret.evaluate_rerank --held-out arguana  # Phase 4, held out: about 10 minutes

uv run python -m memret.fts5_check --dataset all      # Phase 5: FTS5 against our BM25; under a minute
uv run python -m memret.evaluate_store                # the store against Phase 3, and its costs; a few minutes
uv run python -m memret.crash --kills 1000            # the crash gate: about 15 minutes, resumable

uv run python -m memret.evaluate_memory --part temporal      # Phase 6's gate: the temporal suite, seconds
uv run python -m memret.evaluate_memory --part longmemeval --retrievers bm25   # downloads 277 MB once; under a minute
uv run python -m memret.evaluate_memory --part longmemeval --retrievers bm25,dense,hybrid --per-type 10   # embeds; half an hour on 2 CPUs
ANTHROPIC_API_KEY=... uv run python -m memret.evaluate_memory --part extraction   # Claude on the suite, at most 200 calls

uv sync --extra dense --extra service                 # Phase 7
uv run python -m memret.serve --download-models      # the pinned weights, once; the service then runs offline
uv run python -m memret.serve --home ~/.memret        # the service: HTTP on 127.0.0.1:8000, MCP at /mcp/
uv run python -m memret.loadtest embed               # 100,000 LongMemEval turns through bge-small, once per machine
uv run python -m memret.loadtest run                 # the load test, about half an hour: reports/phase7/bench-<machine>.json
uv run python -m memret.loadtest report              # BENCH.md from every machine's JSON
```

Data is fetched from the BeIR datasets on the Hugging Face Hub at pinned
commits, and each file's SHA-256 is checked before use. The embedding model is
fetched the same way, pinned to one commit of its weights.

On macOS, torch and faiss-cpu each bundle their own OpenMP runtime, and a
process that loads both crashes as soon as FAISS starts worker threads. No
command loads both. The test suite does, so on macOS it allows the duplicate
runtime and runs single-threaded (see `tests/conftest.py`).

The first Phase 2 run embeds about 76,000 texts: documents, chunks and queries. On four CPU
cores that takes about an hour; on an Apple-silicon Mac it is faster. Vectors
go to a cache under `data/cache/`, written in shards, so an interrupted run
resumes where it stopped and every later run skips the work.

`evaluate_store` builds its stores under `runs/store/` (FiQA's is 290 MB) and
deletes them at the end. It can also run a part at a time (`--part`, see its
help) where one command may only run for a few minutes. `crash` keeps its state
in `runs/crash/state.json` and resumes where it stopped.

Phase 7's load test embeds 100,000 chat turns once (about 35 minutes on the M2, 70 on 2 CPUs, into the same
cache), then builds its store in a temporary folder, runs the service in a separate process and
deletes everything at the end. Run it with nothing else busy: the numbers are the machine's.

Phase 4's first evaluation reads about 295,000 (query, document) pairs through
the small reranker and 18,700 through the larger one: about three hours on
four CPU cores. Scores are cached the same way, so later runs take a minute.
`evaluate_rerank --score-only` fills the cache for chosen datasets, splits and
lengths, to share the work between machines. Run `bench_rerank` on the machine
that will serve queries, with nothing else busy: the setting that can be
chosen depends on its speed.

## Design decisions

The eight that shaped the most code:

| Decision | Why | Alternative considered |
| --- | --- | --- |
| Match a published baseline before improving anything | A metric bug or a tokenizer difference would silently shift every later comparison | Trust our own numbers |
| Tune on development queries only | Test queries are used once, to check the choice | Pick the best setting on test, which overstates the gain |
| Only settings whose measured p95 fits the budget can be chosen | A setting the serving machine can't afford isn't a result, it's a wish | Choose on quality, then hope it's fast enough |
| SQLite is the only source of truth; the vector index is derived through an outbox | Two stores can't commit together; with an outbox, a crash leaves only work to redo, never a disagreement | Write both and hope |
| Assertions never change; memories are derived from them | Late news, "what did we believe then" and exact forgetting all need the history, which in-place edits destroy | Phase 0's `memories` rows with `valid_to` and `superseded_by`, edited as news arrives |
| One thread for every SQLite call, one for every model call | The connection belongs to one thread and the store has one writer; inference off that thread never holds up a 2 ms read | A thread pool sharing the connection behind a lock |
| A bounded queue: past 4 running and 32 waiting, refuse at once | An unbounded queue turns a burst into minutes of latency for everyone; a fast 503 tells the client to back off | Queue everything and let clients time out |
| Filter recall to valid memories inside both retrievers | Filtering the fused list returns fewer than k, and lets a superseded fact take a valid one's place | Filter after fusion |

<details>
<summary>All 46 decisions, each with the alternative considered</summary>

| Decision | Why | Alternative considered |
| --- | --- | --- |
| Match a published baseline before improving anything | A metric bug or a tokenizer difference would silently shift every later comparison | Trust our own numbers |
| Lucene's idf, ln(1 + (N − df + 0.5) / (df + 0.5)) | Never negative, so very common terms still count slightly | Textbook idf, negative for terms in over half the documents |
| Exact document lengths by default; Lucene's one-byte lengths as an option | Exact is correct; the option exists only to explain the gap | Copy Lucene's rounding everywhere |
| Drop a result whose id equals the query id | BEIR and Anserini do it; FiQA has 55 test queries whose ids collide with unrelated document ids | Keep them, and fail to match the reference |
| Tune on development queries only | Test queries are used once, to check the choice | Pick the best setting on test, which overstates the gain |
| Report per-query values and paired tests | Differences of 0.005 nDCG are common; a mean alone can't tell signal from noise | Compare means |
| Reproduce the embedding model's published scores first | The same reason as for BM25: an error in pooling or normalisation would shift every later comparison | Trust the library defaults |
| Pin the model to a commit of its weights | A model updated upstream would silently change every vector | Load "latest" |
| Cache keyed by (model, revision, pooling, text) | A vector can never be served for a different model, and identical text is never embedded twice | Cache by document id, which breaks when text changes |
| Exact search by default | 3.8 ms p95 at 57,638 vectors, and it never misses a neighbour; HNSW only pays off near a million vectors | HNSW from the start |
| Whole documents, not chunks, by default | Chunking made no measurable difference on development queries | Always chunk |
| Compare against tuned BM25, not default BM25 | A weak baseline overstates the new method's gain | Default k1 and b |
| Fuse the union of each retriever's top list, rescoring every candidate with both | Both searches are exact, so no score is missing | Fuse each top list's own scores and impute the gaps |
| One fusion setting for every dataset | A user's data has no judgements to tune on; per-dataset tuning didn't beat it on test | Tune per collection |
| Read the ten worst losses per dataset, not only the averages | The averages say the hybrid wins; the losses say where and why it doesn't | Report means only |
| Only settings whose measured p95 fits the budget can be chosen | A setting the serving machine can't afford isn't a result, it's a wish | Choose on quality, then hope it's fast enough |
| Time every setting on the serving machine and feed the numbers into the choice | The same reranker is several times faster or slower elsewhere | Quote a benchmark from another machine |
| Blend the reranker's score with the fused score | Alone, the small reranker is worse than the hybrid on every dataset; blended, its mistakes are bounded | Reranker's order alone, the textbook setup |
| Stop between batches when the next won't fit, and reorder what was scored | Rereading fewer candidates is a smaller loss than not reranking at all | All or nothing |
| The ceiling is a perfect reranker of the same candidates | Recall@N isn't on nDCG's scale, so it can't bound it | Phase 0's plan: Recall@50 |
| SQLite is the only source of truth; the vector index is derived through an outbox | Two stores can't commit together; with an outbox, a crash leaves only work to redo, never a disagreement | Write both and hope |
| Filter vector hits through SQLite before fusion | A lagging index then can't return, or take a place for, a deleted chunk | Delete from the index synchronously |
| Our own postings table | The gate is Phase 3's exact rankings; FTS5 matched our top 10 for 1 of 648 FiQA queries | FTS5, as Phase 0 planned |
| `AUTOINCREMENT` chunk and outbox ids | A reused chunk id lets a stale vector score new text until the index catches up; a reused outbox id would never be applied | SQLite's default rowids |
| The index file records the nonce of its last outbox row, not just its id | A restored database reuses ids for different work; only the nonce tells "behind" from "another history" | Trust the id |
| Erasure as an option, not the default | It rewrites the whole index file; bulk deletes shouldn't pay that per document | Erase on every forget |
| Kill the process 1,000 times and recount everything after each | Crash bugs live in rare interleavings that unit tests don't reach | Reason about it and test the happy path |
| Assertions never change; memories are derived from them | Late news, "what did we believe then" and exact forgetting all need the history, which in-place edits destroy | Phase 0's `memories` rows with `valid_to` and `superseded_by`, edited as news arrives |
| One thread for every SQLite call, one for every model call | The connection belongs to one thread and the store has one writer; inference off that thread never holds up a 2 ms read | A thread pool sharing the connection behind a lock |
| A bounded queue: past 4 running and 32 waiting, refuse at once | An unbounded queue turns a burst into minutes of latency for everyone; a fast 503 tells the client to back off | Queue everything and let clients time out |
| Valid time and record time, both queryable | An agent must explain what it believed when it acted, not only what is true now | Valid time only |
| Slots from a fixed vocabulary | Supersession only works if the same attribute always has the same name | Let the model name slots freely |
| Always store the turn; extract facts after, through a queue | A failed or slow model loses nothing, and the turn is searchable at once | Store facts only, or extract inside the write |
| Filter recall to valid memories inside both retrievers | Filtering the fused list returns fewer than k, and lets a superseded fact take a valid one's place | Filter after fusion |
| A correction names the value it corrects, resolved at derivation | A model gives days, not times, so "same instant" can't express a correction; resolving late keeps forgetting exact | Copy the wrong statement's timestamp at write time |
| Measure retrieval on LongMemEval, not answers | Answers need ~90,000 extraction calls, an answering model and a judge | End-to-end QA |
| A deadline per request, and every write idempotent | A thread can't be cancelled, so timed-out work finishes; a retry must then find it done, not do it twice | Cancel work, which Python threads can't |
| Degrade, and say so, rather than fail | A search without its reranker or without vectors is still worth returning; a silent partial answer isn't | Fail the request on any stage's error |
| Forget erases by default: the index file and the log, at once | A crash right after a forget must not leave the text on disk; a test checks the files the moment the forget returns | Erase in the background, later |
| Back up through a second connection, in one step | One read snapshot is consistent and, in WAL mode, never blocks the writer | Copy the files, or stop the service |
| Change the embedding model by backfill, snapshot, then one switch step | Search keeps working throughout; the step that switches also finishes the stragglers, so it converges under load | Re-embed offline and restart |
| Keep the postings in memory, derived and updated only after COMMIT | Keyword search at 100,000 chunks: 285 ms p95 from SQLite, 4.7 ms from memory, scores unchanged; a crash loses nothing to recover | Read SQLite per query, or WAND-style pruning |
| Static API keys bound to owners, kept as SHA-256 | One user and a few agents; 256 random bits need no slow hash, and a leaked list gives no key away | OAuth 2.1, which MCP specifies for remote servers: an identity provider to run for one user |
| The service checks owners; HTTP only authenticates | One check covers HTTP and MCP, and a new route can't forget it | A check in each route and each tool |
| No keys means loopback only, enforced at start | An open network service should take a deliberate act, not a missing variable | A warning in the log |
| Weights baked into the image; one machine that stops when idle | A cold start never waits on the hub; SQLite and the volume have one owner, and idle costs disk only | Download at first start; several machines, which would be several memories |

</details>

## Repository layout

```
src/memret/
    datasets.py    pinned BEIR downloads, checksum checks, loading
    text.py        analyzer: tokenizer, stopwords, Porter stemming
    bm25.py        inverted index and BM25 scoring
    metrics.py     nDCG, MRR, recall, per query
    stats.py       paired bootstrap interval, paired randomization test
    experiment.py  indexing, querying and timing shared by the commands
    evaluate.py    command: test-set evaluation against Anserini
    tune.py        command: development-set tuning and analyzer ablation
    embed.py       embedding model: tokenise, encode, [CLS] pooling, normalise
    cache.py       content-addressed embedding cache, sharded on disk
    chunking.py    sentence-aware chunking with a hard token cap
    dense.py       exact search, FAISS HNSW, best chunk per document
    evaluate_dense.py   command: dense retrieval against BM25 and the published scores
    ann.py         command: exact against HNSW, recall-versus-latency, scaling
    bench_embed.py command: embedding throughput and cache hit rates
    fusion.py      rank fusion and score normalisation
    hybrid.py      candidates from both retrievers, fused per query
    evaluate_hybrid.py  command: fusion settings on dev, hybrid against both retrievers, losers, hard queries
    evaluate_transfer.py  command: the shipped setting on a held-out dataset
    rerank.py      cross-encoder, score cache, blending, cost model, budgeted search
    bench_rerank.py     command: latency of every setting on this machine; the budget checked live
    evaluate_rerank.py  command: reranking settings on dev, reranked against the hybrid, ceilings, hard queries
    store.py       the SQLite store: documents, chunks, postings, embeddings, outbox; BM25 over postings
    vector_store.py     the vector index derived from it: atomic saves, replay, recovery
    engine.py      store and vector index together; Phase 3's hybrid search over them
    crashpoints.py named points where a crash can be forced
    crash.py       command: kill a writer 1,000 times, recover, check nothing was lost or came back
    fts5_check.py  command: SQLite's FTS5 against our BM25
    evaluate_store.py   command: the store against Phase 3 on three datasets, and what it costs
    timeline.py    valid and record time: periods and beliefs derived from assertions
    extract.py     facts from a chat turn: slot vocabulary, scripted and Claude extractors
    memory.py      remember, extract through a queue, supersede, forget, recall as of a time
    temporal.py    the temporal suite's runner (temporal_suite.json holds the scenarios)
    longmemeval.py LongMemEval_S: pinned download, per-question retrieval, scores
    evaluate_memory.py  command: the temporal suite, extraction with Claude, LongMemEval
    postings.py    the keyword index's postings kept in memory, derived from SQLite, never ahead
    pipeline.py    the read path in stages: embed, retrieve, rerank, assemble; degraded modes; explanations
    service.py     the service: engine and models threads, admission, deadlines, startup, maintenance
    api.py         the HTTP API (FastAPI)
    mcp_tools.py   the same operations as MCP tools
    models.py      the real embedder and reranker, loaded offline, warmed, the cost model fitted
    serve.py       command: run the service over HTTP or MCP stdio
    backup.py      online backups, restores, the restore drill
    migrate.py     changing the embedding model without downtime
    loadtest.py    command: the 100,000-turn load test; bench_report.py lays out BENCH.md
    auth.py        API keys: hashes, owners, admin; command: make a key
    smoke.py       command: check a running deploy from outside and time it
examples/          quickstart.py, the example above (tests/test_quickstart.py runs it)
tests/             460 tests
reports/phase1/    results written by the Phase 1 commands
reports/phase2/    results written by the Phase 2 commands
reports/phase3/    results written by the Phase 3 commands
reports/phase4/    results written by the Phase 4 commands
reports/phase5/    results written by the Phase 5 commands
reports/phase6/    results written by the Phase 6 commands
reports/phase7/    the load test's raw results, one JSON per machine (BENCH.md lays them out)
reports/phase8/    smoke-test results: the image here, and Fly.io warm and cold
Dockerfile         the service's image; fly.toml deploys it to Fly.io
docs/design/       one write-up per phase
docs/pr/           pull request descriptions
```

## Limitations

- Phases 1 to 4's commands still build their indexes in memory from the benchmark files; the store
  (Phase 5) is what an agent's memory will use.
- The crash tests kill a process; they don't cut the power. Data the OS had accepted but not yet
  written to disk is not tested (that needs LazyFS or similar). The crash run used an x86 container.
- One writer process per store, enforced by a lock. Concurrent readers are possible with WAL but untested.
- Erasure reaches the store's own files, not backups or blocks the file system freed.
- Phase 5's keyword search read its postings from SQLite and was nine times slower than in memory on FiQA.
  Phase 7 keeps a copy of the postings in memory (16 bytes a posting, rebuilt at every start),
  which brings it back; a store whose postings don't fit in memory would need Phase 5's path, kept as
  the fallback.
- BM25 statistics and deduplicated vectors are shared by every owner in a store.
- English only. The tokenizer approximates Lucene's Unicode word-break rules with a regular expression.
- Timings come from a 4-CPU Linux virtual machine on an Apple-silicon MacBook.
  Phase 7's come from the MacBook itself (Apple M2) and a 2-CPU build machine; BENCH.md has both.
  They show the order of magnitude, not a tuned benchmark. Part of FiQA's
  embeddings were computed on a second, x86 machine to save time; the cache
  merges them because it is keyed by text, and the results match the model card.
- Scaling beyond 57,638 vectors was measured on padded copies of real vectors, not on real documents.
- The fusion setting was chosen on development queries of the same three datasets it is reported on.
  One held-out dataset (ArguAna) is a first check that it travels, not proof; there it matched dense
  rather than beating it.
- Latency varies between runs on the same VM: the Phase 3 total's p95 came out between 3.2 and 4.9 ms
  over three runs. Single numbers in the reports are one run.
- Phase 4's choice belongs to one machine. On a faster CPU more settings fit the budget; on a GPU the
  larger reranker would. Its development queries are a sample of 200 per dataset, and the best settings
  differ by less than the noise there.
- The budget is a p95 target, not a hard deadline: 3% of test queries ran over it.
- Phase 6's extraction with a real model is measured on our own suite only: 43 messages, one run.
  Slot values are the model's words, so a restatement worded differently would supersede a fact with
  itself. Supersession's effect on answers (not retrieval) is not measured.
- Standalone facts ("likes jazz") are deduplicated only on equal normalised text and are never
  superseded; only slots change. The slot vocabulary is fixed and English.
- LongMemEval is retrieval only, on the S version (about 50 sessions per question).
- Dates are UTC days: "yesterday" said late at night in India can put a fact's start up to a day off.
- Deployed on Fly.io, the first request after idle waits 33.6 s for a cold start, and from India
  every request crosses to Singapore and back.
- On a network the service needs API keys, which are static: rotating one means adding the new
  entry, restarting, then removing the old one. Admission is global, so one busy key can take every
  slot. One process, so one machine, owns a store: no replication, and a deploy is a short outage.
  The stdio MCP server can't run beside the HTTP one on the same store.
- Forgetting with erase rewrites the whole vector index file, so its cost grows with the store
  (see BENCH.md); bulk deletes should erase once at the end.
- A model migration's progress lives in the service's memory. Stopped midway, the vectors backfilled
  so far are kept and a new migration resumes from them, but the candidate index is rebuilt.

## Roadmap

| Phase | Adds | Status |
| --- | --- | --- |
| 1 | Evaluation harness, BM25 from scratch | Done |
| 2 | Embeddings, embedding cache, exact and HNSW vector search | Done |
| 3 | Rank fusion of keyword and vector results, failure analysis | Done |
| 4 | Cross-encoder reranking under a latency budget | Done |
| 5 | SQLite store, transactional outbox, deletes, crash tests | Done |
| 6 | Agent memory: fact extraction, deduplication, facts that change over time | Done |
| 7 | Service: API, MCP interface, degraded modes, load tests, provable deletion | Done |
| 8 | Production: Docker image, API keys bound to owners, CI smoke test, deployed to Fly.io | Done |
