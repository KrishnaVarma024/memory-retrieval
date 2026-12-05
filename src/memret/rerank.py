"""Reranking: a cross-encoder rereads the hybrid's best candidates.

Phases 2 and 3 compare a query with a document through two vectors computed
apart: the document's months ago, the query's now. That is a bi-encoder, and it
is what makes search over a whole collection cheap, since document vectors are
computed once. The price is that query and document never see each other: each
is squeezed into 384 numbers without knowing what the other will ask.

A cross-encoder reads them together. The query and one document go through the
transformer as one sequence, [CLS] query [SEP] document [SEP], so every query
token attends to every document token in every layer, and a small head turns
the [CLS] vector into one relevance score. It can notice that the document
answers the question, not merely that it shares words or a topic with it. It
also has nothing to store: every score is computed at query time, one forward
pass per (query, document) pair. Reading 50 documents costs 50 forward passes,
which is why it only rereads a short list, never the collection:

    query ─ hybrid (Phase 3) ─ top N, fused order ─ cross-encoder, N pairs ─ blend ─ top k

On a CPU the cost is roughly proportional to the tokens read, N times the pair
length, so the two knobs are how many candidates (N) and how many tokens of each
(max_length). A time budget bounds what one query may spend. Candidates are
scored in small batches in fused order, and before each batch a cost model
(fitted on the serving machine) predicts whether it fits in the time left. If
it doesn't, reranking stops there, and only the candidates already scored are
reordered: since they are the fused top m, that is exactly "rerank fewer
candidates", a graceful step down rather than a fall back to no reranking at
all. The result says how many candidates were reread.

The reranker's score can replace the fused score or be blended with it, each
min-max normalised over the reranked candidates: weight 1 is the reranker's
order alone, weight 0 the hybrid's. Blending keeps the evidence both retrievers
had, which a reranker trained on one kind of data (MS MARCO web questions) may
lack on another.

Scores are cached like embeddings, under (model, revision, max_length, query,
document), so an evaluation reads each pair through the model once.

torch and transformers are imported only when a CrossEncoder is created.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cache import EmbeddingCache
from .fusion import normalise
from .hybrid import SHIPPED as SHIPPED_FUSION
from .hybrid import FusionConfig, HybridSearcher, fuse_scored

Pair = tuple[str, str]  # (query, document)


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    revision: str  # exact commit of the weights on the Hugging Face Hub
    params_millions: int  # for reports only

    def fingerprint(self, max_length: int) -> str:
        """Everything that changes a score. Cached scores are keyed by it."""
        return f"{self.name}@{self.revision}|pair-logit|max{max_length}|longest_first"


# A 6-layer MiniLM trained on MS MARCO passage ranking: the small reranker.
MINILM_L6 = RerankerSpec("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a", 23)
# A 22-layer ModernBERT reranker, about seven times larger: the larger one Phase 0 asked us to measure.
GTE_RERANKER = RerankerSpec("Alibaba-NLP/gte-reranker-modernbert-base", "f7481e6055501a30fb19d090657df9ec1f79ab2c", 150)


class CrossEncoder:
    """Scores (query, document) pairs with one forward pass each; higher means more relevant.

    Pairs longer than max_length tokens are cut, the longer of the two first
    (in practice the document; a query is cut only when it alone is too long).
    """

    def __init__(self, spec: RerankerSpec, max_length: int, *, batch_size: int = 10, threads: int | None = None,
                 model=None, tokenizer=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if threads is not None:
            torch.set_num_threads(threads)
        self.spec, self.max_length, self.batch_size = spec, max_length, batch_size
        self._torch = torch
        self._auto_model = AutoModelForSequenceClassification
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(spec.name, revision=spec.revision)
        self._model = model.eval() if model is not None else None

    @property
    def model(self):
        """Loaded on first use: an evaluation whose scores are all cached never loads it."""
        if self._model is None:
            self._model = self._auto_model.from_pretrained(self.spec.name, revision=self.spec.revision).eval()
        return self._model

    @property
    def fingerprint(self) -> str:
        return self.spec.fingerprint(self.max_length)

    def tokenize(self, pairs: Sequence[Pair]):
        return self.tokenizer([q for q, _ in pairs], [d for _, d in pairs], padding=True, truncation=True,
                              max_length=self.max_length, return_tensors="pt")

    def forward(self, encoded) -> np.ndarray:
        with self._torch.inference_mode():
            return self.model(**encoded).logits[:, 0].float().numpy()

    def token_counts(self, pairs: Sequence[Pair]) -> list[int]:
        enc = self.tokenizer([q for q, _ in pairs], [d for _, d in pairs], truncation=True,
                             max_length=self.max_length)
        return [len(ids) for ids in enc["input_ids"]]

    def score(self, pairs: Sequence[Pair], *, sort_by_length: bool = True) -> np.ndarray:
        """One score per pair, in the order given.

        Sorting by length first only changes speed: each batch then pads to a
        similar length, the trick Phase 2's embedder uses.
        """
        out = np.empty(len(pairs), dtype=np.float32)
        if not pairs:
            return out
        idx = np.argsort(self.token_counts(pairs), kind="stable") if sort_by_length else np.arange(len(pairs))
        for start in range(0, len(idx), self.batch_size):
            part = idx[start:start + self.batch_size]
            out[part] = self.forward(self.tokenize([pairs[i] for i in part]))
        return out


class PairScoreCache(EmbeddingCache):
    """Phase 2's content-addressed cache, holding one number per (query, document) pair.

    The key hashes each text's length before the text, so ("ab", "c") and
    ("a", "bc") can never share a key, whatever characters the texts contain.
    """

    def __init__(self, fingerprint: str, root: Path | None = None, *, shard_size: int = 4096):
        super().__init__(fingerprint, 1, root, shard_size=shard_size)

    def key(self, pair: Pair) -> bytes:  # type: ignore[override]
        h = hashlib.sha256(self._prefix)
        for text in pair:
            data = text.encode("utf-8")
            h.update(len(data).to_bytes(8, "little"))
            h.update(data)
        return h.digest()

    def scores(self, pairs: Sequence[Pair], compute: Callable[[list[Pair]], np.ndarray]) -> np.ndarray:
        """Scores for pairs, computing only those not cached."""
        out = self.get_many(pairs, lambda part: np.asarray(compute(part), dtype=np.float32).reshape(-1, 1))
        return out[:, 0]


@dataclass(frozen=True)
class RerankConfig:
    """How the reranker is used.

    candidates: how many of the hybrid's best are reread. max_length: tokens
    per (query, document) pair, both included. weight: the reranker's share of
    the final score; 1 is its order alone, 0 leaves the hybrid's order.
    """

    candidates: int
    max_length: int
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.candidates < 1:
            raise ValueError(f"candidates must be >= 1, got {self.candidates}")
        if self.max_length < 8:
            raise ValueError(f"max_length must be >= 8, got {self.max_length}")
        if not 0 <= self.weight <= 1:
            raise ValueError(f"weight must be in [0, 1], got {self.weight}")

    def label(self) -> str:
        return f"top {self.candidates}, {self.max_length} tokens, reranker weight {self.weight:g}"


def blend(reranker_scores: np.ndarray, fused_scores: np.ndarray, weight: float) -> np.ndarray:
    """weight × min-max(reranker) + (1 - weight) × min-max(fused), over the reranked candidates."""
    return (weight * normalise(reranker_scores, "minmax")
            + (1 - weight) * normalise(fused_scores, "minmax"))


def rerank(docs: np.ndarray, fused_scores: np.ndarray, reranker_scores: np.ndarray, weight: float) -> np.ndarray:
    """Reorder the first len(reranker_scores) documents of a fused ranking.

    docs and fused_scores are the fused ranking, best first. The documents
    beyond the reranked ones keep their fused order behind them. Equal blended
    scores keep the fused order, so weight 0 returns the ranking unchanged.
    """
    docs = np.asarray(docs)
    m = len(reranker_scores)
    if m > len(docs):
        raise ValueError(f"{m} reranker scores for {len(docs)} documents")
    if m == 0:
        return docs
    head = blend(np.asarray(reranker_scores, dtype=np.float64), np.asarray(fused_scores[:m], dtype=np.float64),
                 weight)
    return np.concatenate([docs[:m][np.lexsort((np.arange(m), -head))], docs[m:]])


def _tokens(encoded) -> int:
    """Token slots in a tokenized batch, padding included: what the forward pass pays for."""
    ids = encoded["input_ids"]
    return int(ids.numel()) if hasattr(ids, "numel") else int(np.size(ids))


@dataclass(frozen=True)
class CostModel:
    """Predicted milliseconds for one forward pass: fixed_ms + per_token_ms × (batch size × padded length).

    Fitted on the machine that serves queries, because the same model can be
    several times faster or slower elsewhere.
    """

    fixed_ms: float
    per_token_ms: float
    margin: float = 1.0  # predictions are multiplied by this: above 1 plans for the slow batches, not the average

    def predict(self, tokens: int) -> float:
        return (self.fixed_ms + self.per_token_ms * tokens) * self.margin


def fit_cost_model(encoder: CrossEncoder, pairs: Sequence[Pair], *, repeats: int = 2,
                   margin_quantile: float | None = None) -> CostModel:
    """Time forward passes over batches of the given pairs and fit a straight line through (tokens, ms).

    Uses full and half batches so the fit sees a range of sizes. Needs at least
    one full batch of pairs. margin_quantile (e.g. 0.95): also measure how far
    actual times ran over the line, and plan with that quantile of the ratio, so
    a budget holds for the slow batches too, not just the typical ones. Phase 7's
    service found it needed: with the plain line, batches let in near the edge of
    the budget overran it for more than 5% of searches.
    """
    bs = encoder.batch_size
    if len(pairs) < bs:
        raise ValueError(f"need at least {bs} pairs to fit a cost model, got {len(pairs)}")
    encoder.forward(encoder.tokenize(pairs[:bs]))  # the first call is always slow
    tokens, ms = [], []
    for _ in range(repeats):
        for size in (bs, max(1, bs // 2)):
            for start in range(0, len(pairs) - size + 1, size):
                enc = encoder.tokenize(pairs[start:start + size])
                t = time.perf_counter()
                encoder.forward(enc)
                ms.append((time.perf_counter() - t) * 1000)
                tokens.append(_tokens(enc))
    x, y = np.asarray(tokens, dtype=float), np.asarray(ms, dtype=float)
    slope, intercept = np.polyfit(x, y, 1) if len(set(tokens)) > 1 else (0.0, -1.0)
    if intercept < 0:  # a negative fixed cost is noise; refit the line through the origin instead of clipping it
        slope, intercept = float(x @ y / (x @ x)), 0.0
    slope = max(slope, 1e-9)
    margin = 1.0
    if margin_quantile is not None:
        ratios = y / (intercept + slope * x)
        margin = max(1.0, float(np.quantile(ratios, margin_quantile)))
    return CostModel(fixed_ms=float(intercept), per_token_ms=float(slope), margin=margin)


@dataclass(frozen=True)
class SearchResult:
    docs: np.ndarray  # document positions, best first
    reranked: int  # candidates the reranker scored and reordered
    planned: int  # candidates it was meant to score
    timings_ms: dict[str, float]  # embed, retrieve (both retrievers and fusion), rerank, total

    @property
    def status(self) -> str:
        if self.reranked == self.planned:
            return "reranked"
        return "partial" if self.reranked else "not_reranked"


class RerankedSearcher:
    """The read path end to end: embed the query, retrieve and fuse (Phase 3), rerank within a time budget.

    texts are the documents as the reranker should read them, by position.
    embed turns a query into its vector; pass a vector to search instead when
    it is already known. A budget needs a cost model to predict whether the
    next batch fits. min_rerank: below this many scored candidates, the fused
    order is returned as it is, since reordering one document is no reranking.
    """

    def __init__(self, hybrid: HybridSearcher, texts: Sequence[str], encoder: CrossEncoder, config: RerankConfig, *,
                 fusion: FusionConfig = SHIPPED_FUSION, embed: Callable[[str], np.ndarray] | None = None,
                 cost: CostModel | None = None, min_rerank: int = 2):
        if config.max_length != encoder.max_length:
            raise ValueError(f"config reads {config.max_length} tokens per pair, the encoder {encoder.max_length}")
        if len(texts) != hybrid.n_docs:
            raise ValueError(f"{len(texts)} texts for {hybrid.n_docs} documents")
        self.hybrid, self.texts, self.encoder, self.config = hybrid, texts, encoder, config
        self.fusion, self.embed, self.cost, self.min_rerank = fusion, embed, cost, min_rerank

    def search(self, query: str, query_vector: np.ndarray | None = None, *, k: int = 10,
               budget_ms: float | None = None) -> SearchResult:
        t0 = time.perf_counter()
        if budget_ms is not None and self.cost is None:
            raise ValueError("a time budget needs a cost model (fit_cost_model)")
        deadline = None if budget_ms is None else t0 + budget_ms / 1000
        if query_vector is None:
            if self.embed is None:
                raise ValueError("no query vector and no embed function")
            query_vector = self.embed(query)
        t1 = time.perf_counter()
        candidates = self.hybrid.candidates(query, query_vector, self.fusion.depth)
        docs, fused = fuse_scored(candidates, self.fusion, max(k, self.config.candidates))
        t2 = time.perf_counter()

        planned = min(self.config.candidates, len(docs))
        scores: list[np.ndarray] = []
        for start in range(0, planned, self.encoder.batch_size):
            batch = [(query, self.texts[d]) for d in docs[start:min(start + self.encoder.batch_size, planned)]]
            encoded = self.encoder.tokenize(batch)
            if deadline is not None:
                predicted = self.cost.predict(_tokens(encoded)) / 1000
                if time.perf_counter() + predicted > deadline:
                    break
            scores.append(self.encoder.forward(encoded))
        reranker_scores = np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
        if len(reranker_scores) < self.min_rerank:
            reranker_scores = reranker_scores[:0]
        ranked = rerank(docs, fused, reranker_scores, self.config.weight)
        t3 = time.perf_counter()
        timings = {"embed_ms": (t1 - t0) * 1000, "retrieve_ms": (t2 - t1) * 1000, "rerank_ms": (t3 - t2) * 1000,
                   "total_ms": (t3 - t0) * 1000}
        return SearchResult(ranked[:k], len(reranker_scores), planned, timings)


# Phase 0's latency target for a whole search at the 95th percentile, on a laptop:
# embedding the query, both retrievers, fusion and reranking together.
BUDGET_MS = 250.0

# The setting evaluate_rerank chose on development queries (reports/phase4/rerank.md).
# It depends on the machine's speed as much as on the data: re-run bench_rerank and
# evaluate_rerank before serving from different hardware.
SHIPPED = RerankConfig(candidates=10, max_length=256, weight=0.3)
