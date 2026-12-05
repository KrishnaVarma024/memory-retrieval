"""The read path as a service runs it: stages it can time, put on the right thread, and degrade one at a time.

Phase 4's RerankedSearcher runs the whole read path in one call over an
in-memory collection. A service needs the same steps over the store, split so
that each runs where it belongs and fails on its own:

    embed_query ─ models thread    a failure → keyword only            (degraded: keyword_only)
    retrieve    ─ engine thread    keyword failure → vector only       (degraded: vector_only)
                                   SQLite I/O error → StoreUnavailable (the caller answers 503)
    rerank      ─ models thread    out of time or broken → fused order (degraded: not_reranked,
                                                                                  partially_reranked)
    assemble    ─ anywhere         every result explained

A degraded search still answers, and says how it is degraded: never a silent
partial answer, never a 500 for something a smaller answer can survive. Only
the store itself failing stops a search, because without it there is nothing
true to return.

Every result carries its explanation: its keyword rank and BM25 score, its
vector rank and cosine, its fused score, and its reranker score if it was
reread. When a result is wrong, that says which stage put it there.

`search()` runs all four stages in the calling thread, for tests and the
in-process benchmark; the service calls them one by one.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from .engine import Engine, KeywordHits, VectorHits
from .hybrid import CandidateSet, FusionConfig, fuse_scored
from .rerank import CostModel, RerankConfig, _tokens, blend
from .store import StoredChunk

# What a degraded search can say about itself, in the order the stages run.
KEYWORD_ONLY = "keyword_only"        # the query couldn't be embedded: no vector search
VECTOR_ONLY = "vector_only"          # keyword search failed: no BM25
NOT_RERANKED = "not_reranked"        # the reranker read nothing (out of time, or it failed): fused order
PARTIALLY_RERANKED = "partially_reranked"  # it read the fused top m < planned before time ran out


class StoreUnavailable(Exception):
    """SQLite reported a disk or I/O error: no answer can be trusted, so none is given."""


class NothingToSearchWith(Exception):
    """Neither retriever could run: the query couldn't be embedded and keyword search failed too."""


@dataclass(frozen=True)
class Explanation:
    keyword_rank: int | None    # 1-based rank in BM25's top `depth`, None outside it
    vector_rank: int | None     # 1-based rank in the vector search's top `depth`, None outside it
    keyword_score: float | None  # BM25; 0 when the query shares no term; None when there was no keyword search
    vector_score: float | None  # cosine; None when there was no vector search
    fused_score: float
    rerank_score: float | None  # the cross-encoder's logit; None if it didn't reread this chunk


@dataclass(frozen=True)
class Result:
    chunk: StoredChunk
    score: float  # what ordered it: the blended score if reranked, else the fused score
    explanation: Explanation


@dataclass
class Retrieved:
    """What the engine thread hands back: the fused order, the candidates behind it, the chunks' texts."""
    order: np.ndarray            # chunk ids, fused order, best first
    fused: np.ndarray            # their fused scores
    candidates: CandidateSet
    chunks: dict[int, StoredChunk]
    degraded: list[str] = field(default_factory=list)
    turns: dict[int, tuple] = field(default_factory=dict)  # chat turns among the chunks' documents (the service fills it)


@dataclass(frozen=True)
class Outcome:
    results: list[Result]
    degraded: tuple[str, ...]
    reranked: int  # candidates the reranker read
    planned: int   # candidates it was meant to read
    timings_ms: dict[str, float]


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 3)


def embed_query(embed: Callable[[str], np.ndarray], query: str, timings: dict[str, float]) -> np.ndarray | None:
    """The query's vector, or None if it can't be had (model not loaded, out of memory): keyword only then."""
    t = time.perf_counter()
    try:
        vector = np.asarray(embed(query), dtype=np.float32).reshape(-1)
    except Exception:  # noqa: BLE001 - any failure here is survivable: BM25 still answers
        vector = None
    timings["embed_ms"] = _ms(t)
    return vector


def retrieve(engine: Engine, query: str, vector: np.ndarray | None, config: FusionConfig, n: int,
             owner_id: int | None, allowed: np.ndarray | None, timings: dict[str, float]) -> Retrieved:
    """Both retrievers, fusion, and the top n chunks' texts. Runs on the thread that owns the store."""
    degraded: list[str] = [] if vector is not None else [KEYWORD_ONLY]
    t = time.perf_counter()
    keyword: KeywordHits | None
    try:
        keyword = engine.keyword_candidates(query, config.depth, owner_id, allowed)
    except sqlite3.DatabaseError as err:
        raise StoreUnavailable(str(err)) from err
    except Exception:  # noqa: BLE001 - the analyzer or scoring failed on this query: vector search still answers
        keyword = None
        degraded.append(VECTOR_ONLY)
    timings["keyword_ms"] = _ms(t)

    t = time.perf_counter()
    vec: VectorHits | None = None
    if vector is not None:
        try:
            vec = engine.vector_candidates(vector, config.depth, owner_id, allowed)
        except sqlite3.DatabaseError as err:
            raise StoreUnavailable(str(err)) from err
    timings["vector_ms"] = _ms(t)
    if keyword is None and vec is None:
        raise NothingToSearchWith("the query couldn't be embedded and keyword search failed")

    t = time.perf_counter()
    try:
        candidates = engine.combine(keyword, vec, vector, config.depth)
        cfg = config if keyword is not None and vec is not None else \
            replace(config, method="bm25" if vec is None else "dense")
        order, fused = fuse_scored(candidates, cfg, n)
        timings["fuse_ms"] = _ms(t)
        t = time.perf_counter()
        chunks = engine.store.chunks(order.tolist())
    except sqlite3.DatabaseError as err:
        raise StoreUnavailable(str(err)) from err
    keep = np.array([int(c) in chunks for c in order], dtype=bool)  # deleted since it was scored: drop it
    timings["fetch_ms"] = _ms(t)
    return Retrieved(order[keep], fused[keep], candidates, chunks, degraded)


def rerank_scores(encoder, query: str, retrieved: Retrieved, config: RerankConfig, *, cost: CostModel | None,
                  deadline: float | None, timings: dict[str, float], min_rerank: int = 2) -> np.ndarray:
    """Cross-encoder scores for the fused top m, m <= config.candidates, as far as the deadline allows.

    Batches are read in fused order. Before each, the cost model predicts its
    time; if it wouldn't finish by `deadline` (a time.perf_counter() value),
    reranking stops there, so the scored ones are exactly the fused top m.
    Fewer than min_rerank scores count as none: reordering one chunk is no
    reranking. A reranker that raises reads nothing (not_reranked).
    """
    t = time.perf_counter()
    planned = min(config.candidates, len(retrieved.order))
    scores: list[np.ndarray] = []
    try:
        for start in range(0, planned, encoder.batch_size):
            ids = retrieved.order[start:min(start + encoder.batch_size, planned)]
            encoded = encoder.tokenize([(query, retrieved.chunks[int(c)].text) for c in ids])
            if deadline is not None:
                predicted = cost.predict(_tokens(encoded)) / 1000 if cost is not None else 0.0
                if time.perf_counter() + predicted > deadline:
                    break
            scores.append(np.asarray(encoder.forward(encoded), dtype=np.float32))
    except Exception:  # noqa: BLE001 - a broken reranker costs the reordering, not the answer
        scores = []
    out = np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
    timings["rerank_ms"] = _ms(t)
    return out if len(out) >= min_rerank else out[:0]


def assemble(retrieved: Retrieved, reranker: np.ndarray, weight: float, k: int, planned: int) -> tuple[list[Result], list[str]]:
    """The final top k, each explained, and the reranking's own degraded flag if any."""
    order, fused, c = retrieved.order, retrieved.fused, retrieved.candidates
    m = len(reranker)
    score = fused.astype(np.float64).copy()
    if m:
        head = blend(reranker.astype(np.float64), fused[:m].astype(np.float64), weight)
        within = np.lexsort((np.arange(m), -head))
        perm = np.concatenate([within, np.arange(m, len(order))])
        score[:m] = head
    else:
        perm = np.arange(len(order))
    rerank_of = {int(order[i]): float(reranker[i]) for i in range(m)}
    pos = np.searchsorted(c.docs, order)
    had_keyword = VECTOR_ONLY not in retrieved.degraded
    results = []
    for i in perm[:k]:
        chunk_id, p = int(order[i]), int(pos[i])
        kr, vr = c.ranks[0, p], c.ranks[1, p]
        vs = c.scores[1, p]
        results.append(Result(retrieved.chunks[chunk_id], float(score[i]), Explanation(
            int(kr) if np.isfinite(kr) else None, int(vr) if np.isfinite(vr) else None,
            float(c.scores[0, p]) if had_keyword else None, None if np.isnan(vs) else float(vs), float(fused[i]), rerank_of.get(chunk_id))))
    flags = []
    if planned >= 2:
        if m == 0:
            flags.append(NOT_RERANKED)
        elif m < planned:
            flags.append(PARTIALLY_RERANKED)
    return results, flags


def search(engine: Engine, embed: Callable[[str], np.ndarray], query: str, *, fusion: FusionConfig, k: int = 10,
           owner_id: int | None = None, allowed: np.ndarray | None = None, encoder=None,
           rerank: RerankConfig | None = None, cost: CostModel | None = None, budget_ms: float | None = None) -> Outcome:
    """The whole read path in the calling thread: what the service does, minus the threads."""
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    deadline = None if budget_ms is None else t0 + budget_ms / 1000
    vector = embed_query(embed, query, timings)
    n = max(k, rerank.candidates if rerank and encoder is not None else 0)
    retrieved = retrieve(engine, query, vector, fusion, n, owner_id, allowed, timings)
    planned = min(rerank.candidates, len(retrieved.order)) if rerank and encoder is not None else 0
    scores = rerank_scores(encoder, query, retrieved, rerank, cost=cost, deadline=deadline, timings=timings) \
        if planned else np.empty(0, dtype=np.float32)
    results, flags = assemble(retrieved, scores, rerank.weight if rerank else 1.0, k, planned)
    timings["total_ms"] = _ms(t0)
    return Outcome(results, tuple(retrieved.degraded + flags), len(scores), planned, timings)
