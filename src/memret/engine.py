"""The store, its vector index and hybrid search, put together.

    engine = Engine.open("memory.sqlite", "memory.index", BGE_SMALL, embed=embedder.encode)
    owner = engine.store.owner("agent-42")
    engine.put(owner, "file", "notes/2026-11.md", text)       # one transaction
    engine.checkpoint()                                       # vector index catches up and is saved
    hits = engine.search("where did we deploy?", query_vector, SHIPPED)

Opening takes an exclusive lock on the store, then runs recovery
(vector_store.recover) before anything else, so an engine that opened
successfully is the only writer and is consistent with its database. One writer
is a design rule (each engine keeps and saves its own vector index); the lock
makes it a checked one. It is an flock on `<index path>.lock`, which the OS
drops when the process dies, so a crash never leaves a stale lock behind.

Search is Phase 3's hybrid, with SQLite as the source: BM25 over the postings
table, exact cosine over the vector index, the union of each one's top `depth`
with both scores known for every candidate, then the same fusion. Over the same
collection it returns exactly Phase 3's ranking (evaluate_store checks this on
three datasets). Two things differ from Phase 3 because the data can now change:

- A vector hit whose chunk was deleted is skipped before fusion, so it can
  neither be returned nor take a candidate's place.
- A chunk too new to be in the vector index yet still gets its true cosine, from
  the vector stored with it in SQLite, so a lagging index changes no score.
"""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import crashpoints
from .chunking import chunk_spans
from .embed import ModelSpec
from .hybrid import CandidateSet, FusionConfig, fuse_scored, top_depth
from .store import NewDocument, PutResult, ForgetResult, Store, StoredChunk
from .text import DEFAULT, Analyzer
from .vector_store import Recovery, VectorIndex, catch_up, checkpoint, dense_candidates, recover

Embed = Callable[[list[str]], np.ndarray]
Chunker = Callable[[str], list[tuple[int, int]]]


def whole(text: str) -> list[tuple[int, int]]:
    """The default chunker: the whole text is one chunk, as the benchmark documents were in Phase 3."""
    return [(0, len(text))]


def word_chunker(max_words: int, overlap: int) -> Chunker:
    """Phase 2's chunk boundaries over whitespace-separated words, for texts without a model tokenizer."""
    import re

    def chunk(text: str) -> list[tuple[int, int]]:
        spans = [m.span() for m in re.finditer(r"\S+", text)] or [(0, len(text))]
        return chunk_spans(text, spans, max_words, overlap)
    return chunk


class StoreInUse(Exception):
    """Another engine (in this process or another) has this store open."""


@dataclass(frozen=True)
class Lag:
    """How far search's vector index is behind the database (Engine.lag)."""
    rows: int                      # outbox rows the in-memory index hasn't applied yet
    oldest_seconds: float | None   # how long ago the oldest of them was written; None when rows == 0


@dataclass(frozen=True)
class Hit:
    chunk: StoredChunk
    score: float  # the fused score


@dataclass(frozen=True)
class Pending:
    """A document chunked, with the vectors the store already had; `todo` still needs embedding (Engine.plan)."""
    owner_id: int
    source: str
    external_id: str
    text: str
    spans: tuple[tuple[int, int], ...]
    texts: tuple[str, ...]
    known: dict[str, np.ndarray]
    todo: tuple[str, ...]
    fingerprint: str | None = None  # the active model when planned: the store refuses the document if it changed

    def finish(self, fresh: np.ndarray | None) -> NewDocument:
        """The document to store, given the vectors of `todo` in order."""
        known = dict(self.known)
        if self.todo:
            if fresh is None or len(fresh) != len(self.todo):
                raise ValueError(f"need {len(self.todo)} vectors, got {0 if fresh is None else len(fresh)}")
            known.update(zip(self.todo, np.asarray(fresh, dtype=np.float32)))
        vectors = np.vstack([known[t] for t in self.texts]).astype(np.float32)
        return NewDocument(self.owner_id, self.source, self.external_id, self.text, list(self.spans), vectors,
                           self.fingerprint)


@dataclass(frozen=True)
class KeywordHits:
    """BM25 over the postings: every matching chunk's score (ids ascending), and the best `depth` of them."""
    ids: np.ndarray
    scores: np.ndarray
    top: np.ndarray


@dataclass(frozen=True)
class VectorHits:
    """Cosine over the vector index: the best `depth` live chunks, and every indexed row's score."""
    top: np.ndarray
    all_scores: np.ndarray


class Engine:
    def __init__(self, store: Store, index: VectorIndex, index_path: Path, embed: Embed,
                 recovery: Recovery, *, k1: float = 0.9, b: float = 0.4, analyzer: Analyzer = DEFAULT,
                 lock_fd: int | None = None):
        self.store, self.index, self.index_path, self.embed = store, index, Path(index_path), embed
        self.recovery, self.k1, self.b, self.analyzer = recovery, k1, b, analyzer
        self._lock_fd = lock_fd
        self.prune_limit: int | None = None  # set while a migration's candidate index needs outbox rows kept

    @classmethod
    def open(cls, db_path: str | Path, index_path: str | Path, model: ModelSpec, embed: Embed, *,
             k1: float = 0.9, b: float = 0.4, analyzer: Analyzer = DEFAULT, synchronous: str = "FULL",
             fullfsync: bool | None = None, postings_in_memory: bool = True) -> Engine:
        crashpoints.hit("engine.open")
        lock_fd = _lock(Path(f"{index_path}.lock"))
        try:
            store = Store(db_path, model, analyzer=analyzer, synchronous=synchronous, fullfsync=fullfsync,
                          postings_in_memory=postings_in_memory)
            try:
                index, recovery = recover(store, Path(index_path))
            except BaseException:
                store.close()
                raise
        except BaseException:
            os.close(lock_fd)  # closing the descriptor releases the lock
            raise
        return cls(store, index, Path(index_path), embed, recovery, k1=k1, b=b, analyzer=analyzer, lock_fd=lock_fd)

    def close(self) -> None:
        self.store.close()
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    # ----- writes ---------------------------------------------------------------------------------

    def plan(self, owner_id: int, source: str, external_id: str, text: str, chunker: Chunker = whole) -> Pending:
        """The part of prepare() that reads the store: chunk boundaries, and the vectors SQLite already has.

        A service runs this on the thread that owns the store, embeds `pending.todo`
        elsewhere, then calls pending.finish(vectors): model inference never holds up the store.
        """
        spans = chunker(text)
        texts = [text[a:b] for a, b in spans]
        known = self.store.cached_vectors(texts)
        return Pending(owner_id, source, external_id, text, tuple(spans), tuple(texts), known,
                       tuple(sorted({t for t in texts if t not in known})), self.store.model.fingerprint)

    def prepare(self, owner_id: int, source: str, external_id: str, text: str, chunker: Chunker = whole) -> NewDocument:
        """Chunk and embed, outside any transaction. Vectors already in SQLite are reused, not recomputed."""
        pending = self.plan(owner_id, source, external_id, text, chunker)
        return pending.finish(np.asarray(self.embed(list(pending.todo)), dtype=np.float32) if pending.todo else None)

    def put(self, owner_id: int, source: str, external_id: str, text: str, chunker: Chunker = whole) -> PutResult:
        return self.store.put_document(self.prepare(owner_id, source, external_id, text, chunker))

    def forget(self, owner_id: int, source: str, external_id: str, *, erase: bool = False) -> ForgetResult:
        """Delete a document and everything derived from it.

        Search never returns it once this returns. But copies stay on disk for a
        while: the vector in the index file until the next checkpoint, old pages
        in SQLite's write-ahead log until the next WAL checkpoint, and the outbox
        row naming its chunks until pruned. erase=True removes all of those
        before returning: the index catches up and is saved (the vector leaves
        the file), the outbox is pruned, and the WAL is folded in and truncated
        (CheckpointBlocked if another connection is reading it). It runs even if
        the document is already gone, so retrying an erase that was interrupted
        finishes it. Not the default: it rewrites the whole index file, which
        bulk deletes shouldn't pay per document. Copies outside this store
        (backups, blocks the file system freed) are beyond it.
        """
        result = self.store.forget(owner_id, source, external_id)
        if erase:
            self.checkpoint()
            crashpoints.hit("engine.erase.saved")
            self.store.checkpoint_wal()
        return result

    def checkpoint(self) -> int:
        """Bring the vector index up to date, save it, prune the outbox. Returns how many outbox rows were applied."""
        return checkpoint(self.store, self.index, self.index_path, prune_limit=self.prune_limit)

    def switch_model(self, model: ModelSpec, embed: Embed, index: VectorIndex) -> ModelSpec:
        """Make `model` the one searched, in one step: its candidate index (built from a snapshot of its
        vectors) catches up on the outbox rows since, the store marks it active, and the index and embedder
        are swapped. The previous model keeps its vectors. Returns it. The index file is saved by the next
        checkpoint; a crash before then rebuilds it at open (its saved fingerprint is the old model's)."""
        if index.fingerprint != model.fingerprint or index.dim != model.dim:
            raise ValueError("the index wasn't built with this model")
        model_id = next(m["id"] for m in self.store.embedding_models() if m["name"] == model.fingerprint)
        catch_up(self.store, index, model_id=model_id)
        previous = self.store.set_active(model)
        self.index, self.embed = index, embed
        return previous

    def refresh(self) -> int:
        """Apply pending outbox rows to the index in memory, without saving: search sees every chunk by vector.

        Cheap next to checkpoint() (no file is written), so a layer that writes
        and then searches at once (memory.py) can call it every time. Returns rows applied.
        """
        return catch_up(self.store, self.index)

    def lag(self, now: float | None = None) -> Lag:
        """How far search's vector index is behind SQLite: the number to graph and alert on.

        Measured against the index in memory (`applied`, what search uses), not
        the saved file. Search stays correct while it lags (see candidates),
        but a new chunk with no keyword overlap is invisible until the worker
        catches up, so a stalled worker shows up here first. Alert on the age,
        not the count: a big ingest makes `rows` large and that's fine; an
        oldest row minutes old means nothing is applying. Ages have one-second
        resolution. `now` is for tests: seconds since the epoch.
        """
        rows = self.store.last_outbox_id() - self.index.applied
        if rows == 0:
            return Lag(0, None)
        # Never pruned: rows are pruned only up to the saved file, which is never ahead of memory.
        written = self.store.outbox_written_at(self.index.applied + 1)
        if written is None:
            raise RuntimeError(f"outbox row {self.index.applied + 1} is missing; the index can't catch up")
        return Lag(rows, (time.time() if now is None else now) - written)

    # ----- search ---------------------------------------------------------------------------------

    def keyword_candidates(self, query_text: str, depth: int, owner_id: int | None = None,
                           allowed: np.ndarray | None = None) -> KeywordHits:
        b_ids, b_scores = self.store.bm25_arrays(self.analyzer(query_text), self.k1, self.b)
        if owner_id is not None and len(b_ids):
            mine = self.store.live_mask(b_ids, owner_id)
            b_ids, b_scores = b_ids[mine], b_scores[mine]
        if allowed is not None and len(b_ids):
            keep = np.isin(b_ids, allowed)
            b_ids, b_scores = b_ids[keep], b_scores[keep]
        b_top = b_ids[top_depth(b_scores, depth, positive_only=True)] if len(b_ids) else b_ids
        return KeywordHits(b_ids, b_scores, b_top)

    def vector_candidates(self, query_vector: np.ndarray, depth: int, owner_id: int | None = None,
                          allowed: np.ndarray | None = None, *, index: VectorIndex | None = None) -> VectorHits:
        """index: search another index than the live one (a migration comparing a candidate model)."""
        d_top, _, all_dense = dense_candidates(self.store, index or self.index, query_vector, depth, owner_id, allowed)
        return VectorHits(d_top, all_dense)

    def combine(self, keyword: KeywordHits | None, vector: VectorHits | None, query_vector: np.ndarray | None,
                depth: int, *, index: VectorIndex | None = None) -> CandidateSet:
        """Phase 3's candidate set from the two retrievers' results. Either may be missing (a degraded search):
        its ranks are then all inf, and its scores 0 for BM25 and NaN for cosine, which nothing fuses with."""
        empty = np.empty(0, dtype=np.int64)
        b_ids, b_scores, b_top = (keyword.ids, keyword.scores, keyword.top) if keyword else (empty, np.empty(0), empty)
        d_top = vector.top if vector else empty
        docs = np.union1d(b_top, d_top).astype(np.int64)
        ranks = np.full((2, len(docs)), np.inf)
        for r, ranked in enumerate((b_top, d_top)):
            ranks[r, np.searchsorted(docs, ranked)] = np.arange(1, len(ranked) + 1)
        dense = np.full(len(docs), np.nan, dtype=np.float32)
        live = index or self.index
        if vector is not None:
            pos = np.searchsorted(live.ids, docs)
            found = (pos < len(live.ids)) & (live.ids[np.minimum(pos, len(live.ids) - 1)] == docs) \
                if len(live.ids) else np.zeros(len(docs), dtype=bool)
            dense[found] = vector.all_scores[pos[found]]
            if not found.all():  # newer than the vector index: score it from the vector stored in SQLite
                ids, vecs = self.store.vectors(docs[~found].tolist()) if index is None else (np.empty(0, np.int64),
                                                                                             np.empty((0, live.dim)))
                fresh = dict(zip(ids.tolist(), (np.asarray(query_vector, dtype=np.float32) @ vecs.T).tolist()))
                dense[~found] = [fresh.get(int(c), -1.0) for c in docs[~found]]
        at = np.searchsorted(b_ids, docs)
        hit = (at < len(b_ids)) & (b_ids[np.minimum(at, max(len(b_ids) - 1, 0))] == docs) if len(b_ids) \
            else np.zeros(len(docs), dtype=bool)
        bm = np.zeros(len(docs))
        bm[hit] = b_scores[at[hit]]
        scores = np.vstack([bm, dense.astype(np.float64)])
        return CandidateSet(docs, scores, ranks, depth)

    def candidates(self, query_text: str, query_vector: np.ndarray, depth: int,
                   owner_id: int | None = None, allowed: np.ndarray | None = None) -> CandidateSet:
        """Phase 3's candidate set, built from the store: docs are chunk ids, ascending.

        allowed (sorted chunk ids): rank only these, as both retrievers' own
        filter, not after the fact, so each still returns its `depth` best.
        """
        return self.combine(self.keyword_candidates(query_text, depth, owner_id, allowed),
                            self.vector_candidates(query_vector, depth, owner_id, allowed), query_vector, depth)

    def search(self, query_text: str, query_vector: np.ndarray, config: FusionConfig, k: int = 10,
               owner_id: int | None = None, allowed: np.ndarray | None = None) -> list[Hit]:
        ids, fused = fuse_scored(self.candidates(query_text, query_vector, config.depth, owner_id, allowed), config, k)
        stored = self.store.chunks(ids.tolist())
        return [Hit(stored[int(c)], float(s)) for c, s in zip(ids, fused) if int(c) in stored]


def _lock(path: Path) -> int:
    """An exclusive, non-blocking lock on `path`, held as long as the returned descriptor is open."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise StoreInUse(f"{path}: another engine has this store open; one writer at a time") from None
    return fd


def ingest_corpus(engine: Engine, owner_id: int, external_ids: Sequence[str], texts: Sequence[str],
                  vectors: np.ndarray, *, batch: int = 500) -> float:
    """Bulk-load a benchmark corpus, one chunk per document, in transactions of `batch` documents.

    Vectors are given (from Phase 2's cache), so nothing is embedded. Returns seconds taken.
    """
    import time
    start = time.perf_counter()
    for s in range(0, len(texts), batch):
        docs = [NewDocument(owner_id, "corpus", external_ids[i], texts[i], [(0, len(texts[i]))], vectors[i:i + 1])
                for i in range(s, min(s + batch, len(texts)))]
        engine.store.put_documents(docs)
    return time.perf_counter() - start
