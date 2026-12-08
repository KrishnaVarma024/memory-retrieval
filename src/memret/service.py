"""The engine as a long-running service: one process, one thread for the store, one for the models, bounded work.

Everything below the API is single-threaded on purpose. A SQLite connection
belongs to the thread that opened it, and the store has one writer (Phase 5's
lock), so every store call runs on one thread, the *engine thread*. Model
inference (embedding, reranking) is slow and CPU-bound, so it runs on another,
the *models thread*, and never holds the store up: a write is chunked and
looked up on the engine thread, embedded on the models thread, then committed
on the engine thread. A language-model call for extraction runs on an *io*
thread, and a backup reads through its own connection there too.

    request ─ admission ─┬─ models thread: embed the query, embed new text, rerank
             (bounded)   └─ engine thread: every read and write of SQLite, the vector index
    maintenance, every few seconds: catch the vector index up and save it; retry a pending erase
    extraction, if a language model is configured: due turns (engine) ─ extract (io) ─ apply (engine)

**Back-pressure.** At most `max_running` requests are worked on at once and
at most `max_waiting` wait behind them. A request beyond that is refused at
once with Overloaded (503 + Retry-After), not queued: a queue without a bound
turns a burst into minutes of latency for everyone, and the client can't tell
a slow service from a dead one. **Timeouts.** Every request has a deadline
(`timeout_s`) covering its wait and its work; past it, TimedOut (503). The
work already handed to a thread can't be cancelled and finishes, so every
write is idempotent: a client that timed out retries, and the retry finds the
write done ("unchanged").

**Readiness.** Startup opens the store (recovery replays the outbox into the
vector index), loads and warms the models, then starts maintenance. Until all
of that is done every request gets NotReady (503 + Retry-After), so a client
never sees the slow first call or an index that is still catching up.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import auth, pipeline
from .embed import ModelSpec
from .engine import Engine, word_chunker
from .extract import ExtractionFailed, ExtractionStopped, Extractor, Turn, iso_time
from .hybrid import SHIPPED as SHIPPED_FUSION, FusionConfig
from .memory import Memory, utc_now
from .rerank import RerankConfig
from .store import CheckpointBlocked, ModelChanged, SOURCES

log = logging.getLogger("memret.service")


class NotReady(Exception):
    """Still starting (or already stopping): come back shortly."""


class Overloaded(Exception):
    """Too many requests are running and waiting: refused now rather than queued without bound."""


class TimedOut(Exception):
    """The request ran past its deadline. A write may still have committed; every write is safe to retry."""


class Conflict(Exception):
    """The request contradicts what is stored, e.g. a turn that exists with different text."""


class Invalid(Exception):
    """Input the API's validation let through but the store refused (the schema is the last line of defence)."""


class Models(Protocol):
    """What the service needs from its models. LocalModels is the real one; tests use fakes."""
    spec: ModelSpec          # the embedding model: the store's vectors are this model's
    encoder: Any             # a reranker with batch_size, tokenize, forward; or None for no reranking
    cost: Any                # its CostModel (rerank.py), to keep reranking within a budget; or None

    def load(self) -> None: ...                       # load and warm up; runs on the models thread
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, query: str) -> np.ndarray: ...


@dataclass(frozen=True)
class Settings:
    home: Path                       # holds memory.sqlite and memory.index
    max_running: int = 4             # requests worked on at once
    max_waiting: int = 32            # requests waiting behind them; beyond this, refused at once
    timeout_s: float = 10.0          # deadline for a whole request, waiting included
    search_budget_ms: float = 250.0  # a search's latency target; reranking stops in time to meet it
    fusion: FusionConfig = SHIPPED_FUSION
    rerank: RerankConfig | None = None
    chunk_words: int = 200           # file chunks: ~270 bge-small tokens, inside its 512
    chunk_overlap: int = 40
    maintain_every_s: float = 5.0    # catch the vector index up and save it, at most this often
    extract_every_s: float = 5.0
    extract_batch: int = 20
    synchronous: str = "FULL"        # SQLite's: FULL survives a power cut (Phase 5)


@dataclass
class Trace:
    """One request: its id, and how long each stage took. Returned with the response and logged."""
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    timings_ms: dict[str, float] = field(default_factory=dict)
    tool: str | None = None  # the MCP tool this request called, if it was one


# The HTTP request being served, so an MCP tool (called under it, with no `request` of its own) can time its work
# into the same log line.
current_trace: ContextVar[Trace | None] = ContextVar("memret_trace", default=None)


class Admission:
    """Back-pressure: `running` slots, `waiting` places in line, and nothing beyond."""

    def __init__(self, running: int, waiting: int):
        self.running, self.waiting = running, waiting
        self._free = asyncio.Semaphore(running)
        self.queued = 0
        self.active = 0

    @asynccontextmanager
    async def slot(self, deadline: float):
        loop = asyncio.get_running_loop()
        if self._free.locked() and self.queued >= self.waiting:
            raise Overloaded(f"{self.active} requests running and {self.queued} waiting")
        self.queued += 1
        try:
            await asyncio.wait_for(self._free.acquire(), timeout=max(0.0, deadline - loop.time()))
        except TimeoutError:
            raise TimedOut("no free slot before the deadline") from None
        finally:
            self.queued -= 1
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1
            self._free.release()


class Service:
    def __init__(self, settings: Settings, models: Models, *, extractor: Extractor | None = None,
                 clock=utc_now, model_factory=None):
        """model_factory(name) -> Models: what a migration loads (an embedding model; the reranker stays)."""
        self.settings, self.models, self.extractor, self.clock = settings, models, extractor, clock
        self.model_factory = model_factory
        self.migration = None  # migrate.Migration while one is in progress or awaiting finish
        self.state = "stopped"
        self.engine: Engine | None = None
        self.memory: Memory | None = None
        self.started_at: float | None = None
        self.counts: Counter[str] = Counter()
        self._engine = ThreadPoolExecutor(1, thread_name_prefix="engine")
        self._models = ThreadPoolExecutor(1, thread_name_prefix="models")
        self._io = ThreadPoolExecutor(2, thread_name_prefix="io")
        self._admission: Admission | None = None
        self._tasks: list[asyncio.Task] = []
        self._erase_pending = False
        self._extraction_stopped: str | None = None
        self._chunker = word_chunker(settings.chunk_words, settings.chunk_overlap)

    # ----- life cycle ------------------------------------------------------------------------------

    async def start(self) -> None:
        """Phase 0's startup: store open and recovered, models loaded and warm, maintenance running; then ready."""
        self.state = "starting"
        self._admission = Admission(self.settings.max_running, self.settings.max_waiting)
        try:
            await asyncio.gather(self._call(self._models, self.models.load), self._call(self._engine, self._open))
            calibrate = getattr(self.models, "calibrate", None)
            if calibrate is not None and self.models.encoder is not None:
                # Timed alone, after the store has opened, on the store's own chunks: a cost model fitted while
                # the other thread loaded the store made every batch look too slow, and nothing was reranked.
                texts = await self._call(self._engine, self._sample_texts, 40)
                await self._call(self._models, calibrate, texts)
        except BaseException:
            self.state = "failed"
            raise
        self._tasks = [asyncio.create_task(self._maintain_loop(), name="maintain")]
        if self.extractor is not None:
            self._tasks.append(asyncio.create_task(self._extract_loop(), name="extract"))
        self.started_at = time.time()
        self.state = "ready"
        log.info("ready: %s", self.engine.recovery if self.engine else None)

    async def stop(self) -> None:
        self.state = "stopping"
        if self.migration is not None and self.migration.task is not None:
            self._tasks.append(self.migration.task)
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.engine is not None:
            await self._call(self._engine, self._close)
        for pool in (self._io, self._models, self._engine):
            pool.shutdown(wait=True)
        self.state = "stopped"

    def _open(self) -> None:  # engine thread
        home = Path(self.settings.home)
        home.mkdir(parents=True, exist_ok=True)
        self.engine = Engine.open(home / "memory.sqlite", home / "memory.index", self.models.spec,
                                  self._embed_from_engine_thread, synchronous=self.settings.synchronous)
        self.memory = Memory(self.engine, self.extractor, clock=self.clock,
                             embed_query=lambda q: self._embed_from_engine_thread([q])[0])

    def _sample_texts(self, n: int) -> list[str]:  # engine thread
        return [t for (t,) in self.engine.store.con.execute(
            "SELECT text FROM chunks WHERE id IN (SELECT id FROM chunks ORDER BY random() LIMIT ?)", (n,))]

    def _close(self) -> None:  # engine thread
        try:
            self.engine.checkpoint()  # the index file catches up, so the next start replays nothing
        finally:
            self.engine.close()
            self.engine = self.memory = None

    def _embed_from_engine_thread(self, texts: list[str]) -> np.ndarray:
        """For the few writes that embed while holding the store's thread (a memory's text, when extraction
        or a forget rebuilds it): the model still runs only on the models thread, so it is never used by
        two threads at once (a Hugging Face tokenizer isn't safe for that)."""
        return self._models.submit(self.models.embed, list(texts)).result()

    # ----- plumbing --------------------------------------------------------------------------------

    @staticmethod
    async def _call(pool: ThreadPoolExecutor, fn, *args, deadline: float | None = None, **kwargs):
        """Run fn on a pool's thread; past `deadline` (loop time) raise TimedOut. The work itself isn't
        cancelled (a thread can't be), so it finishes in the background."""
        future = asyncio.wrap_future(pool.submit(fn, *args, **kwargs))
        if deadline is None:
            return await future
        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
        except TimeoutError:
            raise TimedOut("the deadline passed while the work was running") from None

    async def _store(self, fn, *args, deadline: float | None = None, **kwargs):
        """fn on the engine thread, with SQLite's errors turned into the service's."""
        def run():
            try:
                return fn(*args, **kwargs)
            except sqlite3.IntegrityError as err:
                raise Invalid(str(err)) from err
            except sqlite3.DatabaseError as err:
                raise pipeline.StoreUnavailable(str(err)) from err
        return await self._call(self._engine, run, deadline=deadline)

    @asynccontextmanager
    async def _request(self, kind: str, trace: Trace):
        if self.state != "ready":
            self.counts["not_ready"] += 1
            raise NotReady(f"the service is {self.state}")
        loop = asyncio.get_running_loop()
        start = loop.time()
        deadline = start + self.settings.timeout_s
        try:
            async with self._admission.slot(deadline):
                trace.timings_ms["queue_ms"] = round((loop.time() - start) * 1000, 3)
                yield deadline
        except Overloaded:
            self.counts["overloaded"] += 1
            raise
        except TimedOut:
            self.counts["timed_out"] += 1
            raise
        self.counts[kind] += 1

    # ----- writes ----------------------------------------------------------------------------------

    async def ingest(self, owner: str, source: str, external_id: str, text: str, *, trace: Trace | None = None) -> dict:
        """Store a document (chunked by words, embedded, indexed). Same text again: 'unchanged'."""
        auth.require_owner(owner)
        if source not in ("file", "corpus"):
            raise Invalid(f"source must be 'file' or 'corpus' here, not {source!r}: chat turns go through remember")
        trace = trace or Trace()
        async with self._request("ingest", trace) as deadline:
            for attempt in range(3):  # a model switch between planning and committing: plan again
                t = time.perf_counter()
                pending = await self._store(lambda: self.engine.plan(self.engine.store.owner(owner), source,
                                                                     external_id, text, self._chunker), deadline=deadline)
                trace.timings_ms["plan_ms"] = _ms(t)
                doc = await self._finish(pending, trace, deadline)
                if doc is None:
                    continue
                t = time.perf_counter()
                try:
                    put = await self._store(self.engine.store.put_document, doc, deadline=deadline)
                except ModelChanged:
                    continue
                trace.timings_ms["commit_ms"] = _ms(t)
                break
            else:
                raise TimedOut("the embedding model kept changing during this write; retry it")
        return {"document_id": put.document_id, "status": put.status, "chunks": len(put.chunk_ids)}

    async def _finish(self, pending, trace: Trace, deadline: float):
        """Embed what the plan still needs, with the model the plan was made under; None if that changed."""
        models = self.models
        if pending.fingerprint != models.spec.fingerprint:
            return None
        t = time.perf_counter()
        vectors = await self._call(self._models, models.embed, list(pending.todo), deadline=deadline) \
            if pending.todo else None
        trace.timings_ms["embed_ms"] = _ms(t)
        return pending.finish(vectors)

    async def remember(self, owner: str, session_id: str, position: int, role: str, text: str, occurred_at: str,
                       *, trace: Trace | None = None) -> dict:
        """Store a chat turn; a user turn is queued for fact extraction. The same turn again: 'unchanged'."""
        auth.require_owner(owner)
        trace = trace or Trace()
        turn = Turn(session_id, position, role, text, iso_time(occurred_at))
        async with self._request("remember", trace) as deadline:
            t = time.perf_counter()

            def plan():
                owner_id = self.engine.store.owner(owner)
                row = self.memory.con.execute("SELECT text FROM turns WHERE owner_id = ? AND session_id = ? AND position = ?",
                                              (owner_id, session_id, position)).fetchone()
                if row is not None:  # remember() answers this without embedding anything
                    return owner_id, None
                return owner_id, self.engine.plan(owner_id, "chat", f"{session_id}#{position}", text, self.memory.chunker)
            for attempt in range(3):  # a model switch between planning and committing: plan again
                t = time.perf_counter()
                owner_id, pending = await self._store(plan, deadline=deadline)
                trace.timings_ms["plan_ms"] = _ms(t)
                doc = await self._finish(pending, trace, deadline) if pending is not None else None
                if pending is not None and doc is None:
                    continue
                t = time.perf_counter()
                try:
                    result = await self._store(self.memory.remember, owner_id, turn, doc=doc, deadline=deadline)
                except ModelChanged:
                    continue
                except ValueError as err:
                    raise Conflict(str(err)) from err
                trace.timings_ms["commit_ms"] = _ms(t)
                break
            else:
                raise TimedOut("the embedding model kept changing during this write; retry it")
        extraction = "skipped" if not result.queued else ("pending" if self.extractor is not None else "off")
        return {"turn_id": result.document_id, "status": result.status, "extraction": extraction}

    # ----- forgetting ------------------------------------------------------------------------------

    async def forget_document(self, owner: str, source: str, external_id: str, *, erase: bool = True,
                              trace: Trace | None = None) -> dict:
        return await self._forget("forget", trace, erase, lambda owner_id: self.engine.store.forget(
            owner_id, source, external_id).document_id is not None, owner)

    async def forget_turn(self, owner: str, session_id: str, position: int, *, erase: bool = True,
                          trace: Trace | None = None) -> dict:
        return await self._forget("forget", trace, erase, lambda owner_id: self.memory.forget_turn(
            owner_id, session_id, position).document_id is not None, owner)

    async def forget_memory(self, owner: str, memory_id: int, *, erase: bool = True, trace: Trace | None = None) -> dict:
        return await self._forget("forget", trace, erase, lambda owner_id: bool(self.memory.forget_memory(
            owner_id, memory_id)), owner)

    async def forget_owner(self, owner: str, *, erase: bool = True, trace: Trace | None = None) -> dict:
        def delete(owner_id: int) -> bool:
            self.memory.forget_owner(owner_id)
            return True
        return await self._forget("forget", trace, erase, delete, owner)

    async def _forget(self, kind: str, trace: Trace | None, erase: bool, delete, owner: str) -> dict:
        """Delete, then (erase) push the deleted bytes out of every file: the vector index file is saved without
        them and the write-ahead log is folded in and truncated. The delete is what search sees and it
        commits first; if the log can't be truncated now (a backup is reading it), maintenance retries."""
        auth.require_owner(owner)
        trace = trace or Trace()
        async with self._request(kind, trace) as deadline:
            def run():
                owner_id = self.engine.store.owner_id(owner)
                deleted = owner_id is not None and delete(owner_id)
                erased = None
                if erase and deleted:
                    self.engine.checkpoint()
                    try:
                        self.engine.store.checkpoint_wal()
                        erased = True
                    except CheckpointBlocked:
                        self._erase_pending, erased = True, False
                return deleted, erased
            t = time.perf_counter()
            deleted, erased = await self._store(run, deadline=deadline)
            trace.timings_ms["forget_ms"] = _ms(t)
        return {"deleted": bool(deleted), "erased": erased}

    # ----- reads -----------------------------------------------------------------------------------

    async def search(self, owner: str, query: str, *, k: int = 10, sources: list[str] | None = None,
                     since: str | None = None, until: str | None = None, rerank: bool = True,
                     budget_ms: float | None = None, trace: Trace | None = None) -> dict:
        """Hybrid search over an owner's documents and chat turns, reranked within the budget, every result explained."""
        auth.require_owner(owner)
        trace = trace or Trace()
        timings = trace.timings_ms
        t0 = time.perf_counter()
        budget = self.settings.search_budget_ms if budget_ms is None else budget_ms
        models = self.models
        use_rerank = rerank and models.encoder is not None and self.settings.rerank is not None
        async with self._request("search", trace) as deadline:
            vector = await self._call(self._models, pipeline.embed_query, models.embed_query, query, timings,
                                      deadline=deadline)
            n = max(k, self.settings.rerank.candidates if use_rerank else 0)
            retrieved = await self._store(self._retrieve, owner, query, vector, n, sources, since, until, timings,
                                          models.spec.fingerprint, deadline=deadline)
            planned = min(self.settings.rerank.candidates, len(retrieved.order)) if use_rerank and retrieved else 0
            scores = np.empty(0, dtype=np.float32)
            if planned:
                scores = await self._call(self._models, self._rerank, models.encoder, models.cost, query, retrieved,
                                          t0 + budget / 1000, timings, deadline=deadline)
        if retrieved is None:
            timings["total_ms"] = _ms(t0)
            return {"results": [], "degraded": [], "reranked": 0, "planned": 0, "timings_ms": timings}
        results, flags = pipeline.assemble(retrieved, scores, self.settings.rerank.weight if use_rerank else 1.0, k,
                                           planned)
        degraded = retrieved.degraded + flags
        for flag in degraded:
            self.counts[f"degraded.{flag}"] += 1
        timings["total_ms"] = _ms(t0)
        return {"results": [_result(r, retrieved.turns.get(r.chunk.document_id)) for r in results],
                "degraded": degraded, "reranked": len(scores), "planned": planned, "timings_ms": timings}

    def _rerank(self, encoder, cost, query, retrieved, deadline, timings):  # models thread
        return pipeline.rerank_scores(encoder, query, retrieved, self.settings.rerank, cost=cost, deadline=deadline,
                                      timings=timings)

    def _matching(self, vector, fingerprint: str):  # engine thread
        """The query vector, unless the model switched since it was embedded: then None (keyword only),
        never a comparison of one model's query with another model's index."""
        if vector is not None and fingerprint != self.engine.index.fingerprint:
            self.counts["model_switched_mid_search"] += 1
            return None
        return vector

    def _retrieve(self, owner: str, query: str, vector, n: int, sources, since, until, timings,
                  fingerprint: str):  # engine thread
        vector = self._matching(vector, fingerprint)
        owner_id = self.engine.store.owner_id(owner)
        if owner_id is None:
            return None
        t = time.perf_counter()
        self.engine.refresh()  # the index applies any rows written since: a write is searchable by vector at once
        timings["refresh_ms"] = _ms(t)
        allowed = None
        if sources or since or until:
            t = time.perf_counter()
            allowed = self._allowed(owner_id, sources, since, until)
            timings["filter_ms"] = _ms(t)
            if not len(allowed):
                return None
        retrieved = pipeline.retrieve(self.engine, query, vector, self.settings.fusion, n, owner_id, allowed, timings)
        chat = [c.document_id for c in retrieved.chunks.values() if c.source == "chat"]
        retrieved.turns = {row[0]: row[1:] for row in self.engine.store.con.execute(
            "SELECT document_id, session_id, position, role, occurred_at FROM turns "
            f"WHERE document_id IN ({','.join('?' * len(chat))})", chat)} if chat else {}
        return retrieved

    def _allowed(self, owner_id: int, sources, since, until) -> np.ndarray:
        """The owner's chunk ids passing the filters, sorted: both retrievers rank only these.
        Time is when the content was written: a chat turn's occurred_at, else the document's last update."""
        sql = ("SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id "
               "LEFT JOIN turns t ON t.document_id = d.id WHERE c.owner_id = ?")
        args: list = [owner_id]
        if sources:
            bad = set(sources) - set(SOURCES)
            if bad:
                raise Invalid(f"unknown sources {sorted(bad)}")
            sql += f" AND d.source IN ({','.join('?' * len(sources))})"
            args += list(sources)
        if since:
            sql, args = sql + " AND coalesce(t.occurred_at, d.updated_at) >= ?", args + [iso_time(since)]
        if until:
            sql, args = sql + " AND coalesce(t.occurred_at, d.updated_at) < ?", args + [iso_time(until)]
        return np.fromiter((r[0] for r in self.engine.store.con.execute(sql + " ORDER BY c.id", args)), dtype=np.int64)

    async def recall(self, owner: str, query: str, *, k: int = 10, as_of: str | None = None,
                     known_at: str | None = None, trace: Trace | None = None) -> dict:
        """Search the facts true at `as_of` as known at `known_at`: a superseded value can't come back."""
        auth.require_owner(owner)
        trace = trace or Trace()
        timings = trace.timings_ms
        t0 = time.perf_counter()
        models = self.models
        async with self._request("recall", trace) as deadline:
            vector = await self._call(self._models, pipeline.embed_query, models.embed_query, query, timings,
                                      deadline=deadline)

            def run():
                nonlocal vector
                vector = self._matching(vector, models.spec.fingerprint)
                owner_id = self.engine.store.owner_id(owner)
                if owner_id is None:
                    return None, {}
                view_of = self.memory.valid_chunks(owner_id, as_of=as_of, known_at=known_at)
                if not view_of:
                    return None, {}
                self.engine.refresh()
                allowed = np.array(sorted(view_of), dtype=np.int64)
                return pipeline.retrieve(self.engine, query, vector, self.settings.fusion, k, owner_id, allowed,
                                         timings), view_of
            retrieved, view_of = await self._store(run, deadline=deadline)
        if retrieved is None:
            timings["total_ms"] = _ms(t0)
            return {"memories": [], "degraded": [], "timings_ms": timings}
        results, _ = pipeline.assemble(retrieved, np.empty(0, dtype=np.float32), 1.0, k, 0)
        timings["total_ms"] = _ms(t0)
        return {"memories": [dict(_view(view_of[r.chunk.id]), score=r.score, explanation=_explain(r.explanation))
                             for r in results], "degraded": retrieved.degraded, "timings_ms": timings}

    async def facts(self, owner: str, *, as_of: str | None = None, known_at: str | None = None,
                    trace: Trace | None = None) -> dict:
        auth.require_owner(owner)
        trace = trace or Trace()
        async with self._request("facts", trace) as deadline:
            def run():
                owner_id = self.engine.store.owner_id(owner)
                return [] if owner_id is None else self.memory.facts(owner_id, as_of=as_of, known_at=known_at)
            views = await self._store(run, deadline=deadline)
        return {"facts": [_view(v) for v in views]}

    async def history(self, owner: str, slot: str, *, known_at: str | None = None, trace: Trace | None = None) -> dict:
        auth.require_owner(owner)
        trace = trace or Trace()
        async with self._request("history", trace) as deadline:
            def run():
                owner_id = self.engine.store.owner_id(owner)
                return [] if owner_id is None else self.memory.history(owner_id, slot, known_at=known_at)
            views = await self._store(run, deadline=deadline)
        return {"slot": slot, "history": [_view(v) for v in views]}

    async def health(self) -> dict:
        """Liveness and the numbers worth alerting on. Never queued behind requests; the store part
        has a short deadline of its own, so a stuck engine thread shows as busy instead of hanging this."""
        out: dict[str, Any] = {"status": self.state, "model": self.models.spec.fingerprint,
                               "reranker": None if self.models.encoder is None or self.settings.rerank is None
                               else self.settings.rerank.label(),
                               "extraction": "on" if self.extractor is not None else "off",
                               "rerank_cost_model": None if getattr(self.models, "cost", None) is None else {
                                   "fixed_ms": round(self.models.cost.fixed_ms, 3),
                                   "per_token_ms": round(self.models.cost.per_token_ms, 5),
                                   "margin": round(self.models.cost.margin, 3)},
                               "counts": dict(self.counts)}
        if self._admission is not None:
            out["admission"] = {"running": self._admission.active, "waiting": self._admission.queued,
                                "max_running": self._admission.running, "max_waiting": self._admission.waiting}
        if self.state == "ready":
            out["uptime_s"] = round(time.time() - self.started_at, 1)
            out["recovery"] = {"how": self.engine.recovery.how, "replayed": self.engine.recovery.replayed}
            loop = asyncio.get_running_loop()
            try:
                lag, pending = await self._store(lambda: (self.engine.lag(), self.memory.pending()),
                                                 deadline=loop.time() + 1.0)
                out["index_lag"] = {"rows": lag.rows, "oldest_seconds": lag.oldest_seconds}
                out["extraction_queue"] = pending
            except TimedOut:
                out["engine"] = "busy"
            if self._extraction_stopped:
                out["extraction_stopped"] = self._extraction_stopped
            if self._erase_pending:
                out["erase_pending"] = True
            if self.migration is not None:
                out["migration"] = self.migration.status()
        return out

    # ----- changing the embedding model (migrate.py) ------------------------------------------------

    async def begin_migration(self, name: str, *, batch: int = 64) -> dict:
        """Start backfilling vectors of the model called `name`; search keeps using the active one."""
        auth.require_admin()
        from .migrate import Migration
        if self.state != "ready":
            raise NotReady(f"the service is {self.state}")
        if self.model_factory is None:
            raise Invalid("this service has no model factory, so it can't load another model")
        if self.migration is not None and self.migration.state not in ("finished", "failed", "cancelled"):
            raise Conflict(f"a migration is already {self.migration.state}")
        target = self.model_factory(name)
        if target.spec.fingerprint == self.models.spec.fingerprint:
            raise Conflict(f"{name} is already the active model")
        self.migration = Migration(self, target, batch=batch)
        self.migration.task = asyncio.create_task(self.migration.run(), name="migration")
        return self.migration.status()

    def _migration(self):
        from .migrate import NotReadyToSwitch
        if self.migration is None:
            raise NotReadyToSwitch("no migration")
        return self.migration

    async def rollback_migration(self) -> dict:
        """Back to the model that was active before the switch: its vectors were kept, so only the chunks
        written since need embedding. Then switches, as a migration of its own."""
        auth.require_admin()
        from .migrate import Migration, NotReadyToSwitch
        done = self._migration()
        if done.state != "switched":
            raise NotReadyToSwitch(f"nothing to roll back: the migration is {done.state}")
        back = Migration(self, done.source)
        back.target.load = lambda: None  # still loaded: it was serving a moment ago
        self.migration = back
        back.task = asyncio.create_task(back.run(), name="migration")
        await back.task
        if back.state != "ready":
            raise NotReadyToSwitch(f"rolling back failed: {back.error}")
        return dict(await back.switch(), rolled_back_from=done.target.spec.fingerprint)

    # ----- background ------------------------------------------------------------------------------

    async def _maintain_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.maintain_every_s)
            try:
                await self._store(self._maintain)
            except Exception:  # noqa: BLE001 - maintenance must outlive one bad round; it is logged
                log.exception("maintenance failed")

    def _maintain(self) -> None:  # engine thread
        if self.engine.lag().rows:
            self.engine.checkpoint()
        if self._erase_pending:
            try:
                self.engine.store.checkpoint_wal()
                self._erase_pending = False
            except CheckpointBlocked:
                pass

    async def _extract_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.extract_every_s)
            try:
                await self.extract_once()
            except Exception:  # noqa: BLE001
                log.exception("extraction failed")

    async def extract_once(self) -> dict:
        """One round of extraction: the model is called on an io thread, never the engine thread."""
        done = Counter()
        jobs = await self._store(self.memory.due, self.settings.extract_batch)
        for job in jobs:
            try:
                found = await self._call(self._io, self.extractor.extract, job.turn, job.context, job.known)
            except ExtractionFailed as err:
                found = err
            except ExtractionStopped as err:  # a bad key or a spent budget: nothing will succeed until a human acts
                self._extraction_stopped = str(err)
                break
            done[await self._store(self.memory.finish, job, found)] += 1
        return dict(done)

    async def backup(self, dest: Path) -> dict:
        """An online backup of the database, consistent as of one moment, taken while requests are served."""
        auth.require_admin()
        from .backup import backup_database
        if self.state != "ready":
            raise NotReady(f"the service is {self.state}")
        t = time.perf_counter()
        info = await self._call(self._io, backup_database, Path(self.settings.home) / "memory.sqlite", Path(dest))
        return dict(info, seconds=round(time.perf_counter() - t, 3))


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 3)


def _explain(e: pipeline.Explanation) -> dict:
    return {"keyword_rank": e.keyword_rank, "vector_rank": e.vector_rank, "keyword_score": e.keyword_score,
            "vector_score": e.vector_score, "fused_score": e.fused_score, "rerank_score": e.rerank_score}


def _result(r: pipeline.Result, turn) -> dict:
    c = r.chunk
    out = {"text": c.text, "score": r.score,
           "provenance": {"source": c.source, "external_id": c.external_id, "document_id": c.document_id,
                          "chunk_id": c.id, "chunk": c.ordinal, "start_char": c.start_char, "end_char": c.end_char},
           "explanation": _explain(r.explanation)}
    if turn is not None:
        session_id, position, role, occurred_at = turn
        out["provenance"].update(session_id=session_id, position=position, role=role, occurred_at=occurred_at)
    return out


def _view(v) -> dict:
    return {"memory_id": v.id, "slot": v.slot or None, "value": v.value if v.slot else None, "text": v.text,
            "valid_from": v.valid_from, "valid_to": v.valid_to}
