"""Switching embedding models without downtime: backfill, compare, switch in one step, roll back.

A better embedding model comes out. Its vectors can't be compared with the old
one's, so every chunk needs a new vector, and search must keep working while
they are computed. Real teams hit this; the store was built for it (Phase 5's
schema keys every vector by (chunk, model) and gives each model a status).

    begin      register the new model ('backfilling') and load it on an io thread, so loading
               never stalls the models thread that embeds queries
    backfill   chunks without a new vector, a batch at a time: read (engine thread), embed
               (models thread), store (engine thread). Requests run between batches; search
               keeps using the old model the whole time. Writes keep storing only the old
               model's vectors: the backfill comes back for them, so writes pay nothing extra
    build      a candidate index from one read snapshot, through a connection of its own on an
               io thread, taken only when that snapshot has no chunk without a new vector.
               From here the outbox isn't pruned, so the candidate can catch up later
    compare    the same queries through both models, judged if you give relevant documents
    switch     one step on the engine thread: embed the few chunks written since (the step
               converges however busy writes are), catch the candidate up on the outbox, mark
               the new model active in one transaction, swap the index and the embedder
    roll back  the same, back to the old model: its vectors were kept, so only chunks written
               after the switch need embedding
    finish     retire the old model: delete its vectors, a batch per transaction

Two races are closed rather than hoped away. A search whose query was embedded
by the old model just before the switch would compare it against the new
index; the service notices the fingerprints differ and answers keyword-only
for that one request. A write planned and embedded under one model and
committed under the other would mix two models' vectors; the store refuses it
(ModelChanged) and the service plans it again.

A migration lives in the service's memory. If the process stops mid-way, the
vectors backfilled so far are kept (they are rows like any other) and a new
migration to the same model resumes where it left off.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embed import ModelSpec
from .metrics import ndcg_at_k, recall_at_k
from .store import Store
from .vector_store import VectorIndex


def snapshot_index(db_path: Path, model: ModelSpec, model_id: int) -> VectorIndex | None:
    """A candidate index for `model` from one read snapshot, through a connection of its own.

    None if, in that snapshot, some chunk has no vector of this model yet: the
    index would then miss chunks whose outbox rows it has already passed.
    """
    con = sqlite3.connect(db_path, isolation_level=None)
    try:
        con.execute("BEGIN")
        try:
            if con.execute(f"SELECT count(*) {Store._MISSING}", (model_id,)).fetchone()[0]:
                return None
            rows = con.execute(
                "SELECT ce.chunk_id, ec.vector FROM chunk_embeddings ce JOIN embedding_cache ec ON ec.key = ce.cache_key "
                "WHERE ce.model_id = ? ORDER BY ce.chunk_id", (model_id,)).fetchall()
            seq = con.execute("SELECT seq FROM sqlite_sequence WHERE name = 'outbox'").fetchone()
            last = seq[0] if seq else 0
            through, pruned_nonce = con.execute("SELECT through, nonce FROM outbox_pruned").fetchone()
            row = con.execute("SELECT nonce FROM outbox WHERE id = ?", (last,)).fetchone()
            nonce = pruned_nonce if last == through else (row[0] if row else None)
        finally:
            con.execute("COMMIT")
    finally:
        con.close()
    if nonce is None:
        raise RuntimeError(f"outbox row {last} is neither in the outbox nor the last row pruned")
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    mat = (np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows
           else np.empty((0, model.dim), dtype=np.float32))
    return VectorIndex(model.dim, model.fingerprint, ids, mat, applied=last, nonce=nonce)


class NotReadyToSwitch(Exception):
    """The candidate index isn't built yet (still backfilling), or there is no migration."""


@dataclass
class Query:
    owner: str
    text: str
    relevant: tuple[str, ...] = ()  # external ids of the documents that answer it; empty: not judged


class Migration:
    """One migration in a running service, from its active model to `target` (a Models without a reranker)."""

    def __init__(self, service, target, *, batch: int = 64):
        self.service, self.target, self.batch = service, target, batch
        self.source = service.models
        self.state = "starting"
        self.model_id: int | None = None
        self.backfilled = 0
        self.rounds = 0
        self.candidate: VectorIndex | None = None
        self.started = time.time()
        self.switched_at: float | None = None
        self.switch_ms: float | None = None
        self.error: str | None = None
        self.task: asyncio.Task | None = None

    def status(self) -> dict:
        return {"from": self.source.spec.fingerprint, "to": self.target.spec.fingerprint, "state": self.state,
                "backfilled": self.backfilled, "rounds": self.rounds, "seconds": round(time.time() - self.started, 1),
                "candidate_chunks": None if self.candidate is None else len(self.candidate),
                "switch_ms": self.switch_ms, "error": self.error}

    async def run(self) -> None:
        """Load the target, backfill, build the candidate. Ends in 'ready' (or 'failed')."""
        s = self.service
        try:
            self.state = "loading"
            await s._call(s._io, self.target.load)
            self.model_id = await s._store(s.engine.store.register_model, self.target.spec)
            while True:
                self.state = "backfilling"
                await self._backfill()
                self.state = "building"
                await s._store(self._hold_pruning)
                self.candidate = await s._call(s._io, snapshot_index, Path(s.settings.home) / "memory.sqlite",
                                               self.target.spec, self.model_id)
                if self.candidate is not None:
                    break  # writes landed between the last batch and the snapshot: backfill them first
            self.state = "ready"
        except asyncio.CancelledError:
            self.state = "cancelled"
            await s._store(self._release_pruning)
            raise
        except Exception as err:  # noqa: BLE001 - reported in the status; the old model keeps serving
            self.state, self.error = "failed", f"{type(err).__name__}: {err}"
            await s._store(self._release_pruning)

    async def _backfill(self) -> None:
        s = self.service
        while True:
            todo = await s._store(s.engine.store.missing_embeddings, self.model_id, self.batch)
            if not todo:
                return
            vectors = await s._call(s._models, self.target.embed, [t for _, t in todo])
            self.backfilled += await s._store(s.engine.store.add_embeddings, self.target.spec, self.model_id,
                                              [(c, t, v) for (c, t), v in zip(todo, vectors)])
            self.rounds += 1

    def _hold_pruning(self) -> None:  # engine thread: keep every outbox row from now on
        s = self.service
        s.engine.prune_limit = s.engine.store.pruned_through()

    def _release_pruning(self) -> None:
        self.service.engine.prune_limit = None

    async def compare(self, queries: list[Query], k: int = 10) -> dict:
        """Each query through the active model and through the candidate, same BM25, same fusion.

        With relevant documents: nDCG@k and recall@k of each, and on how many
        queries the candidate is better, worse or tied. Without: only how much the
        two top k overlap, which says how different, not which is better.
        """
        if self.candidate is None:
            raise NotReadyToSwitch(f"the candidate index isn't built yet ({self.state})")
        s = self.service
        rows = []
        for q in queries:
            old_v = await s._call(s._models, self.source.embed_query, q.text)
            new_v = await s._call(s._models, self.target.embed_query, q.text)
            old_ids, new_ids = await s._store(self._both, q, old_v, new_v, k)
            row = {"query": q.text, "overlap": len(set(old_ids) & set(new_ids)) / k}
            if q.relevant:
                judged = dict.fromkeys(q.relevant, 1)
                for name, got in (("old", old_ids), ("new", new_ids)):
                    row[f"{name}_ndcg"] = float(ndcg_at_k(got, judged, k))
                    row[f"{name}_recall"] = float(recall_at_k(got, judged, k))
            rows.append(row)
        out = {"queries": len(rows), "k": k, "mean_overlap": float(np.mean([r["overlap"] for r in rows])) if rows else None}
        judged = [r for r in rows if "new_ndcg" in r]
        if judged:
            diff = [r["new_ndcg"] - r["old_ndcg"] for r in judged]
            out.update(judged=len(judged),
                       old_ndcg=float(np.mean([r["old_ndcg"] for r in judged])),
                       new_ndcg=float(np.mean([r["new_ndcg"] for r in judged])),
                       old_recall=float(np.mean([r["old_recall"] for r in judged])),
                       new_recall=float(np.mean([r["new_recall"] for r in judged])),
                       better=sum(d > 1e-12 for d in diff), worse=sum(d < -1e-12 for d in diff),
                       tied=sum(abs(d) <= 1e-12 for d in diff))
        return out

    def _both(self, q: Query, old_v, new_v, k: int):  # engine thread
        from .hybrid import fuse_scored
        e = self.service.engine
        owner_id = e.store.owner_id(q.owner)
        if owner_id is None:
            return [], []
        fusion = self.service.settings.fusion
        keyword = e.keyword_candidates(q.text, fusion.depth, owner_id)
        out = []
        for vector, index in ((old_v, None), (new_v, self.candidate)):
            vec = e.vector_candidates(vector, fusion.depth, owner_id, index=index)
            ids, _ = fuse_scored(e.combine(keyword, vec, vector, fusion.depth, index=index), fusion, k)
            chunks = e.store.chunks(ids.tolist())
            docs = [chunks[int(i)].external_id for i in ids if int(i) in chunks]
            out.append(list(dict.fromkeys(docs)))  # a document ranks where its best chunk does
        return out[0], out[1]

    async def switch(self) -> dict:
        if self.candidate is None or self.state != "ready":
            raise NotReadyToSwitch(f"the migration is {self.state}; switch once it is ready")
        s = self.service
        t = time.perf_counter()
        info = await s._store(self._switch_step)
        self.switch_ms = round((time.perf_counter() - t) * 1000, 1)
        self.state, self.switched_at = "switched", time.time()
        return dict(info, switch_ms=self.switch_ms)

    def _switch_step(self) -> dict:  # engine thread: nothing else touches the store while this runs
        s = self.service
        store = s.engine.store
        late = 0
        while todo := store.missing_embeddings(self.model_id, 1000):  # written since the snapshot
            vectors = s._models.submit(self.target.embed, [t for _, t in todo]).result()
            late += store.add_embeddings(self.target.spec, self.model_id,
                                         [(c, t, v) for (c, t), v in zip(todo, vectors)])
        self.target.encoder, self.target.cost = self.source.encoder, self.source.cost  # the reranker stays
        s.engine.switch_model(self.target.spec, s._embed_from_engine_thread, self.candidate)
        s.models = self.target
        s.engine.prune_limit = None
        return {"active": self.target.spec.fingerprint, "embedded_at_switch": late,
                "chunks": len(s.engine.index)}

    async def finish(self) -> dict:
        """Delete the previous model's vectors. After this there is no rolling back without a full backfill."""
        if self.state != "switched":
            raise NotReadyToSwitch(f"the migration is {self.state}; finish after switching")
        s = self.service
        old_id = await s._store(lambda: next(m["id"] for m in s.engine.store.embedding_models()
                                             if m["name"] == self.source.spec.fingerprint))
        deleted = await s._store(s.engine.store.retire_model, old_id)
        self.state = "finished"
        return {"retired": self.source.spec.fingerprint, "vectors_deleted": deleted}
