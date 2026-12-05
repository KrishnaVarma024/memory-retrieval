"""The vector index, kept in step with SQLite through the outbox, and its recovery.

The index is derived data: every vector in it is also in SQLite. It lives in
memory (Phase 2 kept exact search: at 57,638 vectors one matrix product is a
few milliseconds, and it is never wrong) and is saved to a file now and then,
so a restart doesn't have to rebuild it from scratch.

The file records the id of the last outbox row the index includes, and that
row's random nonce. Those two values are what make recovery simple:

    start:  load the file  ──  check it  ──  replay every outbox row after its id  ──  save  ──  prune  ──  ready
            (missing, corrupt, another model, ahead of the database, another
             history, or needing rows already pruned: rebuild from SQLite instead)

The id says how far along the database's history the file is; the nonce says
*which* history. A database restored from a backup and then written to reuses
outbox ids (and chunk ids) for different work, so an index file from before the
restore can carry an id the database has, with a different row behind it. Only
the nonce tells them apart, and then the file is rebuilt, not replayed onto.

Replay must be idempotent, because a crash can happen after some rows were
applied in memory but before the file was saved: those rows will be applied
again. "index" adds only chunks not already present (an exact index would
otherwise hold the same vector twice and return duplicate results); "unindex"
removes whatever of its chunks is present. Applying a row twice therefore
leaves the same index as applying it once.

The file is written whole to a temporary name, flushed, and renamed over the
old one, so it is always either the old version or the new one, never half of
each. A checksum at the end catches a file damaged any other way.

After a save, outbox rows the file includes are deleted (Store.prune_outbox),
up to the id the *file* records, never further: memory is lost in a crash, the
file isn't. If the process dies between saving and pruning, the rows are merely
pruned at the next checkpoint. Between consecutive rows replay also checks that
no id is missing; ids are contiguous by construction (AUTOINCREMENT, and a
rolled-back insert gives its id back), so a gap means lost work: rebuild.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import crashpoints
from .hybrid import top_depth
from .store import Store

MAGIC = b"MRVI1\n"
_HEADER_LEN = struct.Struct("<Q")


class CorruptIndex(Exception):
    """The index file can't be trusted; rebuild from SQLite."""


class OutboxGap(Exception):
    """Outbox rows the index needs are missing: replay would silently skip work."""


def full_fsync(fd: int) -> None:
    """fsync, and on macOS F_FULLFSYNC, which also empties the drive's write cache (plain fsync there doesn't)."""
    if hasattr(fcntl, "F_FULLFSYNC"):
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except OSError:
            pass  # some file systems refuse it; fall back to fsync
    os.fsync(fd)


class VectorIndex:
    """Exact inner-product search over chunk vectors, rows kept in chunk-id order.

    Keeping rows sorted by chunk id makes ties resolve to the lower id, the same
    rule BM25 and Phase 3 use with document positions.
    """

    def __init__(self, dim: int, fingerprint: str, ids: np.ndarray | None = None,
                 vectors: np.ndarray | None = None, applied: int = 0, nonce: str | None = ""):
        """applied: the last outbox row included; nonce: that row's nonce (None: a file from before nonces)."""
        self.dim, self.fingerprint, self.applied, self.nonce = dim, fingerprint, applied, nonce
        self.saved: int | None = None  # `applied` as of the last save or load: what the file on disk includes
        self.ids = np.asarray(ids if ids is not None else np.empty(0), dtype=np.int64)
        self.vectors = np.ascontiguousarray(vectors if vectors is not None else np.empty((0, dim)), dtype=np.float32)
        if self.vectors.shape != (len(self.ids), dim):
            raise ValueError(f"{len(self.ids)} ids but vectors of shape {self.vectors.shape}")
        if len(self.ids) > 1 and np.any(np.diff(self.ids) <= 0):
            raise ValueError("ids must be strictly increasing")

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, chunk_id: int) -> bool:
        i = np.searchsorted(self.ids, chunk_id)
        return bool(i < len(self.ids) and self.ids[i] == chunk_id)

    def add(self, ids: np.ndarray, vectors: np.ndarray) -> int:
        """Add the chunks not already present. Returns how many were added."""
        ids = np.asarray(ids, dtype=np.int64)
        new = ~np.isin(ids, self.ids)
        if not new.any():
            return 0
        ids, vectors = ids[new], np.asarray(vectors, dtype=np.float32)[new]
        if len(self.ids) == 0 or ids.min() > self.ids[-1]:  # the usual case: ids only grow
            order = np.argsort(ids, kind="stable")
            self.ids = np.concatenate([self.ids, ids[order]])
            self.vectors = np.ascontiguousarray(np.vstack([self.vectors, vectors[order]]))
        else:
            all_ids = np.concatenate([self.ids, ids])
            order = np.argsort(all_ids, kind="stable")
            self.ids = all_ids[order]
            self.vectors = np.ascontiguousarray(np.vstack([self.vectors, vectors])[order])
        return int(new.sum())

    def remove(self, ids: np.ndarray) -> int:
        """Remove whichever of these chunks are present. Returns how many were removed."""
        keep = ~np.isin(self.ids, np.asarray(ids, dtype=np.int64))
        removed = int((~keep).sum())
        if removed:
            self.ids, self.vectors = self.ids[keep], np.ascontiguousarray(self.vectors[keep])
        return removed

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        """Similarity of the query to every stored vector, in row (chunk-id) order."""
        return np.asarray(np.atleast_2d(query_vector), dtype=np.float32) @ self.vectors.T

    def save(self, path: Path) -> None:
        """Atomically replace the file at path with this index."""
        path = Path(path)
        header = json.dumps({"fingerprint": self.fingerprint, "dim": self.dim, "applied": self.applied,
                             "nonce": self.nonce, "count": len(self.ids)}).encode("utf-8")
        body = MAGIC + _HEADER_LEN.pack(len(header)) + header + self.ids.tobytes() + self.vectors.tobytes()
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(body)
                f.write(hashlib.sha256(body).digest())
                f.flush()
                full_fsync(f.fileno())
            crashpoints.hit("index.save.tmp_written")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        crashpoints.hit("index.save.replaced")
        _full_fsync_dir(path.parent)
        self.saved = self.applied

    @classmethod
    def load(cls, path: Path) -> VectorIndex:
        data = Path(path).read_bytes()
        if len(data) < len(MAGIC) + _HEADER_LEN.size + 32 or not data.startswith(MAGIC):
            raise CorruptIndex(f"{path}: not an index file")
        body, digest = data[:-32], data[-32:]
        if hashlib.sha256(body).digest() != digest:
            raise CorruptIndex(f"{path}: checksum mismatch")
        (n,) = _HEADER_LEN.unpack_from(body, len(MAGIC))
        start = len(MAGIC) + _HEADER_LEN.size
        meta = json.loads(body[start:start + n])
        count, dim = meta["count"], meta["dim"]
        rest = body[start + n:]
        if len(rest) != count * 8 + count * dim * 4:
            raise CorruptIndex(f"{path}: expected {count} vectors of {dim} dimensions")
        ids = np.frombuffer(rest[:count * 8], dtype=np.int64).copy()
        vecs = np.frombuffer(rest[count * 8:], dtype=np.float32).reshape(count, dim).copy()
        index = cls(dim, meta["fingerprint"], ids, vecs, meta["applied"], meta.get("nonce"))
        index.saved = index.applied
        return index


def _full_fsync_dir(folder: Path) -> None:
    """Make a rename durable: flush the folder that records it, with F_FULLFSYNC where there is one."""
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:  # not every platform can open a folder
        return
    try:
        full_fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Recovery:
    how: str  # "loaded" or "rebuilt", and why if rebuilt
    replayed: int  # outbox rows applied after loading


def recover(store: Store, path: Path) -> tuple[VectorIndex, Recovery]:
    """Load the saved index and bring it up to date with SQLite; rebuild it if the file can't be trusted."""
    crashpoints.hit("recover.begin")
    for stale in Path(path).parent.glob(Path(path).name + ".*.tmp"):
        stale.unlink(missing_ok=True)  # a save that was killed before its rename; one writer, so nobody else's
    how = "loaded"
    try:
        index = VectorIndex.load(path)
        if index.fingerprint != store.model.fingerprint or index.dim != store.model.dim:
            raise CorruptIndex("built with a different embedding model")
        _check_history(store, index)
    except FileNotFoundError:
        index, how = rebuild(store), "rebuilt: no index file"
    except (CorruptIndex, ValueError, KeyError, json.JSONDecodeError) as err:
        index, how = rebuild(store), f"rebuilt: {err}"
    crashpoints.hit("recover.loaded")
    try:
        replayed = catch_up(store, index)
    except OutboxGap as err:
        index, how, replayed = rebuild(store), f"rebuilt: {err}", 0
    crashpoints.hit("recover.replayed")
    if index.saved != index.applied:  # otherwise the file on disk is already exactly this index
        index.save(path)
        crashpoints.hit("recover.saved")
    store.prune_outbox(index.saved)
    return index, Recovery(how, replayed)


def _check_history(store: Store, index: VectorIndex) -> None:
    """Raise CorruptIndex unless the index is a prefix of this database's own outbox history."""
    last = store.last_outbox_id()
    if index.applied > last:
        # It includes work this database never issued: it belongs to another copy, e.g. before a restore.
        raise CorruptIndex(f"applied {index.applied} but the database's outbox ends at {last}")
    if index.nonce is None:
        raise CorruptIndex("written before outbox rows had nonces, so its history can't be checked")
    if index.applied == 0 and len(index):
        raise CorruptIndex("it holds vectors but includes no outbox row")
    expected = store.history_nonce(index.applied)
    if expected is None:
        raise CorruptIndex(f"it needs the outbox rows after {index.applied}, "
                           f"but rows through {store.pruned_through()} were pruned")
    if expected != index.nonce:
        raise CorruptIndex(f"a different history: outbox row {index.applied} isn't the one it includes")


def rebuild(store: Store) -> VectorIndex:
    """A fresh index from every vector in SQLite, as of one snapshot."""
    ids, vectors, last, nonce = store.snapshot_vectors()
    return VectorIndex(store.model.dim, store.model.fingerprint, ids, vectors, applied=last, nonce=nonce)


def catch_up(store: Store, index: VectorIndex, *, batch: int = 10_000, model_id: int | None = None) -> int:
    """Apply every outbox row after index.applied, in order. Returns how many rows were applied.

    Consecutive 'index' rows are applied together: their vectors are read in one go and added
    in one step, because adding re-sorts the whole matrix. An 'unindex' row applies whatever
    is pending first, so order is kept. Chunk ids are never reused, so a chunk that was added
    and removed in the same stretch simply has no vector left to add.

    Raises OutboxGap if a row the index needs is missing, before applying anything of that batch.
    model_id: catch up an index of another model than the active one (a migration's candidate).
    """
    def vectors(ids):
        return store.vectors(ids) if model_id is None else store.vectors(ids, model_id, index.dim)

    if index.applied < store.pruned_through():
        # The rows after `applied` were pruned. Without this check, when *every* later row is gone, the
        # loop below finds nothing to read and reports success: the index would silently miss chunks.
        # The live index can't get here (pruning never passes its saved position); a migration's candidate can.
        raise OutboxGap(f"outbox rows after {index.applied} were pruned (through {store.pruned_through()})")
    total = 0
    while True:
        rows = store.outbox_after(index.applied, batch)
        if not rows:
            return total
        for expected, row in enumerate(rows, start=index.applied + 1):
            if row.id != expected:
                raise OutboxGap(f"outbox row {expected} is missing (the next one is {row.id})")
        pending: list[int] = []
        for row in rows:
            if row.op == "index":
                pending.extend(row.chunks)
                continue
            if pending:
                index.add(*vectors(pending))  # chunks deleted since have no vector: nothing to add
                pending = []
            index.remove(np.asarray(row.chunks, dtype=np.int64))
        if pending:
            index.add(*vectors(pending))
        index.applied, index.nonce = rows[-1].id, rows[-1].nonce
        crashpoints.hit("worker.applied")
        total += len(rows)


def checkpoint(store: Store, index: VectorIndex, path: Path, *, prune_limit: int | None = None) -> int:
    """What the background worker does: catch up, save the file, then prune what the file includes.

    Saves whenever the file is behind memory, not only when this call applied
    rows: a save that failed last time (a full disk) is retried here. Returns
    how many outbox rows were applied.
    """
    applied = catch_up(store, index)
    if index.saved != index.applied:
        index.save(path)
        crashpoints.hit("worker.saved")
    if index.saved is not None:  # prune_limit: rows a migration's candidate index still needs are kept
        store.prune_outbox(index.saved if prune_limit is None else min(index.saved, prune_limit))
    return applied


def dense_candidates(store: Store, index: VectorIndex, query_vector: np.ndarray, depth: int,
                     owner_id: int | None = None, allowed: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The `depth` best live chunks by cosine, and every indexed chunk's score.

    A vector whose chunk was deleted but not yet unindexed is skipped here, so
    it can't take a place in the top `depth` from a live chunk. `allowed`
    (sorted chunk ids) limits the search to those chunks, e.g. the memories
    valid at some time; only they are ranked, so none of the `depth` places
    goes to a chunk outside it.
    Returns (chunk ids best first, their scores, the score of every row of the index).
    """
    scores = index.scores(query_vector)[0] if len(index) else np.empty(0, dtype=np.float32)
    pool = np.arange(len(index)) if allowed is None else np.flatnonzero(np.isin(index.ids, allowed))
    want, picked = depth, np.empty(0, dtype=np.int64)
    while len(pool):
        rows = pool[top_depth(scores[pool], min(want, len(pool)))]
        live = store.live(index.ids[rows].tolist(), owner_id)
        picked = np.array([r for r in rows if int(index.ids[r]) in live], dtype=np.int64)
        if len(picked) >= depth or len(rows) == len(pool):
            break
        want = 2 * want + (depth - len(picked))  # some were dead or another owner's: look further
    picked = picked[:depth]
    return index.ids[picked], scores[picked], scores
