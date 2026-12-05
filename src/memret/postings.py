"""The keyword index's postings, and each chunk's owner and length, kept in memory: derived from SQLite, never ahead.

Phase 5 scored BM25 straight from the postings table. At 100,000 chat turns
that is the slowest part of a search by far: a typical question shares a word
with 64,000 of them, and SQLite hands every posting back as a Python tuple,
term after term, then the owner check asks SQLite again, 500 ids at a time.
Measured on the load-test store: 119 ms at the median for keyword search
alone, against a 50 ms target for a whole search.

So the store keeps a copy in numpy arrays: for every term, the ids of the
chunks containing it (ascending) and how often; for every chunk, its owner and
its length. Scoring reads arrays instead of rows; the owner check is one
vectorised comparison. SQLite remains the only source of truth:

- The copy is built from SQLite when the store opens, so a crash loses
  nothing: there is nothing to recover, only to rebuild.
- A write changes it only after its transaction commits. The store buffers what
  a transaction adds and removes and applies it once COMMIT has returned; a
  rollback discards the buffer. So the copy is never ahead of the database, and
  between transactions it equals it exactly (check() compares them).
- If applying ever fails, the copy is dropped and the store goes back to
  reading SQLite: slower, never wrong.

The arrays hold exactly what the SQL query returned, in the same order (chunk
ids are never reused and only grow, so a new chunk is always appended at the
end), so BM25's arithmetic is unchanged: scores are equal to the last bit.

Memory: about 12 bytes a posting. The 100,000-turn load-test store has
roughly 7 million postings, so under 100 MB.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from itertools import chain

import numpy as np


class Postings:
    def __init__(self, con: sqlite3.Connection):
        n = con.execute("SELECT count(*) FROM postings").fetchone()[0]
        flat = np.fromiter(chain.from_iterable(con.execute(
            "SELECT term_id, chunk_id, tf FROM postings ORDER BY term_id, chunk_id")), dtype=np.int64, count=3 * n)
        flat = flat.reshape(-1, 3)
        self.lists: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if n:
            starts = np.concatenate([[0], np.flatnonzero(np.diff(flat[:, 0])) + 1])
            ends = np.concatenate([starts[1:], [n]])
            ids, tf = np.ascontiguousarray(flat[:, 1]), np.ascontiguousarray(flat[:, 2])
            for a, b in zip(starts.tolist(), ends.tolist()):
                self.lists[int(flat[a, 0])] = (ids[a:b], tf[a:b])
        rows = con.execute("SELECT id, owner_id, n_terms FROM chunks").fetchall()
        top = max((r[0] for r in rows), default=0)
        self.owner = np.zeros(max(1024, top + 1), dtype=np.int64)  # 0: no such chunk
        self.length = np.zeros_like(self.owner)
        if rows:
            arr = np.array(rows, dtype=np.int64)
            self.owner[arr[:, 0]], self.length[arr[:, 0]] = arr[:, 1], arr[:, 2]

    def postings(self, term_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(chunk ids ascending, tf, chunk length) for one term: what the SQL query over postings returns."""
        ids, tf = self.lists.get(term_id, (np.empty(0, np.int64), np.empty(0, np.int64)))
        return ids, tf, self.length[ids]

    def live_mask(self, chunk_ids: np.ndarray, owner_id: int | None = None) -> np.ndarray:
        ids = np.asarray(chunk_ids, dtype=np.int64)
        inside = ids < len(self.owner)
        owners = np.zeros(len(ids), dtype=np.int64)
        owners[inside] = self.owner[ids[inside]]
        return owners != 0 if owner_id is None else owners == owner_id

    def apply(self, added: list[tuple[int, int, int]], removed: list[tuple[int, int]],
              chunks_added: list[tuple[int, int, int]], chunks_removed: list[int]) -> None:
        """One committed transaction: postings (term, chunk, tf) added and (term, chunk) removed, chunks
        (id, owner, length) added and removed. Removals first: a replaced document's old chunks go, its
        new ones (higher ids) are appended."""
        gone: dict[int, list[int]] = defaultdict(list)
        for term_id, chunk_id in removed:
            gone[term_id].append(chunk_id)
        for term_id, chunk_ids in gone.items():
            ids, tf = self.lists[term_id]
            keep = ~np.isin(ids, chunk_ids)
            if keep.any():
                self.lists[term_id] = (ids[keep], tf[keep])
            else:
                del self.lists[term_id]
        new: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for term_id, chunk_id, tf in added:
            new[term_id].append((chunk_id, tf))
        for term_id, pairs in new.items():
            pairs.sort()
            add_ids = np.fromiter((c for c, _ in pairs), dtype=np.int64, count=len(pairs))
            add_tf = np.fromiter((t for _, t in pairs), dtype=np.int64, count=len(pairs))
            ids, tf = self.lists.get(term_id, (np.empty(0, np.int64), np.empty(0, np.int64)))
            if len(ids) and add_ids[0] <= ids[-1]:
                raise AssertionError(f"chunk {add_ids[0]} isn't newer than every chunk of term {term_id}")
            self.lists[term_id] = (np.concatenate([ids, add_ids]), np.concatenate([tf, add_tf]))
        if chunks_removed:
            self.owner[np.asarray(chunks_removed, dtype=np.int64)] = 0
        for chunk_id, owner_id, length in chunks_added:
            if chunk_id >= len(self.owner):
                size = max(2 * len(self.owner), chunk_id + 1)
                self.owner = np.concatenate([self.owner, np.zeros(size - len(self.owner), np.int64)])
                self.length = np.concatenate([self.length, np.zeros(size - len(self.length), np.int64)])
            self.owner[chunk_id], self.length[chunk_id] = owner_id, length

    def check(self, con: sqlite3.Connection) -> list[str]:
        """Differences from SQLite; [] when the copy equals the database."""
        fresh = Postings(con)
        problems = []
        if fresh.lists.keys() != self.lists.keys():
            problems.append(f"terms differ: {len(fresh.lists.keys() ^ self.lists.keys())} not in both")
        for term_id in fresh.lists.keys() & self.lists.keys():
            a, b = fresh.lists[term_id], self.lists[term_id]
            if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
                problems.append(f"term {term_id}: postings differ")
        n = min(len(fresh.owner), len(self.owner))
        if not (np.array_equal(fresh.owner[:n], self.owner[:n]) and not self.owner[n:].any()
                and not fresh.owner[n:].any()):
            problems.append("chunk owners differ")
        live = fresh.owner[:n] != 0
        if not np.array_equal(fresh.length[:n][live], self.length[:n][live]):
            problems.append("chunk lengths differ")
        return problems
