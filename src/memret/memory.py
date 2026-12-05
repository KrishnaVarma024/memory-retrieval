"""Agent memory: chat turns in, facts that stay correct over time out.

This is Phase 0's "remember from a conversation" and "facts change" on top of
the Phase 5 store. Four things live here:

1. **Past-chat search.** Every chat turn is a document (source 'chat') with
   its time, role and session, so it is searchable like anything else, with a
   time window: search_chats.
2. **Extraction**, through the outbox pattern again. remember() stores the turn
   and queues it for extraction in one transaction. extract_pending() calls the
   extractor *outside* any transaction, then applies the facts and removes the
   queue row in one. A failure leaves the turn stored and searchable and the
   row queued, retried with exponential backoff, and given up after
   `max_attempts` (still visible in pending()). Extraction is a second consumer
   of the store with its own queue, not rows in the vector index's outbox:
   that outbox is pruned up to the index's saved position, which knows nothing
   about extraction.
3. **Facts over time.** Extraction writes *assertions* (slot, value, text,
   valid_from, recorded_at), and nothing else. Memories and their validity are
   derived from the assertions by timeline.beliefs, per slot, and stored
   (memories, memory_beliefs) so queries are plain SQL. One memory per distinct
   fact: a slot's value, or a standalone fact's normalised text. So repeating a
   fact adds evidence, never a second memory (deduplication), and a new value
   for a slot ends the old one without deleting it (supersession).
4. **Forgetting.** forget_turn deletes the turn, its assertions, and derives
   every affected slot again, in one transaction. The result, including what
   "known_at" queries answer about the past, is what it would have been had the
   turn never been said. forget_memory forgets every turn that is evidence for
   a fact: the only way to forget a fact, since the turns still say it.

Two clocks, as in timeline.py: valid time ("as_of": when it was true) and
record time ("known_at": when we learned it). Both default to now.
"""

from __future__ import annotations

import calendar
import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from . import crashpoints
from .engine import Chunker, Engine, whole
from .extract import ExtractionFailed, Extractor, Fact, Turn, iso_time, same_day
from .hybrid import SHIPPED, FusionConfig
from .store import NewDocument
from .timeline import Assertion, Belief, beliefs as derive_beliefs

Key = tuple[str, str | None]  # (slot, value) for a standalone fact (slot ''), (slot, None) for a slot


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time()))  # one clock: see store._now


def add_seconds(when: str, seconds: float) -> str:
    t = calendar.timegm(time.strptime(when, "%Y-%m-%dT%H:%M:%SZ")) + seconds
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


@dataclass(frozen=True)
class RememberResult:
    document_id: int
    status: str  # 'inserted' or 'unchanged'
    queued: bool  # waiting for extraction


@dataclass(frozen=True)
class ExtractRun:
    turns: int  # extracted successfully
    facts: int
    failed: int  # will be retried
    gave_up: int  # failed max_attempts times; left in the queue, not retried


@dataclass(frozen=True)
class ExtractJob:
    """One queued turn, with the context and known slots the extractor reads (Memory.due)."""
    turn_id: int
    attempts: int
    owner_id: int
    turn: Turn
    context: tuple[Turn, ...]
    known: tuple[str, ...]


@dataclass(frozen=True)
class MemoryView:
    id: int
    slot: str  # '' for a standalone fact
    value: str
    text: str
    valid_from: str
    valid_to: str | None  # None: still true (as known at the time asked)


@dataclass(frozen=True)
class MemoryHit:
    memory: MemoryView
    score: float


@dataclass(frozen=True)
class TurnHit:
    session_id: str
    position: int
    role: str
    occurred_at: str
    text: str
    score: float


@dataclass(frozen=True)
class ForgetTurnResult:
    document_id: int | None  # None: there was no such turn
    memories_removed: int
    memories_changed: int


def _rows(rows) -> list[tuple]:
    """Belief rows in a fixed order; None ("still") sorts after every time."""
    return sorted((tuple(r) for r in rows), key=lambda r: tuple((x is None, x or "") for x in r))


def memory_external_id(slot: str, value: str) -> str:
    return hashlib.sha256(f"{slot}\0{value}".encode("utf-8")).hexdigest()[:32]


_HOLDS = ("b.recorded_from <= :known AND (b.recorded_to IS NULL OR :known < b.recorded_to) "
          "AND b.valid_from <= :asof AND (b.valid_to IS NULL OR :asof < b.valid_to)")


class Memory:
    """Agent memory over one Engine. One thread, like the store; the engine's lock makes it the only writer."""

    def __init__(self, engine: Engine, extractor: Extractor | None = None, *,
                 embed_query: Callable[[str], np.ndarray] | None = None, clock: Callable[[], str] = utc_now,
                 chunker: Chunker = whole, extract_roles: Sequence[str] = ("user",), max_attempts: int = 5,
                 context_turns: int = 3, retry_after: float = 60.0):
        self.engine, self.store, self.extractor = engine, engine.store, extractor
        self.embed_query = embed_query or (lambda q: np.asarray(engine.embed([q]), dtype=np.float32)[0])
        self.clock, self.chunker = clock, chunker
        self.extract_roles, self.max_attempts = tuple(extract_roles), max_attempts
        self.context_turns, self.retry_after = context_turns, retry_after

    @property
    def con(self):
        return self.store.con

    # ----- writes ---------------------------------------------------------------------------------

    def remember(self, owner_id: int, turn: Turn, *, doc: NewDocument | None = None) -> RememberResult:
        """Store one chat turn and queue it for extraction, in one transaction. Turns are immutable.

        doc: the turn already chunked and embedded (Engine.plan, then Pending.finish), so a
        service can embed off the store's thread. It must be this turn's text under this
        owner; otherwise the turn is prepared here.
        """
        if turn.role not in ("user", "assistant"):
            raise ValueError(f"role must be 'user' or 'assistant', not {turn.role!r}")
        occurred = iso_time(turn.occurred_at)
        row = self.con.execute("SELECT document_id, text FROM turns WHERE owner_id = ? AND session_id = ? AND position = ?",
                               (owner_id, turn.session_id, turn.position)).fetchone()
        if row is not None:
            if row[1] != turn.text:
                raise ValueError(f"turn {turn.session_id}#{turn.position} exists with other text; forget it first")
            return RememberResult(row[0], "unchanged", False)
        external_id = f"{turn.session_id}#{turn.position}"
        if doc is None:
            doc = self.engine.prepare(owner_id, "chat", external_id, turn.text, self.chunker)
        elif (doc.owner_id, doc.source, doc.external_id, doc.text) != (owner_id, "chat", external_id, turn.text):
            raise ValueError("doc was prepared for a different turn")
        queued = turn.role in self.extract_roles
        with self.store.transaction("memory.remember"):
            put = self.store.put_in_transaction(doc)
            self.con.execute("INSERT INTO turns(document_id, owner_id, session_id, position, role, text, occurred_at) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (put.document_id, owner_id, turn.session_id, turn.position, turn.role, turn.text, occurred))
            if queued:
                self.con.execute("INSERT INTO extraction_queue(turn_id, next_try_at) VALUES (?, ?)",
                                 (put.document_id, self.clock()))
        return RememberResult(put.document_id, "inserted", queued)

    def pending(self, owner_id: int | None = None) -> dict[str, int]:
        """Queued turns: 'waiting' (will be tried) and 'given_up' (failed max_attempts times)."""
        sql = ("SELECT q.next_try_at IS NULL, count(*) FROM extraction_queue q JOIN turns t ON t.document_id = q.turn_id"
               + (" WHERE t.owner_id = ?" if owner_id is not None else "") + " GROUP BY 1")
        counts = dict(self.con.execute(sql, () if owner_id is None else (owner_id,)).fetchall())
        return {"waiting": counts.get(0, 0), "given_up": counts.get(1, 0)}

    def extract_pending(self, limit: int = 100) -> ExtractRun:
        """Extract facts from up to `limit` queued turns that are due, oldest said first.

        ExtractionFailed for one turn: counted, retried later. ExtractionStopped
        (a bad key, a spent budget) propagates: the turns stay queued.
        due() and finish() are the two halves that touch the store, so a service
        can call the extractor on another thread in between.
        """
        if self.extractor is None:
            return ExtractRun(0, 0, 0, 0)
        counts = {"done": 0, "facts": 0, "failed": 0, "gave_up": 0}
        for job in self.due(limit):
            try:
                found: Sequence[Fact] | ExtractionFailed = self.extractor.extract(job.turn, job.context, job.known)
            except ExtractionFailed as err:
                found = err
            counts[self.finish(job, found)] += 1
            if not isinstance(found, ExtractionFailed):
                counts["facts"] += len(found)
        return ExtractRun(counts["done"], counts["facts"], counts["failed"], counts["gave_up"])

    def due(self, limit: int = 100) -> list[ExtractJob]:
        """The queued turns due for extraction, oldest said first, each with what the extractor reads."""
        rows = self.con.execute(
            "SELECT q.turn_id, q.attempts, t.owner_id, t.session_id, t.position, t.role, t.text, t.occurred_at "
            "FROM extraction_queue q JOIN turns t ON t.document_id = q.turn_id "
            "WHERE q.next_try_at IS NOT NULL AND q.next_try_at <= ? ORDER BY t.occurred_at, q.turn_id LIMIT ?",
            (self.clock(), limit)).fetchall()
        jobs = []
        for turn_id, attempts, owner_id, session_id, position, role, text, occurred in rows:
            context = tuple(Turn(session_id, p, r, x, o) for p, r, x, o in reversed(self.con.execute(
                "SELECT position, role, text, occurred_at FROM turns WHERE owner_id = ? AND session_id = ? AND position < ? "
                "ORDER BY position DESC LIMIT ?", (owner_id, session_id, position, self.context_turns)).fetchall()))
            known = tuple(s for (s,) in self.con.execute(
                "SELECT DISTINCT slot FROM assertions WHERE owner_id = ? AND slot != '' ORDER BY slot", (owner_id,)))
            jobs.append(ExtractJob(turn_id, attempts, owner_id, Turn(session_id, position, role, text, occurred),
                                   context, known))
        return jobs

    def finish(self, job: ExtractJob, found: Sequence[Fact] | ExtractionFailed) -> str:
        """Apply what the extractor returned for `job`, or record its failure. Returns 'done', 'failed' or 'gave_up'.

        Safe if the turn was forgotten meanwhile: the facts are dropped (_apply checks the queue row).
        """
        if isinstance(found, ExtractionFailed):
            attempts = job.attempts + 1 if found.retry else self.max_attempts
            return "failed" if self._record_failure(job.turn_id, attempts, str(found)) else "gave_up"
        self._apply(job.owner_id, job.turn_id, job.turn, found)
        return "done"

    def _record_failure(self, turn_id: int, attempts: int, error: str) -> bool:
        """Back off exponentially; give up (next_try_at NULL) after max_attempts. True if it will be retried."""
        retry = attempts < self.max_attempts
        when = add_seconds(self.clock(), min(86400.0, self.retry_after * 2 ** (attempts - 1))) if retry else None
        with self.store.transaction("memory.extract_failed"):
            self.con.execute("UPDATE extraction_queue SET attempts = ?, next_try_at = ?, last_error = ? WHERE turn_id = ?",
                             (attempts, when, error[:500], turn_id))
        return retry

    def _apply(self, owner_id: int, turn_id: int, turn: Turn, facts: Sequence[Fact]) -> None:
        facts = [same_day(f, turn) for f in facts]
        keys = {self._key(f.slot, f.value) for f in facts}
        vectors = self._vectors([f.text for f in facts] + self._first_texts(owner_id, keys))
        recorded = self.clock()
        with self.store.transaction("memory.extract"):
            if self.con.execute("SELECT 1 FROM extraction_queue WHERE turn_id = ?", (turn_id,)).fetchone() is None:
                return  # forgotten while we were extracting
            for f in facts:
                self.con.execute("INSERT INTO assertions(owner_id, turn_id, slot, value, text, valid_from, recorded_at, corrects) "
                                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                 (owner_id, turn_id, f.slot, f.value, f.text, f.valid_from or turn.occurred_at, recorded,
                                  f.corrects))
            for key in sorted(keys, key=str):
                self._rebuild(owner_id, key, vectors)
            self.con.execute("DELETE FROM extraction_queue WHERE turn_id = ?", (turn_id,))

    def forget_turn(self, owner_id: int, session_id: str, position: int, *, erase: bool = False) -> ForgetTurnResult:
        """Forget a turn and everything derived from it, in one transaction; erase=True as in Engine.forget."""
        row = self.con.execute("SELECT document_id FROM turns WHERE owner_id = ? AND session_id = ? AND position = ?",
                               (owner_id, session_id, position)).fetchone()
        removed = changed = 0
        if row is not None:
            turn_id = row[0]
            keys = {self._key(s, v) for s, v in self.con.execute(
                "SELECT slot, value FROM assertions WHERE turn_id = ?", (turn_id,))}
            vectors = self._vectors(self._first_texts(owner_id, keys, without_turn=turn_id))
            with self.store.transaction("memory.forget"):
                self.con.execute("DELETE FROM assertions WHERE turn_id = ?", (turn_id,))
                for key in sorted(keys, key=str):
                    r, c = self._rebuild(owner_id, key, vectors)
                    removed, changed = removed + r, changed + c
                self.con.execute("DELETE FROM extraction_queue WHERE turn_id = ?", (turn_id,))
                self.con.execute("DELETE FROM turns WHERE document_id = ?", (turn_id,))
                self.store.forget_in_transaction(owner_id, "chat", f"{session_id}#{position}")
        if erase:
            self.engine.checkpoint()
            crashpoints.hit("memory.erase.saved")
            self.store.checkpoint_wal()
        return ForgetTurnResult(None if row is None else row[0], removed, changed)

    def forget_owner(self, owner_id: int, *, erase: bool = False) -> int:
        """Delete an owner and everything they ever stored, in one transaction. Returns documents deleted.

        Memories and their beliefs, assertions, queued extractions, turns, then
        every document (each through the store, so chunks, postings, shared
        embeddings' reference counts and the vector index's outbox are handled
        as for one forget), then the owner row itself. erase=True as in Engine.forget.
        """
        docs = self.con.execute("SELECT source, external_id FROM documents WHERE owner_id = ? ORDER BY id",
                                (owner_id,)).fetchall()
        with self.store.transaction("memory.forget_owner"):
            self.con.execute("DELETE FROM memory_beliefs WHERE memory_id IN (SELECT id FROM memories WHERE owner_id = ?)",
                             (owner_id,))
            self.con.execute("DELETE FROM memories WHERE owner_id = ?", (owner_id,))
            self.con.execute("DELETE FROM assertions WHERE owner_id = ?", (owner_id,))
            self.con.execute("DELETE FROM extraction_queue WHERE turn_id IN (SELECT document_id FROM turns WHERE owner_id = ?)",
                             (owner_id,))
            self.con.execute("DELETE FROM turns WHERE owner_id = ?", (owner_id,))
            for source, external_id in docs:
                self.store.forget_in_transaction(owner_id, source, external_id)
            self.con.execute("DELETE FROM owners WHERE id = ?", (owner_id,))
        if erase:
            self.engine.checkpoint()
            crashpoints.hit("memory.erase.saved")
            self.store.checkpoint_wal()
        return len(docs)

    def valid_chunks(self, owner_id: int, *, as_of: str | None = None, known_at: str | None = None
                     ) -> dict[int, MemoryView]:
        """Every chunk of a memory true at `as_of` as known at `known_at`, with its memory: what recall searches."""
        rows = self.con.execute(
            "SELECT c.id, m.id, m.slot, m.value, c.text, b.valid_from, b.valid_to FROM memories m "
            "JOIN memory_beliefs b ON b.memory_id = m.id JOIN chunks c ON c.document_id = m.document_id "
            f"WHERE m.owner_id = :owner AND {_HOLDS}", {"owner": owner_id, **self._times(as_of, known_at)}).fetchall()
        return {r[0]: MemoryView(*r[1:]) for r in rows}

    def forget_memory(self, owner_id: int, memory_id: int, *, erase: bool = False) -> list[tuple[str, int]]:
        """Forget a fact by forgetting every turn that states it (other facts from those turns go too).

        The turns are the evidence: deleting only the fact would leave it in the
        chat history, and the next extraction of those turns would bring it back.
        Returns the (session id, position) of each turn forgotten.
        """
        row = self.con.execute("SELECT slot, value FROM memories WHERE id = ? AND owner_id = ?", (memory_id, owner_id)).fetchone()
        if row is None:
            return []
        turns = self.con.execute(
            "SELECT DISTINCT t.session_id, t.position FROM assertions a JOIN turns t ON t.document_id = a.turn_id "
            "WHERE a.owner_id = ? AND a.slot = ? AND a.value = ? ORDER BY t.occurred_at", (owner_id, *row)).fetchall()
        for i, (session_id, position) in enumerate(turns):
            self.forget_turn(owner_id, session_id, position, erase=erase and i == len(turns) - 1)
        return [tuple(t) for t in turns]

    # ----- derivation -----------------------------------------------------------------------------

    @staticmethod
    def _key(slot: str, value: str) -> Key:
        return (slot, value) if slot == "" else (slot, None)

    def _assertions(self, owner_id: int, key: Key, without_turn: int | None = None) -> list[tuple]:
        slot, value = key
        sql = "SELECT id, value, text, valid_from, recorded_at, corrects FROM assertions WHERE owner_id = ? AND slot = ?"
        args: list = [owner_id, slot]
        if value is not None:
            sql, args = sql + " AND value = ?", args + [value]
        if without_turn is not None:
            sql, args = sql + " AND turn_id != ?", args + [without_turn]
        return self.con.execute(sql + " ORDER BY recorded_at, id", args).fetchall()

    def _first_texts(self, owner_id: int, keys, without_turn: int | None = None) -> list[str]:
        """The text each value's memory shows: that of its earliest-recorded assertion."""
        out = []
        for key in keys:
            seen = set()
            for _, value, text, *_ in self._assertions(owner_id, key, without_turn):
                if value not in seen:
                    seen.add(value)
                    out.append(text)
        return out

    def _vectors(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        """Vectors for these texts, from the store where it has them, embedded otherwise. Outside transactions."""
        texts = list(dict.fromkeys(texts))
        known = self.store.cached_vectors(texts)
        todo = [t for t in texts if t not in known]
        if todo:
            known.update(zip(todo, np.asarray(self.engine.embed(todo), dtype=np.float32)))
        return known

    def _rebuild(self, owner_id: int, key: Key, vectors: dict[str, np.ndarray]) -> tuple[int, int]:
        """Derive one slot's (or standalone fact's) memories from its assertions. Inside a transaction.

        Returns (memories removed, memories whose validity changed).
        """
        slot, only = key
        rows = self._assertions(owner_id, key)
        first: dict[str, str] = {}
        for _, value, text, *_ in rows:
            first.setdefault(value, text)
        by_value: dict[str, list[Belief]] = defaultdict(list)
        for b in derive_beliefs([Assertion(i, v, vf, ra, c) for i, v, _, vf, ra, c in rows]):
            by_value[b.value].append(b)
        sql = "SELECT id, value FROM memories WHERE owner_id = ? AND slot = ?" + (" AND value = ?" if only is not None else "")
        existing = dict((v, i) for i, v in self.con.execute(sql, [owner_id, slot] + ([only] if only is not None else [])))
        removed = changed = 0
        for value, text in first.items():
            doc = NewDocument(owner_id, "memory", memory_external_id(slot, value), text, [(0, len(text))],
                              vectors[text][None, :])
            put = self.store.put_in_transaction(doc)
            new_rows = _rows((b.valid_from, b.valid_to, b.recorded_from, b.recorded_to) for b in by_value[value])
            if value in existing:
                memory_id = existing[value]
                old = _rows(self.con.execute("SELECT valid_from, valid_to, recorded_from, recorded_to FROM memory_beliefs "
                                             "WHERE memory_id = ?", (memory_id,)).fetchall())
                if old == new_rows:
                    continue
                changed += 1
                self.con.execute("DELETE FROM memory_beliefs WHERE memory_id = ?", (memory_id,))
            else:
                memory_id = self.con.execute("INSERT INTO memories(owner_id, slot, value, document_id) VALUES (?, ?, ?, ?)",
                                             (owner_id, slot, value, put.document_id)).lastrowid
            self.con.executemany("INSERT INTO memory_beliefs VALUES (?, ?, ?, ?, ?)",
                                 [(memory_id, *r) for r in new_rows])
        for value, memory_id in existing.items():
            if value not in first:  # no assertion says it any more
                self.con.execute("DELETE FROM memory_beliefs WHERE memory_id = ?", (memory_id,))
                self.con.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                self.store.forget_in_transaction(owner_id, "memory", memory_external_id(slot, value))
                removed += 1
        return removed, changed

    # ----- reads ----------------------------------------------------------------------------------

    def _times(self, as_of: str | None, known_at: str | None) -> dict[str, str]:
        now = self.clock()
        return {"asof": iso_time(as_of) if as_of else now, "known": iso_time(known_at) if known_at else now}

    def _views(self, where: str, params: dict) -> list[MemoryView]:
        rows = self.con.execute(
            "SELECT m.id, m.slot, m.value, c.text, b.valid_from, b.valid_to FROM memories m "
            "JOIN memory_beliefs b ON b.memory_id = m.id JOIN chunks c ON c.document_id = m.document_id "
            f"WHERE {where} ORDER BY b.valid_from, m.id", params).fetchall()
        return [MemoryView(*r) for r in rows]

    def current(self, owner_id: int, slot: str, *, as_of: str | None = None, known_at: str | None = None) -> MemoryView | None:
        """The slot's value at `as_of`, as known at `known_at` (both default to now); None if it had none."""
        if not slot:
            raise ValueError("current() needs a slot; standalone facts are listed by facts()")
        views = self._views(f"m.owner_id = :owner AND m.slot = :slot AND {_HOLDS}",
                            {"owner": owner_id, "slot": slot, **self._times(as_of, known_at)})
        if len(views) > 1:
            raise AssertionError(f"{len(views)} values of {slot!r} hold at once")  # derivation bug: verify() would say
        return views[0] if views else None

    def history(self, owner_id: int, slot: str, *, known_at: str | None = None) -> list[MemoryView]:
        """Every value the slot has held, oldest first, as known at `known_at` (default now)."""
        known = self._times(None, known_at)["known"]
        return self._views("m.owner_id = :owner AND m.slot = :slot AND b.recorded_from <= :known "
                           "AND (b.recorded_to IS NULL OR :known < b.recorded_to)",
                           {"owner": owner_id, "slot": slot, "known": known})

    def facts(self, owner_id: int, *, as_of: str | None = None, known_at: str | None = None) -> list[MemoryView]:
        """Everything true at `as_of` as known at `known_at`: slots' current values and standalone facts."""
        return self._views(f"m.owner_id = :owner AND {_HOLDS}", {"owner": owner_id, **self._times(as_of, known_at)})

    def recall(self, owner_id: int, query: str, *, k: int = 10, as_of: str | None = None, known_at: str | None = None,
               config: FusionConfig = SHIPPED) -> list[MemoryHit]:
        """Hybrid search over the memories true at `as_of` as known at `known_at`. A superseded value can't appear."""
        # One query for the memories that hold and their chunks: no list of ids bound as parameters, which SQLite
        # caps (32,766 a statement), so an owner with more valid memories than that can still recall.
        view_of = self.valid_chunks(owner_id, as_of=as_of, known_at=known_at)
        if not view_of:
            return []
        self.engine.refresh()
        hits = self.engine.search(query, self.embed_query(query), config, k, owner_id,
                                  np.array(sorted(view_of), dtype=np.int64))
        return [MemoryHit(view_of[h.chunk.id], h.score) for h in hits]

    def search_chats(self, owner_id: int, query: str, *, k: int = 10, since: str | None = None, until: str | None = None,
                     config: FusionConfig = SHIPPED) -> list[TurnHit]:
        """Hybrid search over past chat turns said in [since, until). A long turn's chunks count once."""
        sql = "SELECT c.id, t.document_id FROM turns t JOIN chunks c ON c.document_id = t.document_id WHERE t.owner_id = ?"
        args: list = [owner_id]
        if since:
            sql, args = sql + " AND t.occurred_at >= ?", args + [iso_time(since)]
        if until:
            sql, args = sql + " AND t.occurred_at < ?", args + [iso_time(until)]
        turn_of = dict(self.con.execute(sql, args).fetchall())
        if not turn_of:
            return []
        self.engine.refresh()
        hits = self.engine.search(query, self.embed_query(query), config, k * 4, owner_id,
                                  np.array(sorted(turn_of), dtype=np.int64))
        out, seen = [], set()
        for h in hits:
            turn_id = turn_of[h.chunk.id]
            if turn_id in seen:
                continue
            seen.add(turn_id)
            s, p, r, x, o = self.con.execute("SELECT session_id, position, role, text, occurred_at FROM turns "
                                             "WHERE document_id = ?", (turn_id,)).fetchone()
            out.append(TurnHit(s, p, r, o, x, h.score))
            if len(out) == k:
                break
        return out

    # ----- checks ---------------------------------------------------------------------------------

    def verify(self) -> list[str]:
        """Derive every memory again from the assertions and compare with what's stored. [] when consistent.

        The memory equivalent of the crash harness's recount: memories and
        their validity are derived data, so they must equal a derivation from
        scratch, and every memory and turn must have its document.
        """
        problems = []
        keys = {(o, s, v if s == "" else None) for o, s, v in self.con.execute(
            "SELECT owner_id, slot, value FROM assertions UNION SELECT owner_id, slot, value FROM memories")}
        for owner_id, slot, only in sorted(keys, key=str):
            rows = self._assertions(owner_id, (slot, only))
            want: dict[str, list] = defaultdict(list)
            for b in derive_beliefs([Assertion(i, v, vf, ra, c) for i, v, _, vf, ra, c in rows]):
                want[b.value].append((b.valid_from, b.valid_to, b.recorded_from, b.recorded_to))
            texts: dict[str, str] = {}
            for _, value, text, *_ in rows:
                texts.setdefault(value, text)
            sql = ("SELECT m.id, m.value, c.text FROM memories m LEFT JOIN chunks c ON c.document_id = m.document_id "
                   "WHERE m.owner_id = ? AND m.slot = ?" + (" AND m.value = ?" if only is not None else ""))
            have = {v: (i, t) for i, v, t in self.con.execute(sql, [owner_id, slot] + ([only] if only is not None else []))}
            if set(have) != set(texts):
                problems.append(f"owner {owner_id} slot {slot!r}: memories {sorted(have)} but assertions say {sorted(texts)}")
            for value, (memory_id, text) in have.items():
                if value in texts and text != texts[value]:
                    problems.append(f"memory {memory_id}: shows {text!r}, its first assertion says {texts[value]!r}")
                got = _rows(self.con.execute("SELECT valid_from, valid_to, recorded_from, recorded_to FROM memory_beliefs "
                                             "WHERE memory_id = ?", (memory_id,)).fetchall())
                if got != _rows(want.get(value, [])):
                    problems.append(f"memory {memory_id} ({slot}={value}): stored beliefs differ from a fresh derivation")
        for (n,) in self.con.execute("SELECT count(*) FROM documents d WHERE d.source = 'memory' "
                                     "AND NOT EXISTS (SELECT 1 FROM memories m WHERE m.document_id = d.id)"):
            if n:
                problems.append(f"{n} memory documents belong to no memory")
        for (n,) in self.con.execute("SELECT count(*) FROM documents d WHERE d.source = 'chat' "
                                     "AND NOT EXISTS (SELECT 1 FROM turns t WHERE t.document_id = d.id)"):
            if n:
                problems.append(f"{n} chat documents belong to no turn")
        return problems
