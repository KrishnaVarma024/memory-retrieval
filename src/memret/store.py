"""The durable store: one SQLite file is the only source of truth.

Phases 1 to 4 rebuilt every index in memory on each run. From here on,
documents, chunks, the keyword index, embeddings and a log of pending
vector-index work live in one SQLite database. Everything else (the in-memory
vector index, any cache) is derived from it and can be rebuilt from it. When
SQLite and anything else disagree, SQLite wins.

One write is one transaction. Storing a document inserts the document, its
chunks, their keyword-index postings, their embeddings and an outbox row
("add these chunks to the vector index"), then commits. Either all of it is on
disk or none of it is. The vector index is not updated inside the transaction:
a worker applies outbox rows afterwards (vector_store.py). That gap is safe
because a search looks every vector hit up in SQLite and drops the ones whose
chunk is gone, so a lagging index can miss a new chunk for a moment but can
never return a deleted one.

    put_document:  BEGIN IMMEDIATE ─ document ─ chunks ─ postings ─ embeddings ─ outbox(index) ─ COMMIT
    forget:        BEGIN IMMEDIATE ─ postings out ─ embeddings out ─ chunks out ─ document out ─ outbox(unindex) ─ COMMIT
    prune_outbox:  BEGIN IMMEDIATE ─ outbox rows the saved index includes out ─ record how far ─ COMMIT

Decisions worth knowing (docs/design/05-storage.md has the alternatives):

- The keyword index is our own postings table, not SQLite's FTS5. FTS5's BM25
  has fixed parameters and its own tokenizer; measured, its top 10 equals our
  BM25's for 5% of SciFact queries, 21% of NFCorpus's and 1 of 648 FiQA's
  (reports/phase5/fts5.md). Postings scored with Phase 1's formula reproduce
  Phase 3 exactly.
- Chunk and outbox ids use AUTOINCREMENT, so an id is never reused. Without it,
  SQLite can hand a deleted chunk's id to a new chunk; until the vector index
  catches up, it still holds the old vector under that id, and search would
  score the new text with it. (Replay applies the delete before the add, so it
  heals; the harm is the gap.) Outbox ids must never repeat either: the index's
  record of "every row up to this id" would otherwise skip a new row.
- Every outbox row carries a random nonce. The vector index file records the
  id *and* nonce of the last row it includes, so recovery can tell an index
  that is merely behind from one written by a different history of this
  database (a restore from backup rewinds the ids, so ids alone can't).
- Outbox rows the saved index includes are deleted (prune_outbox), and how far
  that went is recorded, so recovery knows when an index needs rows that are gone.
- Embeddings are content-addressed with reference counts: identical text shares
  one vector, and a vector is deleted when its last chunk is.
- Embedding happens before BEGIN, never inside: a transaction holds the one
  write lock, and slow work inside it would block every other writer.
- secure_delete is on, so a deleted row's bytes are overwritten, not just
  unlinked; forget() can also checkpoint the write-ahead log, where an old copy
  of the page would otherwise survive.
- synchronous=FULL with fullfsync: a commit returns only after the log is on
  the disk itself. On macOS plain fsync() stops at the drive's cache, which a
  power cut empties; F_FULLFSYNC flushes it too. Linux ignores the setting.
"""

from __future__ import annotations

import hashlib
import calendar
import json
import secrets
import sqlite3
import time
import unicodedata
from collections import Counter
from itertools import chain
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import crashpoints
from .embed import ModelSpec
from .postings import Postings
from .text import DEFAULT, Analyzer

SCHEMA_VERSION = 3
SOURCES = ("file", "chat", "memory", "corpus")

SCHEMA = """
CREATE TABLE owners (
  id          INTEGER PRIMARY KEY,
  external_id TEXT NOT NULL UNIQUE,
  created_at  TEXT NOT NULL
);

CREATE TABLE documents (
  id           INTEGER PRIMARY KEY,
  owner_id     INTEGER NOT NULL REFERENCES owners(id),
  source       TEXT NOT NULL CHECK (source IN ('file', 'chat', 'memory', 'corpus')),
  external_id  TEXT NOT NULL,
  content_hash TEXT NOT NULL,           -- sha256 of the NFC-normalised text
  created_at   TEXT NOT NULL,
  updated_at   TEXT NOT NULL,
  UNIQUE (owner_id, source, external_id) -- one live version per document
);

CREATE TABLE chunks (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,  -- never reused: see the module docstring
  document_id INTEGER NOT NULL REFERENCES documents(id),
  owner_id    INTEGER NOT NULL REFERENCES owners(id),  -- copied so filters need no join
  ordinal     INTEGER NOT NULL,
  start_char  INTEGER NOT NULL,
  end_char    INTEGER NOT NULL CHECK (end_char >= start_char),
  text        TEXT NOT NULL,
  text_hash   TEXT NOT NULL,
  n_terms     INTEGER NOT NULL CHECK (n_terms >= 0),  -- analysed length, for BM25
  UNIQUE (document_id, ordinal)
);
CREATE INDEX chunks_owner ON chunks(owner_id);

-- The keyword index: for every term, the chunks containing it and how often.
CREATE TABLE terms (
  id   INTEGER PRIMARY KEY,
  term TEXT NOT NULL UNIQUE,
  df   INTEGER NOT NULL CHECK (df > 0)    -- a term no chunk contains is deleted, not kept at 0
);
CREATE TABLE postings (
  term_id  INTEGER NOT NULL REFERENCES terms(id),
  chunk_id INTEGER NOT NULL REFERENCES chunks(id),
  tf       INTEGER NOT NULL CHECK (tf > 0),
  n_terms  INTEGER NOT NULL,              -- the chunk's length, copied so scoring needs no join
  PRIMARY KEY (term_id, chunk_id)
) WITHOUT ROWID;
CREATE INDEX postings_chunk ON postings(chunk_id);
CREATE TABLE collection_stats (
  id          INTEGER PRIMARY KEY CHECK (id = 1),
  chunks      INTEGER NOT NULL,
  nonempty    INTEGER NOT NULL,           -- chunks with at least one term: BM25's N
  total_terms INTEGER NOT NULL
);
INSERT INTO collection_stats VALUES (1, 0, 0, 0);

CREATE TABLE embedding_models (
  id       INTEGER PRIMARY KEY,
  name     TEXT NOT NULL,
  revision TEXT NOT NULL,
  dim      INTEGER NOT NULL CHECK (dim > 0),
  status   TEXT NOT NULL CHECK (status IN ('backfilling', 'active', 'retired')),
  UNIQUE (name, revision)
);
-- A rowid table on purpose: in a WITHOUT ROWID table a row over ~1 KB (a 384-d vector is 1.5 KB)
-- spills into an overflow page of its own, which made this table 3x the size of its vectors.
CREATE TABLE embedding_cache (
  key       TEXT PRIMARY KEY,             -- sha256(fingerprint, NUL, text), as in Phase 2's cache
  model_id  INTEGER NOT NULL REFERENCES embedding_models(id),
  vector    BLOB NOT NULL,                -- float32 x dim
  ref_count INTEGER NOT NULL CHECK (ref_count > 0)
);
CREATE TABLE chunk_embeddings (
  chunk_id  INTEGER NOT NULL REFERENCES chunks(id),
  model_id  INTEGER NOT NULL REFERENCES embedding_models(id),
  cache_key TEXT NOT NULL REFERENCES embedding_cache(key),
  PRIMARY KEY (chunk_id, model_id)
) WITHOUT ROWID;

-- Work the vector index still has to do, in the order it happened.
CREATE TABLE outbox (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  op         TEXT NOT NULL CHECK (op IN ('index', 'unindex')),
  payload    TEXT NOT NULL,               -- JSON: {"chunks": [ids]}
  created_at TEXT NOT NULL,
  nonce      TEXT NOT NULL CHECK (length(nonce) = 16)  -- random: two histories differ here at the same id
);
-- Rows up to `through` are in the saved vector index and were deleted; `nonce` was row `through`'s.
CREATE TABLE outbox_pruned (
  id      INTEGER PRIMARY KEY CHECK (id = 1),
  through INTEGER NOT NULL,
  nonce   TEXT NOT NULL
);
INSERT INTO outbox_pruned VALUES (1, 0, '');
""" + "\n"  # Phase 6's tables follow (MEMORY_SCHEMA), so a new database is version 3 in one go


# Phase 6: agent memory. Added by migration 2 -> 3, so an existing store keeps everything it has.
MEMORY_SCHEMA = """
-- A chat turn is a document (source 'chat'); this is what it has beyond its chunks.
CREATE TABLE turns (
  document_id INTEGER PRIMARY KEY REFERENCES documents(id),
  owner_id    INTEGER NOT NULL REFERENCES owners(id),
  session_id  TEXT NOT NULL,
  position    INTEGER NOT NULL CHECK (position >= 0),
  role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
  text        TEXT NOT NULL,
  occurred_at TEXT NOT NULL,              -- when it was said: the default valid time of what it states
  UNIQUE (owner_id, session_id, position)
);
CREATE INDEX turns_time ON turns(owner_id, occurred_at);

-- Turns waiting for fact extraction: an outbox with its own consumer (the vector index has the other).
CREATE TABLE extraction_queue (
  turn_id     INTEGER PRIMARY KEY REFERENCES turns(document_id),
  attempts    INTEGER NOT NULL DEFAULT 0,
  next_try_at TEXT,                       -- NULL: gave up after too many failures
  last_error  TEXT
);

-- What extraction found: the log every memory is derived from (timeline.py).
CREATE TABLE assertions (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  owner_id    INTEGER NOT NULL REFERENCES owners(id),
  turn_id     INTEGER NOT NULL REFERENCES turns(document_id),
  slot        TEXT NOT NULL,              -- e.g. 'home_city'; '' for a standalone fact
  value       TEXT NOT NULL,              -- normalised: equal values say the same thing
  text        TEXT NOT NULL,              -- the fact as extracted: what search shows
  valid_from  TEXT NOT NULL,              -- valid time
  recorded_at TEXT NOT NULL,              -- record time
  corrects    TEXT                        -- a correction: the value it says was wrong (timeline rule 0); else NULL
);
CREATE INDEX assertions_turn ON assertions(turn_id);
CREATE INDEX assertions_key ON assertions(owner_id, slot, value);

-- One searchable document per distinct fact: a slot's value, or a standalone fact.
CREATE TABLE memories (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  owner_id    INTEGER NOT NULL REFERENCES owners(id),
  slot        TEXT NOT NULL,
  value       TEXT NOT NULL,
  document_id INTEGER NOT NULL UNIQUE REFERENCES documents(id),
  UNIQUE (owner_id, slot, value)
);
-- When each memory held (valid time), as believed over record time. Derived: timeline.beliefs.
CREATE TABLE memory_beliefs (
  memory_id     INTEGER NOT NULL REFERENCES memories(id),
  valid_from    TEXT NOT NULL,
  valid_to      TEXT,
  recorded_from TEXT NOT NULL,
  recorded_to   TEXT
);
CREATE INDEX memory_beliefs_memory ON memory_beliefs(memory_id);
"""

# Version 1 (Phase 5 as first merged) to 2: outbox rows get nonces, done_at goes, pruning is recorded.
# SQLite can't add a NOT NULL CHECKed column to rows that exist, so the outbox table is rebuilt, and
# its AUTOINCREMENT counter carried over by hand (dropping a table drops its sqlite_sequence row).
MIGRATE_1_TO_2 = """
CREATE TABLE outbox_v2 (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  op         TEXT NOT NULL CHECK (op IN ('index', 'unindex')),
  payload    TEXT NOT NULL,               -- JSON: {"chunks": [ids]}
  created_at TEXT NOT NULL,
  nonce      TEXT NOT NULL CHECK (length(nonce) = 16)  -- random: two histories differ here at the same id
);
INSERT INTO outbox_v2(id, op, payload, created_at, nonce)
  SELECT id, op, payload, created_at, lower(hex(randomblob(8))) FROM outbox ORDER BY id;
DROP INDEX outbox_pending;
DROP TABLE outbox;
ALTER TABLE outbox_v2 RENAME TO outbox;
CREATE TABLE outbox_pruned (
  id      INTEGER PRIMARY KEY CHECK (id = 1),
  through INTEGER NOT NULL,
  nonce   TEXT NOT NULL
);
INSERT INTO outbox_pruned VALUES (1, 0, '');
"""


class CheckpointBlocked(Exception):
    """The write-ahead log couldn't be folded in and truncated: another connection is reading it."""


class ModelMismatch(Exception):
    """The store is opened with an embedding model that isn't its active one.

    Its vectors are another model's: searching them with this model's query
    vectors compares two different spaces. (Before Phase 7 this silently
    registered a second active model, and search ran over only the chunks
    written since.) Open it with its active model, or migrate (migrate.py)."""


class ModelChanged(Exception):
    """A document was embedded with a model that is no longer the active one (a switch happened meanwhile)."""


def content_hash(text: str) -> str:
    """Identity of a text: the same characters, in any Unicode normal form, hash the same."""
    return hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()


def cache_key(fingerprint: str, text: str) -> str:
    """The key Phase 2's file cache uses, as hex, so its vectors can be carried over."""
    return hashlib.sha256(fingerprint.encode("utf-8") + b"\x00" + text.encode("utf-8")).hexdigest()


TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"  # UTC, whole seconds


def _now() -> str:
    # time.gmtime() with no argument reads C time(NULL), the kernel's coarse clock, which can still
    # show the last second for a few ms after time.time() has moved on. Pass time.time() so every
    # timestamp here comes from one clock.
    return time.strftime(TIME_FORMAT, time.gmtime(time.time()))


@dataclass(frozen=True)
class PutResult:
    document_id: int
    status: str  # "inserted", "unchanged" or "replaced"
    chunk_ids: tuple[int, ...]  # the document's chunks after the call
    removed: tuple[int, ...] = ()  # chunks of the old version, for "replaced"


@dataclass(frozen=True)
class ForgetResult:
    document_id: int | None  # None: there was no such document
    removed: tuple[int, ...] = ()


@dataclass(frozen=True)
class StoredChunk:
    id: int
    document_id: int
    owner_id: int
    ordinal: int
    start_char: int
    end_char: int
    text: str
    external_id: str
    source: str = ""  # the document's source: 'file', 'chat', 'memory' or 'corpus'


@dataclass(frozen=True)
class OutboxRow:
    id: int
    op: str
    chunks: tuple[int, ...]
    nonce: str


@dataclass(frozen=True)
class NewDocument:
    """One document to store: its text, the character span of each chunk, and one vector per chunk."""

    owner_id: int
    source: str
    external_id: str
    text: str
    spans: Sequence[tuple[int, int]]
    vectors: np.ndarray
    fingerprint: str | None = None  # the model the vectors came from; checked against the active one if given


class Store:
    """The SQLite database behind the memory framework. One connection, one thread."""

    def __init__(self, path: str | Path, model: ModelSpec, *, analyzer: Analyzer = DEFAULT,
                 synchronous: str = "FULL", secure_delete: bool = True, fullfsync: bool | None = None,
                 postings_in_memory: bool = False):
        """fullfsync: on macOS, plain fsync() leaves the write in the drive's cache, where a power cut
        loses it; F_FULLFSYNC flushes the cache too. Default: on whenever synchronous is FULL or EXTRA.
        Elsewhere SQLite ignores it."""
        if synchronous not in ("OFF", "NORMAL", "FULL", "EXTRA"):
            raise ValueError(f"unknown synchronous mode {synchronous!r}")
        fullfsync = synchronous in ("FULL", "EXTRA") if fullfsync is None else fullfsync
        self.path, self.model, self.analyzer = Path(path), model, analyzer
        self.con = sqlite3.connect(self.path, isolation_level=None)  # we issue BEGIN and COMMIT ourselves
        mode = self.con.execute("PRAGMA journal_mode = WAL").fetchone()[0]
        if mode.lower() != "wal":  # e.g. a file system without shared memory; every durability argument assumes WAL
            self.con.close()
            raise RuntimeError(f"{self.path}: SQLite would not use WAL mode here (got {mode!r})")
        self.con.execute(f"PRAGMA synchronous = {synchronous}")
        self.con.execute(f"PRAGMA fullfsync = {'ON' if fullfsync else 'OFF'}")
        self.con.execute(f"PRAGMA checkpoint_fullfsync = {'ON' if fullfsync else 'OFF'}")
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.execute(f"PRAGMA secure_delete = {'ON' if secure_delete else 'OFF'}")
        self.con.execute("PRAGMA busy_timeout = 5000")
        self._in_txn = False
        self._txn_terms: dict[str, int] = {}  # terms this transaction inserted or looked up
        self._txn_dropped: set[str] = set()  # terms this transaction deleted
        self._term_ids: dict[str, int] = {}  # committed term -> id, filled lazily
        self._txn_postings: tuple[list, list, list, list] = ([], [], [], [])  # added, removed, chunks in, chunks out
        self._mem: Postings | None = None
        self._writing = False  # a write transaction is open: its changes aren't in the in-memory copy yet
        self._migrate()
        self.model_id = self._register_model(model)
        self._mem = Postings(self.con) if postings_in_memory else None  # postings.py: derived, never ahead

    def close(self) -> None:
        self.con.close()

    # ----- schema ---------------------------------------------------------------------------------

    def _migrate(self) -> None:
        version = self.con.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version not in (0, 1, 2):
            raise RuntimeError(f"{self.path} has schema version {version}; this code knows {SCHEMA_VERSION}")
        with self._write():
            if version == 0:
                self._run(SCHEMA)
            if version == 1:
                seq = self.con.execute("SELECT seq FROM sqlite_sequence WHERE name = 'outbox'").fetchone()
                self._run(MIGRATE_1_TO_2)
                self.con.execute("DELETE FROM sqlite_sequence WHERE name IN ('outbox', 'outbox_v2')")
                if seq is not None:
                    self.con.execute("INSERT INTO sqlite_sequence(name, seq) VALUES ('outbox', ?)", seq)
            self._run(MEMORY_SCHEMA)  # 2 -> 3, and part of every new database
            self.con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _run(self, script: str) -> None:
        for statement in script.split(";\n"):
            if statement.strip():
                self.con.execute(statement)

    def _register_model(self, model: ModelSpec) -> int:
        """This model's id, if it is the store's active model; a new store makes it the active one."""
        active = self.con.execute("SELECT id, name, dim FROM embedding_models WHERE status = 'active'").fetchone()
        if active is None:  # a new store
            with self._write():
                cur = self.con.execute(
                    "INSERT INTO embedding_models(name, revision, dim, status) VALUES (?, ?, ?, 'active') "
                    "ON CONFLICT(name, revision) DO UPDATE SET status = 'active' RETURNING id",
                    (model.fingerprint, model.revision, model.dim))
                return cur.fetchone()[0]
        if active[1] != model.fingerprint:
            raise ModelMismatch(f"{self.path}: its active embedding model is {active[1]}, not {model.fingerprint}; "
                                "open it with that model, or migrate to this one")
        if active[2] != model.dim:
            raise ValueError(f"{model.fingerprint} is registered with dim {active[2]}, not {model.dim}")
        return active[0]

    # ----- embedding models: what a migration needs (migrate.py) -----------------------------------

    def embedding_models(self) -> list[dict]:
        return [dict(zip(("id", "name", "revision", "dim", "status"), r)) for r in self.con.execute(
            "SELECT id, name, revision, dim, status FROM embedding_models ORDER BY id")]

    def register_model(self, model: ModelSpec) -> int:
        """A model to backfill: written, not yet searched. Registering it again (or a retired one) is fine."""
        with self._write("store.register_model"):
            row = self.con.execute("SELECT id, dim, status FROM embedding_models WHERE name = ? AND revision = ?",
                                   (model.fingerprint, model.revision)).fetchone()
            if row is None:
                return self.con.execute("INSERT INTO embedding_models(name, revision, dim, status) "
                                        "VALUES (?, ?, ?, 'backfilling')",
                                        (model.fingerprint, model.revision, model.dim)).lastrowid
            if row[1] != model.dim:
                raise ValueError(f"{model.fingerprint} is registered with dim {row[1]}, not {model.dim}")
            if row[2] == "retired":
                self.con.execute("UPDATE embedding_models SET status = 'backfilling' WHERE id = ?", (row[0],))
            return row[0]

    _MISSING = ("FROM chunks c WHERE NOT EXISTS (SELECT 1 FROM chunk_embeddings e "
                "WHERE e.chunk_id = c.id AND e.model_id = ?)")

    def missing_embeddings(self, model_id: int, limit: int) -> list[tuple[int, str]]:
        """(chunk id, text) of chunks that have no vector from this model yet, oldest first."""
        return self.con.execute(f"SELECT c.id, c.text {self._MISSING} ORDER BY c.id LIMIT ?", (model_id, limit)).fetchall()

    def count_missing(self, model_id: int) -> int:
        return self.con.execute(f"SELECT count(*) {self._MISSING}", (model_id,)).fetchone()[0]

    def add_embeddings(self, model: ModelSpec, model_id: int, items: Sequence[tuple[int, str, np.ndarray]]) -> int:
        """Store another model's vectors for existing chunks, in one transaction. Chunks deleted since they
        were read, or that got a vector meanwhile, are skipped. Returns how many were added."""
        added = 0
        with self._write("store.add_embeddings"):
            for chunk_id, text, vector in items:
                vector = np.asarray(vector, dtype=np.float32)
                if vector.shape != (model.dim,):
                    raise ValueError(f"need a {model.dim}-d vector, got {vector.shape}")
                if self.con.execute("SELECT 1 FROM chunks WHERE id = ? AND text = ?", (chunk_id, text)).fetchone() is None:
                    continue
                if self.con.execute("SELECT 1 FROM chunk_embeddings WHERE chunk_id = ? AND model_id = ?",
                                    (chunk_id, model_id)).fetchone() is not None:
                    continue
                key = cache_key(model.fingerprint, text)
                self.con.execute("INSERT INTO embedding_cache(key, model_id, vector, ref_count) VALUES (?, ?, ?, 1) "
                                 "ON CONFLICT(key) DO UPDATE SET ref_count = ref_count + 1",
                                 (key, model_id, vector.tobytes()))
                self.con.execute("INSERT INTO chunk_embeddings(chunk_id, model_id, cache_key) VALUES (?, ?, ?)",
                                 (chunk_id, model_id, key))
                added += 1
        return added

    def set_active(self, model: ModelSpec) -> ModelSpec:
        """Make `model` (registered, every chunk embedded) the one search uses, in one transaction. The previous
        active model goes back to 'backfilling': its vectors are kept, so switching back needs only the
        chunks written since. Returns the previous model's spec as this store knew it."""
        with self._write("store.set_active"):
            row = self.con.execute("SELECT id FROM embedding_models WHERE name = ? AND revision = ?",
                                   (model.fingerprint, model.revision)).fetchone()
            if row is None:
                raise ValueError(f"{model.fingerprint} isn't registered")
            missing = self.count_missing(row[0])
            if missing:
                raise ValueError(f"{missing} chunks have no {model.fingerprint} vector yet")
            self.con.execute("UPDATE embedding_models SET status = 'backfilling' WHERE status = 'active'")
            self.con.execute("UPDATE embedding_models SET status = 'active' WHERE id = ?", (row[0],))
        previous, self.model, self.model_id = self.model, model, row[0]
        return previous

    def retire_model(self, model_id: int, batch: int = 2000) -> int:
        """Delete a non-active model's vectors, `batch` chunks per transaction, then mark it retired.
        Shared cache rows lose one reference each and go when the last one does. Returns vectors deleted."""
        if model_id == self.model_id:
            raise ValueError("the active model can't be retired")
        deleted = 0
        while True:
            with self._write("store.retire_model"):
                rows = self.con.execute("SELECT chunk_id, cache_key FROM chunk_embeddings WHERE model_id = ? LIMIT ?",
                                        (model_id, batch)).fetchall()
                for chunk_id, key in rows:
                    self.con.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ? AND model_id = ?",
                                     (chunk_id, model_id))
                    left = self.con.execute("UPDATE embedding_cache SET ref_count = ref_count - 1 WHERE key = ? "
                                            "AND ref_count > 1 RETURNING ref_count", (key,)).fetchone()
                    if left is None:
                        self.con.execute("DELETE FROM embedding_cache WHERE key = ?", (key,))
                if not rows:
                    self.con.execute("UPDATE embedding_models SET status = 'retired' WHERE id = ?", (model_id,))
                    return deleted
            deleted += len(rows)

    # ----- transactions ---------------------------------------------------------------------------

    @contextmanager
    def _write(self, crash_label: str = "") -> Iterator[None]:
        """One write transaction. IMMEDIATE takes the write lock up front, so it can't fail halfway on a busy lock."""
        if self._in_txn:
            raise RuntimeError("transactions don't nest")
        self.con.execute("BEGIN IMMEDIATE")
        self._in_txn = self._writing = True
        added: dict[str, int] = {}
        removed: set[str] = set()
        self._txn_terms, self._txn_dropped = added, removed
        postings = self._txn_postings = ([], [], [], [])
        try:
            yield
            if crash_label:
                crashpoints.hit(f"{crash_label}.written")
            self.con.execute("COMMIT")
        except BaseException:
            if self.con.in_transaction:  # some errors (a full disk at COMMIT) have already rolled it back
                self.con.execute("ROLLBACK")
            raise
        finally:
            self._in_txn = self._writing = False
            self._txn_terms, self._txn_dropped = {}, set()
            self._txn_postings = ([], [], [], [])
        # Only now are the term ids real: a rolled-back transaction's new terms never existed.
        self._term_ids.update(added)
        for term in removed:
            self._term_ids.pop(term, None)
        if self._mem is not None and any(postings):  # and only now does the in-memory copy change
            try:
                self._mem.apply(*postings)
            except Exception:  # noqa: BLE001 - a copy we can't trust is dropped: SQLite answers, slower
                self._mem = None
        if crash_label:
            crashpoints.hit(f"{crash_label}.committed")

    @contextmanager
    def transaction(self, crash_label: str = "") -> Iterator[None]:
        """One write transaction (BEGIN IMMEDIATE ... COMMIT), for layers built on the store (memory.py).

        Inside it, put_in_transaction and forget_in_transaction do what
        put_document and forget do, as part of the caller's transaction.
        """
        with self._write(crash_label):
            yield

    def put_in_transaction(self, doc: NewDocument) -> PutResult:
        if not self._in_txn:
            raise RuntimeError("put_in_transaction needs an open Store.transaction()")
        self._validate(doc)
        return self._put(doc)

    def forget_in_transaction(self, owner_id: int, source: str, external_id: str) -> ForgetResult:
        if not self._in_txn:
            raise RuntimeError("forget_in_transaction needs an open Store.transaction()")
        return self._forget(owner_id, source, external_id)

    @contextmanager
    def read(self) -> Iterator[None]:
        """A read transaction: every SELECT inside sees the same snapshot, even if another connection commits meanwhile."""
        if self._in_txn:
            yield
            return
        self.con.execute("BEGIN")
        self._in_txn = True
        try:
            yield
        finally:
            self.con.execute("COMMIT")
            self._in_txn = False

    # ----- writes ---------------------------------------------------------------------------------

    def owner(self, external_id: str) -> int:
        """The owner's id, created on first use."""
        row = self.con.execute("SELECT id FROM owners WHERE external_id = ?", (external_id,)).fetchone()
        if row is not None:
            return row[0]
        with self._write():
            cur = self.con.execute("INSERT INTO owners(external_id, created_at) VALUES (?, ?)", (external_id, _now()))
        return cur.lastrowid

    def owner_id(self, external_id: str) -> int | None:
        """The owner's id, or None if it has never stored anything. Unlike owner(), never creates one:
        a read must not write, and a search for a stranger must not make them exist."""
        row = self.con.execute("SELECT id FROM owners WHERE external_id = ?", (external_id,)).fetchone()
        return None if row is None else row[0]

    def put_document(self, doc: NewDocument) -> PutResult:
        """Store one document in one transaction. Same text again: nothing changes. New text: replaced atomically."""
        return self.put_documents([doc])[0]

    def put_documents(self, docs: Sequence[NewDocument]) -> list[PutResult]:
        """Several documents in one transaction: all of them, or none. For bulk loading."""
        for doc in docs:
            self._validate(doc)
        crashpoints.hit("store.put.begin")
        results = []
        with self._write("store.put"):
            for doc in docs:
                results.append(self._put(doc))
        return results

    def _validate(self, doc: NewDocument) -> None:
        if doc.source not in SOURCES:
            raise ValueError(f"unknown source {doc.source!r}; choose from {SOURCES}")
        if not doc.spans:
            raise ValueError("a document needs at least one chunk")
        if doc.fingerprint is not None and doc.fingerprint != self.model.fingerprint:
            raise ModelChanged(f"embedded with {doc.fingerprint}, but the active model is now {self.model.fingerprint}")
        if np.shape(doc.vectors) != (len(doc.spans), self.model.dim):
            raise ValueError(f"need one {self.model.dim}-d vector per chunk, got {np.shape(doc.vectors)}")
        for a, b in doc.spans:
            if not 0 <= a <= b <= len(doc.text):
                raise ValueError(f"chunk span {(a, b)} is outside a text of {len(doc.text)} characters")

    def _put(self, doc: NewDocument) -> PutResult:
        h, now = content_hash(doc.text), _now()
        row = self.con.execute("SELECT id, content_hash FROM documents WHERE owner_id = ? AND source = ? AND external_id = ?",
                               (doc.owner_id, doc.source, doc.external_id)).fetchone()
        if row is not None and row[1] == h:
            ids = [r[0] for r in self.con.execute("SELECT id FROM chunks WHERE document_id = ? ORDER BY ordinal", (row[0],))]
            return PutResult(row[0], "unchanged", tuple(ids))
        removed: list[int] = []
        if row is None:
            doc_id = self.con.execute(
                "INSERT INTO documents(owner_id, source, external_id, content_hash, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)", (doc.owner_id, doc.source, doc.external_id, h, now, now)).lastrowid
        else:
            doc_id = row[0]
            removed = self._remove_chunks(doc_id)
            self.con.execute("UPDATE documents SET content_hash = ?, updated_at = ? WHERE id = ?", (h, now, doc_id))
            self._outbox("unindex", removed)
        ids = self._add_chunks(doc_id, doc)
        self._outbox("index", ids)
        return PutResult(doc_id, "inserted" if row is None else "replaced", tuple(ids), tuple(removed))

    def forget(self, owner_id: int, source: str, external_id: str, *, checkpoint: bool = False) -> ForgetResult:
        """Delete a document and everything derived from it, in one transaction.

        checkpoint=True then copies the write-ahead log into the database and
        truncates it, so the deleted text no longer survives in the log either
        (checkpoint_wal; raises CheckpointBlocked if it can't). This covers
        SQLite's files only: the vector index file is the engine's
        (Engine.forget(erase=True)).
        """
        crashpoints.hit("store.forget.begin")
        with self._write("store.forget"):
            result = self._forget(owner_id, source, external_id)
        if checkpoint:
            self.checkpoint_wal()
        return result

    def _forget(self, owner_id: int, source: str, external_id: str) -> ForgetResult:
        row = self.con.execute("SELECT id FROM documents WHERE owner_id = ? AND source = ? AND external_id = ?",
                               (owner_id, source, external_id)).fetchone()
        if row is None:
            return ForgetResult(None)
        removed = self._remove_chunks(row[0])
        self.con.execute("DELETE FROM documents WHERE id = ?", (row[0],))
        self._outbox("unindex", removed)
        return ForgetResult(row[0], tuple(removed))

    def checkpoint_wal(self) -> None:
        """Copy the write-ahead log into the database and truncate it to zero bytes.

        The log keeps old copies of pages, deleted text included, until this
        happens. Another connection reading an older snapshot blocks it; then
        SQLite gives up after the busy timeout and says so in the first column,
        and this raises instead of letting the caller believe the log is empty.
        """
        busy, _, _ = self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if busy:
            raise CheckpointBlocked(f"{self.path}: another connection is reading the write-ahead log, so it "
                                    "wasn't truncated and may still hold deleted text; retry when it's done")

    def _outbox(self, op: str, chunk_ids: Sequence[int]) -> None:
        if chunk_ids:
            self.con.execute("INSERT INTO outbox(op, payload, created_at, nonce) VALUES (?, ?, ?, ?)",
                             (op, json.dumps({"chunks": list(chunk_ids)}), _now(), secrets.token_hex(8)))

    def _add_chunks(self, doc_id: int, doc: NewDocument) -> list[int]:
        ids, nonempty, total = [], 0, 0
        vectors = np.asarray(doc.vectors, dtype=np.float32)
        for ordinal, ((a, b), vector) in enumerate(zip(doc.spans, vectors)):
            text = doc.text[a:b]
            terms = self.analyzer(text)
            chunk_id = self.con.execute(
                "INSERT INTO chunks(document_id, owner_id, ordinal, start_char, end_char, text, text_hash, n_terms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (doc_id, doc.owner_id, ordinal, a, b, text, content_hash(text), len(terms))).lastrowid
            ids.append(chunk_id)
            counts = Counter(terms)
            term_ids, new = self._ensure_terms(list(counts))
            self.con.executemany("UPDATE terms SET df = df + 1 WHERE id = ?", [(term_ids[t],) for t in counts if t not in new])
            self.con.executemany("INSERT INTO postings(term_id, chunk_id, tf, n_terms) VALUES (?, ?, ?, ?)",
                                 [(term_ids[t], chunk_id, tf, len(terms)) for t, tf in counts.items()])
            if self._mem is not None:
                self._txn_postings[0].extend((term_ids[t], chunk_id, tf) for t, tf in counts.items())
                self._txn_postings[2].append((chunk_id, doc.owner_id, len(terms)))
            nonempty += bool(terms)
            total += len(terms)
            key = cache_key(self.model.fingerprint, text)
            self.con.execute("INSERT INTO embedding_cache(key, model_id, vector, ref_count) VALUES (?, ?, ?, 1) "
                             "ON CONFLICT(key) DO UPDATE SET ref_count = ref_count + 1",
                             (key, self.model_id, vector.tobytes()))
            self.con.execute("INSERT INTO chunk_embeddings(chunk_id, model_id, cache_key) VALUES (?, ?, ?)",
                             (chunk_id, self.model_id, key))
        self.con.execute("UPDATE collection_stats SET chunks = chunks + ?, nonempty = nonempty + ?, "
                         "total_terms = total_terms + ? WHERE id = 1", (len(ids), nonempty, total))
        return ids

    def _ensure_terms(self, terms: list[str]) -> tuple[dict[str, int], set[str]]:
        """Ids for these terms, and which of them are new. A new term is inserted with df 1 (CHECK df > 0)."""
        out, missing, new = {}, [], set()
        for t in terms:
            i = self._txn_terms.get(t)
            if i is None and t not in self._txn_dropped:
                i = self._term_ids.get(t)
            if i is None:
                missing.append(t)
            else:
                out[t] = i
        for start in range(0, len(missing), 500):
            part = missing[start:start + 500]
            found = dict(self.con.execute(f"SELECT term, id FROM terms WHERE term IN ({','.join('?' * len(part))})", part))
            for t in part:
                if t not in found:
                    found[t] = self.con.execute("INSERT INTO terms(term, df) VALUES (?, 1)", (t,)).lastrowid
                    new.add(t)
                self._txn_terms[t] = found[t]
                self._txn_dropped.discard(t)
                out[t] = found[t]
        return out, new

    def _remove_chunks(self, doc_id: int) -> list[int]:
        rows = self.con.execute("SELECT id, n_terms FROM chunks WHERE document_id = ? ORDER BY id", (doc_id,)).fetchall()
        if not rows:
            return []
        ids = [r[0] for r in rows]
        marks = ",".join("?" * len(ids))
        pairs = self.con.execute(f"SELECT term_id, chunk_id FROM postings WHERE chunk_id IN ({marks})", ids).fetchall()
        term_ids = [t for t, _ in pairs]
        if self._mem is not None:
            self._txn_postings[1].extend(pairs)
            self._txn_postings[3].extend(ids)
        self.con.execute(f"DELETE FROM postings WHERE chunk_id IN ({marks})", ids)
        for term_id, n in Counter(term_ids).items():
            left = self.con.execute("UPDATE terms SET df = df - ? WHERE id = ? AND df > ? RETURNING df", (n, term_id, n)).fetchone()
            if left is None:  # no chunk contains it any more: the term itself goes, so deleted text leaves no trace
                term = self.con.execute("DELETE FROM terms WHERE id = ? RETURNING term", (term_id,)).fetchone()[0]
                self._txn_dropped.add(term)
                self._txn_terms.pop(term, None)
        keys = [r[0] for r in self.con.execute(f"SELECT cache_key FROM chunk_embeddings WHERE chunk_id IN ({marks})", ids)]
        self.con.execute(f"DELETE FROM chunk_embeddings WHERE chunk_id IN ({marks})", ids)
        for key, n in Counter(keys).items():
            left = self.con.execute("UPDATE embedding_cache SET ref_count = ref_count - ? WHERE key = ? AND ref_count > ? "
                                    "RETURNING ref_count", (n, key, n)).fetchone()
            if left is None:
                self.con.execute("DELETE FROM embedding_cache WHERE key = ?", (key,))
        self.con.execute(f"DELETE FROM chunks WHERE id IN ({marks})", ids)
        nonempty = sum(1 for _, n in rows if n > 0)
        self.con.execute("UPDATE collection_stats SET chunks = chunks - ?, nonempty = nonempty - ?, "
                         "total_terms = total_terms - ? WHERE id = 1", (len(ids), nonempty, sum(n for _, n in rows)))
        return ids

    # ----- reads ----------------------------------------------------------------------------------

    def cached_vectors(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        """Stored vectors for whichever of these texts already have one, keyed by text."""
        keys = {cache_key(self.model.fingerprint, t): t for t in texts}
        out = {}
        items = list(keys)
        for start in range(0, len(items), 500):
            part = items[start:start + 500]
            for key, blob in self.con.execute(
                    f"SELECT key, vector FROM embedding_cache WHERE key IN ({','.join('?' * len(part))})", part):
                out[keys[key]] = np.frombuffer(blob, dtype=np.float32)
        return out

    def stats(self) -> dict[str, int]:
        chunks, nonempty, total = self.con.execute("SELECT chunks, nonempty, total_terms FROM collection_stats").fetchone()
        return {"chunks": chunks, "nonempty": nonempty, "total_terms": total}

    def bm25_scores(self, query_terms: Sequence[str], k1: float, b: float) -> dict[int, float]:
        """bm25_arrays as a dict: chunk id -> score, for matching chunks only."""
        ids, scores = self.bm25_arrays(query_terms, k1, b)
        return dict(zip(ids.tolist(), scores.tolist()))

    def bm25_arrays(self, query_terms: Sequence[str], k1: float, b: float) -> tuple[np.ndarray, np.ndarray]:
        """Every matching chunk's BM25 score, by Phase 1's formula and in Phase 1's order of operations.

        Returns (chunk ids ascending, scores). The same arithmetic, element by
        element and term by term, as BM25.scores over the same collection: each
        chunk's score starts at 0.0 and gets each query term's weight added in the
        same order, so the scores are identical to the last bit, not just close.
        Chunks sharing no term with the query are absent (score 0).
        """
        parts = []
        with self.read():
            n, total = self.con.execute("SELECT nonempty, total_terms FROM collection_stats").fetchone()
            if n == 0:
                return np.empty(0, dtype=np.int64), np.empty(0)
            avg_len = total / n
            for term, qtf in Counter(query_terms).items():
                row = self.con.execute("SELECT id, df FROM terms WHERE term = ?", (term,)).fetchone()
                if row is None:
                    continue
                if self._mem is not None and not self._writing:  # the same rows, from the in-memory copy
                    chunk_ids, tf_i, dl_i = self._mem.postings(row[0])
                else:
                    post = self.con.execute("SELECT chunk_id, tf, n_terms FROM postings WHERE term_id = ? "
                                            "ORDER BY chunk_id", (row[0],)).fetchall()
                    flat = np.fromiter(chain.from_iterable(post), dtype=np.int64, count=3 * len(post)).reshape(-1, 3)
                    chunk_ids, tf_i, dl_i = flat[:, 0], flat[:, 1], flat[:, 2]
                tf, dl = tf_i.astype(np.float64), dl_i.astype(np.float64)
                idf = np.log1p((n - row[1] + 0.5) / (row[1] + 0.5))
                weights = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg_len))
                parts.append((chunk_ids, qtf * weights))
        if not parts:
            return np.empty(0, dtype=np.int64), np.empty(0)
        if self._mem is not None and not self._writing:
            # Chunk ids are small dense integers, so accumulate into an array indexed by id: no sort to find
            # the union (np.unique over every posting was most of a query's time at 100,000 chunks). Each
            # chunk still starts at 0.0 and gets each term's weight in the same order: the same bits.
            size = len(self._mem.owner)
            dense = np.zeros(size)
            hit = np.zeros(size, dtype=bool)
            for chunk_ids, w in parts:
                dense[chunk_ids] += w
                hit[chunk_ids] = True
            ids = np.flatnonzero(hit)
            return ids, dense[ids]
        ids = np.unique(np.concatenate([p[0] for p in parts]))
        scores = np.zeros(len(ids))
        for chunk_ids, w in parts:  # a term names each chunk once, so this += never loses an update
            scores[np.searchsorted(ids, chunk_ids)] += w
        return ids, scores

    def live_mask(self, chunk_ids: np.ndarray, owner_id: int | None = None) -> np.ndarray:
        """For each chunk id, whether it exists (and belongs to owner_id, if given). Vectorised when the
        postings are in memory: one comparison instead of a query per 500 ids."""
        if self._mem is not None and not self._writing:
            return self._mem.live_mask(chunk_ids, owner_id)
        ids = np.asarray(chunk_ids, dtype=np.int64)
        return np.isin(ids, np.fromiter(self.live(ids.tolist(), owner_id), dtype=np.int64)) if len(ids) \
            else np.zeros(0, dtype=bool)

    def postings_problems(self) -> list[str]:
        """How the in-memory postings differ from SQLite's ([] if equal, or if they aren't kept in memory)."""
        return [] if self._mem is None else self._mem.check(self.con)

    def live(self, chunk_ids: Sequence[int], owner_id: int | None = None) -> set[int]:
        """Which of these chunks still exist (and belong to owner_id, if given)."""
        out: set[int] = set()
        ids = list(chunk_ids)
        for start in range(0, len(ids), 500):
            part = ids[start:start + 500]
            sql = f"SELECT id FROM chunks WHERE id IN ({','.join('?' * len(part))})"
            args: list = list(part)
            if owner_id is not None:
                sql += " AND owner_id = ?"
                args.append(owner_id)
            out.update(r[0] for r in self.con.execute(sql, args))
        return out

    def chunks(self, chunk_ids: Sequence[int]) -> dict[int, StoredChunk]:
        """The stored chunks among these ids, with their document's external id. Missing ids are simply absent."""
        out = {}
        ids = list(chunk_ids)
        for start in range(0, len(ids), 500):
            part = ids[start:start + 500]
            for row in self.con.execute(
                    "SELECT c.id, c.document_id, c.owner_id, c.ordinal, c.start_char, c.end_char, c.text, d.external_id, d.source "
                    f"FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id IN ({','.join('?' * len(part))})", part):
                out[row[0]] = StoredChunk(*row)
        return out

    def vectors(self, chunk_ids: Sequence[int], model_id: int | None = None, dim: int | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """(ids, vectors) for those of these chunks that still exist, in id order. Another model's: model_id."""
        model_id, dim = (self.model_id, self.model.dim) if model_id is None else (model_id, dim)
        found: dict[int, np.ndarray] = {}
        ids = list(chunk_ids)
        for start in range(0, len(ids), 500):
            part = ids[start:start + 500]
            for chunk_id, blob in self.con.execute(
                    "SELECT ce.chunk_id, ec.vector FROM chunk_embeddings ce JOIN embedding_cache ec ON ec.key = ce.cache_key "
                    f"WHERE ce.model_id = ? AND ce.chunk_id IN ({','.join('?' * len(part))})", [model_id, *part]):
                found[chunk_id] = np.frombuffer(blob, dtype=np.float32)
        order = sorted(found)
        mat = np.vstack([found[i] for i in order]) if order else np.empty((0, dim), dtype=np.float32)
        return np.array(order, dtype=np.int64), mat

    def snapshot_vectors(self) -> tuple[np.ndarray, np.ndarray, int, str]:
        """Every chunk's vector, the last outbox id and its nonce, from one consistent snapshot: what a rebuild starts from."""
        with self.read():
            rows = self.con.execute(
                "SELECT ce.chunk_id, ec.vector FROM chunk_embeddings ce JOIN embedding_cache ec ON ec.key = ce.cache_key "
                "WHERE ce.model_id = ? ORDER BY ce.chunk_id", (self.model_id,)).fetchall()
            last = self.last_outbox_id()
            nonce = self.history_nonce(last)
        if nonce is None:
            raise RuntimeError(f"outbox row {last} is neither in the outbox nor the last row pruned")
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = (np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows
               else np.empty((0, self.model.dim), dtype=np.float32))
        return ids, mat, last, nonce

    def last_outbox_id(self) -> int:
        """The highest outbox id ever issued (AUTOINCREMENT remembers it even if rows are deleted)."""
        row = self.con.execute("SELECT seq FROM sqlite_sequence WHERE name = 'outbox'").fetchone()
        return row[0] if row else 0

    def outbox_written_at(self, outbox_id: int) -> float | None:
        """When outbox row `outbox_id` was written, in seconds since the epoch (whole seconds); None if it's gone.

        created_at is UTC, so it is read with calendar.timegm: time.mktime
        would read it as local time and be off by the time zone (5 h 30 min in India).
        """
        row = self.con.execute("SELECT created_at FROM outbox WHERE id = ?", (outbox_id,)).fetchone()
        return None if row is None else float(calendar.timegm(time.strptime(row[0], TIME_FORMAT)))

    def outbox_after(self, after_id: int, limit: int = 10_000) -> list[OutboxRow]:
        rows = self.con.execute("SELECT id, op, payload, nonce FROM outbox WHERE id > ? ORDER BY id LIMIT ?",
                                (after_id, limit))
        return [OutboxRow(i, op, tuple(json.loads(p)["chunks"]), n) for i, op, p, n in rows]

    def pruned_through(self) -> int:
        """Outbox rows up to this id have been deleted (the saved vector index includes them)."""
        return self.con.execute("SELECT through FROM outbox_pruned").fetchone()[0]

    def history_nonce(self, outbox_id: int) -> str | None:
        """The nonce of outbox row `outbox_id`, which pins down the history up to it.

        "" for 0 (no rows yet). None when the row is gone: pruned, or never
        issued by this database. Rows above pruned_through are all still there.
        """
        through, nonce = self.con.execute("SELECT through, nonce FROM outbox_pruned").fetchone()
        if outbox_id == through:
            return nonce
        if outbox_id < through:
            return None
        row = self.con.execute("SELECT nonce FROM outbox WHERE id = ?", (outbox_id,)).fetchone()
        return row[0] if row else None

    def prune_outbox(self, up_to: int) -> int:
        """Delete outbox rows up to `up_to`, which the *saved* vector index file includes. Returns rows deleted.

        Pass the id the file on disk records, never the in-memory index's: a
        crash loses memory, and rows pruned past the file would be gone for good
        (recovery then rebuilds rather than replays, see vector_store.recover).
        """
        if up_to <= self.pruned_through():
            return 0
        with self._write("store.prune"):
            nonce = self.history_nonce(up_to)
            if nonce is None:
                raise RuntimeError(f"outbox row {up_to} doesn't exist; can't prune through it")
            deleted = self.con.execute("DELETE FROM outbox WHERE id <= ?", (up_to,)).rowcount
            self.con.execute("UPDATE outbox_pruned SET through = ?, nonce = ?", (up_to, nonce))
        return deleted
