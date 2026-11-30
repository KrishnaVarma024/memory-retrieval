-- The store's schema version 1, as Phase 5 first shipped it (src/memret/store.py at 534757a).
-- Kept so the migration to version 2 is tested against the real thing, not a reconstruction.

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
  done_at    TEXT
);
CREATE INDEX outbox_pending ON outbox(id) WHERE done_at IS NULL;
