"""Backups, restores, and the drill that proves a backup can be restored.

A backup nobody has restored is a hope, not a backup. So this module has three parts:

- backup_database copies the live database with SQLite's online backup API,
  through a connection of its own, in a single step. A single step is one read
  transaction, so the copy is consistent as of one moment; in WAL mode a reader
  never blocks the writer, so the service keeps taking writes while it runs.
  The copy is checked (PRAGMA integrity_check) and renamed into place only
  when complete, so a crash mid-backup leaves no half file under the real name.
- restore puts a backup in place of a store's database. The service must be
  stopped: restore takes the store's lock, the same one Engine.open takes. The
  vector index file is deleted, not restored: it is derived from the database
  and is rebuilt when the store opens. (Had it been kept, recovery would have
  rebuilt it anyway: its outbox history no longer matches the database's,
  which is what the outbox nonces are for.)
- drill backs a store up, restores the copy somewhere else, opens it, and
  checks it: integrity, the memory's derived tables (Memory.verify), every
  table's row count against the backup, and a search per sample query.

The vector index isn't backed up because it can be rebuilt; the database can't
be. Backups are also where forgotten text outlives a forget: a backup taken
before a forget still holds it. Keep backups only as long as you must, and
treat restoring an old one as undoing every forget since.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .engine import _lock


def backup_database(src: Path, dest: Path) -> dict:
    """Copy the database at `src` to `dest`, consistent as of one moment, while it stays in use."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        source = sqlite3.connect(src)  # reads only; read-only mode can't open a WAL database whose -shm is missing
        target = sqlite3.connect(tmp)
        try:
            source.backup(target)  # pages=-1: everything in one step, so one snapshot
            target.execute("PRAGMA journal_mode = DELETE")  # a standalone file: no -wal beside it to lose
            check = target.execute("PRAGMA integrity_check").fetchone()[0]
            pages = target.execute("PRAGMA page_count").fetchone()[0]
        finally:
            target.close()
            source.close()
        if check != "ok":
            raise RuntimeError(f"the copy failed its integrity check: {check}")
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"path": str(dest), "bytes": dest.stat().st_size, "pages": pages, "integrity": check}


def restore(backup: Path, home: Path) -> dict:
    """Replace the database in `home` with `backup`. The store must not be open (its lock is taken)."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(backup)
    try:
        check = con.execute("PRAGMA integrity_check").fetchone()[0]
    except sqlite3.DatabaseError as err:  # damaged badly enough that SQLite can't even run the check
        check = str(err)
    finally:
        con.close()
    if check != "ok":
        raise RuntimeError(f"{backup} failed its integrity check: {check}")
    lock_fd = _lock(home / "memory.index.lock")
    try:
        fd, tmp_name = tempfile.mkstemp(dir=home, prefix="memory.sqlite.", suffix=".restore")
        os.close(fd)
        shutil.copyfile(backup, tmp_name)
        with open(tmp_name, "rb+") as f:
            os.fsync(f.fileno())
        for derived in ("memory.sqlite-wal", "memory.sqlite-shm", "memory.index"):
            (home / derived).unlink(missing_ok=True)
        os.replace(tmp_name, home / "memory.sqlite")
    finally:
        os.close(lock_fd)
    return {"restored": str(home / "memory.sqlite"), "integrity": check}


TABLES = ("owners", "documents", "chunks", "postings", "terms", "embedding_cache", "chunk_embeddings",
          "turns", "assertions", "memories", "memory_beliefs", "extraction_queue")


def table_counts(db: Path) -> dict[str, int]:
    con = sqlite3.connect(db)
    try:
        return {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}
    finally:
        con.close()


@dataclass
class DrillReport:
    backup_seconds: float
    restore_seconds: float
    open_seconds: float       # opening the restored store: recovery rebuilds the vector index
    recovery: str
    backup_bytes: int
    counts: dict[str, int]
    counts_match: bool
    memory_problems: list[str]
    searches: int
    searches_ok: int
    passed: bool


def drill(home: Path, scratch: Path, model, embed, queries: list[str], *, owner: str | None = None) -> DrillReport:
    """Back up the store in `home`, restore it into `scratch`, open it, check it. `home` may be in use."""
    from .engine import Engine
    from .hybrid import SHIPPED
    from .memory import Memory

    scratch = Path(scratch)
    t = time.perf_counter()
    info = backup_database(Path(home) / "memory.sqlite", scratch / "backup.sqlite")
    backup_s = time.perf_counter() - t
    counts = table_counts(scratch / "backup.sqlite")
    t = time.perf_counter()
    restore(scratch / "backup.sqlite", scratch / "restored")
    restore_s = time.perf_counter() - t
    t = time.perf_counter()
    engine = Engine.open(scratch / "restored" / "memory.sqlite", scratch / "restored" / "memory.index", model, embed)
    open_s = time.perf_counter() - t
    try:
        restored = table_counts(scratch / "restored" / "memory.sqlite")
        problems = Memory(engine).verify()
        owner_id = engine.store.owner_id(owner) if owner else None
        ok = 0
        for q in queries:
            hits = engine.search(q, embed([q])[0], SHIPPED, 10, owner_id)
            live = engine.store.live([h.chunk.id for h in hits])
            ok += bool(hits) and all(h.chunk.id in live for h in hits)
        recovery = engine.recovery.how
    finally:
        engine.close()
    return DrillReport(round(backup_s, 3), round(restore_s, 3), round(open_s, 3), recovery, info["bytes"], counts,
                       restored == counts, problems, len(queries), ok,
                       restored == counts and not problems and ok == len(queries))


def main() -> None:
    p = argparse.ArgumentParser(description="Back up a store, or run the restore drill on it.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backup", help="online backup of HOME/memory.sqlite to DEST")
    b.add_argument("--home", type=Path, required=True)
    b.add_argument("--dest", type=Path, required=True)
    r = sub.add_parser("restore", help="replace HOME's database with BACKUP (service stopped)")
    r.add_argument("--backup", type=Path, required=True)
    r.add_argument("--home", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "backup":
        print(json.dumps(backup_database(args.home / "memory.sqlite", args.dest), indent=2))
    else:
        print(json.dumps(restore(args.backup, args.home), indent=2))


if __name__ == "__main__":
    main()
