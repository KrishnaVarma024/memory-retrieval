"""Crash tests: kill a writer at random moments, recover, and check nothing was lost or came back.

    uv run python -m memret.crash --kills 1000                  # the Phase 5 gate
    uv run python -m memret.crash --kills 50 --targeted 5        # a quick run, plus 5 kills at each named point

Each round:

1. A child process opens the store (running recovery), then works through a
   fixed, seeded sequence of operations: put a new version of a document, put
   the same version again, forget a document (every other forget with
   erase=True, which also saves the index, prunes the outbox and truncates the
   WAL), or checkpoint the vector index (which also prunes the outbox).
   After each operation returns, it appends the operation's number to an ack
   log and fsyncs it. An acked operation is one the system told its caller had
   succeeded.
2. The parent SIGKILLs it after a random delay: during start-up, recovery,
   a transaction, an index save, anywhere.
3. The parent reopens the store, which runs recovery, and checks:

   - SQLite's own integrity and foreign-key checks pass.
   - Lost: every acked operation is in effect. The one operation in flight when
     the kill landed may or may not be, but nothing else may differ.
   - Resurrected: no forgotten document or replaced version is anywhere: not in
     the documents or chunks, not in the keyword index, not in the vector index,
     not in a search result.
   - Derived data is exact: postings, document frequencies and collection
     statistics equal a recount from the chunk text; embedding reference counts
     equal the number of chunks using each vector; the vector index holds
     exactly the chunks SQLite holds, each with its vector.
   - The index file on disk is exactly the recovered index (ids, vectors, and
     the outbox row it includes), and the outbox holds every row after the
     pruned ones and nothing at or before them.

4. The next round resumes from the first unacked operation, so the operation
   that was in flight is retried: a retry after a crash must be harmless.

The documents are synthetic, and the embedder is a hash of the text, not the
model: crash safety doesn't depend on what the vectors mean, and loading the
model in every child would make 1,000 rounds take hours. Every version of every
document carries a unique marker word, so "this text is gone" is checkable by
searching for its marker.

What SIGKILL tests and what it doesn't: a killed process loses everything not
yet handed to the operating system, which is exactly the application's own
responsibility. It doesn't lose what the OS had accepted but not yet written to
disk; a power cut does. That needs fault injection below the file system
(LazyFS, dm-flakey) and is out of scope here; synchronous=FULL is the setting
that covers it in principle.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .crashpoints import read_phase
from .embed import ModelSpec

FAKE = ModelSpec(name="fake/hash-embedder", revision="0", dim=16)
N_DOCS = 24
OWNER = "crash-test"
WORDS = ("alpha beta gamma delta epsilon zeta theta kappa lambda sigma omega river stone cloud field "
         "market signal vector index commit rollback journal page cache ledger").split()
# Points a targeted kill aims at: the windows where a crash is most likely to break something.
POINTS = ("store.put.written", "store.put.committed", "store.forget.written", "store.forget.committed",
          "worker.applied", "index.save.tmp_written", "index.save.replaced", "worker.saved",
          "store.prune.written", "store.prune.committed", "recover.loaded", "recover.replayed")


def fake_embed(texts: list[str]) -> np.ndarray:
    """A deterministic unit vector per text. Same text, same vector, in any process."""
    out = np.empty((len(texts), FAKE.dim), dtype=np.float32)
    for i, t in enumerate(texts):
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little"))
        v = rng.standard_normal(FAKE.dim)
        out[i] = v / np.linalg.norm(v)
    return out


def marker(doc: int, version: int) -> str:
    return f"mk{doc}x{version}"


def make_text(seed: int, doc: int, version: int) -> str:
    """Version `version` of document `doc`: 10 to 400 words, its marker word repeated through it."""
    rng = random.Random(f"{seed}-{doc}-{version}")
    words = [rng.choice(WORDS) for _ in range(rng.randint(10, 400))]
    for i in range(0, len(words), 37):
        words[i] = marker(doc, version)
    return " ".join(words) + "."


@dataclass(frozen=True)
class Op:
    i: int
    kind: str  # "put", "repeat", "forget" or "checkpoint"
    doc: int


KINDS = ("put", "repeat", "forget", "checkpoint")
BLOCK = 1 << 16


@functools.lru_cache(maxsize=64)
def _block(seed: int, block: int) -> tuple[list[int], list[int]]:
    """Operations block*BLOCK .. (block+1)*BLOCK-1 for a seed: kinds and documents, drawn together."""
    rng = np.random.default_rng([seed, block])
    kinds = rng.choice(len(KINDS), size=BLOCK, p=(0.55, 0.10, 0.20, 0.15))
    docs = rng.integers(0, N_DOCS, size=BLOCK)
    return kinds.tolist(), docs.tolist()


def op_at(seed: int, i: int) -> Op:
    kinds, docs = _block(seed, i // BLOCK)
    return Op(i, KINDS[kinds[i % BLOCK]], docs[i % BLOCK])


class Model:
    """What the store should contain after a sequence of operations: document -> version."""

    def __init__(self) -> None:
        self.live: dict[int, int] = {}
        self.last: dict[int, int] = {}  # last version ever put, which a "repeat" puts again
        self.dead: set[tuple[int, int]] = set()  # (doc, version) pairs that must never be seen again

    def version_for(self, op: Op) -> int:
        return self.last.get(op.doc, op.i) if op.kind == "repeat" else op.i

    def apply(self, op: Op) -> None:
        if op.kind in ("put", "repeat"):
            v = self.version_for(op)
            old = self.live.get(op.doc)
            if old is not None and old != v:
                self.dead.add((op.doc, old))
            self.live[op.doc], self.last[op.doc] = v, v
            self.dead.discard((op.doc, v))
        elif op.kind == "forget" and op.doc in self.live:
            self.dead.add((op.doc, self.live.pop(op.doc)))

    def copy(self) -> Model:
        m = Model()
        m.live, m.last, m.dead = dict(self.live), dict(self.last), set(self.dead)
        return m


def model_after(seed: int, n_ops: int, m: Model | None = None, start: int = 0) -> Model:
    """The model after operations 0..n_ops-1; pass a model already at `start` to continue from there."""
    m = m if m is not None else Model()
    for i in range(start, n_ops):
        m.apply(op_at(seed, i))
    return m


# ----- the child -----------------------------------------------------------------------------------

def _open_engine(folder: Path, synchronous: str):
    from .engine import Engine, word_chunker  # imported here so the parent's own checks share the code
    return Engine.open(folder / "store.sqlite", folder / "store.index", FAKE, fake_embed,
                       synchronous=synchronous), word_chunker(60, 10)


def child(folder: Path, seed: int, start: int, stop: int, synchronous: str) -> None:
    """Run operations start..stop-1, acking each after it returns."""
    engine, chunker = _open_engine(folder, synchronous)
    owner = engine.store.owner(OWNER)
    model = model_after(seed, start)
    with open(folder / "acks.log", "ab") as acks:
        for i in range(start, stop):
            op = op_at(seed, i)
            if op.kind in ("put", "repeat"):
                v = model.version_for(op)
                engine.put(owner, "file", f"doc-{op.doc}", make_text(seed, op.doc, v), chunker)
            elif op.kind == "forget":
                engine.forget(owner, "file", f"doc-{op.doc}", erase=op.i % 2 == 0)  # by number: the sequence stays seeded
            else:
                engine.checkpoint()
            model.apply(op)
            acks.write(f"{i}\n".encode())
            acks.flush()
            os.fsync(acks.fileno())


# ----- the checks ----------------------------------------------------------------------------------

def read_acks(path: Path) -> list[int]:
    """Complete lines only; a line torn by the kill is cut off so the next child appends cleanly."""
    if not path.exists():
        return []
    data = path.read_bytes()
    cut = data.rfind(b"\n") + 1
    if cut != len(data):
        with open(path, "r+b") as f:
            f.truncate(cut)
    return [int(x) for x in data[:cut].split()]


def check(folder: Path, seed: int, acked: int, synchronous: str, before: Model | None = None) -> list[str]:
    """Recover the store and return every problem found (empty: all good).

    before: the model after the acked operations, if the caller keeps one (saves replaying them all).
    """
    from .store import cache_key
    from .text import DEFAULT

    problems: list[str] = []
    engine, chunker = _open_engine(folder, synchronous)
    con = engine.store.con
    try:
        if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            problems.append("integrity_check failed")
        if con.execute("PRAGMA foreign_key_check").fetchall():
            problems.append("foreign_key_check failed")

        before = before.copy() if before is not None else model_after(seed, acked)
        in_flight = op_at(seed, acked)
        after = before.copy()
        after.apply(in_flight)
        docs = {int(e.split("-")[1]): h for e, h in con.execute("SELECT external_id, content_hash FROM documents")}

        def expected_hashes(m: Model) -> dict[int, str]:
            from .store import content_hash
            return {d: content_hash(make_text(seed, d, v)) for d, v in m.live.items()}

        if docs == expected_hashes(before):
            model = before
        elif docs == expected_hashes(after):
            model = after
        else:
            exp = expected_hashes(before)
            lost = sorted(d for d in exp if docs.get(d) != exp[d] and expected_hashes(after).get(d) != docs.get(d))
            extra = sorted(d for d in docs if d not in exp and d not in expected_hashes(after))
            problems.append(f"documents differ from every allowed state: lost or stale {lost}, unexpected {extra}")
            model = before

        # Chunks: exactly the expected texts, in order.
        rows = con.execute("SELECT d.external_id, c.ordinal, c.text, c.id, c.n_terms FROM chunks c "
                           "JOIN documents d ON d.id = c.document_id ORDER BY d.external_id, c.ordinal").fetchall()
        got: dict[int, list[str]] = {}
        for ext, _, text, _, _ in rows:
            got.setdefault(int(ext.split("-")[1]), []).append(text)
        for d, v in model.live.items():
            t = make_text(seed, d, v)
            if got.get(d) != [t[a:b] for a, b in chunker(t)]:
                problems.append(f"doc-{d}: chunks don't match version {v}")
        if set(got) - set(model.live):
            problems.append(f"chunks of forgotten documents remain: {sorted(set(got) - set(model.live))}")

        # Keyword index: a recount from the chunk text.
        df, postings, nonempty, total = Counter(), set(), 0, 0
        for _, _, text, cid, n in rows:
            terms = DEFAULT(text)
            if len(terms) != n:
                problems.append(f"chunk {cid}: stored length {n}, recounted {len(terms)}")
            for t, tf in Counter(terms).items():
                df[t] += 1
                postings.add((t, cid, tf))
            nonempty += bool(terms)
            total += len(terms)
        stored_df = dict(con.execute("SELECT term, df FROM terms"))
        if stored_df != dict(df):
            problems.append(f"term frequencies differ from a recount ({len(set(stored_df.items()) ^ set(df.items()))} terms)")
        stored_post = set(con.execute("SELECT t.term, p.chunk_id, p.tf FROM postings p JOIN terms t ON t.id = p.term_id"))
        if stored_post != postings:
            problems.append(f"postings differ from a recount ({len(stored_post ^ postings)} rows)")
        if engine.store.stats() != {"chunks": len(rows), "nonempty": nonempty, "total_terms": total}:
            problems.append(f"collection stats {engine.store.stats()} don't match a recount")

        # Embeddings: reference counts and vectors.
        refs = Counter(k for (k,) in con.execute("SELECT cache_key FROM chunk_embeddings"))
        stored_refs = dict(con.execute("SELECT key, ref_count FROM embedding_cache"))
        if stored_refs != dict(refs):
            problems.append("embedding reference counts differ from the chunks using them")
        for _, _, text, cid, _ in rows:
            if (cid,) not in con.execute("SELECT chunk_id FROM chunk_embeddings WHERE cache_key = ?",
                                         (cache_key(FAKE.fingerprint, text),)).fetchall():
                problems.append(f"chunk {cid} has no embedding for its text")
                break

        # Vector index: exactly SQLite's chunks, each with its own vector.
        chunk_ids = np.array(sorted(r[3] for r in rows), dtype=np.int64)
        if not np.array_equal(engine.index.ids, chunk_ids):
            extra = np.setdiff1d(engine.index.ids, chunk_ids)
            missing = np.setdiff1d(chunk_ids, engine.index.ids)
            problems.append(f"vector index differs from SQLite: {len(extra)} extra (resurrected), {len(missing)} missing")
        else:
            by_id = {r[3]: r[2] for r in rows}
            expect = fake_embed([by_id[int(c)] for c in chunk_ids]) if len(chunk_ids) else np.empty((0, FAKE.dim))
            if not np.array_equal(engine.index.vectors, expect):
                problems.append("vector index holds a wrong vector")

        # The index file on disk, and the outbox around it.
        from .vector_store import CorruptIndex, VectorIndex
        try:
            on_disk = VectorIndex.load(folder / "store.index")
            if not (np.array_equal(on_disk.ids, engine.index.ids) and np.array_equal(on_disk.vectors, engine.index.vectors)
                    and (on_disk.applied, on_disk.nonce) == (engine.index.applied, engine.index.nonce)):
                problems.append("the index file on disk differs from the recovered index")
        except (FileNotFoundError, CorruptIndex) as err:
            problems.append(f"the index file on disk can't be loaded after recovery: {err}")
        through, last = engine.store.pruned_through(), engine.store.last_outbox_id()
        if [i for (i,) in con.execute("SELECT id FROM outbox ORDER BY id")] != list(range(through + 1, last + 1)):
            problems.append(f"the outbox isn't exactly rows {through + 1} to {last}")
        if engine.index.applied < through:
            problems.append(f"the index includes rows up to {engine.index.applied}, but rows up to {through} were pruned")

        # Search: no dead marker comes back, and every live document is found by its own marker.
        # Eight of each, drawn per round: reproducible, and over many rounds a different eight each time.
        from .hybrid import FusionConfig
        config = FusionConfig("convex", depth=50, weight=0.5, norm="tmm")
        pick = random.Random(f"check-{seed}-{acked}")
        dead, live = sorted(model.dead), sorted(model.live.items())
        for d, v in pick.sample(dead, min(8, len(dead))):
            if engine.store.bm25_scores(DEFAULT(marker(d, v)), engine.k1, engine.b):
                problems.append(f"keyword index still matches dead text {marker(d, v)}")
            hits = engine.search(marker(d, v), fake_embed([marker(d, v)])[0], config, k=10)
            if any(re.search(rf"\b{marker(d, v)}\b", h.chunk.text) for h in hits):  # whole word: mk1x1 isn't mk1x12
                problems.append(f"search returned dead text {marker(d, v)}")
        for d, v in pick.sample(live, min(8, len(live))):
            hits = engine.search(marker(d, v), fake_embed([marker(d, v)])[0], config, k=3)
            if not hits or hits[0].chunk.external_id != f"doc-{d}":
                problems.append(f"search for live doc-{d}'s marker didn't find it first")
    finally:
        engine.close()
    return problems


# ----- the harness ---------------------------------------------------------------------------------

def run_child(folder: Path, seed: int, start: int, stop: int, synchronous: str, *, delay: float | None,
              crash_at: str = "") -> tuple[str, str, int]:
    """Run operations start..stop-1 in a child; kill it after `delay` seconds, unless it ends first
    (done, or killed by its own crash point). Returns (how it ended, last point reached, return code)."""
    env = dict(os.environ, MEMRET_PHASE_FILE=str(folder / "phase"), OPENBLAS_NUM_THREADS="1")
    env.pop("MEMRET_CRASH_AT", None)
    if crash_at:
        env["MEMRET_CRASH_AT"] = crash_at
    (folder / "phase").write_bytes(b"\0" * 64)
    proc = subprocess.Popen([sys.executable, "-m", "memret.crash", "--child", str(folder), "--seed", str(seed),
                             "--start", str(start), "--stop", str(stop), "--synchronous", synchronous],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        if delay is None:
            _, err = proc.communicate(timeout=120)
        else:
            _, err = proc.communicate(timeout=delay)
        ended = "exited"  # finished on its own, or a crash point killed it
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGKILL)
        _, err = proc.communicate()
        ended = "killed"
    if proc.returncode not in (0, -signal.SIGKILL):
        raise RuntimeError(f"child failed with {proc.returncode}:\n{err.decode()[-2000:]}")
    if proc.returncode == -signal.SIGKILL and ended == "exited":
        ended = "crash point"
    return ended, read_phase(str(folder / "phase")), proc.returncode


def harness(out: Path, kills: int, targeted: int, seed: int, max_delay: float, synchronous: str) -> dict:
    """Random kills on one store that lives across all of them, then targeted kills at each named point."""
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "seed": seed, "synchronous": synchronous, "rounds": [], "targeted": {}, "seconds": 0.0}
    clock = time.perf_counter()

    def save() -> None:  # wall time is added up across resumed runs
        nonlocal clock
        now = time.perf_counter()
        state["seconds"] = state.get("seconds", 0.0) + now - clock
        clock = now
        state_path.write_text(json.dumps(state))

    folder = out / "store"
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"delays-{seed}-{len(state['rounds'])}")
    acked = read_acks(folder / "acks.log")
    model = model_after(seed, acked[-1] + 1 if acked else 0)
    model_at = acked[-1] + 1 if acked else 0
    while len(state["rounds"]) < kills:
        acked = read_acks(folder / "acks.log")
        start = acked[-1] + 1 if acked else 0
        delay = rng.uniform(0.0, max_delay)
        ended, phase, _ = run_child(folder, seed, start, 10**9, synchronous, delay=delay)
        acked = read_acks(folder / "acks.log")
        n_acked = acked[-1] + 1 if acked else 0
        if acked != list(range(n_acked)):
            raise RuntimeError("acks are not contiguous from 0")
        model = model_after(seed, n_acked, model, model_at)
        model_at = n_acked
        problems = check(folder, seed, n_acked, synchronous, model)
        state["rounds"].append({"delay": round(delay, 3), "ended": ended, "phase": phase, "acked": n_acked,
                                "ops_this_round": n_acked - start, "problems": problems})
        if problems:
            print(f"round {len(state['rounds'])}: {problems}", flush=True)
        if len(state["rounds"]) % 25 == 0:
            print(f"{len(state['rounds'])} kills, {n_acked} operations acked, "
                  f"{sum(bool(r['problems']) for r in state['rounds'])} rounds with problems", flush=True)
            save()
    save()

    for point in POINTS:
        done = state["targeted"].setdefault(point, [])
        while len(done) < targeted:
            # A fresh store per targeted kill, with some history, so the point is reached in a realistic state.
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                f = Path(tmp)
                warm_seed = seed + 1000 * (1 + POINTS.index(point)) + len(done)  # different history per kill
                run_child(f, warm_seed, 0, 40, synchronous, delay=None)  # history: 40 operations, no crash
                nth = 1 if point.startswith("recover.") else 1 + len(done) % 3  # recovery runs once per process
                ended, phase, _ = run_child(f, warm_seed, 40, 240, synchronous, delay=None, crash_at=f"{point}:{nth}")
                acked = read_acks(f / "acks.log")
                n_acked = acked[-1] + 1 if acked else 0
                problems = check(f, warm_seed, n_acked, synchronous)
                done.append({"ended": ended, "phase": phase, "acked": n_acked, "problems": problems})
                if problems:
                    print(f"targeted {point}: {problems}", flush=True)
        save()
    return state


def summary(state: dict) -> dict:
    rounds = state["rounds"]
    phases = Counter(r["phase"] or "(before the first point)" for r in rounds)
    from .experiment import machine
    return {
        "machine": machine(), "seconds": round(state.get("seconds", 0.0), 1),
        "seed": state["seed"], "synchronous": state["synchronous"], "random_kills": len(rounds),
        "rounds_with_problems": sum(bool(r["problems"]) for r in rounds),
        "operations_acked": rounds[-1]["acked"] if rounds else 0,
        "killed_mid_run": sum(r["ended"] == "killed" for r in rounds),
        "where_kills_landed": dict(phases.most_common()),
        "targeted": {p: {"kills": len(v), "crashed_at_point": sum(x["ended"] == "crash point" for x in v),
                         "with_problems": sum(bool(x["problems"]) for x in v)} for p, v in state["targeted"].items()},
        "problems": [r["problems"] for r in rounds if r["problems"]][:20],
    }


def markdown(s: dict) -> str:
    lines = ["# Phase 5: crash tests", "",
             f"{s['random_kills']} random SIGKILLs on one store that lived through all of them "
             f"(seed {s['seed']}, synchronous={s['synchronous']}); {s['operations_acked']} operations acked "
             f"along the way. After every kill the store was reopened (recovery ran) and checked.", "",
             f"Machine: {s['machine']['platform']}, {s['machine']['cpus']} CPUs; {s['seconds'] / 60:.0f} minutes.", "",
             f"**Rounds with any problem: {s['rounds_with_problems']} of {s['random_kills']}.**", "",
             "## Where the random kills landed", "",
             "The last named point the child had reached when the signal arrived.", "",
             "| Last point reached | Kills |", "| --- | --- |"]
    lines += [f"| `{p}` | {n} |" for p, n in s["where_kills_landed"].items()]
    lines += ["", "## Kills aimed at each dangerous point", "",
              "A fresh store with some history, then a child that kills itself the first, second or third time "
              "it reaches the point.", "", "| Point | Kills | Died at the point | With problems |", "| --- | --- | --- | --- |"]
    lines += [f"| `{p}` | {v['kills']} | {v['crashed_at_point']} | {v['with_problems']} |" for p, v in s["targeted"].items()]
    return "\n".join(lines + [""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kills", type=int, default=1000, help="random kills")
    parser.add_argument("--targeted", type=int, default=10, help="kills aimed at each named point")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-delay", type=float, default=1.5, help="seconds; each kill comes after a uniform delay up to this")
    parser.add_argument("--synchronous", default="FULL", choices=["OFF", "NORMAL", "FULL"])
    parser.add_argument("--out", type=Path, default=Path("runs/crash"))
    parser.add_argument("--report", type=Path, default=Path("reports/phase5"))
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--start", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--stop", type=int, default=10**9, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.child, args.seed, args.start, args.stop, args.synchronous)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    state = harness(args.out, args.kills, args.targeted, args.seed, args.max_delay, args.synchronous)
    s = summary(state)
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "crash.json").write_text(json.dumps(s, indent=2) + "\n")
    (args.report / "crash.md").write_text(markdown(s))
    print(json.dumps({k: s[k] for k in ("random_kills", "rounds_with_problems", "operations_acked")}))


if __name__ == "__main__":
    main()
