"""The crash harness's own parts, and a few deterministic crashes. The 1,000-kill run is `python -m memret.crash`."""

import os
import signal
import sqlite3
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from memret.crash import BLOCK, POINTS, Model, check, model_after, op_at, read_acks, run_child
from memret.crashpoints import read_phase
from memret.vector_store import VectorIndex


def test_a_crash_point_kills_the_process_on_the_nth_visit_and_leaves_its_name(tmp_path):
    script = textwrap.dedent("""
        from memret import crashpoints
        for i in range(3):
            crashpoints.hit("somewhere")
            print(i, flush=True)
    """)
    env = dict(os.environ, MEMRET_CRASH_AT="somewhere:2", MEMRET_PHASE_FILE=str(tmp_path / "phase"))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == -signal.SIGKILL
    assert proc.stdout.split() == ["0"]
    assert read_phase(str(tmp_path / "phase")) == "somewhere"


def test_without_the_switches_a_crash_point_does_nothing():
    from memret import crashpoints
    crashpoints.hit("store.put.written")  # still alive


def test_read_acks_drops_a_line_torn_by_the_kill(tmp_path):
    path = tmp_path / "acks.log"
    path.write_bytes(b"0\n1\n2\n3")
    assert read_acks(path) == [0, 1, 2]
    assert path.read_bytes() == b"0\n1\n2\n"  # so the next child appends cleanly
    assert read_acks(tmp_path / "missing") == []


def test_the_operation_sequence_is_fixed_by_the_seed():
    assert [op_at(3, i) for i in range(50)] == [op_at(3, i) for i in range(50)]
    assert [op_at(3, i) for i in range(50)] != [op_at(4, i) for i in range(50)]
    assert op_at(3, BLOCK) != op_at(3, BLOCK - 1) or op_at(3, BLOCK + 1) != op_at(3, BLOCK)
    kinds = [op_at(0, i).kind for i in range(5000)]
    assert 0.5 < kinds.count("put") / 5000 < 0.6


def test_the_model_can_continue_from_where_it_was():
    m = model_after(1, 300)
    assert model_after(1, 700, m.copy(), 300).live == model_after(1, 700).live


@pytest.fixture(scope="module")
def healthy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("store")
    ended, _, code = run_child(folder, 7, 0, 80, "FULL", delay=None)
    assert (ended, code) == ("exited", 0)
    return folder


def copy_of(folder, tmp_path):
    for p in folder.iterdir():
        if p.is_file():
            (tmp_path / p.name).write_bytes(p.read_bytes())
    return tmp_path


def test_a_clean_run_passes_every_check(healthy):
    assert check(healthy, 7, len(read_acks(healthy / "acks.log")), "FULL") == []


def test_the_checks_catch_a_lost_posting(healthy, tmp_path):
    f = copy_of(healthy, tmp_path)
    con = sqlite3.connect(f / "store.sqlite")
    con.execute("DELETE FROM postings WHERE (term_id, chunk_id) IN (SELECT term_id, chunk_id FROM postings LIMIT 1)")
    con.commit()
    con.close()
    assert any("postings differ" in p for p in check(f, 7, 80, "FULL"))


def test_the_checks_catch_a_resurrected_vector(healthy, tmp_path):
    f = copy_of(healthy, tmp_path)
    index = VectorIndex.load(f / "store.index")
    ghost = VectorIndex(index.dim, index.fingerprint, np.r_[index.ids, index.ids.max() + 1000],
                        np.vstack([index.vectors, index.vectors[:1]]), applied=index.applied, nonce=index.nonce)
    ghost.save(f / "store.index")
    assert any("resurrected" in p for p in check(f, 7, 80, "FULL"))


def test_the_checks_catch_a_lost_document(healthy, tmp_path):
    f = copy_of(healthy, tmp_path)
    con = sqlite3.connect(f / "store.sqlite")
    con.execute("PRAGMA foreign_keys = OFF")
    con.execute("DELETE FROM documents WHERE id = (SELECT max(id) FROM documents)")
    con.commit()
    con.close()
    problems = check(f, 7, 80, "FULL")
    assert any("documents differ" in p for p in problems)


def test_the_checks_catch_an_index_file_recovery_failed_to_save(healthy, tmp_path, monkeypatch):
    f = copy_of(healthy, tmp_path)
    (f / "store.index").unlink()  # so recovery must rebuild and save
    monkeypatch.setattr(VectorIndex, "save", lambda self, path: setattr(self, "saved", self.applied))  # it "saves"
    problems = check(f, 7, 80, "FULL")
    assert any("index file on disk" in p for p in problems)
    assert not any("vector index differs" in p for p in problems)  # memory is right: only the file check sees it


@pytest.mark.parametrize("point", ["store.put.written", "store.forget.committed", "index.save.tmp_written",
                                   "worker.saved", "store.prune.written", "store.prune.committed", "recover.loaded"])
def test_a_crash_at_a_dangerous_point_loses_and_resurrects_nothing(healthy, tmp_path, point):
    assert point in POINTS
    f = copy_of(healthy, tmp_path)
    ended, phase, _ = run_child(f, 7, 80, 400, "FULL", delay=None, crash_at=f"{point}:1")
    assert ended == "crash point" and phase == point
    assert check(f, 7, len(read_acks(f / "acks.log")), "FULL") == []


def test_model_tracks_dead_versions():
    m = Model()
    from memret.crash import Op
    m.apply(Op(0, "put", 1))
    m.apply(Op(1, "put", 1))
    m.apply(Op(2, "forget", 1))
    assert m.live == {} and len(m.dead) == 2
