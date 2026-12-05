import numpy as np
import pytest

from memret.embed import ModelSpec
from memret.store import NewDocument, Store

MODEL = ModelSpec("test/model", "1", 4)
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma".split()


def doc(owner, ext, text, rng):
    v = rng.standard_normal((1, MODEL.dim)).astype(np.float32)
    return NewDocument(owner, "file", ext, text, [(0, len(text))], v / np.linalg.norm(v))


def text(rng):
    return " ".join(rng.choice(WORDS, size=int(rng.integers(1, 12))))


def test_the_copy_equals_sqlite_and_scores_are_identical_through_random_writes_and_rollbacks(tmp_path):
    rng = np.random.default_rng(7)
    mem = Store(tmp_path / "m.sqlite", MODEL, postings_in_memory=True)
    owners = [mem.owner(f"o{i}") for i in range(3)]
    for step in range(400):
        owner, ext = int(rng.choice(owners)), f"d{rng.integers(0, 60)}"
        action = rng.random()
        if action < 0.55:
            mem.put_document(doc(owner, ext, text(rng), rng))  # new, or a replacement
        elif action < 0.85:
            mem.forget(owner, "file", ext)
        else:  # a transaction that fails after writing: none of it may reach the copy
            with pytest.raises(RuntimeError):
                with mem.transaction():
                    mem.put_in_transaction(doc(owner, f"x{step}", text(rng), rng))
                    mem.forget_in_transaction(owner, "file", ext)
                    raise RuntimeError("abort")
        if step % 50 == 0:
            assert mem.postings_problems() == []
    assert mem.postings_problems() == []

    plain = Store(tmp_path / "m.sqlite", MODEL)  # the same database, read straight from SQLite
    for _ in range(50):
        terms = list(rng.choice(WORDS, size=int(rng.integers(1, 6))))
        a_ids, a = mem.bm25_arrays(terms, 0.9, 0.4)
        b_ids, b = plain.bm25_arrays(terms, 0.9, 0.4)
        assert np.array_equal(a_ids, b_ids) and np.array_equal(a, b)  # equal to the last bit, not approximately
        for owner in owners + [None]:
            assert np.array_equal(mem.live_mask(a_ids, owner), plain.live_mask(a_ids, owner))
    plain.close()
    mem.close()


def test_a_copy_that_cant_be_updated_is_dropped_and_sqlite_answers(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    s = Store(tmp_path / "m.sqlite", MODEL, postings_in_memory=True)
    o = s.owner("u")
    s.put_document(doc(o, "a", "alpha beta", rng))
    monkeypatch.setattr(s._mem, "apply", lambda *a: (_ for _ in ()).throw(MemoryError("no room")))
    s.put_document(doc(o, "b", "alpha gamma", rng))
    assert s._mem is None  # dropped, not trusted half-updated
    ids, _ = s.bm25_arrays(["alpha"], 0.9, 0.4)
    assert len(ids) == 2
    s.close()
