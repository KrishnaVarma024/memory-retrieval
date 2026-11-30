import numpy as np
import pytest

from memret.embed import ModelSpec
from memret.store import NewDocument, Store
from memret.vector_store import CorruptIndex, VectorIndex, catch_up, checkpoint, dense_candidates, recover

MODEL = ModelSpec("test/model", "1", 4)


def vec(i: int) -> np.ndarray:
    v = np.random.default_rng(i).standard_normal(MODEL.dim).astype(np.float32)
    return v / np.linalg.norm(v)


def put(store: Store, owner: int, ext: str, text: str, seed: int) -> tuple[int, ...]:
    return store.put_document(NewDocument(owner, "file", ext, text, [(0, len(text))], vec(seed)[None, :])).chunk_ids


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "m.sqlite", MODEL)
    yield s
    s.close()


def empty() -> VectorIndex:
    return VectorIndex(MODEL.dim, MODEL.fingerprint)


def test_add_keeps_rows_in_id_order_and_skips_ids_it_has():
    index = empty()
    assert index.add(np.array([5, 2]), np.vstack([vec(5), vec(2)])) == 2
    assert index.add(np.array([2, 9]), np.vstack([vec(99), vec(9)])) == 1  # 2 again: kept as it was
    assert index.ids.tolist() == [2, 5, 9]
    np.testing.assert_array_equal(index.vectors[0], vec(2))
    assert index.remove(np.array([5, 77])) == 1 and index.ids.tolist() == [2, 9]


def test_save_and_load_round_trip(tmp_path):
    index = empty()
    index.add(np.array([1, 3]), np.vstack([vec(1), vec(3)]))
    index.applied = 42
    index.save(tmp_path / "i")
    back = VectorIndex.load(tmp_path / "i")
    assert back.ids.tolist() == [1, 3] and back.applied == 42 and back.fingerprint == MODEL.fingerprint
    np.testing.assert_array_equal(back.vectors, index.vectors)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("damage", ["flip", "truncate", "garbage"])
def test_a_damaged_file_is_detected(tmp_path, damage):
    index = empty()
    index.add(np.array([1]), vec(1)[None, :])
    index.save(tmp_path / "i")
    data = bytearray((tmp_path / "i").read_bytes())
    if damage == "flip":
        data[len(data) // 2] ^= 1
    elif damage == "truncate":
        data = data[:-5]
    else:
        data = bytearray(b"not an index at all")
    (tmp_path / "i").write_bytes(bytes(data))
    with pytest.raises(CorruptIndex):
        VectorIndex.load(tmp_path / "i")


def test_replay_is_idempotent(store):
    o = store.owner("a")
    put(store, o, "x", "one", 1)
    put(store, o, "y", "two", 2)
    store.forget(o, "file", "x")
    once = empty()
    catch_up(store, once)
    twice = empty()
    catch_up(store, twice)
    twice.applied = 0
    catch_up(store, twice)  # every row again, as after a crash before the file was saved
    assert once.ids.tolist() == twice.ids.tolist() == [2]
    np.testing.assert_array_equal(once.vectors, twice.vectors)


def test_a_chunk_added_and_removed_between_checkpoints_never_appears(store):
    o = store.owner("a")
    put(store, o, "x", "first", 1)
    put(store, o, "x", "second", 2)  # replaces the first chunk
    put(store, o, "y", "third", 3)
    index = empty()
    assert catch_up(store, index) == 4  # index, unindex, index, index
    assert index.ids.tolist() == [2, 3]
    assert index.applied == store.last_outbox_id()


def test_recover_rebuilds_when_the_file_is_missing_then_loads_it(store, tmp_path):
    o = store.owner("a")
    put(store, o, "x", "one", 1)
    index, how = recover(store, tmp_path / "i")
    assert how.how == "rebuilt: no index file" and index.ids.tolist() == [1]
    index, how = recover(store, tmp_path / "i")
    assert how.how == "loaded" and how.replayed == 0


def test_recover_replays_what_the_file_missed(store, tmp_path):
    o = store.owner("a")
    put(store, o, "x", "one", 1)
    recover(store, tmp_path / "i")
    put(store, o, "y", "two", 2)
    store.forget(o, "file", "x")
    index, how = recover(store, tmp_path / "i")
    assert (how.how, how.replayed) == ("loaded", 2)
    assert index.ids.tolist() == [2]
    assert VectorIndex.load(tmp_path / "i").applied == store.last_outbox_id()  # saved after replay


@pytest.mark.parametrize("problem", ["corrupt", "other model", "ahead of the database"])
def test_recover_rebuilds_from_sqlite_when_the_file_cant_be_trusted(store, tmp_path, problem):
    o = store.owner("a")
    put(store, o, "x", "one", 1)
    path = tmp_path / "i"
    bad = empty()
    bad.add(np.array([1, 50]), np.vstack([vec(1), vec(50)]))  # 50: a chunk this database never had
    if problem == "corrupt":
        path.write_bytes(b"MRVI1\n broken")
    elif problem == "other model":
        VectorIndex(MODEL.dim, "another/model@1", bad.ids, bad.vectors, applied=1).save(path)
    else:
        VectorIndex(MODEL.dim, MODEL.fingerprint, bad.ids, bad.vectors, applied=99).save(path)
    index, how = recover(store, path)
    assert how.how.startswith("rebuilt") and index.ids.tolist() == [1]


def test_recover_clears_temporary_files_left_by_a_killed_save(store, tmp_path):
    (tmp_path / "i.abc123.tmp").write_bytes(b"half a file")
    recover(store, tmp_path / "i")
    assert not list(tmp_path.glob("*.tmp"))


def test_checkpoint_saves_only_when_there_is_work(store, tmp_path):
    o = store.owner("a")
    index, _ = recover(store, tmp_path / "i")
    put(store, o, "x", "one", 1)
    assert checkpoint(store, index, tmp_path / "i") == 1
    assert VectorIndex.load(tmp_path / "i").ids.tolist() == [1]
    assert store.con.execute("SELECT count(*) FROM outbox WHERE done_at IS NULL").fetchone() == (0,)
    assert checkpoint(store, index, tmp_path / "i") == 0


def test_dense_candidates_skip_dead_and_foreign_chunks_without_losing_depth(store):
    a, b = store.owner("a"), store.owner("b")
    for i in range(6):
        put(store, a if i % 2 == 0 else b, f"d{i}", f"text {i}", i)
    index = empty()
    catch_up(store, index)
    query = vec(0)
    store.forget(a, "file", "d0")  # the best match, now dead but still in the index
    ids, scores, every = dense_candidates(store, index, query, depth=2, owner_id=a)
    assert len(every) == 6  # every row is still scored
    assert 1 not in ids.tolist() and len(ids) == 2  # d0 (chunk 1) skipped, the depth still filled
    assert set(ids.tolist()) <= {3, 5}  # only owner a's live chunks
    assert np.all(np.diff(scores) <= 0)
