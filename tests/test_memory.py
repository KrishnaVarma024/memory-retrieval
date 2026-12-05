import hashlib

import numpy as np
import pytest

from memret.embed import ModelSpec
from memret.engine import Engine
from memret.extract import ExtractionFailed, ExtractionStopped, ScriptedExtractor, Turn, make_fact
from memret.memory import ExtractRun, Memory, add_seconds

MODEL = ModelSpec("test/model", "1", 8)
JAN, FEB, MAR, APR, MAY, JUN = (f"2026-0{m}-01T00:00:00Z" for m in range(1, 7))


def embed(texts):
    """Deterministic across processes (unlike hash()), so a test never depends on PYTHONHASHSEED."""
    rows = [np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).standard_normal(MODEL.dim)
            for t in texts]
    out = np.vstack(rows)
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def engine(tmp_path):
    e = Engine.open(tmp_path / "m.sqlite", tmp_path / "m.index", MODEL, embed)
    yield e
    e.close()


def build(engine, script, **kw):
    """A Memory whose extractor returns, for turn (session, position), the facts given in `script`."""
    facts = {key: [make_fact(*f) for f in fs] for key, fs in script.items()}
    clock = Clock(JAN)
    return Memory(engine, ScriptedExtractor(facts, kw.pop("fail", None)), clock=clock, **kw), clock


def say(memory, clock, owner, session, position, text, at, *, recorded=None, role="user"):
    """A turn said at `at`, extracted at `recorded` (default: when it was said)."""
    clock.now = at
    memory.remember(owner, Turn(session, position, role, text, at))
    clock.now = recorded or at
    return memory.extract_pending()


def test_a_turn_is_stored_searchable_and_queued_in_one_go(engine):
    m, clock = build(engine, {})
    o = engine.store.owner("u")
    r = m.remember(o, Turn("s1", 0, "user", "I adopted a greyhound named Comet", JAN))
    assert r.status == "inserted" and r.queued and m.pending(o) == {"waiting": 1, "given_up": 0}
    assert [h.text for h in m.search_chats(o, "greyhound")] == ["I adopted a greyhound named Comet"]
    assert m.remember(o, Turn("s1", 0, "user", "I adopted a greyhound named Comet", JAN)).status == "unchanged"
    with pytest.raises(ValueError):
        m.remember(o, Turn("s1", 0, "user", "edited text", JAN))
    assert not m.remember(o, Turn("s1", 1, "assistant", "What a great name!", JAN)).queued  # users' turns only


def test_a_new_value_supersedes_the_old_without_deleting_it(engine):
    m, clock = build(engine, {("s1", 0): [("Lives in Boston", "home_city", "Boston")],
                              ("s2", 0): [("Moved to Atlanta", "home_city", "Atlanta")]})
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I live in Boston", JAN)
    say(m, clock, o, "s2", 0, "I just moved to Atlanta", MAR)
    clock.now = APR
    assert m.current(o, "home_city").value == "atlanta"
    assert m.current(o, "home_city", as_of=FEB).value == "boston"
    assert [(v.value, v.valid_from, v.valid_to) for v in m.history(o, "home_city")] == [
        ("boston", JAN, MAR), ("atlanta", MAR, None)]
    assert m.verify() == []


def test_known_at_answers_with_what_we_knew_then(engine):
    """Told on 1 April that the move happened on 1 February."""
    m, clock = build(engine, {("s1", 0): [("Lives in Boston", "home_city", "Boston")],
                              ("s2", 0): [("Moved to Atlanta", "home_city", "Atlanta", FEB)]})
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I live in Boston", JAN)
    say(m, clock, o, "s2", 0, "I moved to Atlanta on 1 Feb", APR)
    clock.now = MAY
    assert m.current(o, "home_city", as_of=MAR).value == "atlanta"
    assert m.current(o, "home_city", as_of=MAR, known_at=MAR).value == "boston"
    assert m.current(o, "home_city", as_of=MAR, known_at="2025-12-01") is None  # before we heard anything


def test_repeating_a_fact_adds_evidence_not_memories(engine):
    m, clock = build(engine, {("s1", i): [("Likes jazz",)] for i in range(5)}
                     | {("s1", 9): [("Plays the cello",)], ("s1", 10): [("Runs marathons",)]})
    o = engine.store.owner("u")
    for i in [0, 1, 2, 3, 4, 9, 10]:
        say(m, clock, o, "s1", i, f"turn {i}", JAN)
    facts = m.facts(o)
    assert sorted(f.text for f in facts) == ["Likes jazz", "Plays the cello", "Runs marathons"]
    assert len({h.memory.id for h in m.recall(o, "jazz", k=3)}) == 3  # five restatements can't crowd out the rest
    assert engine.store.con.execute("SELECT count(*) FROM assertions").fetchone() == (7,)


def test_recall_never_returns_a_superseded_value(engine):
    m, clock = build(engine, {("s1", 0): [("Works at Acme", "employer", "Acme")],
                              ("s2", 0): [("Works at Stripe", "employer", "Stripe")]})
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I work at Acme", JAN)
    say(m, clock, o, "s2", 0, "I joined Stripe", MAR)
    clock.now = APR
    assert [h.memory.value for h in m.recall(o, "where does she work Acme", k=5)] == ["stripe"]
    assert [h.memory.value for h in m.recall(o, "where does she work", k=5, as_of=FEB)] == ["acme"]


def test_forgetting_the_turn_that_changed_a_value_brings_the_old_one_back(engine):
    m, clock = build(engine, {("s1", 0): [("Lives in Boston", "home_city", "Boston")],
                              ("s2", 0): [("Moved to Atlanta", "home_city", "Atlanta")]})
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I live in Boston", JAN)
    say(m, clock, o, "s2", 0, "I moved to Atlanta", MAR)
    clock.now = APR
    r = m.forget_turn(o, "s2", 0)
    assert (r.memories_removed, r.memories_changed) == (1, 1)
    assert m.current(o, "home_city").value == "boston"
    assert m.current(o, "home_city", known_at=MAR).value == "boston"  # as if it was never said, even looking back
    assert [h.memory.value for h in m.recall(o, "Atlanta")] == ["boston"]
    assert [h.session_id for h in m.search_chats(o, "Atlanta")] == ["s1"]
    assert m.verify() == []


def test_a_fact_with_other_evidence_survives_forgetting_one_turn(engine):
    m, clock = build(engine, {("s1", 0): [("Likes jazz",)], ("s2", 0): [("Likes jazz",)]})
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I love jazz", JAN)
    say(m, clock, o, "s2", 0, "jazz is my thing", MAR)
    clock.now = APR
    m.forget_turn(o, "s1", 0)
    assert [(f.text, f.valid_from) for f in m.facts(o)] == [("Likes jazz", MAR)]  # now known only from March
    m.forget_turn(o, "s2", 0)
    assert m.facts(o) == [] and m.verify() == []


def test_forget_memory_forgets_every_turn_that_says_it(engine):
    m, clock = build(engine, {("s1", 0): [("Likes jazz",)], ("s2", 0): [("Likes jazz",), ("Has a cat",)]})
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I love jazz", JAN)
    say(m, clock, o, "s2", 0, "jazz, and my cat", FEB)
    clock.now = MAR
    jazz = next(f for f in m.facts(o) if f.text == "Likes jazz")
    assert m.forget_memory(o, jazz.id) == [("s1", 0), ("s2", 0)]
    assert m.facts(o) == [] and m.search_chats(o, "jazz") == []  # the cat went with the turn that said it


def test_failed_extraction_is_retried_with_backoff_then_given_up(engine):
    m, clock = build(engine, {("s1", 0): [("Likes jazz",)]}, fail={("s1", 0): 2}, max_attempts=3, retry_after=60)
    o = engine.store.owner("u")
    run = say(m, clock, o, "s1", 0, "I love jazz", JAN)
    assert (run.turns, run.failed) == (0, 1)
    assert m.extract_pending().turns == 0  # not due yet
    clock.now = add_seconds(JAN, 60)
    assert m.extract_pending().failed == 1  # second failure: now due after 120 s more
    clock.now = add_seconds(JAN, 180)
    assert m.extract_pending().turns == 1 and [f.text for f in m.facts(o)] == ["Likes jazz"]
    assert m.pending(o) == {"waiting": 0, "given_up": 0}


def test_extraction_gives_up_after_max_attempts_and_keeps_the_turn(engine):
    m, clock = build(engine, {}, fail={("s1", 0): 99}, max_attempts=2, retry_after=1)
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I love jazz", JAN)
    clock.now = add_seconds(JAN, 10)
    assert m.extract_pending().gave_up == 1
    assert m.pending(o) == {"waiting": 0, "given_up": 1}
    assert [h.text for h in m.search_chats(o, "jazz")] == ["I love jazz"]  # nothing lost: the turn itself


def test_a_stopped_extractor_leaves_turns_queued(engine):
    class Broken:
        def extract(self, *a):
            raise ExtractionStopped("bad key")
    clock = Clock(JAN)
    m = Memory(engine, Broken(), clock=clock)
    o = engine.store.owner("u")
    m.remember(o, Turn("s1", 0, "user", "hello", JAN))
    with pytest.raises(ExtractionStopped):
        m.extract_pending()
    assert m.pending(o) == {"waiting": 1, "given_up": 0}


def test_a_turn_that_fails_for_good_is_given_up_at_once(engine):
    class CutOff:
        calls = 0

        def extract(self, *a):
            CutOff.calls += 1
            raise ExtractionFailed("the reply was cut off at max_tokens=1024", retry=False)
    clock = Clock(JAN)
    m = Memory(engine, CutOff(), clock=clock)
    o = engine.store.owner("u")
    m.remember(o, Turn("s1", 0, "user", "a very long message", JAN))
    assert m.extract_pending() == ExtractRun(0, 0, 0, 1)
    clock.now = "2026-12-31T00:00:00Z"
    m.extract_pending()
    assert CutOff.calls == 1 and m.pending(o) == {"waiting": 0, "given_up": 1}


def test_search_chats_filters_by_time(engine):
    m, clock = build(engine, {})
    o = engine.store.owner("u")
    for i, at in enumerate([JAN, FEB, MAR]):
        m.remember(o, Turn("s", i, "user", f"budget meeting number {i}", at))
    assert [h.position for h in m.search_chats(o, "budget meeting", since=FEB, until=MAR)] == [1]
    assert len(m.search_chats(o, "budget meeting")) == 3


def test_owners_never_see_each_others_memories(engine):
    m, clock = build(engine, {("a", 0): [("Lives in Boston", "home_city", "Boston")],
                              ("b", 0): [("Lives in Paris", "home_city", "Paris")]})
    alice, bob = engine.store.owner("alice"), engine.store.owner("bob")
    say(m, clock, alice, "a", 0, "I live in Boston", JAN)
    say(m, clock, bob, "b", 0, "I live in Paris", JAN)
    clock.now = FEB
    assert m.current(alice, "home_city").value == "boston" and m.current(bob, "home_city").value == "paris"
    assert [h.memory.value for h in m.recall(alice, "Paris")] == ["boston"]
    assert [h.session_id for h in m.search_chats(alice, "Paris")] == ["a"]


def test_verify_catches_a_memory_that_drifted_from_its_assertions(engine):
    m, clock = build(engine, {("s1", 0): [("Lives in Boston", "home_city", "Boston")]})
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I live in Boston", JAN)
    engine.store.con.execute("UPDATE memory_beliefs SET valid_to = ?", (MAR,))
    assert any("beliefs differ" in p for p in m.verify())


def test_erase_leaves_no_trace_of_a_forgotten_turn_on_disk(engine, tmp_path):
    m, clock = build(engine, {("s1", 0): [("Takes zqxjvmedication daily",)]})
    o = engine.store.owner("u")
    say(m, clock, o, "s1", 0, "I take zqxjvmedication every day", JAN)
    engine.checkpoint()
    m.forget_turn(o, "s1", 0, erase=True)
    leftovers = [p.name for p in tmp_path.iterdir() if p.is_file() and b"zqxjv" in p.read_bytes()]
    assert leftovers == []


def test_recall_works_past_sqlites_limit_on_bound_parameters(engine):
    """recall once bound every valid memory's id as a parameter; SQLite allows 32,766 a statement."""
    m, clock = build(engine, {})
    o = engine.store.owner("u")
    n = 32_800
    with engine.store.transaction("test.bulk"):
        for i in range(n):
            text = f"Fact number {i}"
            put = engine.store.put_in_transaction(engine.prepare(o, "memory", f"f{i}", text))
            mid = engine.store.con.execute("INSERT INTO memories(owner_id, slot, value, document_id) VALUES (?, '', ?, ?)",
                                           (o, text.lower(), put.document_id)).lastrowid
            engine.store.con.execute("INSERT INTO memory_beliefs VALUES (?, ?, NULL, ?, NULL)", (mid, JAN, JAN))
    hits = m.recall(o, "fact number 7", k=3)
    assert len(hits) == 3 and len(m.facts(o)) == n


def test_forgetting_an_owner_removes_everything_they_had_and_nothing_of_anyone_else(engine):
    m, clock = build(engine, {("s", 0): [("Lives in Boston", "home_city", "boston")],
                              ("t", 0): [("Lives in Boston", "home_city", "boston")]})
    a, b = engine.store.owner("a"), engine.store.owner("b")
    for owner, session in ((a, "s"), (b, "t")):
        m.remember(owner, Turn(session, 0, "user", "I live in Boston", JAN))
        engine.put(owner, "file", "notes", "the same note, word for word")
    m.extract_pending()
    assert m.forget_owner(a) == 3  # the turn, the note, and the memory's own document
    tables = ("documents", "chunks", "turns", "assertions", "memories", "extraction_queue")
    left = {t: engine.store.con.execute(f"SELECT count(*) FROM {t} WHERE owner_id = ?" if t != "extraction_queue"
                                        else "SELECT count(*) FROM extraction_queue", (a,) if t != "extraction_queue"
                                        else ()).fetchone()[0] for t in tables}
    assert left == dict.fromkeys(tables, 0) and engine.store.owner_id("a") is None
    assert [f.value for f in m.facts(b)] == ["boston"] and m.verify() == []
    shared = engine.store.cached_vectors(["the same note, word for word"])
    assert len(shared) == 1  # b's copy still has its vector: the shared cache entry lost one reference, not its row
