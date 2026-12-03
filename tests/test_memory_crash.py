"""Kill the process inside each memory transaction, reopen, and require a consistent store.

A child process runs one scripted conversation with MEMRET_CRASH_AT naming a
point; it SIGKILLs itself there. The parent reopens the store (recovery runs),
runs Memory.verify() (every memory equals a fresh derivation from the
assertions), finishes the conversation, and requires the final answers to be
exactly those of a run that never crashed.
"""

import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

CHILD = textwrap.dedent('''
    import sys
    from pathlib import Path
    sys.path.insert(0, {src!r})
    from memret.engine import Engine
    from memret.extract import ScriptedExtractor, Turn, make_fact
    from memret.memory import Memory
    from memret.embed import ModelSpec
    from memret.temporal import fake_embed

    MODEL = ModelSpec("test/model", "1", 8)
    folder = Path(sys.argv[1])
    TURNS = [("a", 0, "I live in Boston", "2026-01-10T09:00:00Z", [("Lives in Boston", "home_city", "Boston")]),
             ("b", 0, "I moved to Atlanta", "2026-03-02T09:00:00Z", [("Lives in Atlanta", "home_city", "Atlanta")]),
             ("c", 0, "I love jazz", "2026-03-05T09:00:00Z", [("Likes jazz",)])]
    clock = ["2026-01-10T09:00:00Z"]
    engine = Engine.open(folder / "m.sqlite", folder / "m.index", MODEL, fake_embed(8))
    memory = Memory(engine, ScriptedExtractor({{(s, p): [make_fact(*f) for f in fs] for s, p, _, _, fs in TURNS}}),
                    clock=lambda: clock[0])
    owner = engine.store.owner("u")
    for s, p, text, at, _ in TURNS:
        clock[0] = at
        memory.remember(owner, Turn(s, p, "user", text, at))
        memory.extract_pending()
    clock[0] = "2026-04-01T00:00:00Z"
    memory.forget_turn(owner, "b", 0, erase=True)
    engine.close()
''')

# Every visit of every point: three turns are remembered and extracted, one is forgotten (with erase).
POINTS = [f"{p}:{n}" for p in ("memory.remember.written", "memory.remember.committed", "memory.extract.written",
                               "memory.extract.committed") for n in (1, 2, 3)] + \
         [f"{p}:1" for p in ("memory.forget.written", "memory.forget.committed", "memory.erase.saved")]
SRC = str(Path(__file__).resolve().parents[1] / "src")


def run_child(folder: Path, crash_at: str | None) -> int:
    script = folder / "child.py"
    script.write_text(CHILD.format(src=SRC))
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMRET_")}
    if crash_at:
        env["MEMRET_CRASH_AT"] = crash_at
    return subprocess.run([sys.executable, str(script), str(folder)], env=env, timeout=120).returncode


def final_state(folder: Path):
    sys.path.insert(0, SRC)
    from memret.embed import ModelSpec
    from memret.engine import Engine
    from memret.extract import ScriptedExtractor, Turn, make_fact
    from memret.memory import Memory
    from memret.temporal import fake_embed

    turns = [("a", 0, "I live in Boston", "2026-01-10T09:00:00Z", [("Lives in Boston", "home_city", "Boston")]),
             ("b", 0, "I moved to Atlanta", "2026-03-02T09:00:00Z", [("Lives in Atlanta", "home_city", "Atlanta")]),
             ("c", 0, "I love jazz", "2026-03-05T09:00:00Z", [("Likes jazz",)])]
    clock = ["2026-04-02T00:00:00Z"]
    engine = Engine.open(folder / "m.sqlite", folder / "m.index", ModelSpec("test/model", "1", 8), fake_embed(8))
    try:
        memory = Memory(engine, ScriptedExtractor({(s, p): [make_fact(*f) for f in fs] for s, p, _, _, fs in turns}),
                        clock=lambda: clock[0])
        problems = memory.verify()
        owner = engine.store.owner("u")
        # Finish what the crashed run didn't: say any turn it never stored (except the forgotten one), extract, forget.
        for s, p, text, at, _ in turns:
            memory.remember(owner, Turn(s, p, "user", text, at))
        memory.extract_pending()
        memory.forget_turn(owner, "b", 0)
        return problems, memory.verify(), memory.current(owner, "home_city").value, sorted(f.text for f in memory.facts(owner))
    finally:
        engine.close()


@pytest.mark.parametrize("point", POINTS)
def test_a_crash_in_any_memory_transaction_leaves_a_consistent_store(tmp_path, point):
    assert run_child(tmp_path, point) == -signal.SIGKILL  # it really died at the point
    before, after, city, facts = final_state(tmp_path)
    assert before == [] and after == []
    assert (city, facts) == ("boston", ["Likes jazz", "Lives in Boston"])


def test_the_uncrashed_run_ends_in_the_same_state(tmp_path):
    assert run_child(tmp_path, None) == 0
    assert final_state(tmp_path)[2:] == ("boston", ["Likes jazz", "Lives in Boston"])
