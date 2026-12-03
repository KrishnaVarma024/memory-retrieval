"""Quickstart: a memory that knows what is true now, what was true then, and what it believed then.

Needs ANTHROPIC_API_KEY in the environment: one model call per user message, two here.
The first run downloads the embedding model (about 130 MB). Run: uv run python examples/quickstart.py
"""
import shutil
import tempfile
from pathlib import Path

from memret.embed import BGE_SMALL, Embedder
from memret.engine import Engine
from memret.extract import ClaudeExtractor, Turn
from memret.memory import Memory

home = Path(tempfile.mkdtemp())
embedder = Embedder(BGE_SMALL)                       # bge-small-en-v1.5, pinned to one commit
engine = Engine.open(home / "memory.sqlite", home / "memory.index", BGE_SMALL, embedder.encode)
now = ["2026-01-10T09:00:00Z"]                       # the clock is injectable; here it replays two months
memory = Memory(engine, ClaudeExtractor(), clock=lambda: now[0],
                embed_query=lambda q: embedder.encode([embedder.query_text(q)])[0])
me = engine.store.owner("demo-user")

memory.remember(me, Turn("s1", 0, "user", "I live in Boston.", now[0]))
memory.extract_pending()
now[0] = "2026-03-20T09:00:00Z"
memory.remember(me, Turn("s2", 0, "user", "Forgot to say: I moved to Atlanta on 1 February.", now[0]))
memory.extract_pending()

print(memory.current(me, "home_city").value)                                             # atlanta
print(memory.current(me, "home_city", as_of="2026-01-20").value)                         # boston
print(memory.current(me, "home_city", as_of="2026-02-15", known_at="2026-03-01").value)  # boston: believed then
print([h.memory.text for h in memory.recall(me, "Where does the user live?")])          # Atlanta only
memory.forget_turn(me, "s2", 0)                                                          # as if never said
print(memory.current(me, "home_city").value)                                             # boston
engine.close()
shutil.rmtree(home)
