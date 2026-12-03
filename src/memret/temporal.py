"""The temporal suite: Phase 6's gate.

Scripted conversations where facts change (temporal_suite.json), each with
the right answer at each date. Every scenario runs in a fresh store. With the
scripted extractor (the facts written in the suite), a failure is a bug in the
memory logic; the gate is 100%. With a real extractor, the same checks measure
the whole pipeline, extraction included, and the per-fact comparison with the
written facts measures extraction alone.
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .embed import ModelSpec
from .engine import Engine
from .extract import Extractor, Fact, ScriptedExtractor, Turn, iso_time, make_fact, normalise
from .memory import Memory

SUITE = Path(__file__).with_name("temporal_suite.json")


def load_suite(path: Path = SUITE) -> list[dict]:
    return json.loads(path.read_text())["scenarios"]


def turns_of(scenario: dict) -> list[tuple[Turn, list[Fact]]]:
    """Every 'say' step as a Turn (positions counted per session) with its written facts."""
    out, next_position = [], {}
    for step in scenario["steps"]:
        if "say" in step:
            s = step["say"]
            position = next_position.get(s["session"], 0)
            next_position[s["session"]] = position + 1
            turn = Turn(s["session"], position, s.get("role", "user"), s["text"], iso_time(s.get("said", step["at"])))
            out.append((turn, [make_fact(f["text"], f.get("slot"), f.get("value"), f.get("valid_from"), f.get("corrects"))
                                for f in s["facts"]]))
    return out


def scripted(scenario: dict) -> ScriptedExtractor:
    return ScriptedExtractor({(t.session_id, t.position): facts for t, facts in turns_of(scenario)})


@dataclass
class CheckResult:
    scenario: str
    check: dict
    at: str
    passed: bool
    got: object = None
    close: bool = False  # passed, or a slot value worded differently with half its words shared (a model's paraphrase)


@dataclass
class ScenarioRun:
    name: str
    checks: list[CheckResult] = field(default_factory=list)
    extracted: dict[tuple[str, int], list[Fact]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)  # Memory.verify() at the end


class _Recording:
    """Wraps an extractor to keep what it returned for each turn."""

    def __init__(self, inner: Extractor):
        self.inner, self.seen = inner, {}

    def extract(self, turn, context, known_slots):
        facts = self.inner.extract(turn, context, known_slots)
        self.seen[(turn.session_id, turn.position)] = facts
        return facts


def run_scenario(scenario: dict, extractor: Extractor, embed: Callable, model: ModelSpec, folder: Path) -> ScenarioRun:
    clock_now = [scenario["steps"][0]["at"]]
    engine = Engine.open(folder / "m.sqlite", folder / "m.index", model, embed)
    recording = _Recording(extractor)
    memory = Memory(engine, recording, clock=lambda: clock_now[0])
    owner = engine.store.owner("user")
    run = ScenarioRun(scenario["name"])
    turns = iter(turns_of(scenario))
    try:
        for step in scenario["steps"]:
            clock_now[0] = iso_time(step["at"])
            if "say" in step:
                turn, _ = next(turns)
                memory.remember(owner, turn)
                memory.extract_pending()
            elif "forget" in step:
                memory.forget_turn(owner, step["forget"]["session"], step["forget"]["position"])
            elif "check" in step:
                passed, got = _check(memory, owner, step["check"])
                close = passed or ("slot" in step["check"] and isinstance(got, str)
                                   and similar(got, _norm(step["check"]["expect"])))
                run.checks.append(CheckResult(scenario["name"], step["check"], clock_now[0], passed, got, close))
        run.extracted = recording.seen
        run.problems = memory.verify()
    finally:
        engine.close()
    return run


def _norm(v):
    return None if v is None else normalise(str(v))


def _check(memory: Memory, owner: int, c: dict) -> tuple[bool, object]:
    when = {"as_of": c.get("as_of"), "known_at": c.get("known_at")}
    if "slot" in c:
        view = memory.current(owner, c["slot"], **when)
        got = None if view is None else view.value
        return got == _norm(c["expect"]), got
    if "history" in c:
        got = [[v.value, v.valid_from, v.valid_to] for v in memory.history(owner, c["history"], known_at=c.get("known_at"))]
        want = [[_norm(v), iso_time(a), iso_time(b) if b else None] for v, a, b in c["expect"]]
        return got == want, got
    if "facts_count" in c:
        got = len(memory.facts(owner, **when))
        return got == c["facts_count"], got
    if "recall" in c:
        hits = memory.recall(owner, c["recall"], k=c.get("k", 5), **when)
        values = [h.memory.value for h in hits]
        texts = [h.memory.text for h in hits]
        ok = all(_norm(v) in values for v in c.get("expect_values", []))
        ok &= not any(_norm(v) in values for v in c.get("absent_values", []))
        ok &= not any(t in texts for t in c.get("absent_texts", []))
        if "distinct" in c:
            ok &= len({h.memory.id for h in hits}) == c["distinct"]
        return ok, values
    if "chats" in c:
        hits = memory.search_chats(owner, c["chats"], k=c.get("k", 3))
        ids = [f"{h.session_id}#{h.position}" for h in hits]
        ok = all(t in ids for t in c.get("expect_turns", [])) and not any(t in ids for t in c.get("absent_turns", []))
        return ok, ids
    raise ValueError(f"unknown check {c}")


def run_suite(extractor_for: Callable[[dict], Extractor], embed: Callable, model: ModelSpec,
              scenarios: list[dict] | None = None) -> list[ScenarioRun]:
    runs = []
    for scenario in scenarios or load_suite():
        with tempfile.TemporaryDirectory() as tmp:
            runs.append(run_scenario(scenario, extractor_for(scenario), embed, model, Path(tmp)))
    return runs


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalise(text)))


def similar(a: str, b: str) -> bool:
    """At least half the words in common (Jaccard >= 0.5): the same fact worded differently."""
    x, y = _words(a), _words(b)
    return bool(x | y) and len(x & y) / len(x | y) >= 0.5


def compare_facts(written: list[Fact], extracted: list[Fact]) -> dict[str, int]:
    """How many written facts an extractor found, strictly and leniently, and how many it added.

    A slotted fact matches an extracted one with the same base slot (before
    any ':qualifier') and the same normalised value; leniently, when one value
    contains the other ("atlanta" in "atlanta, georgia"). A standalone fact
    matches an extracted fact sharing at least half its words (Jaccard >= 0.5),
    slot or not; standalone facts have no single right wording.
    """
    def base(slot):
        return slot.split(":")[0]

    def match(w: Fact, e: Fact, lenient: bool) -> bool:
        if w.slot:
            if base(w.slot) != base(e.slot):
                return False
            return w.value == e.value or (lenient and (w.value in e.value or e.value in w.value))
        return similar(w.text, e.text)

    out = {"written": len(written), "extracted": len(extracted)}
    for mode in ("strict", "lenient"):
        free = list(extracted)
        found = 0
        for w in written:
            m = next((e for e in free if match(w, e, mode == "lenient")), None)
            if m is not None:
                free.remove(m)
                found += 1
        out[f"found_{mode}"] = found
        out[f"extra_{mode}"] = len(free)
    return out


def fake_embed(dim: int = 8) -> Callable:
    """Deterministic vectors for running the suite without a model. The checks don't depend on the embedder."""
    import hashlib

    def embed(texts):
        rows = [np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).standard_normal(dim)
                for t in texts]
        out = np.vstack(rows)
        return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)
    return embed
