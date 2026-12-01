"""Facts that change over time, as a pure function of what was said and when we heard it.

An agent hears "I live in Boston" in January and "I moved to Atlanta" in March.
Both stay in memory: the first stops being *current*, it isn't deleted. Two
clocks matter, and this module keeps them apart:

- **Valid time**: when a fact was true in the world. Boston from January,
  Atlanta from March.
- **Record time**: when the system learned it. A message sent on 20 March that
  says "I've been in Atlanta since February" is recorded on 20 March but is
  valid from February.

The input is a list of assertions about one *slot* (a single-valued attribute
such as `home_city`), each with a value, the time it became true and the time
it was recorded. Everything else is derived:

    periods(assertions)  ->  the slot's timeline: who held it from when to when
    beliefs(assertions)  ->  that timeline as it was believed at every record time

Rules, in the order they apply:

0. A correction ("sorry, I meant Atlanta, not Austin") names the value it
   says was wrong. It voids the latest statement of that value still standing,
   with the period it belongs to, and takes that period's start: Austin was
   never true. Corrections are resolved in record order from the assertions
   alone, so forgetting the corrected turn re-derives correctly too: with no
   Austin to void, the correction stands at its own time.
1. Assertions are placed by valid time, not by arrival. A late message about
   the past is inserted into the past.
2. Two assertions about the same instant: the one recorded later wins.
3. Consecutive equal values merge. Saying the same thing twice is one period,
   with two pieces of evidence, not two memories. This is deduplication.
4. A period ends where the next one starts. Nothing ends on its own.

Because the result depends only on the assertions, forgetting is simple: delete
the assertions that came from the forgotten turn and derive again. The answer
to every question, including "what did we believe last Tuesday", is then what
it would have been had that turn never been said.

Times are strings in one format, "YYYY-MM-DDTHH:MM:SSZ" (UTC), so they compare
correctly as text.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import groupby
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Assertion:
    """One statement that a slot held a value from some time on."""

    id: int  # breaks ties between assertions recorded at the same instant: lower first
    value: str  # normalised: two assertions with equal values say the same thing
    valid_from: str  # when it became true in the world
    recorded_at: str  # when the system learned it
    corrects: str | None = None  # a correction: the (normalised) value it says was wrong (rule 0)


@dataclass(frozen=True)
class Period:
    """A value held from `start` until `end` (None: still held)."""

    value: str
    start: str
    end: str | None
    evidence: tuple[int, ...]  # ids of the assertions behind it, including restatements


@dataclass(frozen=True)
class Belief:
    """What the system believed, from `recorded_from` until `recorded_to`, about when a value held.

    A query "what was true at world time T, as known at record time S" matches
    the rows with recorded_from <= S < recorded_to and valid_from <= T < valid_to,
    where a missing end means "still".
    """

    value: str
    valid_from: str
    valid_to: str | None
    recorded_from: str
    recorded_to: str | None

    def holds(self, as_of: str, known_at: str) -> bool:
        return (self.recorded_from <= known_at and (self.recorded_to is None or known_at < self.recorded_to)
                and self.valid_from <= as_of and (self.valid_to is None or as_of < self.valid_to))


def standing(assertions: Iterable[Assertion]) -> list[Assertion]:
    """Rule 0: apply corrections in record order; what's left is what rules 1 to 4 see.

    A correction finds the latest standing statement of the value it names,
    voids the period that statement belongs to (it and any restatements in the
    same run), and takes the period's start: "I meant Atlanta, not Austin" says
    the whole Austin claim was wrong, from when it was said to hold. If no
    standing statement has that value, the correction stands as it is.
    """
    out: list[Assertion] = []
    for a in sorted(assertions, key=lambda a: (a.recorded_at, a.id)):
        wrong = next((x for x in reversed(out) if x.value == a.corrects), None) if a.corrects else None
        if wrong is not None:
            run = next((p for p in _periods(out) if wrong.id in p.evidence),
                       Period(wrong.value, wrong.valid_from, None, (wrong.id,)))
            out = [x for x in out if x.id not in run.evidence]
            a = replace(a, valid_from=run.start)
        out.append(a)
    return out


def periods(assertions: Iterable[Assertion]) -> list[Period]:
    """The slot's timeline from these assertions (rules 0 to 4 in the module docstring)."""
    return _periods(standing(assertions))


def _periods(assertions: Iterable[Assertion]) -> list[Period]:
    """Rules 1 to 4, on assertions whose corrections are already resolved."""
    segments: list[list] = []  # [value, start, evidence ids]
    for a in sorted(assertions, key=lambda a: (a.valid_from, a.recorded_at, a.id)):
        if segments and segments[-1][1] == a.valid_from and segments[-1][0] != a.value:
            segments.pop()  # rule 2: a later statement about the same instant replaces the earlier one
        if segments and segments[-1][0] == a.value:
            segments[-1][2].append(a.id)  # rule 3: the same value continues
        else:
            segments.append([a.value, a.valid_from, [a.id]])
    return [Period(v, start, segments[i + 1][1] if i + 1 < len(segments) else None, tuple(ids))
            for i, (v, start, ids) in enumerate(segments)]


def beliefs(assertions: Sequence[Assertion]) -> list[Belief]:
    """Every belief the system held about this slot, by replaying the assertions in the order they were recorded.

    After each record time, the timeline is derived from everything recorded so
    far. A period that appears is opened at that time; one that disappears or
    changes (a new value cut it short, a late message moved its start) is closed
    at that time and, if it changed, reopened in its new shape. Assertions
    recorded at the same instant are applied together.
    """
    ordered = sorted(assertions, key=lambda a: (a.recorded_at, a.id))
    seen: list[Assertion] = []
    open_rows: dict[tuple[str, str, str | None], str] = {}  # (value, start, end) -> recorded_from
    rows: list[Belief] = []
    for recorded_at, group in groupby(ordered, key=lambda a: a.recorded_at):
        seen.extend(group)
        now = {(p.value, p.start, p.end) for p in periods(seen)}
        for key in [k for k in open_rows if k not in now]:
            rows.append(Belief(*key, open_rows.pop(key), recorded_at))
        for key in now:
            open_rows.setdefault(key, recorded_at)
    rows.extend(Belief(*key, since, None) for key, since in open_rows.items())
    return sorted(rows, key=lambda b: (b.recorded_from, b.valid_from, b.value))


def value_at(rows: Iterable[Belief], as_of: str, known_at: str) -> str | None:
    """The slot's value at world time `as_of`, as known at record time `known_at`; None if it had none."""
    held = {b.value for b in rows if b.holds(as_of, known_at)}
    if len(held) > 1:  # periods never overlap, so this would be a bug in periods()
        raise AssertionError(f"several values held at once: {sorted(held)}")
    return held.pop() if held else None
