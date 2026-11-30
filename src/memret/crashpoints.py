"""Named points in the code where a crash is most dangerous, for the crash tests.

Production code calls hit("store.put.written") and similar at the moments that
matter: between writing rows and committing, between saving the vector index
and recording that it was saved, and so on. Normally hit() does nothing.

Two switches turn it on, both read once from the environment at import:

- MEMRET_CRASH_AT="name" or "name:n" makes the process SIGKILL itself the n-th
  time (default the first) it reaches that point. That is how the tests put a
  crash at each dangerous moment deterministically.
- MEMRET_PHASE_FILE=path records the most recent point reached in a small
  memory-mapped file. A process killed from outside at a random moment leaves
  its last point behind, so the crash harness can report where its random kills
  actually landed. A page written through mmap survives the death of the
  process; it does not survive a power cut, which nothing here claims to test.

SIGKILL rather than an exception: an exception would run finally blocks and
context managers, which a real crash doesn't.
"""

from __future__ import annotations

import mmap
import os
import signal
from collections import Counter

PHASE_BYTES = 64

_target = os.environ.get("MEMRET_CRASH_AT", "")
_name, _, _nth = _target.partition(":")
_nth_value = int(_nth) if _nth else 1
_counts: Counter[str] = Counter()
_phase: mmap.mmap | None = None


def _open_phase_file(path: str) -> mmap.mmap:
    with open(path, "a+b") as f:
        if os.path.getsize(path) < PHASE_BYTES:
            f.truncate(PHASE_BYTES)
        return mmap.mmap(f.fileno(), PHASE_BYTES)


if os.environ.get("MEMRET_PHASE_FILE"):
    _phase = _open_phase_file(os.environ["MEMRET_PHASE_FILE"])


def hit(point: str) -> None:
    """Mark that execution reached `point`; crash here if asked to."""
    if _phase is not None:
        _phase[:] = point.encode("ascii")[:PHASE_BYTES].ljust(PHASE_BYTES, b"\0")
    if _name and point == _name:
        _counts[point] += 1
        if _counts[point] == _nth_value:
            os.kill(os.getpid(), signal.SIGKILL)


def read_phase(path: str) -> str:
    """The last point a process recorded in its phase file ("" if none)."""
    try:
        with open(path, "rb") as f:
            return f.read(PHASE_BYTES).rstrip(b"\0").decode("ascii", "replace")
    except FileNotFoundError:
        return ""
