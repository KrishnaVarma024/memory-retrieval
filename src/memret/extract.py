"""Turning a chat turn into facts: the one place Phase 6 uses a language model.

A fact is a short sentence about the user, plus, when it describes a
single-valued attribute that can change ("lives in Atlanta"), the *slot* it
fills and its value. Slots are what let a new fact replace an old one: "home
city: Atlanta" supersedes "home city: Boston". A fact without a slot ("likes
jazz") is never superseded, only deduplicated by its text.

Supersession works only if the same attribute always gets the same slot name,
so slots come from a fixed vocabulary (SLOTS), optionally qualified when a user
has several of one kind ("deadline:thesis", "deadline:visa"). Values are
normalised (normalise) before comparison, so "Atlanta" and "atlanta." are the
same value.

Two extractors:

- ScriptedExtractor returns facts written down in advance for each turn. The
  temporal suite uses it, so the gate tests the memory logic, not a model.
- ClaudeExtractor asks Claude through the Messages API, using only the
  standard library. It validates the reply against the schema below and
  raises ExtractionFailed (worth retrying later) or ExtractionStopped (stop
  the run: a bad key, a spent budget) rather than store anything malformed.

Failures follow the outbox's rule: the turn is already stored and searchable,
and extraction is retried later (memory.Memory.extract_pending).
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Protocol, Sequence

SLOTS = (
    "home_city", "home_country", "employer", "job_title", "school", "degree", "relationship_status",
    "partner", "pet", "car", "phone", "diet", "favorite_cuisine", "favorite_sport", "preferred_language",
    "timezone", "fitness_goal", "current_project", "deadline", "budget",
)
_SLOT = re.compile(r"^([a-z_]+)(?::([a-z0-9][a-z0-9_-]{0,40}))?$")
_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?Z?)?$")


class ExtractionFailed(Exception):
    """This turn's extraction failed. retry=True (a timeout, a malformed reply): try the turn again later.
    retry=False: this turn will fail the same way every time (its reply doesn't fit in max_tokens), so give up
    on it now instead of spending the remaining attempts."""

    def __init__(self, message: str, *, retry: bool = True):
        super().__init__(message)
        self.retry = retry


class ExtractionStopped(Exception):
    """Stop extracting altogether: retrying can't help (a rejected key, a spent call budget)."""


@dataclass(frozen=True)
class Turn:
    session_id: str
    position: int
    role: str  # 'user' or 'assistant'
    text: str
    occurred_at: str  # "YYYY-MM-DDTHH:MM:SSZ", UTC


@dataclass(frozen=True)
class Fact:
    text: str  # what search shows, e.g. "Lives in Atlanta"
    slot: str = ""  # '' for a standalone fact
    value: str = ""  # normalised; for a standalone fact, its normalised text
    valid_from: str | None = None  # None: from when the turn was said
    corrects: str | None = None  # "I meant Atlanta, not Austin": the normalised wrong value (timeline rule 0)


class Extractor(Protocol):
    def extract(self, turn: Turn, context: Sequence[Turn], known_slots: Sequence[str]) -> list[Fact]: ...


def normalise(text: str) -> str:
    """The form two values are compared in: NFKC, case-folded, single spaces, no surrounding punctuation."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" .,;:!?\"'`()[]")


def iso_time(value: str) -> str:
    """'2026-03-01', '2026-03-01 09:30' or '2026-03-01T09:30:00Z' as '2026-03-01T09:30:00Z'. ValueError otherwise."""
    m = _DATE.match(value.strip())
    if not m:
        raise ValueError(f"not a date: {value!r}")
    y, mo, d, h, mi, s = m.groups()
    time.strptime(f"{y}-{mo}-{d}", "%Y-%m-%d")  # rejects 2026-02-30
    return f"{y}-{mo}-{d}T{h or '00'}:{mi or '00'}:{s or '00'}Z"


def make_fact(text: str, slot: str | None = None, value: str | None = None, valid_from: str | None = None,
              corrects: str | None = None) -> Fact:
    """A validated Fact: a known slot, a value when there is a slot, a parseable date. ValueError otherwise.

    `corrects`, the value a correction says was wrong, needs a slot; a standalone fact drops it.
    """
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text or len(text) > 300:
        raise ValueError(f"a fact's text must be 1 to 300 characters, got {len(text)}")
    slot = (slot or "").strip()
    if slot:
        m = _SLOT.match(slot)
        if not m or m.group(1) not in SLOTS:
            raise ValueError(f"unknown slot {slot!r}")
        value = normalise(value or "")
        if not value:
            raise ValueError(f"slot {slot!r} needs a value")
    else:
        value = normalise(text)
    wrong = normalise(corrects) if slot and corrects else ""
    return Fact(text, slot, value, iso_time(valid_from) if valid_from else None, wrong or None)


class ScriptedExtractor:
    """Facts written down in advance, looked up by (session id, position). Used by the temporal suite."""

    def __init__(self, facts: Mapping[tuple[str, int], Sequence[Fact]], fail: Mapping[tuple[str, int], int] | None = None):
        self.facts = dict(facts)
        self.fail = dict(fail or {})  # turn -> how many times to fail first, to test retries
        self.calls = 0

    def extract(self, turn: Turn, context: Sequence[Turn], known_slots: Sequence[str]) -> list[Fact]:
        self.calls += 1
        key = (turn.session_id, turn.position)
        if self.fail.get(key, 0) > 0:
            self.fail[key] -= 1
            raise ExtractionFailed("scripted failure")
        return list(self.facts.get(key, ()))


SYSTEM_PROMPT = """You extract durable facts about the user from one chat message, for a long-term memory.

Return only a JSON object: {"facts": [{"text": ..., "slot": ..., "value": ..., "valid_from": ..., "corrects": ...}, ...]}.

- text: one short sentence about the user, in the third person without a name ("Lives in Atlanta").
- slot: when the fact is the current value of an attribute that has one value at a time and can change,
  one of: SLOTS. Add ":qualifier" when the user has several of that kind, e.g. "deadline:thesis".
  Reuse a slot from KNOWN_SLOTS when it is the same attribute. Otherwise null.
- value: for a slot, the value alone, short and canonical ("Atlanta", "Stripe", "2026-12-05"). Otherwise null.
- valid_from: when the fact became or becomes true, as YYYY-MM-DD, only if the message names a day other than
  today ("since January", "from next Monday"); resolve relative dates against NOW. Otherwise null.
- corrects: only when the user fixes a slot value they said earlier that was wrong ("sorry, I meant Atlanta,
  not Austin"): the wrong value, as it was given then ("Austin"). Not when something changed ("I moved to
  Atlanta"). Otherwise null.

Only facts the user states or confirms about themselves: not questions, hypotheticals, small talk, or facts
about the world. Most messages contain none; then return {"facts": []}."""


class ClaudeExtractor:
    """Fact extraction with Claude through the Messages API, standard library only.

    Transient errors (timeouts, 429, 5xx) are retried with exponential backoff
    and full jitter, up to `retries` times, then ExtractionFailed. A rejected
    request (400, 401, 403, 404) raises ExtractionStopped: retrying the same
    request can't fix it. `max_calls` caps the HTTP calls this object will
    ever make, retries included, so a run can't spend more than you allowed.

    No `temperature` is sent unless one is given: newer models, claude-haiku-5-5
    among them, reject the parameter (HTTP 400, "`temperature` is deprecated for
    this model"). So two runs can extract slightly different facts; the
    evaluation report keeps what was extracted, turn by turn.
    """

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str = "claude-haiku-5-5", *, api_key: str | None = None, max_calls: int = 500,
                 retries: int = 3, timeout: float = 60.0, max_tokens: int = 1024, temperature: float | None = None,
                 transport: Callable[[urllib.request.Request, float], bytes] | None = None,
                 sleep: Callable[[float], None] = time.sleep, seed: int = 0):
        self.model, self.max_calls, self.retries, self.timeout, self.max_tokens = model, max_calls, retries, timeout, max_tokens
        self.temperature = temperature
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.transport = transport or _urlopen
        self.sleep, self.rng = sleep, random.Random(seed)
        self.calls = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.problems: list[str] = []  # facts parse_facts had to repair or drop

    def extract(self, turn: Turn, context: Sequence[Turn], known_slots: Sequence[str]) -> list[Fact]:
        if not self.api_key:
            raise ExtractionStopped("ANTHROPIC_API_KEY isn't set")
        body = {
            "model": self.model, "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT.replace("SLOTS", ", ".join(SLOTS)),
            "messages": [{"role": "user", "content": self._prompt(turn, context, known_slots)}],
        }
        if self.temperature is not None:  # only for models that still take it
            body["temperature"] = self.temperature
        reply = self._call(body)
        if reply.get("stop_reason") == "max_tokens":  # cut off: the JSON is incomplete, and would be again
            raise ExtractionFailed(f"the reply was cut off at max_tokens={self.max_tokens}", retry=False)
        try:
            text = "".join(block.get("text", "") for block in reply["content"] if block.get("type") == "text")
            return parse_facts(text, self.problems)
        except (KeyError, TypeError, ValueError) as err:
            raise ExtractionFailed(f"malformed reply: {err}") from None

    @staticmethod
    def _prompt(turn: Turn, context: Sequence[Turn], known_slots: Sequence[str]) -> str:
        earlier = "\n".join(f"{t.role}: {t.text[:1000]}" for t in context) or "(none)"
        return (f"NOW: {turn.occurred_at[:10]}\nKNOWN_SLOTS: {', '.join(known_slots) or '(none)'}\n"
                f"EARLIER IN THIS CONVERSATION (context only, don't extract from it):\n{earlier}\n\n"
                f"MESSAGE FROM THE USER:\n{turn.text}")

    def _call(self, body: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.retries + 1):
            if self.calls >= self.max_calls:
                raise ExtractionStopped(f"call budget of {self.max_calls} spent")
            self.calls += 1
            request = urllib.request.Request(self.URL, data=data, method="POST", headers={
                "x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
            wait = 0.0
            try:
                reply = json.loads(self.transport(request, self.timeout))
                for key in self.usage:
                    self.usage[key] += int(reply.get("usage", {}).get(key, 0))
                return reply
            except urllib.error.HTTPError as err:
                if err.code not in (408, 409, 429) and err.code < 500:
                    raise ExtractionStopped(f"HTTP {err.code} from the API, which said: {_api_error(err)}") from None
                error, wait = f"HTTP {err.code}: {_api_error(err)}", _retry_after(err)
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as err:
                error = f"{type(err).__name__}: {err}"
            if attempt < self.retries:
                # Full jitter, but never sooner than the API asked (Retry-After), capped so one turn can't stall the run.
                self.sleep(max(min(wait, 60.0), self.rng.uniform(0, min(20.0, 1.0 * 2 ** attempt))))
        raise ExtractionFailed(f"gave up after {self.retries + 1} attempts: {error}")


def same_day(fact: Fact, turn: Turn) -> Fact:
    """A day without a time (midnight) on the day the turn was said means "from this message".

    Extractors give days, not times. "I moved to Atlanta today", said at 18:00,
    would otherwise start at 00:00 and sort *before* "I'm in Boston" said at
    09:00 the same day, leaving Boston current. The message's own time is the
    earliest the fact is known to hold. Memory applies this to every fact.
    """
    said = iso_time(turn.occurred_at)
    if fact.valid_from and fact.valid_from[:10] == said[:10] and fact.valid_from.endswith("T00:00:00Z") \
            and fact.valid_from < said:
        return replace(fact, valid_from=None)
    return fact


def _retry_after(err: urllib.error.HTTPError) -> float:
    """The seconds a 429 or 5xx asks us to wait (its Retry-After header), or 0 when it doesn't say."""
    try:
        return max(0.0, float((err.headers or {}).get("retry-after", 0) or 0))
    except (TypeError, ValueError):  # an HTTP date instead of seconds: fall back to our own backoff
        return 0.0


def _api_error(err: urllib.error.HTTPError) -> str:
    """The API's own explanation of an error (its type and message), so a rejected run says why.

    The body is {"type": "error", "error": {"type": ..., "message": ...}}; it
    never echoes the key. Anything else is shown as its first 300 characters.
    """
    try:
        raw = err.read(4096).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - a body we can't read is no reason to lose the status code
        return "(no readable body)"
    try:
        detail = json.loads(raw)["error"]
        return f"{detail.get('type', 'error')}: {detail.get('message', '')}"[:300]
    except (ValueError, KeyError, TypeError, AttributeError):
        return raw[:300] or "(empty body)"


def _urlopen(request: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def parse_facts(text: str, problems: list[str] | None = None) -> list[Fact]:
    """The facts in a model's reply: the first JSON object in it, checked fact by fact.

    The reply as a whole must be {"facts": [...]}, or ValueError: that's a
    malformed reply, worth retrying. A single bad fact inside a good reply is
    repaired or dropped rather than failing the turn, because the same prompt
    would only produce it again: an unparseable date becomes "from when it was
    said"; an empty or overlong text is dropped; and a fact given a slot that
    isn't one of ours (or a slot with no value) is dropped. Each is noted in
    `problems`.

    That last one used to become a standalone fact instead. But the model gave
    it a slot because it is a value that changes, and a standalone fact never
    changes: "Lives in Atlanta" under an invented slot "city" would sit beside
    home_city = boston for good, and the memory would contradict itself. A
    missing fact can be learned from the next message; a wrong permanent one
    can't be superseded.
    """
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    obj = json.loads(text[start:end + 1])
    items = obj.get("facts") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        raise ValueError('expected {"facts": [...]}')
    notes = problems if problems is not None else []
    facts = []
    for item in items:
        if not isinstance(item, dict):
            notes.append(f"dropped a non-object: {item!r:.60}")
            continue
        body, slot, value, since = (str(item.get(k) or "") for k in ("text", "slot", "value", "valid_from"))
        corrects = str(item.get("corrects") or "") or None
        first_error = None
        # Most faithful first: as given, then without the date. Never without the slot (see above).
        for args in ((slot, value, since), (slot, value, "")):
            try:
                facts.append(make_fact(body, args[0] or None, args[1] or None, args[2] or None, corrects))
                break
            except ValueError as err:
                first_error = first_error or err
        else:
            notes.append(f"dropped {body[:60]!r}: {first_error}")
            continue
        if first_error:
            notes.append(f"repaired {body[:60]!r}: {first_error}")
    return facts
