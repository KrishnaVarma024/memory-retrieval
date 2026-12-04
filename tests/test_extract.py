import io
import json
import urllib.error

import pytest

from memret.extract import (ClaudeExtractor, ExtractionFailed, ExtractionStopped, Fact, ScriptedExtractor, Turn,
                            iso_time, make_fact, normalise, parse_facts, same_day)

TURN = Turn("s1", 3, "user", "I moved to Atlanta last week.", "2026-03-10T09:00:00Z")


def reply(text: str) -> bytes:
    return json.dumps({"content": [{"type": "text", "text": text}],
                       "usage": {"input_tokens": 100, "output_tokens": 20}}).encode()


class Transport:
    """Plays back a list of outcomes: bytes to return, or an exception to raise."""

    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, request, timeout):
        self.requests.append(json.loads(request.data))
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


def http_error(code, body=b"", headers=None):
    return urllib.error.HTTPError("https://api.anthropic.com/v1/messages", code, "x", headers or {}, io.BytesIO(body))


def claude(transport, **kw):
    return ClaudeExtractor(api_key="test-key", transport=transport, sleep=lambda s: None, **kw)


def test_normalise_makes_trivially_different_values_equal():
    assert normalise("  Atlanta. ") == normalise("ATLANTA") == "atlanta"
    assert normalise("New   York") == "new york"


def test_dates_are_normalised_and_impossible_ones_rejected():
    assert iso_time("2026-03-01") == "2026-03-01T00:00:00Z"
    assert iso_time("2026-03-01 09:30") == "2026-03-01T09:30:00Z"
    with pytest.raises(ValueError):
        iso_time("2026-02-30")
    with pytest.raises(ValueError):
        iso_time("March 1st")


def test_make_fact_checks_slots_and_values():
    assert make_fact("Lives in Atlanta", "home_city", "Atlanta.") == Fact("Lives in Atlanta", "home_city", "atlanta")
    assert make_fact("Thesis due 5 Dec", "deadline:thesis", "2026-12-05").slot == "deadline:thesis"
    assert make_fact("Likes jazz") == Fact("Likes jazz", "", "likes jazz")
    for bad in [("x", "hometown", "a"), ("x", "home_city", ""), ("", None, None)]:
        with pytest.raises(ValueError):
            make_fact(*bad)


def test_a_bad_fact_inside_a_good_reply_is_repaired_or_dropped_not_fatal():
    notes = []
    facts = parse_facts('Here you go: {"facts": [{"text": "Lives in Atlanta", "slot": "home_city", "value": "Atlanta"},'
                        ' {"text": "Starts at Stripe", "slot": "employer", "value": "Stripe", "valid_from": "soon"},'
                        ' {"text": "Likes jazz", "valid_from": "a while"},'
                        ' {"text": ""}]}', notes)
    assert [(f.slot, f.value, f.valid_from) for f in facts] == [
        ("home_city", "atlanta", None), ("employer", "stripe", None), ("", "likes jazz", None)]
    assert len(notes) == 3 and all(n.startswith(("repaired", "dropped")) for n in notes)


def test_a_fact_with_a_slot_we_dont_have_is_dropped_not_made_permanent():
    """Demoted to a standalone fact, "Lives in Atlanta" would never be superseded and would contradict home_city."""
    notes = []
    facts = parse_facts('{"facts": [{"text": "Lives in Atlanta", "slot": "city", "value": "Atlanta",'
                        ' "valid_from": "next Tuesday"}, {"text": "Works somewhere", "slot": "employer"}]}', notes)
    assert facts == [] and len(notes) == 2 and all(n.startswith("dropped") for n in notes)


def test_a_correction_names_the_wrong_value_and_needs_a_slot():
    facts = parse_facts('{"facts": [{"text": "Lives in Atlanta", "slot": "home_city", "value": "Atlanta",'
                        ' "corrects": "Austin."}, {"text": "Likes blues", "corrects": "jazz"}]}')
    assert [(f.slot, f.value, f.corrects) for f in facts] == [("home_city", "atlanta", "austin"),
                                                              ("", "likes blues", None)]


@pytest.mark.parametrize("valid_from, kept", [
    ("2026-03-10", None),  # today, as a day: from the message (09:00), not midnight
    ("2026-03-10T07:30:00Z", "2026-03-10T07:30:00Z"),  # a time was given: keep it
    ("2026-03-09", "2026-03-09T00:00:00Z"),  # another day: keep it
    ("2026-03-11", "2026-03-11T00:00:00Z"),  # tomorrow: keep it
])
def test_a_day_without_a_time_on_the_turns_own_day_means_from_the_turn(valid_from, kept):
    assert same_day(make_fact("Lives in Atlanta", "home_city", "Atlanta", valid_from), TURN).valid_from == kept


@pytest.mark.parametrize("text", ["no json here", '{"fact": []}', '["a list"]'])
def test_a_reply_that_isnt_the_schema_is_an_error(text):
    with pytest.raises(ValueError):
        parse_facts(text)


def test_claude_sends_the_turn_and_parses_the_reply():
    t = Transport(reply('{"facts": [{"text": "Lives in Atlanta", "slot": "home_city", "value": "Atlanta",'
                        ' "valid_from": "2026-03-03"}]}'))
    x = claude(t)
    assert x.extract(TURN, [], ["home_city"]) == [Fact("Lives in Atlanta", "home_city", "atlanta", "2026-03-03T00:00:00Z")]
    sent = t.requests[0]
    assert "temperature" not in sent  # claude-haiku-5-5 rejects it
    assert "I moved to Atlanta" in sent["messages"][0]["content"]
    assert "NOW: 2026-03-10" in sent["messages"][0]["content"] and "KNOWN_SLOTS: home_city" in sent["messages"][0]["content"]
    assert x.usage == {"input_tokens": 100, "output_tokens": 20}


def test_transient_errors_are_retried_then_succeed():
    t = Transport(http_error(529), urllib.error.URLError("timed out"), reply('{"facts": []}'))
    x = claude(t, retries=3)
    assert x.extract(TURN, [], []) == [] and x.calls == 3


def test_a_429_waits_as_long_as_retry_after_asks_capped_at_a_minute():
    waits = []
    for after, expect in (("7", 7.0), ("600", 60.0)):
        t = Transport(http_error(429, headers={"retry-after": after}), reply('{"facts": []}'))
        ClaudeExtractor(api_key="test-key", transport=t, sleep=waits.append).extract(TURN, [], [])
        assert waits[-1] == expect
    t = Transport(http_error(429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}), reply('{"facts": []}'))
    ClaudeExtractor(api_key="test-key", transport=t, sleep=waits.append).extract(TURN, [], [])
    assert waits[-1] <= 1.0  # a date, not seconds: our own jittered backoff


def test_a_reply_cut_off_at_max_tokens_gives_up_on_the_turn_without_retrying():
    cut = json.dumps({"content": [{"type": "text", "text": '{"facts": [{"text": "Lives in'}], "stop_reason": "max_tokens",
                      "usage": {"input_tokens": 100, "output_tokens": 1024}}).encode()
    extractor = claude(Transport(cut))
    with pytest.raises(ExtractionFailed) as info:
        extractor.extract(TURN, [], [])
    assert info.value.retry is False and extractor.calls == 1 and extractor.usage["output_tokens"] == 1024


def test_transient_errors_past_the_retries_fail_the_turn_not_the_run():
    x = claude(Transport(http_error(500), http_error(500)), retries=1)
    with pytest.raises(ExtractionFailed):
        x.extract(TURN, [], [])


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_a_rejected_request_stops_the_run(code):
    with pytest.raises(ExtractionStopped):
        claude(Transport(http_error(code))).extract(TURN, [], [])


def test_temperature_is_sent_only_when_asked_for():
    t = Transport(reply('{"facts": []}'), reply('{"facts": []}'))
    claude(t).extract(TURN, [], [])
    claude(t, temperature=0.0).extract(TURN, [], [])
    assert "temperature" not in t.requests[0] and t.requests[1]["temperature"] == 0.0


def test_a_rejected_request_says_what_the_api_said():
    body = b'{"type": "error", "error": {"type": "not_found_error", "message": "model: claude-nope"}}'
    with pytest.raises(ExtractionStopped, match="not_found_error: model: claude-nope"):
        claude(Transport(http_error(404, body))).extract(TURN, [], [])
    with pytest.raises(ExtractionStopped, match="<html>bad gateway"):
        claude(Transport(http_error(400, b"<html>bad gateway</html>"))).extract(TURN, [], [])


def test_the_call_budget_is_never_exceeded():
    x = claude(Transport(*[reply('{"facts": []}')] * 5), max_calls=2)
    x.extract(TURN, [], [])
    x.extract(TURN, [], [])
    with pytest.raises(ExtractionStopped):
        x.extract(TURN, [], [])
    assert x.calls == 2


def test_no_key_stops_before_any_call():
    x = ClaudeExtractor(api_key="", transport=Transport())
    with pytest.raises(ExtractionStopped):
        x.extract(TURN, [], [])
    assert x.calls == 0


def test_a_malformed_reply_is_a_retryable_failure():
    with pytest.raises(ExtractionFailed):
        claude(Transport(reply("Sorry, I can't help with that."))).extract(TURN, [], [])


def test_scripted_extractor_plays_back_and_can_fail_first():
    facts = {("s1", 3): [make_fact("Lives in Atlanta", "home_city", "Atlanta")]}
    x = ScriptedExtractor(facts, fail={("s1", 3): 1})
    with pytest.raises(ExtractionFailed):
        x.extract(TURN, [], [])
    assert x.extract(TURN, [], []) == facts[("s1", 3)]
    assert x.extract(Turn("s1", 4, "user", "hi", TURN.occurred_at), [], []) == []
