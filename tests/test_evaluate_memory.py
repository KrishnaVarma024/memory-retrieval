from memret.evaluate_memory import sign_test


def test_sign_test_two_sided_and_ties_ignored():
    assert sign_test(0, 0) == 1.0  # no differences: no evidence either way
    assert sign_test(5, 5) == 1.0
    assert sign_test(10, 0) == sign_test(0, 10) == 2 / 2 ** 10
    assert abs(sign_test(16, 3) - 2 * (1 + 19 + 171 + 969) / 2 ** 19) < 1e-15


def test_the_extraction_report_keeps_each_turns_facts(tmp_path, monkeypatch):
    """The per-turn counts once overwrote the facts themselves (both had keys 'written' and 'extracted')."""
    import json

    import memret.evaluate_memory as ev
    import memret.extract as ex
    from memret.temporal import load_suite, turns_of

    written = {t.text: w for sc in load_suite() for t, w in turns_of(sc)}

    def api(request, timeout):  # a perfect model: answers with the written facts
        msg = json.loads(request.data)["messages"][0]["content"].split("MESSAGE FROM THE USER:\n")[1]
        facts = [{"text": f.text, "slot": f.slot or None, "value": f.value or None, "valid_from": f.valid_from,
                  "corrects": f.corrects} for f in written[msg]]
        return json.dumps({"content": [{"type": "text", "text": json.dumps({"facts": facts})}],
                           "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()

    monkeypatch.setattr(ex, "_urlopen", api)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(ev, "OUT", tmp_path)
    ev.extraction("claude-haiku-5-5", 200)
    report = json.loads((tmp_path / "extraction.json").read_text())
    assert report["checks_passed"] == report["checks_close"] == report["checks"]
    assert report["recall"]["strict"] == report["precision"]["strict"] == 1.0
    first = report["turns"][0]
    assert first["written"] == 1 and first["written_facts"][0]["slot"] == "home_city"
    assert first["extracted_facts"] == first["written_facts"]
