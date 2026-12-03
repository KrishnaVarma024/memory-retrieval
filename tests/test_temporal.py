from memret.embed import ModelSpec
from memret.extract import Fact, make_fact
from memret.temporal import compare_facts, fake_embed, load_suite, run_suite, scripted, similar, turns_of

MODEL = ModelSpec("test/model", "1", 8)


def test_the_temporal_suite_passes_completely_with_the_written_facts():
    """Phase 6's gate: every check of every scenario, with a perfect extractor."""
    runs = run_suite(scripted, fake_embed(MODEL.dim), MODEL)
    failed = [(c.scenario, c.check, c.got) for r in runs for c in r.checks if not c.passed]
    assert failed == []
    assert [p for r in runs for p in r.problems] == []  # derived memories equal a fresh derivation at the end
    assert sum(len(r.checks) for r in runs) == 58 and len(runs) == 17


def test_every_scenario_says_something_and_checks_something():
    for scenario in load_suite():
        assert turns_of(scenario) and any("check" in s for s in scenario["steps"]), scenario["name"]


def test_positions_count_per_session():
    scenario = {"steps": [{"at": "2026-01-01", "say": {"session": "a", "text": "x", "facts": []}},
                          {"at": "2026-01-02", "say": {"session": "b", "text": "y", "facts": []}},
                          {"at": "2026-01-03", "say": {"session": "a", "text": "z", "facts": []}}]}
    assert [(t.session_id, t.position) for t, _ in turns_of(scenario)] == [("a", 0), ("b", 0), ("a", 1)]


def test_compare_facts_counts_strict_and_lenient_matches():
    written = [make_fact("Lives in Atlanta", "home_city", "Atlanta"), make_fact("Plays tennis on weekends")]
    extracted = [make_fact("Lives in Atlanta, Georgia", "home_city", "Atlanta, Georgia"),
                 make_fact("Plays tennis at weekends"), make_fact("Has a dog")]
    assert compare_facts(written, extracted) == {"written": 2, "extracted": 3, "found_strict": 1, "extra_strict": 2,
                                                 "found_lenient": 2, "extra_lenient": 1}


def test_similar_means_half_the_words_in_common():
    assert similar("golden retriever called Maple", "golden retriever named Maple")  # 3 of 5 words
    assert not similar("Boston", "Atlanta") and not similar("", "")
