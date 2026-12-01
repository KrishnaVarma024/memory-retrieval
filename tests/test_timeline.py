from memret.timeline import Assertion, Belief, Period, beliefs, periods, value_at

JAN, FEB, MAR, APR, MAY, JUN = (f"2026-0{m}-01T00:00:00Z" for m in range(1, 7))


def a(id, value, valid_from, recorded_at=None):
    return Assertion(id, value, valid_from, recorded_at or valid_from)


def test_a_new_value_ends_the_old_one_where_it_starts():
    assert periods([a(1, "boston", JAN), a(2, "atlanta", MAR)]) == [
        Period("boston", JAN, MAR, (1,)), Period("atlanta", MAR, None, (2,))]


def test_saying_the_same_thing_again_is_one_period_with_more_evidence():
    assert periods([a(1, "boston", JAN), a(2, "boston", FEB), a(3, "boston", MAR)]) == [
        Period("boston", JAN, None, (1, 2, 3))]


def test_a_value_can_come_back():
    assert [(p.value, p.start, p.end) for p in periods([a(1, "a", JAN), a(2, "b", MAR), a(3, "a", MAY)])] == [
        ("a", JAN, MAR), ("b", MAR, MAY), ("a", MAY, None)]


def test_placement_is_by_valid_time_not_by_arrival():
    """Heard in April that the move to Atlanta happened in February."""
    late = [a(1, "boston", JAN), a(2, "atlanta", FEB, recorded_at=APR)]
    assert [(p.value, p.start, p.end) for p in periods(late)] == [("boston", JAN, FEB), ("atlanta", FEB, None)]


def test_a_later_statement_about_the_same_instant_is_a_correction():
    corrected = [a(1, "austin", MAR, recorded_at=MAR), a(2, "atlanta", MAR, recorded_at=APR)]
    assert [(p.value, p.start) for p in periods(corrected)] == [("atlanta", MAR)]


def test_an_earlier_dated_restatement_moves_the_start_back():
    """Atlanta said in March; a message dated February, read in April, says Atlanta already."""
    p = periods([a(1, "boston", JAN), a(2, "atlanta", MAR), a(3, "atlanta", FEB, recorded_at=APR)])
    assert [(x.value, x.start, x.end) for x in p] == [("boston", JAN, FEB), ("atlanta", FEB, None)]
    assert p[1].evidence == (3, 2)


def test_removing_the_middle_value_merges_its_neighbours():
    assert [(p.value, p.start, p.end, p.evidence) for p in periods([a(1, "a", JAN), a(3, "a", MAY)])] == [
        ("a", JAN, None, (1, 3))]


def test_beliefs_record_when_each_period_was_known():
    rows = beliefs([a(1, "boston", JAN), a(2, "atlanta", MAR)])
    assert rows == [
        Belief("boston", JAN, None, JAN, MAR),  # until March we thought Boston was still true
        Belief("boston", JAN, MAR, MAR, None),  # from March we know Boston ended then
        Belief("atlanta", MAR, None, MAR, None),
    ]


def test_bitemporal_questions_have_different_answers():
    rows = beliefs([a(1, "boston", JAN), a(2, "atlanta", FEB, recorded_at=APR)])
    assert value_at(rows, as_of=MAR, known_at=MAR) == "boston"  # in March we didn't know yet
    assert value_at(rows, as_of=MAR, known_at=MAY) == "atlanta"  # now we know she'd moved by then
    assert value_at(rows, as_of=JAN, known_at=MAY) == "boston"
    assert value_at(rows, as_of=MAY, known_at=JAN) == "boston"  # in January we expected nothing else
    assert value_at(rows, as_of=MAY, known_at="2025-12-01T00:00:00Z") is None  # before we heard anything


def test_a_future_dated_fact_is_not_current_until_its_time():
    rows = beliefs([a(1, "acme", JAN), a(2, "stripe", JUN, recorded_at=FEB)])
    assert value_at(rows, as_of=MAR, known_at=MAR) == "acme"
    assert value_at(rows, as_of=JUN, known_at=MAR) == "stripe"


def test_assertions_recorded_together_open_one_belief():
    rows = beliefs([a(1, "a", JAN, recorded_at=MAR), a(2, "b", FEB, recorded_at=MAR)])
    assert {(r.value, r.valid_from, r.valid_to, r.recorded_from, r.recorded_to) for r in rows} == {
        ("a", JAN, FEB, MAR, None), ("b", FEB, None, MAR, None)}


def test_no_assertions_no_timeline():
    assert periods([]) == [] and beliefs([]) == []
