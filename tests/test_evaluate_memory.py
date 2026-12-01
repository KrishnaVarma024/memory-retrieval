from memret.evaluate_memory import sign_test


def test_sign_test_two_sided_and_ties_ignored():
    assert sign_test(0, 0) == 1.0  # no differences: no evidence either way
    assert sign_test(5, 5) == 1.0
    assert sign_test(10, 0) == sign_test(0, 10) == 2 / 2 ** 10
    assert abs(sign_test(16, 3) - 2 * (1 + 19 + 171 + 969) / 2 ** 19) < 1e-15
