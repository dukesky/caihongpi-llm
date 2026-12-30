import pytest

from caihongpi.stats import CI, agreement, paired_diff_ci, win_rate_ci


def test_win_rate_ci_all_wins():
    assert win_rate_ci([1.0] * 50) == CI(1.0, 1.0, 1.0)


def test_win_rate_ci_brackets_the_mean_and_narrows():
    small, big = win_rate_ci([1.0, 0.0] * 10), win_rate_ci([1.0, 0.0] * 500)
    assert small.low < 0.5 < small.high
    assert big.high - big.low < small.high - small.low


def test_empty_scores_are_rejected():
    with pytest.raises(ValueError):
        win_rate_ci([])


def test_paired_diff_is_zero_for_identical():
    assert paired_diff_ci([1, 0, 1, 1], [1, 0, 1, 1]) == CI(0.0, 0.0, 0.0)


def test_paired_diff_length_mismatch():
    with pytest.raises(ValueError):
        paired_diff_ci([1.0], [1.0, 0.0])


def test_agreement_handles_ties():
    assert agreement(["a", "b", "tie", "a"], ["a", "tie", "a", "b"]).mean == pytest.approx(0.5)
