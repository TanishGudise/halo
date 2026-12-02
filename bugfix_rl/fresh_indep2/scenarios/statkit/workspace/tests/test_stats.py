import pytest

from statkit import mean, median, mode, spread


def test_mean_of_integers():
    assert mean([2, 4, 6]) == 4


def test_mean_empty_raises():
    with pytest.raises(ValueError):
        mean([])


def test_median_odd_count():
    assert median([9, 1, 5]) == 5


def test_median_even_count():
    assert median([4, 1, 3, 2]) == 2.5


def test_median_empty_raises():
    with pytest.raises(ValueError):
        median([])


def test_mode_prefers_first_seen_on_tie():
    assert mode(["b", "a", "a", "b", "c"]) == "b"


def test_spread():
    assert spread([3, -2, 7]) == 9
