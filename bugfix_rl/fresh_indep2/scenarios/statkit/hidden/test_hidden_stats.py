from statkit import median


def test_hidden_median_even_tens():
    assert median([40, 10, 30, 20]) == 25


def test_hidden_median_pair():
    assert median([7, 1]) == 4


def test_hidden_median_odd_still_middle():
    assert median([5, 3, 1, 100, 2]) == 3


def test_hidden_median_even_floats():
    assert median([0.5, 1.5, 2.5, 3.5, 4.5, 5.5]) == 3.0
