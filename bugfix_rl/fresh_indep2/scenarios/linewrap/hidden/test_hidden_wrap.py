from linewrap import fill, wrap


def test_hidden_exact_fit_short_words():
    assert wrap("ab cd ef", 5) == ["ab cd", "ef"]


def test_hidden_fill_exact_fit():
    assert fill("x y z", 3) == "x y\nz"


def test_hidden_exact_fit_whole_text():
    assert wrap("lorem ipsum", 11) == ["lorem ipsum"]


def test_hidden_still_breaks_when_over():
    assert wrap("lorem ipsum", 10) == ["lorem", "ipsum"]
