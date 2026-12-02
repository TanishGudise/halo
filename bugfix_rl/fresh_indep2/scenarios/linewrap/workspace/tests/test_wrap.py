import pytest

from linewrap import fill, wrap


def test_short_text_stays_on_one_line():
    assert wrap("hi there", 20) == ["hi there"]


def test_breaks_between_words():
    assert wrap("one two three four five", 12) == ["one two", "three four", "five"]


def test_line_may_be_exactly_width():
    assert wrap("the quick brown fox", 9) == ["the quick", "brown fox"]


def test_long_word_gets_its_own_line():
    assert wrap("a extraordinarily b", 5) == ["a", "extraordinarily", "b"]


def test_empty_text_gives_no_lines():
    assert wrap("   ", 4) == []


def test_fill_joins_with_newlines():
    assert fill("aa bb cc dd", 6) == "aa bb\ncc dd"


def test_width_must_be_positive():
    with pytest.raises(ValueError):
        wrap("abc", 0)
