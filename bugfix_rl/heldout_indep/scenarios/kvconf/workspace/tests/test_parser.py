import pytest

from kvconf import parse, parse_line


def test_basic_pairs():
    assert parse("name = demo\nport = 8080\n") == {"name": "demo", "port": 8080}


def test_comments_and_blanks_skipped():
    assert parse("# comment\n\nkey = v\n") == {"key": "v"}


def test_booleans_and_quotes():
    assert parse("debug = yes\nlabel = '42'\n") == {"debug": True, "label": "42"}


def test_value_may_contain_equals():
    assert parse_line("url = https://x.test/?a=1") == ("url", "https://x.test/?a=1")


def test_negative_integer():
    assert parse("offset = -3") == {"offset": -3}


def test_missing_equals_is_an_error():
    with pytest.raises(ValueError, match="line 2"):
        parse("a = 1\nnonsense\n")
