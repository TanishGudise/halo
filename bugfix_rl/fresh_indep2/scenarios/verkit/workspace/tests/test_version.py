import pytest

from verkit import compare, latest, parse


def test_parse_rejects_non_numeric():
    with pytest.raises(ValueError):
        parse("1.x.0")


def test_compare_patch_level():
    assert compare("1.2.3", "1.2.4") == -1


def test_compare_pads_missing_components():
    assert compare("v1.2", "1.2.0") == 0


def test_compare_multi_digit_component():
    assert compare("1.10.0", "1.9.2") == 1


def test_latest_picks_highest():
    assert latest(["0.2.5", "0.9.1", "0.10.0"]) == "0.10.0"


def test_latest_empty_raises():
    with pytest.raises(ValueError):
        latest([])
