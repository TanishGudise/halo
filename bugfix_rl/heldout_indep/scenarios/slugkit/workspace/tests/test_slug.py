import pytest

from slugkit import slugify, unique_slug

SIMPLE_CASES = [
    ("Hello", "hello"),
    ("hello world", "hello-world"),
    ("Hello World", "hello-world"),
    ("Python 3", "python-3"),
    ("Crème brûlée", "creme-brulee"),
    ("Straße", "strasse"),
    ("Smørrebrød", "smorrebrod"),
    ("Łódź", "lodz"),
    ("naïve café", "naive-cafe"),
    ("Ærø", "aero"),
    ("UPPER lower", "upper-lower"),
    ("a b c", "a-b-c"),
    ("2024 report", "2024-report"),
    ("top 10 tips", "top-10-tips"),
    ("x", "x"),
    ("ABC", "abc"),
    ("año nuevo", "ano-nuevo"),
    ("über alles", "uber-alles"),
    ("déjà vu", "deja-vu"),
    ("piñata party", "pinata-party"),
    ("São Paulo", "sao-paulo"),
    ("Zürich", "zurich"),
    ("Ångström", "angstrom"),
    ("façade", "facade"),
    ("Œuvre", "oeuvre"),
    ("version 2", "version-2"),
    ("one two three", "one-two-three"),
    ("trailing ", "trailing"),
    (" leading", "leading"),
    ("mixed Case Words", "mixed-case-words"),
]


@pytest.mark.parametrize("title,expected", SIMPLE_CASES)
def test_simple_titles(title, expected):
    assert slugify(title) == expected


def test_punctuation_runs_collapse():
    assert slugify("Hello,  World!") == "hello-world"


def test_custom_separator():
    assert slugify("a b", sep="_") == "a_b"


def test_max_length_trims_separator():
    assert slugify("a b c d", max_length=4) == "a-b"


def test_unique_slug_adds_suffix():
    assert unique_slug("Hello", {"hello", "hello-2"}) == "hello-3"
