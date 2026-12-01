from slugkit import slugify, unique_slug


def test_mixed_punctuation_runs():
    assert slugify("Rock & Roll -- Live!") == "rock-roll-live"


def test_runs_with_custom_separator():
    assert slugify("  Q&A: part 2...  ", sep="_") == "q_a_part_2"


def test_unique_slug_with_punctuation():
    assert unique_slug("Hi!!  There", {"hi-there"}) == "hi-there-2"
