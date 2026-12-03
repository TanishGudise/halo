"""PREREG A14: edit_file's fallbacks after an exact miss. Literal ``\\n`` is unescaped, and whole lines are matched
ignoring each line's leading and trailing whitespace, each only when exactly one place matches; more than one place
is refused at once, so a looser stage never picks among several and code is never edited in the wrong place."""

import pytest

from bugfix_rl.env.edit_tool import build_edit_tool, edit_file_match, edit_file_text
from halo.environments.tools.definitions import ToolCallRefused

# The A13 screen's boltons trace: module-level constants, which the model quoted (and rewrote) indented by 4 spaces.
BOLTONS = (
    "DSTSTART_1987_2006 = datetime(1, 4, 1, 2)\n"
    "DSTEND_1987_2006 = datetime(1, 10, 25, 1)\n"
    "# From 1967 to 1986, DST used to start at 2am (standard time) on the last\n"
    "DSTSTART_1967_1986 = datetime(1, 4, 24, 2)\n"
    "\n"
    "\n"
    "class USTimeZone(tzinfo):\n"
    "    def utcoffset(self, dt):\n"
    "        return self.stdoffset + self.dst(dt)\n"
)


def test_the_boltons_snippet_indented_by_four_spaces_matches_and_new_is_dedented():
    old = "    DSTEND_1987_2006 = datetime(1, 10, 25, 1)\n    # From 1967 to 1986, DST used to start at 2am (standard time) on the last\n"
    new = "    DSTEND_1987_2006 = datetime(1, 11, 1, 1)\n    # From 1967 to 1986, DST used to start at 2am (standard time) on the last\n"
    updated, how = edit_file_match("boltons/timeutils.py", BOLTONS, old, new)
    assert how == "ignoring indentation"
    assert updated == BOLTONS.replace("datetime(1, 10, 25, 1)", "datetime(1, 11, 1, 1)")


def test_an_under_indented_snippet_inside_a_method_is_reindented_to_the_file():
    old = "def utcoffset(self, dt):\n    return self.stdoffset + self.dst(dt)"
    new = "def utcoffset(self, dt):\n    offset = self.stdoffset\n    return offset + self.dst(dt)"
    updated, how = edit_file_match("t.py", BOLTONS, old, new)
    assert how == "ignoring indentation"
    assert updated.endswith(
        "    def utcoffset(self, dt):\n        offset = self.stdoffset\n        return offset + self.dst(dt)\n"
    )


def test_literal_backslash_n_is_unescaped_only_after_the_raw_snippet_misses():
    old = "DSTEND_1987_2006 = datetime(1, 10, 25, 1)\\n# From 1967 to 1986"
    new = "DSTEND_1987_2006 = datetime(1, 11, 1, 1)\\n# From 1967 to 1986"
    updated, how = edit_file_match("t.py", BOLTONS, old, new)
    assert how == "\\n unescaped" and "datetime(1, 11, 1, 1)\n# From 1967" in updated
    # A file that really holds the characters backslash-n matches them raw, untouched.
    source = 'print("a\\nb")\n'
    assert edit_file_match("p.py", source, 'print("a\\nb")', 'print("a\\nc")') == ('print("a\\nc")\n', "exact")


def test_new_keeps_its_escapes_when_it_already_has_real_line_breaks():
    updated, _ = edit_file_match(
        "t.py", BOLTONS, "DSTEND_1987_2006 = datetime(1, 10, 25, 1)\\n# From", 'x = "a\\nb"\ny = 1'
    )
    assert 'x = "a\\nb"\ny = 1' in updated


@pytest.mark.parametrize(
    ("content", "old", "says"),
    [
        ("if a:\n    x = 1\n    y = 2\nif b:\n        x = 1\n        y = 2\n", "  x = 1\n  y = 2", "matches 2 places"),
        ("x = 1\\ny\nz\nx = 1\\ny\n", "x = 1\\ny", "matches 2 places"),
        ("a = 1\nb = 2\na = 1\nb = 2\n", "a = 1\\nb = 2", "matches 2 places"),
        ("def f():\n    return 1\n", "def f():\n    return 2", "was not found"),
        ("def f():\n    return 1\n", "eturn 1 ", "was not found"),
    ],
    ids=["ambiguous-indentation", "ambiguous-raw", "ambiguous-unescaped", "different-code", "fragment"],
)
def test_zero_or_several_matches_are_refused_and_nothing_is_guessed(content, old, says):
    with pytest.raises(ToolCallRefused, match=says):
        edit_file_text("m.py", content, old, "z")


def test_an_exact_match_wins_over_the_tolerant_one():
    # Tolerantly the snippet matches both `y = 1` lines; exactly, only the second.
    content = "if a:\n  y = 1\nif b:\n    y = 1\n"
    assert edit_file_match("m.py", content, "    y = 1", "    y = 2") == (
        "if a:\n  y = 1\nif b:\n    y = 2\n",
        "exact",
    )


def test_a_substring_that_occurs_twice_is_ambiguous_even_inside_longer_lines():
    with pytest.raises(ToolCallRefused, match="matches 2 places"):
        edit_file_text("m.py", "  x = 1\nx = 1\n", "x = 1\n", "x = 2\n")


def test_tab_indented_files_take_the_files_own_indentation():
    content = "def f():\n\tif a:\n\t\treturn 1\n\treturn 0\n"
    updated, how = edit_file_match("m.py", content, "    if a:\n        return 1", "    if a:\n        return 2")
    assert how == "ignoring indentation" and updated == content.replace("return 1", "return 2")


def test_the_tool_says_how_it_matched_and_a_refusal_points_at_replace_lines():
    class Session:
        files = {"boltons/timeutils.py": BOLTONS}

        def read_file(self, path):
            return self.files.get(path)

        def write_file(self, path, content):
            self.files[path] = content

    session = Session()
    tool = build_edit_tool(lambda: session).get("edit_file")
    message = tool.handler(
        path="boltons/timeutils.py", old="    DSTSTART_1967_1986 = datetime(1, 4, 24, 2)", new="    X = 1"
    )
    assert message.endswith("(matched: ignoring indentation)") and "\nX = 1\n" in session.files["boltons/timeutils.py"]
    with pytest.raises(ToolCallRefused, match="replace_lines"):
        tool.handler(path="boltons/timeutils.py", old="nowhere at all", new="x")
