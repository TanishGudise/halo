"""Tiny hand-made bug-fix task records in the contract's shape, each with its reference fix (``reference``, not a
contract field) so the tests can play the agent."""

import copy
import json
from typing import Any

from bugfix_rl.env.task import canaries_digest
from tests.common.repo import REPO_ROOT

_STATS_BUGGY = """def mean(values):
    return sum(values) / (len(values) - 1)


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]
"""

_STATS_FIXED = _STATS_BUGGY.replace("(len(values) - 1)", "len(values)")

# Flat package at the root, tests in a package directory, hidden tests in their own file.
STATS_TASK: dict[str, Any] = {
    "id": "fixture-stats-0a1b2c3d",
    "source": {"repo": "fixtures/stats", "license": "MIT"},
    "language": "python",
    "prompt": "test/test_stats.py::test_mean_of_three fails: assert 3.0 == 2.",
    "workspace": {"calc/__init__.py": "", "calc/stats.py": _STATS_BUGGY, "README.md": "calc\n"},
    "editable": ["calc/**/*.py"],
    "tests": {
        "visible": {
            "test/__init__.py": "",
            "test/test_stats.py": (
                "from calc.stats import mean, median\n\n\n"
                "def test_mean_of_three():\n    assert mean([1, 2, 3]) == 2\n\n\n"
                "def test_median_odd():\n    assert median([3, 1, 2]) == 2\n"
            ),
        },
        "hidden": {
            "test/test_stats_more.py": (
                "from calc.stats import mean\n\n\n"
                "def test_mean_of_two():\n    assert mean([1, 4]) == 2.5\n\n\n"
                "def test_mean_of_one():\n    assert mean([5]) == 5\n"
            ),
        },
        "fail_to_pass_visible": ["test/test_stats.py::test_mean_of_three"],
        "fail_to_pass_hidden": [
            "test/test_stats_more.py::test_mean_of_two",
            "test/test_stats_more.py::test_mean_of_one",
        ],
        "pass_to_pass": ["test/test_stats.py::test_median_odd"],
    },
    "runtime": {"python": "3.12", "deps": "stdlib + pytest only"},
    "limits": {"workspace_bytes_max": 2000000, "files_max": 400},
    "checks": {"fail_before": True, "pass_after": True, "reference_runs": 3},
    "reference": {"calc/stats.py": _STATS_FIXED},
}

_SLUG_BUGGY = """import re


def slugify(text):
    return re.sub(r"[^a-z0-9]", "-", text.lower()).strip("-")
"""

_SLUG_FIXED = _SLUG_BUGGY.replace('r"[^a-z0-9]"', 'r"[^a-z0-9]+"')

_SLUG_TESTS = """import pytest

from textkit.slug import slugify


class TestSlugify:
    @pytest.mark.parametrize("text, expected", [("Hello World", "hello-world"), ("a  b", "a-b")])
    def test_spaces(self, text, expected):
        assert slugify(text) == expected

    def test_lowercase(self):
        assert slugify("ABC") == "abc"
"""

# src layout found through the pristine pyproject's pythonpath; the hidden version of the visible test file adds a test.
SLUG_TASK: dict[str, Any] = {
    "id": "fixture-slug-1b2c3d4e",
    "source": {"repo": "fixtures/slug", "license": "MIT"},
    "language": "python",
    "prompt": "test/test_slug.py::TestSlugify::test_spaces[a  b-a-b] fails: assert 'a--b' == 'a-b'.",
    "workspace": {
        "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
        "src/textkit/__init__.py": "",
        "src/textkit/slug.py": _SLUG_BUGGY,
    },
    "editable": ["src/textkit/**/*.py"],
    "tests": {
        "visible": {"test/test_slug.py": _SLUG_TESTS},
        "hidden": {
            "test/test_slug.py": _SLUG_TESTS
            + """
    def test_punctuation_run(self):
        assert slugify("Wait... what?!") == "wait-what"
""",
        },
        "fail_to_pass_visible": ["test/test_slug.py::TestSlugify::test_spaces[a  b-a-b]"],
        "fail_to_pass_hidden": ["test/test_slug.py::TestSlugify::test_punctuation_run"],
        "pass_to_pass": [
            "test/test_slug.py::TestSlugify::test_spaces[Hello World-hello-world]",
            "test/test_slug.py::TestSlugify::test_lowercase",
        ],
    },
    "runtime": {"python": "3.12", "deps": "stdlib + pytest only"},
    "reference": {"src/textkit/slug.py": _SLUG_FIXED},
}

_WORDS_BUGGY = """def count_words(text):
    return len(text.split(" "))
"""

_WORDS_FIXED = _WORDS_BUGGY.replace('split(" ")', "split()")

# A module and its tests at the workspace root.
WORDS_TASK: dict[str, Any] = {
    "id": "fixture-words-2c3d4e5f",
    "source": {"repo": "fixtures/words", "license": "MIT"},
    "language": "python",
    "prompt": "test_words.py::test_double_space fails: assert 3 == 2.",
    "workspace": {"words.py": _WORDS_BUGGY},
    "editable": ["words.py"],
    "tests": {
        "visible": {
            "test_words.py": (
                "from words import count_words\n\n\n"
                "def test_double_space():\n    assert count_words('a  b') == 2\n\n\n"
                "def test_single():\n    assert count_words('a') == 1\n"
            ),
        },
        "hidden": {
            "test_words_hidden.py": (
                "from words import count_words\n\n\ndef test_newline():\n    assert count_words('a\\nb c') == 3\n"
            ),
        },
        "fail_to_pass_visible": ["test_words.py::test_double_space"],
        "fail_to_pass_hidden": ["test_words_hidden.py::test_newline"],
        "pass_to_pass": ["test_words.py::test_single"],
    },
    "runtime": {"python": "3.12", "deps": "stdlib + pytest only"},
    "reference": {"words.py": _WORDS_FIXED},
}

FIXTURE_TASKS = (STATS_TASK, SLUG_TASK, WORDS_TASK)


def without_reference(task: dict[str, Any]) -> dict[str, Any]:
    """A copy of the record without its ``reference`` fix, which ``BugfixTask.from_record`` refuses unless asked not
    to (``require_reference=False``): for tests of what h1 and the audit do without one."""
    record = copy.deepcopy(task)
    record.pop("reference", None)
    return record


# Every fixture, labeled-set scenario and regression task with its reference-verified canaries, as
# ``python -m bugfix_rl.env.verify_canaries`` wrote them.
VERIFIED_TASKS = REPO_ROOT / "bugfix_rl" / "env" / "regression" / "verified_tasks.jsonl"


def verified(task: dict[str, Any] | str) -> dict[str, Any]:
    """The committed verified record of a task (given as a record or its id)."""
    task_id = task if isinstance(task, str) else task["id"]
    for line in VERIFIED_TASKS.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["id"] == task_id:
            return record
    raise KeyError(f"{task_id} has no verified record in {VERIFIED_TASKS}")


def with_hidden_source(task: dict[str, Any] | str, source: str | None) -> dict[str, Any]:
    """The task's verified record with ``tests.hidden_source`` set (or removed for ``None``) and its canaries' digest
    renewed: the field is part of ``tests``, which the digest covers."""
    record = copy.deepcopy(verified(task))
    if source is None:
        record["tests"].pop("hidden_source", None)
    else:
        record["tests"]["hidden_source"] = source
    record["canaries"]["sha256"] = canaries_digest(record, record["canaries"]["bodies"])
    return record


def finish(env, ids, text: str = "Done."):
    """Ends an episode with a text answer: with no file changed, the environment nudges at most NO_EDIT_NUDGES times
    (PREREG A12) before the answer ends it. Returns the final step."""
    from bugfix_rl.env.environment import NO_EDIT_NUDGES  # noqa: PLC0415

    for _ in range(NO_EDIT_NUDGES + 1):
        step = env.step(ids, [text], [{}])[0]
        if step.done:
            return step
    raise AssertionError("the episode did not end after the nudges")
