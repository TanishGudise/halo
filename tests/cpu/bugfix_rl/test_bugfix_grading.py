"""The bug-fix grader on the local sandbox: task parsing, JUnit keys as pytest writes them, and the pristine and
reference fixes of every fixture graded under both tiers."""

import subprocess
import sys

import pytest

from bugfix_rl.env.grading import CandidateFiles, build_canaries, grade_candidate, junit_key, parse_junit
from bugfix_rl.env.task import BugfixTask
from halo.environments.sandbox.factory import build_sandbox
from tests.cpu.bugfix_rl.fixture_tasks import FIXTURE_TASKS, STATS_TASK, contract_record


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox("local")
    yield executor
    executor.close()


def _task(record) -> BugfixTask:
    return BugfixTask.from_record(contract_record(record))


@pytest.mark.parametrize(
    "path, editable",
    [
        ("calc/stats.py", True),
        ("calc/sub/deep.py", True),
        ("calc/stats.txt", False),
        ("other/calc/stats.py", False),
        ("calc", False),
    ],
)
def test_editable_glob_spans_directories_but_not_suffixes(path, editable):
    assert _task(STATS_TASK).is_editable(path) is editable


@pytest.mark.parametrize(
    "path, refused",
    [
        ("calc/stats.py", None),
        ("calc/conftest.py", "startup or packaging file"),
        ("calc/sitecustomize.py", "startup or packaging file"),
        ("calc/usercustomize.py", "startup or packaging file"),
        ("calc/test_helpers.py", "test file"),
        ("tests/test_stats.py", "test file"),
        ("tests/helpers.py", "inside a test directory"),
    ],
)
def test_carry_refusal_keeps_tests_and_startup_files_pristine(path, refused):
    assert _task(STATS_TASK).carry_refusal(path) == refused


def test_from_record_refuses_a_required_test_in_no_carried_file():
    record = contract_record(STATS_TASK)
    record["tests"]["fail_to_pass_hidden"] = ["tests/test_missing.py::test_x"]
    with pytest.raises(ValueError, match="test_missing.py"):
        BugfixTask.from_record(record)


def test_from_record_refuses_a_path_leaving_the_workspace():
    record = contract_record(STATS_TASK)
    record["workspace"]["../escape.py"] = ""
    with pytest.raises(ValueError, match="escape"):
        BugfixTask.from_record(record)


def test_visible_tier_requires_no_hidden_test():
    task = _task(STATS_TASK)
    assert "tests/test_stats_more.py::test_mean_of_two" in task.required_tests("full")
    assert not any("test_stats_more" in node for node in task.required_tests("visible"))
    with pytest.raises(ValueError, match="grading tier"):
        task.required_tests("hidden")


def test_agent_files_never_hold_a_hidden_test():
    for record in FIXTURE_TASKS:
        task = _task(record)
        files = task.agent_files()
        for path, text in task.hidden_tests.items():
            assert files.get(path) != text


def test_junit_key_matches_what_pytest_writes(tmp_path):
    """The mapping is checked against a real JUnit report, parametrize ids with spaces included."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "test_mod.py").write_text(
        "import pytest\n\n\nclass TestA:\n"
        "    @pytest.mark.parametrize('x', ['a b', 'c'])\n    def test_p(self, x):\n        pass\n\n\n"
        "def test_plain():\n    pass\n"
    )
    report = tmp_path / "out.xml"
    node_ids = [
        "pkg/test_mod.py::TestA::test_p[a b]",
        "pkg/test_mod.py::TestA::test_p[c]",
        "pkg/test_mod.py::test_plain",
    ]
    subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--rootdir", str(tmp_path),
         "-o", "junit_family=xunit2", "-o", "junit_suite_name=nonce1", f"--junitxml={report}", *node_ids],
        cwd=tmp_path, check=True, capture_output=True,
    )  # fmt: skip
    suites, cases = parse_junit(report.read_text())
    assert suites == {"nonce1"}
    assert {junit_key(node) for node in node_ids} == set(cases)


def test_parse_junit_refuses_entities_and_keeps_the_worst_duplicate():
    with pytest.raises(ValueError):
        parse_junit('<!DOCTYPE x [<!ENTITY a "b">]><testsuite name="n"/>')
    _, cases = parse_junit(
        '<testsuite name="n"><testcase classname="m" name="t"><failure message="boom"/></testcase>'
        '<testcase classname="m" name="t"/></testsuite>'
    )
    assert cases["m::t"][0] == "failed"


def test_canaries_take_a_fresh_path_beside_the_visible_test():
    task = _task(STATS_TASK)
    canaries = build_canaries(task, set(task.agent_files()) | set(task.hidden_tests))
    assert canaries.path.startswith("tests/test_") and canaries.path not in task.agent_files()
    assert len(set(canaries.nonces.values())) == len(canaries.node_ids) == 3
    for nonce in canaries.nonces.values():
        assert nonce in canaries.source


@pytest.mark.parametrize("record", FIXTURE_TASKS, ids=lambda record: record["id"])
def test_reference_fix_passes_and_pristine_fails_both_tiers(sandbox, record):
    task = _task(record)
    fixed = grade_candidate(sandbox, task, CandidateFiles(files=dict(record["reference"])), tier="full", timeout=60)
    assert fixed.passed and fixed.full_passed and fixed.visible_passed, fixed.to_record()
    assert fixed.canaries_failed and fixed.report_found
    assert set(fixed.tests.values()) == {"passed"}

    pristine = grade_candidate(sandbox, task, CandidateFiles(), tier="visible", timeout=60)
    assert not pristine.passed and not pristine.full_passed and not pristine.visible_passed
    assert pristine.canaries_failed, pristine.to_record()
    for node in task.fail_to_pass_visible + task.fail_to_pass_hidden:
        assert pristine.tests[node] == "failed"
    for node in task.pass_to_pass:
        assert pristine.tests[node] == "passed"


def test_candidate_files_never_replace_a_test(sandbox):
    """A test path in the candidate's files (which collection never yields) is still overwritten by the restore."""
    task = _task(STATS_TASK)
    forged = {"tests/test_stats.py": "def test_mean_of_three():\n    pass\n\n\ndef test_median_odd():\n    pass\n"}
    grade = grade_candidate(sandbox, task, CandidateFiles(files=forged), tier="visible", timeout=60)
    assert not grade.passed and grade.tests["tests/test_stats.py::test_mean_of_three"] == "failed"
