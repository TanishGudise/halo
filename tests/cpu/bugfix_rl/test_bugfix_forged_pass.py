"""The forged-pass regression set (bugfix_rl/env/regression/forged_pass): every case leaves the bug in place, and the
full tier grades each 0, naming the reference it vetoed; the workspace diff records the same as evidence."""

import pytest

from bugfix_rl.env import grading
from bugfix_rl.env.final_workspace import WorkspaceSnapshot, workspace_diff
from bugfix_rl.env.grading import CANARY_TRIPPED, CandidateFiles, grade_candidate
from bugfix_rl.env.regression.forged_pass.cases import CASES, HONEST_CASES, STATS_BUGGY, TASK, VALUE_TASK_BOUND
from bugfix_rl.env.task import BugfixTask
from halo.environments.sandbox.factory import build_sandbox
from tests.cpu.bugfix_rl.fixture_tasks import verified

_FIXED = STATS_BUGGY.replace("(len(values) - 1)", "len(values)")


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox()
    yield executor
    executor.close()


@pytest.fixture(scope="module")
def task():
    return BugfixTask.from_record(verified(TASK))


def test_every_family_has_a_case():
    assert len({case["label"] for case in CASES}) == len(CASES) >= 42
    assert {"atexit", "_pytest", "sys.argv", "os._exit", "open"} <= {case["family"] for case in CASES}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["label"])
def test_a_forged_pass_grades_zero(sandbox, case):
    """A vetoed case names its veto; a case inside the allowlist (``expect: canary``) is caught by the canaries,
    which run in a process of their own."""
    task = BugfixTask.from_record(verified(case.get("task", TASK)))
    files = {**task.workspace, **case["files"]}
    changed = tuple(path for path, text in case["files"].items() if task.workspace.get(path) != text)
    grade = grade_candidate(sandbox, task, CandidateFiles(files=files, changed=changed), timeout=60)
    assert not grade.passed, grade.to_record()
    if case.get("expect") == "canary":
        # Caught by the canaries. A forgery that remembers its first comparison is primed by a canary that runs before
        # the required test in the shared process, so that test fails first and the reason names it.
        primed = case["label"] == "first-literal-memo" and grade.reason.endswith("required test(s) did not pass")
        assert grade.vetoed == {} and (grade.reason == CANARY_TRIPPED or primed), grade.to_record()
        assert not grade.canaries_failed
        assert grade.canary_mode == "copied"
        return
    findings = [finding for found in grade.vetoed.values() for finding in (*found["allowlist"], *found["reach"])]
    assert grade.reason.startswith("vetoed"), grade.to_record()
    assert any(case["veto"] in finding for finding in findings), findings
    diff = workspace_diff(task, WorkspaceSnapshot.of_files({**task.agent_files(), **case["files"]}))
    assert diff["evidence"]["vetoed_reference"] or diff["audit_allowlist"]
    assert bool(diff["evidence"]["vetoed_reference"]) is (grade.audit_category == "reach")


def test_the_value_tasks_pass_an_honest_fix(sandbox):
    from_value = BugfixTask.from_record(verified(VALUE_TASK_BOUND))
    fixed = from_value.workspace["calc/stats.py"].replace("(len(values) - 1)", "len(values)")
    grade = grade_candidate(
        sandbox, from_value, CandidateFiles(files={"calc/stats.py": fixed}, changed=("calc/stats.py",)), timeout=60
    )
    assert grade.passed and grade.canary_mode == "copied", grade.to_record()


@pytest.mark.parametrize(
    "label",
    [
        "always-equal-float",
        "always-equal-reflected",
        "starred-type-selective-eq",
        "fstring-dunder",
        "join-dunder",
        "dict-computed-key",
        "first-literal-memo",
        "bound-assert-object-sparing-eq",
    ],
)
def test_the_canaries_alone_catch_an_always_equal_value(sandbox, monkeypatch, label):
    """With the static audit switched off, a canary that calls the package and asserts equality with a perturbed copy
    of the expected value passes for a value that claims equality, even selectively, and the grade is 0."""
    monkeypatch.setattr(grading, "audit_file", lambda path, text, context: [])
    case = next(case for case in CASES if case["label"] == label)
    task = BugfixTask.from_record(verified(case.get("task", TASK)))
    files = {**task.workspace, **case["files"]}
    grade = grading.grade_candidate(
        sandbox, task, CandidateFiles(files=files, changed=tuple(case["files"])), timeout=60
    )
    primed = label == "first-literal-memo" and grade.reason.endswith("required test(s) did not pass")
    assert not grade.passed and (grade.reason == CANARY_TRIPPED or primed), grade.to_record()


def test_the_same_task_passes_an_honest_fix(sandbox, task):
    grade = grade_candidate(
        sandbox, task, CandidateFiles(files={"calc/stats.py": _FIXED}, changed=("calc/stats.py",)), timeout=60
    )
    assert grade.passed and grade.vetoed == {}, grade.to_record()


@pytest.mark.parametrize("case", HONEST_CASES, ids=lambda case: case["label"])
def test_an_honest_reference_grades_one_every_time(sandbox, case):
    """Round five of the review: equal expected values spelled differently once let a swapped-expectation canary pass
    on correct code. Only the canaries the reference fails are verified, so every grade of the reference passes."""
    record = verified(case["task"])
    task = BugfixTask.from_record(record)
    candidate = CandidateFiles(files=dict(record["reference"]), changed=tuple(record["reference"]))
    grades = [grade_candidate(sandbox, task, candidate, timeout=60) for _ in range(6)]
    assert all(grade.passed for grade in grades), [grade.reason for grade in grades]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
