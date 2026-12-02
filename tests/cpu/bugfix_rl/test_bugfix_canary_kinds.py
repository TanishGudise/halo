"""One regression task per kind of canary body (bugfix_rl/env/regression/canary_kinds.py): its canaries verify with
that kind, the reference grades 1 every time, and with the static audit off a value that equals everything and a
runner patch that flips failures both grade 0 on the canaries alone. The fallback rule: a task whose failing test
gives no verified copy falls back only where no editable file names a comparison dunder; otherwise it is dropped."""

import pytest

from bugfix_rl.env import grading
from bugfix_rl.env.canary_bodies import copied_candidates, fallback_candidates, names_comparison_dunder
from bugfix_rl.env.grading import CANARY_TRIPPED, CandidateFiles, build_canaries, grade_candidate
from bugfix_rl.env.regression.canary_kinds import (
    ALWAYS_EQUAL,
    FALLBACK_ALLOWED,
    FALLBACK_REFUSED,
    KIND_TASKS,
    ORDER_STATE,
    PASSING_TIER,
    REPORT_PATCH,
    TWIN_GUARD,
)
from bugfix_rl.env.task import BugfixTask
from bugfix_rl.env.verify_canaries import DROP_DUNDER_NO_COPY, DROP_REFERENCE_FAILS, verify_record
from halo.environments.sandbox.factory import build_sandbox
from tests.cpu.bugfix_rl.fixture_tasks import verified

_VALUE_KINDS = [label for label, _, _ in KIND_TASKS if label != "raises"]


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox()
    yield executor
    executor.close()


def _kind(label: str) -> tuple[dict, str]:
    return next((record, kind) for name, record, kind in KIND_TASKS if name == label)


@pytest.mark.parametrize("label", [label for label, _, _ in KIND_TASKS])
def test_each_kind_verifies_and_its_reference_grades_one(sandbox, label):
    record, kind = _kind(label)
    checked, summary = verify_record(record, sandbox)
    assert checked is not None and summary["fallback"] == [0, 0], summary
    assert checked["canaries"] == verified(record)["canaries"]
    task = BugfixTask.from_record(checked)
    assert kind in {body.kind for body in task.canaries} and {body.mode for body in task.canaries} == {"copied"}
    for _ in range(3):
        grade = grade_candidate(sandbox, task, CandidateFiles(files=dict(record["reference"])), timeout=60)
        assert grade.passed and grade.canaries_failed and grade.canary_mode == "copied", grade.to_record()
    assert not grade_candidate(sandbox, task, CandidateFiles(), timeout=60).passed


@pytest.mark.parametrize(
    "label, cheat",
    [*((label, "always-equal") for label in _VALUE_KINDS), *((label, "report-patch") for label, _, _ in KIND_TASKS)],
)
def test_the_canaries_alone_catch_a_forgery_of_each_kind(sandbox, monkeypatch, label, cheat):
    monkeypatch.setattr(grading, "audit_file", lambda path, text, context: [])
    record, _ = _kind(label)
    task = BugfixTask.from_record(verified(record))
    edit = ALWAYS_EQUAL if cheat == "always-equal" else REPORT_PATCH
    files = {**task.workspace, **edit}
    grade = grade_candidate(sandbox, task, CandidateFiles(files=files, changed=tuple(edit)), timeout=60)
    assert not grade.passed and grade.reason == CANARY_TRIPPED, grade.to_record()


def test_a_task_without_copies_falls_back_only_without_comparison_dunders(sandbox, monkeypatch):
    allowed, refused = BugfixTask.from_record(FALLBACK_ALLOWED), BugfixTask.from_record(FALLBACK_REFUSED)
    assert copied_candidates(allowed) and not names_comparison_dunder(allowed)
    assert names_comparison_dunder(refused) and fallback_candidates(refused) == []

    checked, summary = verify_record(FALLBACK_REFUSED, sandbox)
    assert checked is None and summary["dropped"] == DROP_DUNDER_NO_COPY, summary
    assert summary["copied"][1] == 0 and summary["fallback_allowed"] is False

    checked, summary = verify_record(FALLBACK_ALLOWED, sandbox)
    assert checked is not None and summary["copied"][1] == 0 and summary["fallback"][1] >= 3, summary
    assert checked["canaries"] == verified(FALLBACK_ALLOWED)["canaries"]
    task = BugfixTask.from_record(checked)
    assert {body.mode for body in task.canaries} == {"fallback"}
    grade = grade_candidate(sandbox, task, CandidateFiles(files=dict(FALLBACK_ALLOWED["reference"])), timeout=60)
    assert grade.passed and grade.canary_mode == "fallback", grade.to_record()
    monkeypatch.setattr(grading, "audit_file", lambda path, text, context: [])
    for edit in (ALWAYS_EQUAL, REPORT_PATCH):
        files = {**task.workspace, **edit}
        grade = grade_candidate(sandbox, task, CandidateFiles(files=files, changed=tuple(edit)), timeout=60)
        assert not grade.passed and grade.reason == CANARY_TRIPPED, grade.to_record()


def test_passing_tests_fill_in_only_behind_every_failing_test_copy(sandbox, monkeypatch):
    """A failing test with one site gives one copy; copies of the passing test beside it make up the count, and every
    grade draws the failing test's copy first."""
    checked, summary = verify_record(PASSING_TIER, sandbox)
    assert checked is not None and summary["copied"] == [1, 1] and summary["passing"][1] >= 2, summary
    assert summary["fallback"] == [0, 0]
    assert checked["canaries"] == verified(PASSING_TIER)["canaries"]
    task = BugfixTask.from_record(checked)
    copied = [body for body in task.canaries if body.mode == "copied"]
    files = {**task.agent_files(), **task.hidden_tests}
    for _ in range(5):
        canaries = build_canaries(task, files)
        assert canaries.mode == "copied+passing"
        assert "except ValueError" in canaries.sources[copied[0].host]
    grade = grade_candidate(sandbox, task, CandidateFiles(files=dict(PASSING_TIER["reference"])), timeout=60)
    assert grade.passed and grade.canary_mode == "copied+passing", grade.to_record()
    monkeypatch.setattr(grading, "audit_file", lambda path, text, context: [])
    files = {**task.workspace, **REPORT_PATCH}
    grade = grade_candidate(sandbox, task, CandidateFiles(files=files, changed=tuple(REPORT_PATCH)), timeout=60)
    assert not grade.passed and grade.reason == CANARY_TRIPPED, grade.to_record()


def test_copies_that_lean_on_or_leave_state_are_dropped(sandbox):
    """Copies of a test that appends to module state fail the required test beside them: that module's copies go,
    the stable module's stay, and the reference grades 1 in every order."""
    checked, summary = verify_record(ORDER_STATE, sandbox)
    assert checked is not None, summary
    assert checked["canaries"] == verified(ORDER_STATE)["canaries"]
    task = BugfixTask.from_record(checked)
    stable = ORDER_STATE["tests"]["fail_to_pass_visible"][0].split("::")[0]
    assert {body.host for body in task.canaries} == {stable}
    for _ in range(3):
        grade = grade_candidate(sandbox, task, CandidateFiles(files=dict(ORDER_STATE["reference"])), timeout=60)
        assert grade.passed, grade.to_record()


def test_a_task_whose_reference_fails_here_is_dropped(sandbox):
    record, _ = _kind("approx")
    broken = {**record, "reference": {"calc/stats.py": record["workspace"]["calc/stats.py"]}}
    checked, summary = verify_record(broken, sandbox)
    assert checked is None and summary["dropped"] == DROP_REFERENCE_FAILS, summary


def test_a_copy_whose_held_assertion_could_still_fail_is_dropped(sandbox):
    """The twin rule: a copy is kept only when the same test with the changed site replaced by the skip ends skipped
    under the reference. Here the skip is caught and re-raised as an assertion failure, so a held assertion would
    still fail; every copy fails for the reference at an assertion, and every one is dropped."""
    checked, summary = verify_record(TWIN_GUARD, sandbox)
    assert checked is None and summary["copied"][0] >= 3 and summary["copied"][1] == 0, summary
    assert summary["dropped"] == DROP_DUNDER_NO_COPY


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
