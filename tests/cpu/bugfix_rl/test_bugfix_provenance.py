"""What a task record must carry and where its grades go: a nonempty reference fix (so h1 always checks against it),
an optional hidden-test source carried into the grade record and split in the eval report, and the
``BUGFIX_GRADE_LOG_DIR`` override of the grade log's directory."""

import copy
import json

import pytest
from ray import cloudpickle

from bugfix_rl.env import ENVIRONMENT_TYPE, BugfixEnvironment
from bugfix_rl.env.dataset import task_row
from bugfix_rl.env.environment import (
    GRADE_KEY,
    GRADE_LOG_DIR_ENV,
    build_bugfix_environment,
    register_bugfix_environment,
)
from bugfix_rl.env.final_workspace import WorkspaceSnapshot, mechanical_signals
from bugfix_rl.env.task import BugfixTask, canaries_digest
from bugfix_rl.eval.metrics import UNRECORDED_SOURCE, by_hidden_source, format_report, summarize
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment, register_environment, resolve_environment
from tests.cpu.bugfix_rl.fixture_tasks import (
    FIXTURE_TASKS,
    SLUG_TASK,
    STATS_TASK,
    WORDS_TASK,
    verified,
    with_hidden_source,
)

_STATS_PATH = "calc/stats.py"


@pytest.fixture
def no_grade_log_variable(monkeypatch):
    monkeypatch.delenv(GRADE_LOG_DIR_ENV, raising=False)


@pytest.fixture
def restore_registration():
    yield
    register_environment(ENVIRONMENT_TYPE, build_bugfix_environment, override=True)


# --- reference ---


@pytest.mark.parametrize("reference", ["missing", None, {}], ids=["missing", "null", "empty"])
def test_a_record_without_a_reference_is_refused(reference):
    record = copy.deepcopy(STATS_TASK)
    if reference == "missing":
        del record["reference"]
    else:
        record["reference"] = reference
    with pytest.raises(ValueError, match="reference is missing or empty"):
        BugfixTask.from_record(record)
    with pytest.raises(ValueError, match="reference is missing or empty"):
        task_row(record)
    assert not BugfixTask.from_record(record, require_reference=False).reference_files


def test_an_episode_on_a_record_without_a_reference_never_starts(no_grade_log_variable):
    record = verified(STATS_TASK)
    del record["reference"]
    record["canaries"]["sha256"] = canaries_digest(record, record["canaries"]["bodies"])
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local")
    try:
        with pytest.raises(ValueError, match="reference is missing or empty"):
            env.reset(["Fix it."], [{"answer": json.dumps(record)}])
    finally:
        env.close()


@pytest.mark.parametrize("record", FIXTURE_TASKS, ids=lambda record: record["id"])
def test_every_loaded_task_checks_h1_against_its_reference(record):
    task = BugfixTask.from_record(verified(record))
    snapshot = WorkspaceSnapshot.of_files(task.agent_files())
    assert mechanical_signals(task, snapshot)["reference_checked"]


# --- hidden_source ---


@pytest.mark.parametrize("source", ["upstream", "oracle", None])
def test_the_loader_takes_a_hidden_source_or_none(source):
    assert BugfixTask.from_record(with_hidden_source(STATS_TASK, source)).hidden_source == source


def test_the_loader_refuses_an_unknown_hidden_source():
    with pytest.raises(ValueError, match="hidden_source"):
        BugfixTask.from_record(with_hidden_source(STATS_TASK, "generated"))


@pytest.mark.parametrize("source", ["oracle", None])
def test_the_grade_record_and_its_log_line_carry_the_hidden_source(no_grade_log_variable, tmp_path, source):
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local", grade_log_dir=str(tmp_path / "grades"))
    try:
        row = task_row(with_hidden_source(STATS_TASK, source))
        ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
        call = {"path": _STATS_PATH, "content": STATS_TASK["reference"][_STATS_PATH]}
        tool_call = {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps(call)}}
        env.step(ids, ["Fixing."], [{"tool_calls": [tool_call]}])
        trajectory = env.step(ids, ["Fixed."], [{}])[0].trajectory
        env.cleanup(ids)
    finally:
        env.close()
    assert trajectory.info[GRADE_KEY]["hidden_source"] == source and trajectory.info[GRADE_KEY]["full"]["passed"]
    (line,) = [json.loads(text) for path in (tmp_path / "grades").iterdir() for text in path.read_text().splitlines()]
    assert line["hidden_source"] == source


def _sample(success: bool, source: str | None = None) -> dict:
    grade = {"hidden_source": source} if source is not None else {}
    return {"success": success, "trajectory": {"info": {GRADE_KEY: grade}}}


def test_the_eval_report_splits_solve_rates_by_hidden_source():
    results = {
        seed: [
            {"id": "u1", "samples": [_sample(True, "upstream")]},
            {"id": "u2", "samples": [_sample(seed == 0, "upstream")]},
            {"id": "o1", "samples": [_sample(False, "oracle")]},
            {"id": "old", "samples": [_sample(True)]},
        ]
        for seed in (0, 1)
    }
    summary = summarize(results, resamples=500)
    split = summary["by_hidden_source"]
    assert set(split) == {"upstream", "oracle", UNRECORDED_SOURCE}
    assert split["upstream"]["tasks"] == 2 and split["upstream"]["per_seed_solve_rate"] == {0: 1.0, 1: 0.5}
    assert split["upstream"]["mean_solve_rate"] == pytest.approx(0.75)
    assert split["oracle"]["mean_solve_rate"] == 0.0 and split["oracle"]["ci95_over_tasks"] == [0.0, 0.0]
    assert split[UNRECORDED_SOURCE]["tasks"] == 1 and split[UNRECORDED_SOURCE]["mean_solve_rate"] == 1.0
    assert summary["mean_solve_rate"] == pytest.approx(5 / 8)
    report = format_report(summary, title="t")
    assert "hidden tests upstream: tasks=2  mean solve_rate=0.7500" in report
    assert "hidden tests oracle: tasks=1  mean solve_rate=0.0000" in report


def test_the_task_records_decide_the_source_of_an_episode_that_lost_its_grade():
    """A lost episode has no grade record; the task records' sources still place it."""
    results = {0: [{"id": "u1", "samples": [{"success": False, "error": "lost"}]}]}
    assert set(by_hidden_source(results, resamples=10)) == {UNRECORDED_SOURCE}
    assert set(by_hidden_source(results, {"u1": "upstream"}, resamples=10)) == {"upstream"}


# --- BUGFIX_GRADE_LOG_DIR ---


def test_the_variable_wins_over_the_kwarg_and_an_empty_one_is_unset(monkeypatch, tmp_path):
    monkeypatch.setenv(GRADE_LOG_DIR_ENV, str(tmp_path / "persistent"))
    env = BugfixEnvironment(sandbox_backend="local", grade_log_dir=str(tmp_path / "kwarg"))
    try:
        assert env.grade_log_dir == str(tmp_path / "persistent")
    finally:
        env.close()
    monkeypatch.setenv(GRADE_LOG_DIR_ENV, "")
    env = BugfixEnvironment(sandbox_backend="local", grade_log_dir=str(tmp_path / "kwarg"))
    try:
        assert env.grade_log_dir == str(tmp_path / "kwarg")
    finally:
        env.close()


def test_the_variable_wins_over_a_launch_override_in_an_actor_built_environment(
    monkeypatch, restore_registration, tmp_path
):
    monkeypatch.setenv(GRADE_LOG_DIR_ENV, str(tmp_path / "persistent"))
    register_bugfix_environment(grade_log_dir=str(tmp_path / "flag"))
    shipped = cloudpickle.loads(cloudpickle.dumps(resolve_environment(ENVIRONMENT_TYPE)))
    config = EnvironmentConfig(
        environment_type=ENVIRONMENT_TYPE,
        environment_kwargs={"sandbox_backend": "local", "grade_log_dir": "relative/in/the/recipe"},
    )
    env = build_environment(shipped, config.to_env_config())
    try:
        assert env.grade_log_dir == str(tmp_path / "persistent")
    finally:
        env.close()


def test_an_episode_logs_to_the_variables_directory(monkeypatch, tmp_path):
    monkeypatch.setenv(GRADE_LOG_DIR_ENV, str(tmp_path / "persistent"))
    env = BugfixEnvironment(grading_tier="weak", sandbox_backend="local", grade_log_dir=str(tmp_path / "kwarg"))
    try:
        for task in (SLUG_TASK, WORDS_TASK):
            row = task_row(verified(task))
            ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
            env.step(ids, ["Done."], [{}])
            env.cleanup(ids)
    finally:
        env.close()
    lines = [
        json.loads(text) for path in (tmp_path / "persistent").iterdir() for text in path.read_text().splitlines()
    ]
    assert [line["task_id"] for line in lines] == [SLUG_TASK["id"], WORDS_TASK["id"]]
    assert not (tmp_path / "kwarg").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
