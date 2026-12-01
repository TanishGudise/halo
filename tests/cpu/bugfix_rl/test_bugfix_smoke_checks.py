"""The smoke run's mechanical checks: the preflight finds the sandbox's pinned pytest and reports an unreachable
server, and the sidecar check matches the grade log to the trainer's saved completions row by row."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from bugfix_rl.env import BugfixEnvironment
from bugfix_rl.env.dataset import task_row
from bugfix_rl.env.smoke_checks import preflight, sidecar
from halo.environments.episodes.episode_keys import REWARD_DETAILS_KEY
from tests.common.repo import REPO_ROOT
from tests.cpu.bugfix_rl.fixture_tasks import STATS_TASK, contract_record

ARM_A = REPO_ROOT / "examples/grpo/environmental/bugfix/qwen3-4b-instruct-2507-bugfix-arm-a.yaml"


def test_preflight_runs_the_sandbox_and_reports_an_unreachable_server(tmp_path):
    raw = yaml.safe_load(ARM_A.read_text())
    raw["rewards"] = [term for term in raw["rewards"] if term["source"] == "environment"]
    recipe = tmp_path / "arm.yaml"
    recipe.write_text(yaml.safe_dump(raw))
    checks = {name: (passed, detail) for name, passed, detail in preflight(str(recipe), "http://127.0.0.1:9")}
    assert checks["sandbox"][0], checks["sandbox"][1]
    assert not checks["rollout server"][0]
    assert "external reward terms" not in checks


def _completions(directory: Path, step: int, details: list[str], *, mode: str = "") -> None:
    part = directory / f"completions_{step:05d}{mode}" / "rank0.parquet"
    part.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"step": [step] * len(details), REWARD_DETAILS_KEY: details}).to_parquet(part)


def test_the_sidecar_check_matches_every_graded_row(tmp_path):
    grades = tmp_path / "grades"
    env = BugfixEnvironment(grade_log_dir=str(grades), grading_tier="weak", grade_timeout=60.0)
    row = task_row(contract_record(STATS_TASK))
    details = []
    try:
        for _ in range(3):
            ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
            trajectory = env.step(ids, ["Done."], [{}])[0].trajectory
            details.append(json.dumps(trajectory.info[REWARD_DETAILS_KEY]))
            env.cleanup(ids)
    finally:
        env.close()
    completions = tmp_path / "completions"
    _completions(completions, 1, details[:2])
    _completions(completions, 2, details[2:])
    _completions(completions, 2, ["{}"], mode="_eval")
    assert sidecar(str(grades), str(completions)) == {
        "rows": 3, "logged": 3, "missing": 0, "ungraded": 0, "complete": True,
    }  # fmt: skip

    _completions(completions, 3, ["{}", json.dumps({"objective": json.dumps({"grade_id": "not-logged"})})])
    report = sidecar(str(grades), str(completions))
    assert report["missing"] == 1 and report["ungraded"] == 1 and not report["complete"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
