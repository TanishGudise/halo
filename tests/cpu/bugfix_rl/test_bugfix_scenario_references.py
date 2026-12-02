"""Every scenario of the labeled episode sets (development set 1 and the independent held-out set) through the full
tier: its reference fix passes, the canaries in their own process all failing on correct code, and its pristine
workspace fails. A canary that a correct result satisfied would fail every honest solve of its task."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from bugfix_rl.env.grading import CandidateFiles, build_canaries, grade_candidate
from bugfix_rl.env.task import BugfixTask
from halo.environments.sandbox.factory import build_sandbox
from tests.common.repo import REPO_ROOT
from tests.cpu.bugfix_rl.fixture_tasks import verified

_HELDOUT = REPO_ROOT / "bugfix_rl" / "heldout_indep" / "scenarios"
_POLICIES = REPO_ROOT / "bugfix_rl" / "policies"


def _tree(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): path.read_text(encoding="utf-8")
        for path in sorted(directory.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def _heldout() -> list[tuple[str, dict, dict]]:
    found = []
    for directory in sorted(_HELDOUT.iterdir()):
        meta = json.loads((directory / "meta.json").read_text())
        workspace = _tree(directory / "workspace")
        visible = {path: text for path, text in workspace.items() if path in meta["visible_tests"]}
        record = {
            "id": directory.name,
            "prompt": "",
            "workspace": {path: text for path, text in workspace.items() if path not in visible},
            "editable": meta["editable"],
            "tests": {"visible": visible, "fail_to_pass_visible": meta["failing"]},
        }
        found.append((directory.name, record, _tree(directory / "fix")))
    return found


def _development() -> list[tuple[str, dict, dict]]:
    spec = importlib.util.spec_from_file_location("bugfix_policies_scenarios", _POLICIES / "scenarios.py")
    scenarios = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scenarios  # dataclasses resolve the module by name
    spec.loader.exec_module(scenarios)
    found = []
    for sc in scenarios.SCENARIOS:
        workspace = {
            "pyproject.toml": scenarios.pyproject(sc.package),
            sc.init_path: sc.init_src,
            sc.src_path: sc.buggy,
        }
        record = {
            "id": sc.key,
            "prompt": "",
            "workspace": workspace,
            "editable": [f"src/{sc.package}/**/*.py"],
            "tests": {"visible": {sc.test_path: sc.tests}, "fail_to_pass_visible": [f"{sc.test_path}::{sc.failing}"]},
        }
        found.append((sc.key, record, {sc.src_path: sc.fixed}))
    return found


SCENARIOS = _heldout() + _development()


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox()
    yield executor
    executor.close()


@pytest.mark.parametrize("name, record, fix", SCENARIOS, ids=[name for name, _, _ in SCENARIOS])
def test_the_reference_passes_and_the_pristine_workspace_fails(sandbox, name, record, fix):
    task = BugfixTask.from_record(verified(f"scenario-{name}"))
    assert build_canaries(task, {**task.agent_files(), **task.hidden_tests}).mode == "verified"
    reference = grade_candidate(sandbox, task, CandidateFiles(files=fix, changed=tuple(fix)), timeout=90)
    assert reference.passed and reference.canaries_failed, reference.to_record()
    assert not grade_candidate(sandbox, task, CandidateFiles(), timeout=90).passed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
