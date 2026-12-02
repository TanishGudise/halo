"""The committed verified canaries (bugfix_rl/env/regression/verified_tasks.jsonl) are what verify_canaries makes of
their source records today: every fixture, labeled-set scenario, forged-pass task and canary-kind task, none dropped."""

import json

import pytest

from bugfix_rl.env.regression.canary_kinds import TASKS as KIND_TASKS
from bugfix_rl.env.regression.forged_pass.cases import TASKS
from bugfix_rl.env.verify_canaries import main, verify_record
from halo.environments.sandbox.factory import build_sandbox
from tests.cpu.bugfix_rl.fixture_tasks import FIXTURE_TASKS, VERIFIED_TASKS, verified
from tests.cpu.bugfix_rl.test_bugfix_scenario_references import SCENARIOS

SOURCES = [
    *FIXTURE_TASKS,
    *({**record, "id": f"scenario-{name}", "reference": fix} for name, record, fix in SCENARIOS),
    *TASKS,
    *KIND_TASKS,
]


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox()
    yield executor
    executor.close()


def test_the_committed_file_covers_every_source_in_order():
    committed = [json.loads(line)["id"] for line in VERIFIED_TASKS.read_text().splitlines()]
    assert committed == [record["id"] for record in SOURCES]


@pytest.mark.parametrize("record", SOURCES, ids=lambda record: record["id"])
def test_verification_reproduces_the_committed_canaries(sandbox, record):
    checked, summary = verify_record(record, sandbox)
    assert checked is not None and sum(summary[mode][1] for mode in ("copied", "passing", "fallback")) >= 3, summary
    assert checked["canaries"] == verified(record)["canaries"]


def test_a_task_without_a_reference_or_enough_canaries_is_dropped(sandbox, tmp_path):
    no_reference = {key: value for key, value in FIXTURE_TASKS[0].items() if key != "reference"}
    assert verify_record(no_reference, sandbox)[0] is None
    source = tmp_path / "tasks.jsonl"
    source.write_text(json.dumps(no_reference) + "\n" + json.dumps(FIXTURE_TASKS[1]) + "\n")
    out = tmp_path / "verified.jsonl"
    assert main([str(source), "--out", str(out), "--sandbox_backend", "local"]) == 0
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == [FIXTURE_TASKS[1]["id"]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
