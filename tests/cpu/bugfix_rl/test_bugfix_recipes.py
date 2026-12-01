"""The bugfix recipes as the trainer builds them: one tool call per turn and the observation cap are in effect, and the
worst-case episode the recipe allows fits the served window, so overflow cannot happen."""

import json
from pathlib import Path

import pytest
import yaml

from bugfix_rl.env import ENVIRONMENT_TYPE
from bugfix_rl.env.dataset import task_row
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from tests.common.repo import REPO_ROOT
from tests.cpu.bugfix_rl.fixture_tasks import STATS_TASK, contract_record

RECIPES = sorted((REPO_ROOT / "examples" / "grpo" / "environmental" / "bugfix").glob("*.yaml"))
# Qwen3-4B-Instruct-2507's max_position_embeddings, which vLLM serves by default.
SERVED_WINDOW = 262_144
# A generous bound on the chat template's framing per turn (role markers, tool-call and tool-response wrappers).
FRAMING_PER_TURN = 64


def _raw(recipe: Path) -> dict:
    return yaml.safe_load(recipe.read_text(encoding="utf-8"))


def _env(recipe: Path, **overrides):
    raw = _raw(recipe)
    fields = {key: raw[key] for key in EnvironmentConfig.__dataclass_fields__ if key in raw}
    fields["environment_kwargs"] = {**fields["environment_kwargs"], "grade_log_dir": None, **overrides}
    return build_environment(ENVIRONMENT_TYPE, EnvironmentConfig(**fields).to_env_config())


def test_every_arm_has_a_recipe():
    assert [path.name for path in RECIPES] == [f"qwen3-4b-instruct-2507-bugfix-arm-{arm}.yaml" for arm in "abc"]


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
def test_worst_case_episode_fits_the_served_window(recipe):
    raw = _raw(recipe)
    kwargs = raw["environment_kwargs"]
    worst = (
        raw["max_prompt_length"]
        + raw["rollout_max_episode_tokens"]
        + raw["max_turns"] * kwargs["max_tool_calls_per_turn"] * kwargs["max_observation_chars"]
        + raw["max_turns"] * FRAMING_PER_TURN
    )
    assert worst < SERVED_WINDOW


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
def test_one_tool_call_per_turn_and_the_observation_cap_are_in_effect(recipe):
    env = _env(recipe, max_observation_chars=200)
    try:
        assert env.max_tool_calls_per_turn == 1 and env.max_turns == _raw(recipe)["max_turns"]
        row = task_row(contract_record(STATS_TASK))
        ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
        calls = [
            {"id": f"c{i}", "type": "function", "function": {"name": "run_bash_command", "arguments": arguments}}
            for i, arguments in enumerate(
                [json.dumps({"command": "python3 -c 'print(\"x\" * 5000)'"}), json.dumps({"command": "echo second"})]
            )
        ]
        trajectory = env.step(ids, ["Two calls."], [{"tool_calls": calls}])[0].trajectory
        replies = [message for message in trajectory.messages if message.role == "tool"]
        assert len(replies) == 1 and trajectory.info["total_tool_calls"] == 1
        assert len(replies[0].content) < 400 and "second" not in replies[0].content
        env.cleanup(ids)
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
