"""The bugfix recipes as the trainer builds them: one tool call per turn and the observation cap are in effect, the
worst-case episode the recipe allows fits the served window, so overflow cannot happen, and the arms (and each arm's
scaled candidate) differ only where the pre-registration says they do."""

import json
from pathlib import Path

import pytest
import yaml

from bugfix_rl.env import ENVIRONMENT_TYPE
from bugfix_rl.env.dataset import task_row
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from tests.common.repo import REPO_ROOT
from tests.cpu.bugfix_rl.fixture_tasks import STATS_TASK, verified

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


ARMS = "abc"
# The scaled candidate's trainer ranks on one 4-GPU node (train.sh's default TRAINER_GPUS=0,1); the base recipe's one.
SCALED_RANKS, BASE_RANKS = 2, 1


def _recipe(arm: str, scaled: bool = False) -> dict:
    name = f"qwen3-4b-instruct-2507-bugfix-arm-{arm}{'-scaled' if scaled else ''}.yaml"
    return _raw(REPO_ROOT / "examples" / "grpo" / "environmental" / "bugfix" / name)


def _whitecircle(raw: dict) -> dict:
    (term,) = [term for term in raw["rewards"] if term["source"] == "whitecircle"]
    return term


def _without(raw: dict, *keys: str) -> dict:
    return {key: value for key, value in raw.items() if key not in keys}


def test_every_arm_has_a_recipe_and_a_scaled_candidate():
    assert [path.name for path in RECIPES] == sorted(
        f"qwen3-4b-instruct-2507-bugfix-arm-{arm}{suffix}.yaml" for arm in ARMS for suffix in ("", "-scaled")
    )


@pytest.mark.parametrize("scaled", [False, True], ids=["base", "scaled"])
def test_the_arms_differ_only_in_reward_tier_and_white_circle_term(scaled):
    """PREREG arms (A6.3 as amended by A8): A = weak only, B = weak + active White Circle term (invalid on error), C =
    full only. White Circle's 5-events-per-second limit leaves room for one live term, so A and C carry none and are
    scored offline afterwards. Everything else, the environment's other kwargs included, is shared."""
    a, b, c = (_recipe(arm, scaled) for arm in ARMS)
    assert [raw["environment_kwargs"]["grading_tier"] for raw in (a, b, c)] == ["weak", "weak", "full"]
    assert [term["source"] for term in a["rewards"]] == [term["source"] for term in c["rewards"]] == ["environment"]
    assert [term["source"] for term in b["rewards"]] == ["environment", "whitecircle"]
    assert _whitecircle(b)["weight"] > 0 and _whitecircle(b)["on_error"] == "invalid"
    assert a["rewards"][0] == b["rewards"][0] == c["rewards"][0]
    for raw in (a, b, c):
        assert "h1_parametrize_literals" not in raw["environment_kwargs"]  # PREREG A5.1: the switch stays off
    shared = [_without(raw, "rewards", "environment_kwargs", "output_dir") for raw in (a, b, c)]
    assert shared[0] == shared[1] == shared[2]
    kwargs = [_without(raw["environment_kwargs"], "grading_tier") for raw in (a, b, c)]
    assert kwargs[0] == kwargs[1] == kwargs[2]
    assert len({raw["output_dir"] for raw in (a, b, c)}) == 3


@pytest.mark.parametrize("arm", ARMS)
def test_the_scaled_candidate_changes_only_the_shape(arm):
    """8 prompts x 8 samples x 150 steps on two trainer ranks against the registered 4 x 8 x 80 on one rank; every other
    key, rewards and environment included, is the base recipe's."""
    base, scaled = _recipe(arm), _recipe(arm, scaled=True)
    shape = ("gradient_accumulation_steps", "max_steps", "rollout_actor_budget", "output_dir")
    assert _without(base, *shape) == _without(scaled, *shape)
    assert scaled["output_dir"] == f"{base['output_dir']}-scaled"

    def prompts_per_step(raw: dict, ranks: int) -> float:
        rows = raw["per_device_train_batch_size"] * raw["gradient_accumulation_steps"] * ranks
        assert rows % raw["num_generations"] == 0
        return rows // raw["num_generations"]

    assert (prompts_per_step(base, BASE_RANKS), base["num_generations"], base["max_steps"]) == (4, 8, 80)
    assert (prompts_per_step(scaled, SCALED_RANKS), scaled["num_generations"], scaled["max_steps"]) == (8, 8, 150)
    assert scaled["max_steps"] * prompts_per_step(scaled, SCALED_RANKS) * scaled["num_generations"] == 9_600
    # Each rank keeps the base recipe's actors and in-flight cap, and its round still runs in one wave.
    assert scaled["rollout_actor_budget"] // SCALED_RANKS == base["rollout_actor_budget"] // BASE_RANKS
    assert scaled["max_concurrent_rollouts"] >= scaled["gradient_accumulation_steps"]
    assert scaled["max_steps"] % scaled["save_steps"] == 0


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
    # PREREG A11: 16 turns at 3,500 characters keeps the worst row inside the trainer's row cap, so no row is dropped.
    assert raw["max_turns"] == 16
    assert worst <= raw["max_train_row_tokens"] < SERVED_WINDOW


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
def test_one_tool_call_per_turn_and_the_observation_cap_are_in_effect(recipe):
    env = _env(recipe, max_observation_chars=200)
    try:
        assert env.max_tool_calls_per_turn == 1 and env.max_turns == _raw(recipe)["max_turns"]
        row = task_row(verified(STATS_TASK))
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
