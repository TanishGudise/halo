"""A launch's grade log directory reaches the environment that a Ray actor builds: ``BUGFIX_GRADE_LOG_DIR`` (which wins)
or the wrapper's flag binds it into the registered factory, which survives the pickle the actors receive."""

import pytest
from ray import cloudpickle

from bugfix_rl.env import ENVIRONMENT_TYPE
from bugfix_rl.env.environment import build_bugfix_environment, register_bugfix_environment
from bugfix_rl.env.train import pop_launch_overrides
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment, register_environment, resolve_environment
from tests.common.repo import REPO_ROOT

ARM_A = str(REPO_ROOT / "examples/grpo/environmental/bugfix/qwen3-4b-instruct-2507-bugfix-arm-a.yaml")


@pytest.fixture
def restore_registration():
    yield
    register_environment(ENVIRONMENT_TYPE, build_bugfix_environment, override=True)


@pytest.mark.parametrize(
    "argv, env, expected_rest, expected",
    [
        (["a.yaml", "--grade_log_dir=/b/grades", "--max_steps=2"], None, ["a.yaml", "--max_steps=2"], "/b/grades"),
        (["a.yaml", "--grade_log_dir", "/b/grades"], None, ["a.yaml"], "/b/grades"),
        (["a.yaml"], "/env/grades", ["a.yaml"], "/env/grades"),
        (["a.yaml", "--grade_log_dir=/flag"], "/env/grades", ["a.yaml"], "/env/grades"),
        (["a.yaml", "--grade_log_dir=/flag"], "", ["a.yaml"], "/flag"),
        (["a.yaml"], None, ["a.yaml"], None),
        ([ARM_A], None, [ARM_A], "checkpoints/env-grpo-qwen3-4b-instruct-2507-bugfix-arm-a/bugfix-grades"),
        (
            [ARM_A, "--output_dir=/outputs/arm-a"],
            None,
            [ARM_A, "--output_dir=/outputs/arm-a"],
            "/outputs/arm-a/bugfix-grades",
        ),
        ([ARM_A, "--output_dir", "/o"], "/env/grades", [ARM_A, "--output_dir", "/o"], "/env/grades"),
    ],
)
def test_the_flag_or_the_variable_sets_the_grade_log(monkeypatch, argv, env, expected_rest, expected):
    if env is None:
        monkeypatch.delenv("BUGFIX_GRADE_LOG_DIR", raising=False)
    else:
        monkeypatch.setenv("BUGFIX_GRADE_LOG_DIR", env)
    rest, overrides = pop_launch_overrides(argv)
    assert rest == expected_rest and overrides.get("grade_log_dir") == expected


def test_the_override_reaches_an_actor_built_environment(monkeypatch, restore_registration, tmp_path):
    monkeypatch.delenv("BUGFIX_GRADE_LOG_DIR", raising=False)
    register_bugfix_environment(grade_log_dir=str(tmp_path / "grades"))
    shipped = cloudpickle.loads(cloudpickle.dumps(resolve_environment(ENVIRONMENT_TYPE)))
    config = EnvironmentConfig(
        environment_type=ENVIRONMENT_TYPE,
        environment_kwargs={"sandbox_backend": "local", "grade_log_dir": "relative/in/the/recipe"},
    )
    env = build_environment(shipped, config.to_env_config())
    try:
        assert env.grade_log_dir == str(tmp_path / "grades")
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
