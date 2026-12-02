"""Environmental GRPO on the ``bugfix`` environment: the stock training script with the environment registered first,
so the trainer and its Ray actors resolve ``environment_type: bugfix``.

    torchrun --nproc_per_node=<N> bugfix_rl/env/train.py examples/grpo/environmental/bugfix/<recipe>.yaml \\
        [--grade_log_dir=<dir>] [other trainer flags]

The grade log goes to ``BUGFIX_GRADE_LOG_DIR`` when it is set and non-empty, else ``--grade_log_dir``, else
``<output_dir>/bugfix-grades``, the output directory read as the trainer reads it (an ``--output_dir`` flag over the
recipe's): beside the checkpoints, so it lands wherever they do (an HF Jobs bucket included). It overrides the recipe's
``environment_kwargs`` entry, which no trainer flag reaches. The variable wins everywhere, as it does in
``BugfixEnvironment`` itself, so a launch on an ephemeral host can pin the log to a persistent mount.
"""

import os
import sys

import yaml

import bugfix_rl.env  # noqa: F401 — registers environment_type: bugfix
from bugfix_rl.env.environment import GRADE_LOG_DIR_ENV, register_bugfix_environment
from halo.entrypoints.script import with_distributed_teardown
from halo.env import env_str
from scripts.training.grpo.environmental import main

GRADE_LOG_FLAG = "--grade_log_dir"
GRADE_LOG_SUBDIR = "bugfix-grades"


def _output_dir(argv: list[str]) -> str | None:
    """The trainer's ``output_dir``: an ``--output_dir`` flag, else the first YAML argument's key."""
    for index, arg in enumerate(argv):
        if arg.startswith("--output_dir="):
            return arg.split("=", 1)[1]
        if arg == "--output_dir" and index + 1 < len(argv):
            return argv[index + 1]
    recipe = next((arg for arg in argv if arg.endswith((".yaml", ".yml")) and os.path.isfile(arg)), None)
    if recipe is None:
        return None
    with open(recipe, encoding="utf-8") as fh:
        return (yaml.safe_load(fh) or {}).get("output_dir")


def pop_launch_overrides(argv: list[str]) -> tuple[list[str], dict[str, str]]:
    """``argv`` without the wrapper's own flag (``--grade_log_dir=<dir>`` or ``--grade_log_dir <dir>``), which the
    trainer's parser would refuse, and the environment overrides: the grade log directory from ``BUGFIX_GRADE_LOG_DIR``
    when set and non-empty, else the flag, else ``<output_dir>/bugfix-grades``."""
    rest, overrides = [], {}
    args = iter(argv)
    for arg in args:
        if arg == GRADE_LOG_FLAG:
            value = next(args, None)
            if not value:
                raise SystemExit(f"{GRADE_LOG_FLAG} needs a directory")
            overrides["grade_log_dir"] = value
        elif arg.startswith(f"{GRADE_LOG_FLAG}="):
            overrides["grade_log_dir"] = arg.split("=", 1)[1]
        else:
            rest.append(arg)
    if env_dir := env_str(GRADE_LOG_DIR_ENV):
        overrides["grade_log_dir"] = env_dir
    if "grade_log_dir" not in overrides and (output_dir := _output_dir(rest)):
        overrides["grade_log_dir"] = os.path.join(output_dir, GRADE_LOG_SUBDIR)
    return rest, overrides


if __name__ == "__main__":
    sys.argv[1:], launch_overrides = pop_launch_overrides(sys.argv[1:])
    register_bugfix_environment(**launch_overrides)
    with_distributed_teardown(main)()
