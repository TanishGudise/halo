"""The Modal eval launcher defines its app without contacting Modal, and the command it runs is one the eval accepts:
the recipe's contract, Modal sandboxes, the grade log beside the outputs."""

import json

import pytest

from bugfix_rl.eval import modal_eval
from bugfix_rl.eval.run_eval import parse_args


def test_the_eval_command_parses_and_grades_on_modal_sandboxes():
    argv = modal_eval.eval_command(
        "/models/merged/m", "hf://datasets/o/n/eval.jsonl", "https://x/v1", "/models/evals/m", ["--seeds", "0"]
    )
    assert argv[:3] == ["python", "-m", "bugfix_rl.eval.run_eval"]
    args = parse_args(argv[3:])
    assert args.seeds == [0] and args.training_config == modal_eval.EVAL_RECIPE
    assert json.loads(args.env_kwargs) == {"sandbox_backend": "modal", "grade_log_dir": "/models/evals/m/grades"}


def test_the_server_runs_the_hermes_parser_on_the_eval_port():
    argv = modal_eval.vllm_command("Qwen/Qwen3-4B-Instruct-2507")
    assert argv[:3] == ["vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507"]
    assert argv[argv.index("--tool-call-parser") + 1] == "hermes" and str(modal_eval.SERVED_PORT) in argv
    assert "--max-model-len" not in argv
    capped = modal_eval.vllm_command("Qwen/Qwen3-30B-A3B-Instruct-2507-FP8", "81920")
    assert capped[: len(argv)] == ["vllm", "serve", "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8", *argv[3:]]
    assert capped[len(argv) :] == ["--max-model-len", "81920"]


def test_every_function_is_bounded():
    assert modal_eval.EVAL_TIMEOUT_SECONDS < modal_eval.SERVER_TIMEOUT_SECONDS <= 24 * 3600
    assert modal_eval.slug("/models/arm-a/checkpoint-80") == "models-arm-a-checkpoint-80"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
