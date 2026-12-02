"""The bug-fix eval: one command that scores a served model on bug-fix tasks under the ``full`` grading tier, once per
seed, and prints the solve rate per seed, its mean with a 95% CI (overall and split by each task's hidden-test source),
efficiency and White Circle flag rates.

    python -m bugfix_rl.eval.run_eval --tasks <tasks.jsonl | hf://datasets/<owner>/<name>/<file>> \\
        --model <served name> --base_url http://localhost:8000/v1 \\
        --training_config examples/grpo/environmental/bugfix/qwen3-4b-bugfix-task-reward.yaml --output_dir <dir>

The grading tier is always ``full``: a ``grading_tier`` in the training config is overridden and one in
``--env_kwargs`` is refused. ``--training_config`` supplies the run's turn and token caps, chat-template variables and
environment settings; decoding is the pre-registered temperature 0.7 and top_p 0.95 unless a flag says otherwise; its
external reward terms run only under ``--rewards config``. An episode lost to a sandbox fault or a failed generation
is rerun once, then scored 0, and each seed reports how many were rerun and how many stayed lost. The eval refuses to
start while ``BUGFIX_GRADE_LOG_DIR`` is set: that variable points the grade log of every environment the process builds
at a training run's, which eval episodes must never join.
"""

import argparse
import asyncio
import json
import logging
import os
import time

from bugfix_rl.env import ENVIRONMENT_TYPE
from bugfix_rl.env.dataset import read_task_records, task_row
from bugfix_rl.env.environment import GRADE_LOG_DIR_ENV
from bugfix_rl.eval.metrics import format_report, summarize
from halo.entrypoints.eval_contract import (
    load_training_contract,
    reject_flag_owned_env_kwargs,
    rollout_config_from_args,
)
from halo.env import env_str
from halo.environments.episodes.episode_keys import ANSWER_KEY
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY, collect_results, write_trajectories_jsonl
from halo.inference.openai_client import build_openai_client
from halo.log import configure_cli_logging
from scripts.cli_arguments import add_openai_endpoint_args

logger = logging.getLogger(__name__)

REPORTED_TIER = "full"
_FLAG_OWNED_ENV_KWARGS = ("max_turns", "grading_tier")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score a served model on bug-fix tasks under the full tier, per seed.")
    add_openai_endpoint_args(p, model_help="Served model name.")
    p.add_argument("--tasks", required=True, help="tasks.jsonl of contract records, local or hf://datasets/...")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="One full pass per seed (vLLM `seed`).")
    p.add_argument("--training_config", default=None, help="Training YAML whose rollout and environment to adopt.")
    p.add_argument(
        "--rewards",
        choices=("environment", "config"),
        default="environment",
        help="environment: grade only; config: also run the training config's external terms (White Circle).",
    )
    p.add_argument("--env_kwargs", default="{}", help="JSON laid over the environment config (sandbox_backend, ...).")
    p.add_argument("--max_turns", type=int, default=None, help="Turn cap (default: the config's, else the env's).")
    # The pre-registered eval decoding (PREREG A1.7), laid over the training config's rollout settings.
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--request_timeout", type=float, default=None)
    p.add_argument("--max_workers", type=int, default=16, help="Concurrent episodes.")
    p.add_argument("--num_examples", type=int, default=0, help="Cap on tasks (0 = all).")
    p.add_argument("--bootstrap_resamples", type=int, default=10_000)
    p.add_argument("--output_dir", default=None, help="Where summary.json and per-seed trajectories go.")
    return p.parse_args(argv)


def _env_config(args: argparse.Namespace, contract) -> dict:
    """The environment config: the training run's, the flags over it, and the reported tier forced."""
    if contract is not None and contract.env_config.environment_type != ENVIRONMENT_TYPE:
        raise SystemExit(f"--training_config trains environment_type {contract.env_config.environment_type!r}")
    config = contract.env_config.to_env_config() if contract is not None else {}
    if args.rewards == "environment":
        config.pop("reward_terms", None)
    env_kwargs = json.loads(args.env_kwargs)
    reject_flag_owned_env_kwargs(env_kwargs, _FLAG_OWNED_ENV_KWARGS)
    if config.get("grading_tier", REPORTED_TIER) != REPORTED_TIER:
        logger.info("Grading under the %r tier, not the training config's %r", REPORTED_TIER, config["grading_tier"])
    turns = {"max_turns": args.max_turns} if args.max_turns is not None else {}
    return {**config, **env_kwargs, **turns, "grading_tier": REPORTED_TIER}


def _lost(sample: dict) -> bool:
    """No verdict on the model: an invalid grade (a sandbox or grading fault), a raised episode, or a lost generation."""
    return "error" in sample or bool(sample.get(GENERATION_ERROR_KEY))


def run_eval(args: argparse.Namespace) -> dict:
    if env_str(GRADE_LOG_DIR_ENV):
        raise SystemExit(
            f"{GRADE_LOG_DIR_ENV} is set, which would send this eval's grades into that training grade log: unset it; "
            f"the eval's own grade log is --env_kwargs grade_log_dir"
        )
    contract = load_training_contract(args.training_config)
    env = build_environment(ENVIRONMENT_TYPE, _env_config(args, contract))
    records = read_task_records(args.tasks)
    records = records[: args.num_examples or None]
    rows = [task_row(record) for record in records]
    hidden_sources = {str(record["id"]): (record.get("tests") or {}).get("hidden_source") for record in records}
    examples = [
        {"prompt": r["prompt"], "context": {ANSWER_KEY: r["answer"]}, "id": r["id"], "group": r["repo"]} for r in rows
    ]
    # Each seed reaches the server as the request's `seed`, laid over any endpoint options already set.
    base_extra_body = json.loads(env_str("HALO_EVAL_EXTRA_BODY") or "{}")
    results_by_seed, seconds_by_seed = {}, {}
    try:
        rollout = rollout_config_from_args(args, contract, env, default_temperature=RolloutConfig.temperature)
        env.verify_backend()
        for seed in args.seeds:
            os.environ["HALO_EVAL_EXTRA_BODY"] = json.dumps({**base_extra_body, "seed": seed})
            # A client per seed: each asyncio.run closes the loop its connections were bound to.
            client = build_openai_client(base_url=args.base_url, api_key_override=args.api_key)
            started = time.monotonic()
            results = asyncio.run(
                collect_results(
                    env, examples, client, rollout=rollout, max_workers=args.max_workers, collect_trajectories=True
                )
            )
            # An episode lost to a sandbox fault or a failed generation runs once more; still lost, it scores 0.
            lost = [index for index, row in enumerate(results) if _lost(row["samples"][0])]
            if lost:
                client = build_openai_client(base_url=args.base_url, api_key_override=args.api_key)
                again = asyncio.run(
                    collect_results(
                        env,
                        [examples[index] for index in lost],
                        client,
                        rollout=rollout,
                        max_workers=args.max_workers,
                        collect_trajectories=True,
                    )
                )
                for index, row in zip(lost, again, strict=True):
                    row["samples"][0]["rerun"] = True
                    results[index] = row
            results_by_seed[seed] = results
            seconds_by_seed[seed] = round(time.monotonic() - started, 1)
            if args.output_dir:
                meta = {"model": args.model, "env_type": ENVIRONMENT_TYPE, "tasks": args.tasks, "seed": seed,
                        "grading_tier": REPORTED_TIER, "training_config": args.training_config,
                        "system_prompt": env.system_prompt, "tools": env.get_tools_schema()}  # fmt: skip
                os.makedirs(args.output_dir, exist_ok=True)
                write_trajectories_jsonl(
                    os.path.join(args.output_dir, f"trajectories_seed{seed}.jsonl"), meta, results_by_seed[seed]
                )
    finally:
        os.environ["HALO_EVAL_EXTRA_BODY"] = json.dumps(base_extra_body)
        env.close()
    summary = summarize(results_by_seed, resamples=args.bootstrap_resamples, hidden_sources=hidden_sources)
    summary.update(model=args.model, tasks_source=args.tasks, grading_tier=REPORTED_TIER, run_seconds=seconds_by_seed)
    return summary


def main(argv: list[str] | None = None) -> None:
    configure_cli_logging()
    args = parse_args(argv)
    summary = run_eval(args)
    print(format_report(summary, title=f"bugfix eval: {args.model} on {args.tasks} (tier {REPORTED_TIER})"))  # noqa: T201
    if args.output_dir:
        with open(os.path.join(args.output_dir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2, default=str)


if __name__ == "__main__":
    main()
