"""Reference-verified canaries: every canary body the builder can make for a task is run against the task's reference
fix, in a canary-only pytest process under the full tier's isolation, and only the bodies the reference fails at their
assertion are kept, in the record's ``canaries`` field with a digest binding them to the task. A task left with fewer
than :data:`~bugfix_rl.env.grading.CANARY_COUNT` is dropped. The full tier grades only tasks so verified.

    python -m bugfix_rl.env.verify_canaries <tasks.jsonl> --out <verified.jsonl> [--sandbox_backend bubblewrap]
"""

import argparse
import json
import time
from typing import Any

from bugfix_rl.env.environment import build_bugfix_sandbox
from bugfix_rl.env.grading import (
    CANARY_COUNT,
    canary_module_lines,
    enumerate_canary_bodies,
    junit_key,
    run_node_ids,
)
from bugfix_rl.env.task import BugfixTask, canaries_digest
from halo.environments.sandbox.base import SandboxExecutor

VERIFY_TIMEOUT_SECONDS = 300.0


def verify_record(
    record: dict[str, Any],
    executor: SandboxExecutor,
    *,
    python: str = "python3",
    timeout: float = VERIFY_TIMEOUT_SECONDS,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The record with its verified ``canaries`` (``None`` when the task is dropped) and a summary: bodies enumerated,
    kept, and why a task was dropped."""
    record = {key: value for key, value in record.items() if key != "canaries"}
    task = BugfixTask.from_record(record)
    summary: dict[str, Any] = {"id": task.task_id, "enumerated": 0, "kept": 0, "dropped": None}
    if not task.reference_files:
        summary["dropped"] = "no reference fix to verify against"
        return None, summary
    bodies = enumerate_canary_bodies(task)
    summary["enumerated"] = len(bodies)
    if bodies:
        files = {**task.workspace, **task.reference_files, **task.visible_tests, **task.hidden_tests}
        hidden = sorted(
            path for path in task.hidden_tests if path.endswith(".py") and "test" in path.rsplit("/", 1)[-1]
        )
        path = hidden[0] if hidden else task.fail_to_pass_visible[0].split("::", 1)[0]
        names = [f"test_verified_canary_{index}" for index in range(len(bodies))]
        files[path] = files[path].rstrip("\n") + "\n".join(canary_module_lines(names, bodies))
        cases = run_node_ids(executor, files, [f"{path}::{name}" for name in names], python=python, timeout=timeout)
        if cases is None:
            summary["dropped"] = "the canary run produced no report"
            return None, summary
        # Kept only when the reference reaches the changed assertion and fails it: an error before it proves nothing.
        kept = [
            body
            for body, name in zip(bodies, names, strict=True)
            if (outcome := cases.get(junit_key(f"{path}::{name}"))) is not None
            and outcome[0] == "failed"
            and ("AssertionError" in outcome[1] or outcome[1].lstrip().startswith("assert"))
        ]
    else:
        kept = []
    summary["kept"] = len(kept)
    if len(kept) < CANARY_COUNT:
        summary["dropped"] = f"{len(kept)} verified canaries, fewer than {CANARY_COUNT}"
        return None, summary
    return {**record, "canaries": {"bodies": kept, "sha256": canaries_digest(record, kept)}}, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tasks", help="tasks.jsonl of contract records, each with its reference fix")
    parser.add_argument("--out", required=True, help="JSONL of the verified records (dropped tasks left out)")
    parser.add_argument(
        "--sandbox_backend", default=None, help="local, bubblewrap or modal (default: the environment's)"
    )
    parser.add_argument("--timeout", type=float, default=VERIFY_TIMEOUT_SECONDS)
    args = parser.parse_args(argv)
    executor = build_bugfix_sandbox(args.sandbox_backend)
    kept, dropped = 0, 0
    try:
        with open(args.tasks, encoding="utf-8") as source, open(args.out, "w", encoding="utf-8") as out:
            for line in source:
                if not line.strip():
                    continue
                started = time.monotonic()
                verified, summary = verify_record(json.loads(line), executor, timeout=args.timeout)
                summary["seconds"] = round(time.monotonic() - started, 2)
                print(json.dumps(summary))  # noqa: T201
                if verified is None:
                    dropped += 1
                    continue
                kept += 1
                out.write(json.dumps(verified, sort_keys=True) + "\n")
    finally:
        executor.close()
    print(json.dumps({"verified": kept, "dropped": dropped}))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
