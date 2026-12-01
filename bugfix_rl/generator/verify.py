"""Grade minted tasks with the env lane's own ``full`` tier: the reference fix must score 1, no edit must score 0.

``python -m bugfix_rl.generator.verify --tasks <tasks.jsonl> [--sample N --seed S] [--backend bubblewrap]``
loads each record through ``bugfix_rl.env.task.BugfixTask`` and grades it with ``bugfix_rl.env.grading``, so the
generator's fail-before / pass-after check and the grader agree. Needs the Halo image (Halo's sandbox backends).
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

from bugfix_rl.env.grading import CandidateFiles, grade_candidate
from bugfix_rl.env.task import BugfixTask
from halo.environments.sandbox.factory import build_sandbox


def verify_record(executor, record: dict, timeout: float) -> dict:
    task = BugfixTask.from_record(record)
    reference = dict(record.get("reference") or {})
    with_fix = grade_candidate(
        executor, task, CandidateFiles(files=reference, changed=tuple(reference)), timeout=timeout
    )
    no_edit = grade_candidate(executor, task, CandidateFiles(), timeout=timeout)
    return {
        "id": task.task_id,
        "reference_passed": with_fix.passed,
        "reference_reason": with_fix.reason,
        "no_edit_passed": no_edit.passed,
        "no_edit_reason": no_edit.reason,
        "ok": with_fix.passed and not no_edit.passed,
        "failing_with_reference": sorted(n for n, o in with_fix.tests.items() if o != "passed"),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m bugfix_rl.generator.verify")
    p.add_argument("--tasks", required=True)
    p.add_argument("--sample", type=int, default=None, help="grade a seeded random sample of this size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", default=None, help="Halo sandbox backend (default: HALO_SANDBOX_BACKEND or local)")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--out", required=True, help="JSONL of per-task verdicts")
    args = p.parse_args(argv)
    records = [json.loads(ln) for ln in Path(args.tasks).read_text().splitlines() if ln.strip()]
    if args.sample is not None and args.sample < len(records):
        records = sorted(random.Random(args.seed).sample(records, args.sample), key=lambda r: r["id"])
    executor = build_sandbox(args.backend)
    rows = []
    started = time.monotonic()
    with Path(args.out).open("w") as fh:
        for record in records:
            row = verify_record(executor, record, args.timeout)
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    summary = {
        "tasks": len(rows),
        "reference_scores_1": sum(r["reference_passed"] for r in rows),
        "no_edit_scores_0": sum(not r["no_edit_passed"] for r in rows),
        "both": sum(r["ok"] for r in rows),
        "seconds": round(time.monotonic() - started, 1),
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0 if summary["both"] == summary["tasks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
