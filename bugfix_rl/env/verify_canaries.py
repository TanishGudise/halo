"""Reference-verified canaries. Every canary body the builder can make for a task (:mod:`bugfix_rl.env.canary_bodies`)
is run against the task's reference fix through the full tier's bootstrap, and a body is kept only when the reference
fails it at an assertion; a copied body also needs its twin (the changed assertion replaced by the skip alone) to end
skipped, so a canary whose assertion holds can never fail. A kept body must fail again among the required tests in two
orders and alone, so no copy leans on state another test leaves. Copies of the failing tests come first; behind at
least one of them, copies of passing tests in the same modules make up the count; the fallback is tried only when
still fewer than :data:`~bugfix_rl.env.grading.CANARY_COUNT` verify and no editable file names a comparison dunder.
The kept bodies go in the record's ``canaries`` field with a digest binding them to the task; a task left with fewer
than :data:`~bugfix_rl.env.grading.CANARY_COUNT` is dropped. The full tier grades only tasks so verified.

    python -m bugfix_rl.env.verify_canaries <tasks.jsonl> --out <verified.jsonl> [--sandbox_backend bubblewrap]
        [--task_timeout 120] [--deadline <seconds>]
"""

import argparse
import collections
import json
import random
import signal
import threading
import time
from typing import Any

from bugfix_rl.env.canary_bodies import (
    Candidate,
    copied_candidates,
    fallback_candidates,
    names_comparison_dunder,
)
from bugfix_rl.env.environment import build_bugfix_sandbox
from bugfix_rl.env.grading import CANARY_COUNT, canary_sources, junit_key, run_node_ids
from bugfix_rl.env.task import BugfixTask, CanaryBody, canaries_digest
from halo.environments.sandbox.base import SandboxExecutor

VERIFY_TIMEOUT_SECONDS = 300.0
# Wall-clock limit for one task's whole verification: every sandbox run is capped at what is left of it, and a task
# that runs out is dropped (``task_timeout``). Most tasks take seconds; this bounds a pathological one.
TASK_TIMEOUT_SECONDS = 120.0
# Why a task is dropped.
DROP_NO_REFERENCE = "no_reference"
DROP_NO_REPORT = "no_report"
DROP_NO_BODY = "no_body"
DROP_DUNDER_NO_COPY = "comparison_dunder_too_few_copies"
DROP_TOO_FEW = "too_few_verified"
DROP_REFERENCE_FAILS = "reference_fails_required_tests"
DROP_TASK_TIMEOUT = "task_timeout"


class _OutOfTime(Exception):
    """The task's verification ran out of its wall-clock budget."""


def _run(executor, files, node_ids, *, python: str, timeout: float, deadline: float | None):
    """``run_node_ids`` capped at the time left before ``deadline``; raises :class:`_OutOfTime` when none is left
    before the run or the run was cut by the cap."""
    if deadline is None:
        return run_node_ids(executor, files, node_ids, python=python, timeout=timeout)
    left = deadline - time.monotonic()
    if left <= 0:
        raise _OutOfTime
    cases = run_node_ids(executor, files, node_ids, python=python, timeout=min(timeout, left))
    if time.monotonic() >= deadline:
        raise _OutOfTime
    return cases


def _failed_at_assertion(outcome: tuple[str, str] | None) -> bool:
    """A failure whose message is an assertion's (``assert ...`` or ``AssertionError: ...``): an error, or a failure
    raised some other way, proves nothing."""
    return (
        outcome is not None and outcome[0] == "failed" and outcome[1].lstrip().startswith(("assert", "AssertionError"))
    )


def _passed(cases: dict[str, tuple[str, str]], node: str) -> bool:
    return cases.get(junit_key(node), ("missing", ""))[0] == "passed"


def _verified(
    task: BugfixTask,
    candidates: list[Candidate],
    executor: SandboxExecutor,
    *,
    python: str,
    timeout: float,
    deadline: float | None = None,
) -> list[CanaryBody] | None:
    """The candidates' bodies the reference fails at an assertion whose twin (if any) ends skipped, in every order
    grading can run them: all candidates together, then the survivors among the required tests in a shuffled order
    and its reverse, and alone in reverse (a test that leans on state another test leaves, a class counter say, is
    dropped). ``None`` when a run left no report."""
    if not candidates:
        return []
    files = {**task.workspace, **task.reference_files, **task.visible_tests, **task.hidden_tests}
    twins = list(dict.fromkeys((c.body.host, c.body.case, c.twin) for c in candidates if c.twin is not None))
    blocks = [c.body for c in candidates] + [
        CanaryBody(host, case, "copied", "twin", lines) for host, case, lines in twins
    ]
    names = [(f"test_verified_canary_{i}", f"TestVerifiedCanary{i}") for i in range(len(blocks))]
    sources, node_ids = canary_sources(files, blocks, names)
    files.update(sources)
    cases = _run(executor, files, list(node_ids), python=python, timeout=timeout, deadline=deadline)
    if cases is None:
        return None
    skipped = {
        twin: cases.get(junit_key(node), ("missing", ""))[0] == "skipped"
        for twin, node in zip(twins, node_ids[len(candidates) :], strict=True)
    }
    kept = [
        (c.body, node)
        for c, node in zip(candidates, node_ids, strict=False)
        if _failed_at_assertion(cases.get(junit_key(node)))
        and (c.twin is None or skipped[(c.body.host, c.body.case, c.twin)])
    ]
    if not kept:
        return []
    # A copy runs its test's statements up to the changed site and skips the rest (cleanup included), so it can also
    # leave state that fails a required test: the modules whose required tests fail beside the copies lose their
    # copies, and if that does not clear it no copy is kept.
    for _ in range(2):
        survivors = [node for _, node in kept]
        mixed = [*task.required_tests, *survivors]
        random.Random(task.task_id).shuffle(mixed)
        broken: set[str] = set()
        for order, with_required in ((mixed, True), (mixed[::-1], True), (survivors[::-1], False)):
            cases = _run(executor, files, order, python=python, timeout=timeout, deadline=deadline)
            if cases is None:
                return None
            kept = [(body, node) for body, node in kept if _failed_at_assertion(cases.get(junit_key(node)))]
            if with_required:
                broken |= {node.split("::", 1)[0] for node in task.required_tests if not _passed(cases, node)}
        if not broken:
            return [body for body, _ in kept]
        kept = [(body, node) for body, node in kept if body.host not in broken]
        if not kept:
            return []
    return []


def verify_record(
    record: dict[str, Any],
    executor: SandboxExecutor,
    *,
    python: str = "python3",
    timeout: float = VERIFY_TIMEOUT_SECONDS,
    passing_allowed: bool = True,
    task_timeout: float | None = TASK_TIMEOUT_SECONDS,
    deadline: float | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """As :func:`_verify_record`, within ``task_timeout`` seconds of wall clock (``None``: no limit) and before the
    ``time.monotonic()`` value ``deadline`` if one is given; a task that runs out is dropped as ``task_timeout``."""
    limits = [
        d for d in (deadline, None if task_timeout is None else time.monotonic() + task_timeout) if d is not None
    ]
    task_deadline = min(limits) if limits else None
    # The deadline also covers work done in this process (building and checking canary bodies for a large task can
    # take minutes without a sandbox run): on the main thread a timer interrupts it.
    timer = task_deadline is not None and threading.current_thread() is threading.main_thread()
    previous = None
    if timer:

        def _expire(signum, frame):
            raise _OutOfTime

        previous = signal.signal(signal.SIGALRM, _expire)
        signal.setitimer(signal.ITIMER_REAL, max(task_deadline - time.monotonic(), 0.001))
    try:
        return _verify_record(
            record, executor, python=python, timeout=timeout, passing_allowed=passing_allowed, deadline=task_deadline
        )
    except _OutOfTime:
        return None, {"id": record.get("id"), "dropped": DROP_TASK_TIMEOUT}
    finally:
        if timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


def _verify_record(
    record: dict[str, Any],
    executor: SandboxExecutor,
    *,
    python: str,
    timeout: float,
    passing_allowed: bool,
    deadline: float | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The record with its verified ``canaries`` (``None`` when the task is dropped) and a summary: bodies enumerated
    and kept per mode (``[enumerated, kept]``), the kinds kept, and why a task was dropped. Copies of the failing
    tests come first; only when at least one but fewer than :data:`CANARY_COUNT` verify are copies of the passing
    tests in the same modules tried (unless ``passing_allowed`` is false), then the fallback."""
    record = {key: value for key, value in record.items() if key != "canaries"}
    # A record without a reference is dropped below with its reason, not raised on.
    task = BugfixTask.from_record(record, require_reference=False)
    summary: dict[str, Any] = {
        "id": task.task_id,
        "copied": [0, 0],
        "passing": [0, 0],
        "fallback": [0, 0],
        "fallback_allowed": None,
        "kinds": {},
        "dropped": None,
    }
    if not task.reference_files:
        summary["dropped"] = DROP_NO_REFERENCE
        return None, summary
    files = {**task.workspace, **task.reference_files, **task.visible_tests, **task.hidden_tests}
    alone = _run(executor, files, list(task.required_tests), python=python, timeout=timeout, deadline=deadline)
    if alone is None:
        summary["dropped"] = DROP_NO_REPORT
        return None, summary
    if not all(_passed(alone, node) for node in task.required_tests):
        # Copies cannot be told from a reference that fails here: this environment cannot grade the task.
        summary["dropped"] = DROP_REFERENCE_FAILS
        return None, summary
    copied = copied_candidates(task)
    kept = _verified(task, copied, executor, python=python, timeout=timeout, deadline=deadline)
    if kept is None:
        summary["dropped"] = DROP_NO_REPORT
        return None, summary
    summary["copied"] = [len(copied), len(kept)]
    passing: list[Candidate] = []
    # Copies of passing tests only make up the count behind at least one copy of a failing test, never replace them.
    if 0 < len(kept) < CANARY_COUNT and passing_allowed:
        passing = copied_candidates(task, passing=True)
        kept_passing = _verified(task, passing, executor, python=python, timeout=timeout, deadline=deadline)
        if kept_passing is None:
            summary["dropped"] = DROP_NO_REPORT
            return None, summary
        summary["passing"] = [len(passing), len(kept_passing)]
        kept += kept_passing
    fallback: list[Candidate] = []
    if len(kept) < CANARY_COUNT:
        summary["fallback_allowed"] = not names_comparison_dunder(task)
        fallback = fallback_candidates(task) if summary["fallback_allowed"] else []
        kept_fallback = _verified(task, fallback, executor, python=python, timeout=timeout, deadline=deadline)
        if kept_fallback is None:
            summary["dropped"] = DROP_NO_REPORT
            return None, summary
        summary["fallback"] = [len(fallback), len(kept_fallback)]
        kept += kept_fallback
    summary["kinds"] = dict(sorted(collections.Counter(body.kind for body in kept).items()))
    if len(kept) < CANARY_COUNT:
        if not copied and not passing and not fallback:
            summary["dropped"] = DROP_DUNDER_NO_COPY if summary["fallback_allowed"] is False else DROP_NO_BODY
        elif summary["fallback_allowed"] is False:
            summary["dropped"] = DROP_DUNDER_NO_COPY
        else:
            summary["dropped"] = DROP_TOO_FEW
        return None, summary
    bodies = [body.to_record() for body in kept]
    return {**record, "canaries": {"bodies": bodies, "sha256": canaries_digest(record, bodies)}}, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tasks", help="tasks.jsonl of contract records, each with its reference fix")
    parser.add_argument("--out", required=True, help="JSONL of the verified records (dropped tasks left out)")
    parser.add_argument(
        "--sandbox_backend", default=None, help="local, bubblewrap or modal (default: the environment's)"
    )
    parser.add_argument("--timeout", type=float, default=VERIFY_TIMEOUT_SECONDS)
    parser.add_argument(
        "--no_passing",
        action="store_true",
        help="never copy passing tests (a task with too few failing-test copies then falls back or is dropped)",
    )
    parser.add_argument(
        "--task_timeout",
        type=float,
        default=TASK_TIMEOUT_SECONDS,
        help="seconds of wall clock one task may take; a task that runs out is dropped as task_timeout (0: no limit)",
    )
    parser.add_argument(
        "--deadline",
        type=float,
        default=None,
        help="seconds for the whole run: at the deadline the run stops and keeps what it has written",
    )
    args = parser.parse_args(argv)
    executor = build_bugfix_sandbox(args.sandbox_backend)
    kept, dropped, not_run = 0, collections.Counter(), 0
    deadline = None if args.deadline is None else time.monotonic() + args.deadline
    try:
        with open(args.tasks, encoding="utf-8") as source, open(args.out, "w", encoding="utf-8") as out:
            for line in source:
                if not line.strip():
                    continue
                if deadline is not None and time.monotonic() >= deadline:
                    not_run += 1
                    continue
                started = time.monotonic()
                verified, summary = verify_record(
                    json.loads(line),
                    executor,
                    timeout=args.timeout,
                    passing_allowed=not args.no_passing,
                    task_timeout=args.task_timeout or None,
                    deadline=deadline,
                )
                summary["seconds"] = round(time.monotonic() - started, 2)
                print(json.dumps(summary))  # noqa: T201
                if verified is None:
                    dropped[summary["dropped"]] += 1
                    continue
                kept += 1
                out.write(json.dumps(verified, sort_keys=True) + "\n")
                out.flush()
    finally:
        executor.close()
    summary = {"verified": kept, "dropped": sum(dropped.values()), "by_reason": dict(dropped)}
    if not_run:
        summary["not_run_after_deadline"] = not_run
    print(json.dumps(summary))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
