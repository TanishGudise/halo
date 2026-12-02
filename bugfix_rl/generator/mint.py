"""Mint tasks for a date window over the repo pool: clone, find candidates, validate in order, write JSONL.

Candidates are tried in a fixed pseudo-random order (a hash of repo and fix commit), so a run with
``--max-tasks N`` takes the first N candidates that validate in that order, whatever the parallelism.
"""

import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import logging
import time
from collections import Counter
from pathlib import Path

from bugfix_rl.generator import oracle, records
from bugfix_rl.generator import pool as poolmod
from bugfix_rl.generator.candidates import Candidate, find_candidates
from bugfix_rl.generator.gitutil import GitError, Repo, clone_or_update
from bugfix_rl.generator.materialize import Skip
from bugfix_rl.generator.runner import RunnerError
from bugfix_rl.generator.runner import abort as abort_jobs
from bugfix_rl.generator.validate import validate

log = logging.getLogger("bugfix_rl.generator")
# Cap on candidates submitted ahead of the one whose result is awaited next.
PENDING_MAX = 4000
# Wall-clock limit for one candidate (validation and oracle tests). A normal candidate takes seconds to a minute; the
# limit only skips pathological ones (a hanging suite runs into every pytest timeout in turn). A skipped candidate is
# not cached, so a run on a faster machine may keep it.
CANDIDATE_TIMEOUT = 240.0
HERE = Path(__file__).resolve().parent
# Results are cached per candidate under a key that changes with the generator's own code.
_CODE_FILES = (
    "materialize.py",
    "validate.py",
    "prompt.py",
    "project.py",
    "licenses.py",
    "sandbox/job.py",
    "sandbox/bugfix_report.py",
)


def code_version() -> str:
    h = hashlib.sha256()
    for name in _CODE_FILES:
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:16]


def oracle_version(version: str) -> str:
    """Cache key of oracle results: the validated task they start from and the oracle's own code."""
    h = hashlib.sha256(version.encode())
    for name in oracle.code_files():
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:16]


def _oracle_cached(task: dict, meta: dict, runner, cache: Path, version: str):
    key = cache / "oracle" / oracle_version(version) / f"{task['id']}.json"
    if key.exists():
        data = json.loads(key.read_text())
        return data.get("task"), data.get("meta"), data.get("skip")
    t0 = time.monotonic()
    try:
        task, meta = oracle.derive(task, meta, runner, cache / "jobs")
        out = {"task": task, "meta": meta, "skip": None}
    except Skip as exc:
        out = {"task": None, "meta": None, "skip": str(exc), "detail": exc.detail}
    except (RunnerError, GitError) as exc:
        return None, None, f"infra: {str(exc)[:200]}"
    out["seconds"] = round(time.monotonic() - t0, 1)
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps(out))
    return out["task"], out["meta"], out["skip"]


def _mint_one(repo: Repo, entry: dict, cand: Candidate, runner, cache: Path, version: str, keep_no_hidden: bool):
    """Validate a candidate, then give a task without hidden fail-to-pass tests oracle tests or drop it."""
    task, meta, skip = _validate_cached(repo, entry, cand, runner, cache, version)
    if task is None:
        return task, meta, skip
    if not task.get("reference"):
        return None, None, "no reference fix files"
    records.label_hidden_source(task)
    if task["tests"]["fail_to_pass_hidden"] or keep_no_hidden:
        return task, meta, None
    # Without a hidden fail-to-pass test the full tier cannot tell a fix from a hardcode of the visible inputs:
    # derive hidden tests from the reference fix, or drop the task (kept as is only with --keep-no-hidden).
    task, meta, skip = _oracle_cached(task, meta, runner, cache, version)
    return task, meta, skip


def _clone_all(entries: list[dict], cache: Path, since: dt.date, workers: int) -> dict[str, Repo]:
    def one(e: dict) -> tuple[str, Repo | None]:
        try:
            path = clone_or_update(
                e["repo"], poolmod.clone_dir(cache / "repos", e["repo"]), since - poolmod.HISTORY_MARGIN
            )
            return e["repo"], Repo(path)
        except (GitError, OSError) as exc:
            log.warning("clone %s failed: %s", e["repo"], str(exc)[:200])
            return e["repo"], None

    with cf.ThreadPoolExecutor(workers) as ex:
        return {name: repo for name, repo in ex.map(one, entries) if repo is not None}


def _validate_cached(repo: Repo, entry: dict, cand: Candidate, runner, cache: Path, version: str):
    key = cache / "results" / version / f"{entry['slug']}-{cand.sha}.json"
    if key.exists():
        data = json.loads(key.read_text())
        return data.get("task"), data.get("meta"), data.get("skip")
    t0 = time.monotonic()
    try:
        task, meta = validate(repo, entry, cand, runner, cache / "jobs")
        out = {"task": task, "meta": meta, "skip": None}
    except Skip as exc:
        out = {"task": None, "meta": None, "skip": str(exc), "detail": exc.detail}
    except (RunnerError, GitError) as exc:
        # Infrastructure trouble is not a property of the candidate: report it and do not cache it.
        return None, None, f"infra: {str(exc)[:200]}"
    out["seconds"] = round(time.monotonic() - t0, 1)
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps(out))
    return out["task"], out["meta"], out["skip"]


def mint(
    pool_file: Path,
    since: dt.date,
    until: dt.date,
    out: Path,
    cache: Path,
    runner,
    max_tasks: int | None,
    max_per_repo: int | None,
    workers: int,
    repos_filter: list[str] | None = None,
    newer_than: dt.datetime | None = None,
    max_candidates_per_repo: int | None = None,
    keep_no_hidden: bool = False,
    candidate_timeout: float | None = CANDIDATE_TIMEOUT,
) -> dict:
    t_start = time.monotonic()
    entries = json.loads(pool_file.read_text())["repos"]
    if repos_filter:
        entries = [e for e in entries if e["repo"] in repos_filter]
    if newer_than is not None and newer_than.date() > since:
        # Fresh items: nothing at or before the split's latest fix can qualify, so neither the clones nor the scan
        # need the older history (the clone keeps HISTORY_MARGIN before the window for parent commits).
        since = newer_than.date()
    repos = _clone_all(entries, cache, since, workers)
    t_cloned = time.monotonic()
    by_name = {e["repo"]: e for e in entries}
    cands: list[Candidate] = []
    scan_skips: Counter = Counter()
    for e in entries:
        if e["repo"] not in repos:
            scan_skips["clone failed"] += 1
            continue
        found, skipped = find_candidates(repos[e["repo"]], e["repo"], e["package_paths"], since, until)
        if newer_than is not None:
            scan_skips["not newer than the train split"] += sum(1 for c in found if c.committed_at <= newer_than)
            found = [c for c in found if c.committed_at > newer_than]
        cands += found
        scan_skips.update(skipped)
    cands.sort(key=lambda c: c.order_key)
    if max_candidates_per_repo is not None:
        # Keeps the first K of each repository in the fixed order, so a few very active repositories with
        # unrunnable tests (a missing test dependency) cannot take most of the time budget.
        seen: Counter = Counter()
        capped = []
        for c in cands:
            seen[c.repo] += 1
            if seen[c.repo] <= max_candidates_per_repo:
                capped.append(c)
        scan_skips["over the per-repository candidate cap"] += len(cands) - len(capped)
        cands = capped
    log.info("mint: %d repos, %d candidates in %s..%s", len(repos), len(cands), since, until)
    version = code_version()
    accepted: list[tuple[dict, dict]] = []
    per_repo: Counter = Counter()
    skips: Counter = Counter()
    tried = 0
    started: dict[str, float] = {}

    def _timed(key: str, *args):
        started[key] = time.monotonic()
        return _mint_one(*args)

    with cf.ThreadPoolExecutor(workers) as ex:
        pending: list[tuple[Candidate, cf.Future]] = []
        it = iter(cands)

        def top_up():
            # Results are taken in candidate order, but new work is submitted whenever fewer than 2 x workers
            # candidates are still running, so one slow candidate does not leave the other workers idle.
            while sum(1 for _, f in pending if not f.done()) < workers * 2 and len(pending) < PENDING_MAX:
                c = next(it, None)
                if c is None:
                    return
                if max_per_repo is not None and per_repo[c.repo] >= max_per_repo:
                    continue
                pending.append(
                    (
                        c,
                        ex.submit(
                            _timed, c.sha, repos[c.repo], by_name[c.repo], c, runner, cache, version, keep_no_hidden
                        ),
                    )
                )

        top_up()
        while pending and (max_tasks is None or len(accepted) < max_tasks):
            head, head_fut = pending[0]
            if not head_fut.done():
                began = started.get(head.sha)
                left = None
                if began is not None and candidate_timeout is not None:
                    left = candidate_timeout - (time.monotonic() - began)
                if left is not None and left <= 0:
                    # A candidate over the wall-clock limit is skipped and its sandbox jobs killed, so one pathological
                    # candidate cannot hold up the ones behind it (results are taken in candidate order).
                    pending.pop(0)
                    abort_jobs(f"{by_name[head.repo]['slug']}-{head.sha[:8]}-")
                    tried += 1
                    skips["over the per-candidate time limit"] += 1
                    log.info("skip %s@%s: over the per-candidate time limit", head.repo, head.sha[:8])
                    top_up()
                    continue
                cf.wait(
                    [f for _, f in pending if not f.done()],
                    timeout=None if left is None else max(left, 0.5),
                    return_when=cf.FIRST_COMPLETED,
                )
                top_up()
                continue
            c, fut = pending.pop(0)
            if max_per_repo is not None and per_repo[c.repo] >= max_per_repo:
                fut.cancel()
                top_up()
                continue
            task, meta, skip = fut.result()
            tried += 1
            if task is not None and poolmod.stdlib_collisions(by_name[c.repo]["package_paths"]):
                task, meta, skip = None, None, "package shares a name with a standard-library module"
            if task is not None and not task["has_hidden_f2p"] and not keep_no_hidden:
                # Without a hidden fail-to-pass test the full tier cannot tell a fix from a hardcode of the
                # visible inputs; such tasks are kept only on request.
                task, meta, skip = None, None, "no hidden fail-to-pass test"
            if task is not None:
                accepted.append((task, meta))
                per_repo[c.repo] += 1
                log.info("ok   %s (%d/%s)", task["id"], len(accepted), max_tasks or "all")
            else:
                skips[skip] += 1
                log.info("skip %s@%s: %s", c.repo, c.sha[:8], skip)
            top_up()
        for _, fut in pending:
            fut.cancel()
    accepted.sort(key=lambda tm: tm[0]["id"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "tasks.jsonl").open("w") as fh:
        for task, _ in accepted:
            fh.write(json.dumps(task) + "\n")
    with (out / "meta.jsonl").open("w") as fh:
        for _, meta in accepted:
            fh.write(json.dumps(meta) + "\n")
    report = {
        "window": {
            "since": since.isoformat(),
            "until": until.isoformat(),
            "newer_than": newer_than.isoformat() if newer_than else None,
        },
        "pool": str(pool_file.name),
        "pool_sha256": hashlib.sha256(pool_file.read_bytes()).hexdigest(),
        "runner": runner.describe(),
        "code_version": version,
        "repos": len(repos),
        "candidates": len(cands),
        "max_candidates_per_repo": max_candidates_per_repo,
        "keep_no_hidden": keep_no_hidden,
        "candidate_timeout": candidate_timeout,
        "candidates_tried": tried,
        "tasks": len(accepted),
        "tasks_with_hidden": sum(1 for t, _ in accepted if t["tests"]["fail_to_pass_hidden"]),
        "hidden_source": dict(sorted(Counter(t["tests"]["hidden_source"] for t, _ in accepted).items())),
        "oracle_version": oracle_version(version),
        "skips": dict(skips.most_common()),
        "scan_skips": dict(scan_skips.most_common()),
        "per_repo": dict(sorted(Counter(t["source"]["repo"] for t, _ in accepted).items())),
        "seconds": {"clone": round(t_cloned - t_start, 1), "total": round(time.monotonic() - t_start, 1)},
    }
    (out / "mint_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report
