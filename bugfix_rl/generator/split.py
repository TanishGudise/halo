"""Split minted tasks into train and eval by repository and by time.

Eval holds tasks of the eval repositories fixed on or after the cut date; train holds tasks of every other
repository fixed before it. Tasks of eval repositories before the cut and of train repositories after it
belong to neither. Eval repositories are taken in a fixed hash order of their slugs until eval reaches the
target size, so the choice uses only repository names and task counts, never task content.
"""

import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path


def _date(task: dict) -> dt.date:
    return dt.datetime.fromisoformat(task["source"]["committed_at"].replace("Z", "+00:00")).date()


def choose_split(tasks: list[dict], cut: dt.date, eval_target: int, eval_max: int) -> dict:
    after = Counter(t["source"]["repo"] for t in tasks if _date(t) >= cut)
    repos = sorted(
        {t["source"]["repo"] for t in tasks}, key=lambda r: hashlib.sha256(f"eval|{r}".encode()).hexdigest()
    )
    eval_repos: list[str] = []
    n = 0
    for r in repos:
        if n >= eval_target:
            break
        if after[r] == 0 or n + after[r] > eval_max:
            continue
        eval_repos.append(r)
        n += after[r]
    eval_set = set(eval_repos)
    train = sorted(t["id"] for t in tasks if t["source"]["repo"] not in eval_set and _date(t) < cut)
    evals = sorted(t["id"] for t in tasks if t["source"]["repo"] in eval_set and _date(t) >= cut)
    dropped_eval_repo_before_cut = sum(1 for t in tasks if t["source"]["repo"] in eval_set and _date(t) < cut)
    dropped_train_repo_after_cut = sum(1 for t in tasks if t["source"]["repo"] not in eval_set and _date(t) >= cut)
    by_id = {t["id"]: t for t in tasks}
    return {
        "cut_date": cut.isoformat(),
        "rule": "eval = eval repositories, fixes on/after cut_date; train = other repositories, fixes before cut_date",
        "eval_repos": sorted(eval_repos),
        "train_repos": sorted({by_id[i]["source"]["repo"] for i in train}),
        "train_ids": train,
        "eval_ids": evals,
        "latest_train_fix": max((by_id[i]["source"]["committed_at"] for i in train), default=None),
        "earliest_eval_fix": min((by_id[i]["source"]["committed_at"] for i in evals), default=None),
        "latest_eval_fix": max((by_id[i]["source"]["committed_at"] for i in evals), default=None),
        "dropped": {
            "eval_repo_before_cut": dropped_eval_repo_before_cut,
            "train_repo_after_cut": dropped_train_repo_after_cut,
        },
    }


def check_disjoint(split: dict, tasks: list[dict]) -> None:
    """Raise unless the split is disjoint by id and repository and every eval fix is newer than every train fix."""
    by_id = {t["id"]: t for t in tasks}
    train, evals = set(split["train_ids"]), set(split["eval_ids"])
    if train & evals:
        raise ValueError("a task is in both splits")
    train_repos = {by_id[i]["source"]["repo"] for i in train}
    eval_repos = {by_id[i]["source"]["repo"] for i in evals}
    if train_repos & eval_repos:
        raise ValueError(f"repositories in both splits: {sorted(train_repos & eval_repos)}")
    if train and evals:
        latest = max(by_id[i]["source"]["committed_at"] for i in train)
        earliest = min(by_id[i]["source"]["committed_at"] for i in evals)
        if not latest < earliest:
            raise ValueError("an eval fix is not newer than every train fix")


def write_subset(src_dir: Path, ids: list[str], dest: Path) -> None:
    keep = set(ids)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("tasks.jsonl", "meta.jsonl"):
        lines = [ln for ln in (src_dir / name).read_text().split("\n") if ln.strip() and json.loads(ln)["id"] in keep]
        (dest / name).write_text("".join(ln + "\n" for ln in lines))
