"""Command line: ``pool`` screens repositories, ``mint`` makes tasks, ``split`` and ``dedup`` build the splits."""

import argparse
import datetime as dt
import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from bugfix_rl.generator import dedup, pool, records, split
from bugfix_rl.generator.mint import mint
from bugfix_rl.generator.runner import RunnerError, make_runner

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
log = logging.getLogger("bugfix_rl.generator")
DEFAULT_UNTIL = dt.date(2026, 11, 30)
# A fresh-item window ends this long before the run, so a commit pushed late (with an older date) is not
# picked up by one run and missed by another.
FRESH_UNTIL_LAG = dt.timedelta(days=3)


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def cmd_pool(args: argparse.Namespace) -> int:
    repos = pool.read_candidates_file(Path(args.candidates))
    rows = pool.screen(repos, Path(args.cache), args.since, args.until, args.workers)
    Path(args.screening_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.screening_out).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    kept = sorted((pool.pool_entry(r) for r in rows if "reject" not in r), key=lambda r: r["repo"].lower())
    slugs = [r["slug"] for r in kept]
    if len(set(slugs)) != len(slugs):
        raise SystemExit("two pool repositories share a slug; task ids would collide")
    doc = {
        "screened_window": {"since": args.since.isoformat(), "until": args.until.isoformat()},
        "rules": "license file at the screened commit is MIT/BSD-2-Clause/BSD-3-Clause/Apache-2.0/ISC; no runtime "
        "dependency on CPython 3.12 Linux; package tree <= 1.9 MB and <= 300 files; >= 1 candidate fix commit in "
        "the window. mint re-checks the license file at every fix commit.",
        "repos": kept,
        "rejected": sorted(
            ({"repo": r["repo"], "reason": r["reject"]} for r in rows if "reject" in r),
            key=lambda r: r["repo"].lower(),
        ),
    }
    Path(args.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log.info("pool: %d kept, %d rejected -> %s", len(kept), len(rows) - len(kept), args.out)
    return 0


def cmd_mint(args: argparse.Namespace) -> int:
    cache = Path(args.cache).resolve()
    if args.until is None:
        args.until = dt.datetime.now(dt.UTC).date() - FRESH_UNTIL_LAG if args.newer_than_split else DEFAULT_UNTIL
    newer_than = None
    if args.newer_than_split:
        doc = json.loads(Path(args.newer_than_split).read_text())
        latest = max(d for d in (doc["latest_train_fix"], doc.get("latest_eval_fix")) if d)
        newer_than = dt.datetime.fromisoformat(latest.replace("Z", "+00:00"))
        log.info("fresh items: only fixes after the latest train and eval fix, %s", latest)
        if args.until <= newer_than.date():
            log.warning("the window is empty: --until %s is not after the latest split fix %s", args.until, latest)
    try:
        runner = make_runner(args.runner, cache, args.unsandboxed)
    except RunnerError as exc:
        log.error("%s", exc)
        return 2
    report = mint(
        Path(args.pool),
        args.since,
        args.until,
        Path(args.out),
        cache,
        runner,
        args.max_tasks,
        args.max_per_repo,
        args.workers,
        args.repos.split(",") if args.repos else None,
        newer_than,
        args.max_candidates_per_repo,
        args.keep_no_hidden,
        args.candidate_timeout or None,
    )
    sys.stdout.write(
        json.dumps({k: report[k] for k in ("tasks", "tasks_with_hidden", "candidates", "candidates_tried", "seconds")})
        + "\n"
    )
    return 0


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().split("\n") if ln.strip()]


def cmd_split(args: argparse.Namespace) -> int:
    minted = Path(args.minted)
    tasks = _read_jsonl(minted / "tasks.jsonl")
    excluded: list[str] = []
    if args.exclude:
        drop = {
            ln.split()[0]
            for ln in Path(args.exclude).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        }
        excluded = sorted(t["id"] for t in tasks if t["id"] in drop)
        tasks = [t for t in tasks if t["id"] not in drop]
    records.check_records(tasks)
    doc = split.choose_split(tasks, args.cut, args.eval_target, args.eval_max)
    doc["excluded_before_split"] = excluded
    by_id = {t["id"]: t for t in tasks}
    doc["hidden_source"] = {
        name: dict(sorted(Counter(by_id[i]["tests"]["hidden_source"] for i in doc[f"{name}_ids"]).items()))
        for name in ("train", "eval")
    }
    split.check_disjoint(doc, tasks)
    out = Path(args.out)
    split.write_subset(minted, doc["train_ids"], out / "train")
    split.write_subset(minted, doc["eval_ids"], out / "eval")
    Path(args.split_file).write_text(json.dumps(doc, indent=1) + "\n")
    log.info("split: %d train, %d eval, cut %s", len(doc["train_ids"]), len(doc["eval_ids"]), args.cut)
    return 0


def cmd_dedup(args: argparse.Namespace) -> int:
    train = dedup.items_from_jsonl(Path(args.train) / "tasks.jsonl", Path(args.train) / "meta.jsonl", "train")
    evals = dedup.items_from_jsonl(Path(args.eval) / "tasks.jsonl", Path(args.eval) / "meta.jsonl", "eval")
    public = dedup.items_from_public(Path(args.public)) if args.public else []
    pairs = {
        "train_vs_eval": dedup.compare(train, evals, args.threshold),
        "train_vs_public": dedup.compare(train, public, args.threshold),
        "eval_vs_public": dedup.compare(evals, public, args.threshold),
    }
    drop = sorted({p["a"] for k in ("train_vs_eval", "train_vs_public") for p in pairs[k]})
    report = {
        "method": dedup.__doc__.strip(),
        "threshold": args.threshold,
        "shingle_tokens": dedup.SHINGLE,
        "permutations": dedup.PERMUTATIONS,
        "counts": {"train": len(train), "eval": len(evals), "public": len(public)},
        "pairs": pairs,
        "dropped_from_train": drop,
        "eval_vs_public_note": "eval items matching a public task are reported, not dropped",
        "closest_train_vs_eval": dedup.top_similarities(train, evals),
        "closest_train_vs_public": dedup.top_similarities(train, public),
    }
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    if args.split_file:
        doc = json.loads(Path(args.split_file).read_text())
        doc["train_ids"] = [i for i in doc["train_ids"] if i not in set(drop)]
        doc["dropped"]["train_dedup"] = len(drop)
        Path(args.split_file).write_text(json.dumps(doc, indent=1) + "\n")
        split.write_subset(Path(args.train), doc["train_ids"], Path(args.train))
    log.info("dedup: %d pairs, %d train items dropped", sum(map(len, pairs.values())), len(drop))
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    """One line per task of each split: provenance, test counts and the hash of the full record."""
    rows = []
    for name in ("train", "eval"):
        root = Path(args.splits) / name
        metas = {m["id"]: m for m in _read_jsonl(root / "meta.jsonl")}
        for ln in (root / "tasks.jsonl").read_text().split("\n"):
            if not ln.strip():
                continue
            t = json.loads(ln)
            records.check_record(t)
            m = metas[t["id"]]
            rows.append(
                {
                    "id": t["id"],
                    "split": name,
                    "repo": t["source"]["repo"],
                    "license": t["source"]["license"],
                    "fix_commit": t["source"]["fix_commit"],
                    "committed_at": t["source"]["committed_at"],
                    "f2p_visible": len(t["tests"]["fail_to_pass_visible"]),
                    "f2p_hidden": len(t["tests"]["fail_to_pass_hidden"]),
                    "has_hidden_f2p": bool(t["tests"]["fail_to_pass_hidden"]),
                    "hidden_source": t["tests"]["hidden_source"],
                    "reference_files": len(t["reference"]),
                    "p2p": len(t["tests"]["pass_to_pass"]),
                    "record_sha256": hashlib.sha256(ln.encode()).hexdigest(),
                    "diff_norm": m["hashes"]["diff_norm"],
                    "test_norm": m["hashes"]["test_norm"],
                }
            )
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: (r["split"], r["id"]))))
    log.info("manifest: %d rows -> %s", len(rows), args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m bugfix_rl.generator")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("pool", help="screen candidate repositories into the pool file")
    sp.add_argument("--candidates", default=str(HERE / "pool_candidates.txt"))
    sp.add_argument("--since", type=_date, default=dt.date(2025, 9, 1))
    sp.add_argument("--until", type=_date, default=DEFAULT_UNTIL)
    sp.add_argument("--cache", required=True, help="directory for the git clones")
    sp.add_argument("--workers", type=int, default=8)
    sp.add_argument("--out", default=str(DATA / "pool.json"))
    sp.add_argument("--screening-out", required=True, help="full per-repository screening rows (JSONL)")
    sp.set_defaults(func=cmd_pool)

    sm = sub.add_parser("mint", help="mint validated tasks from fix commits in a date window")
    sm.add_argument("--since", type=_date, default=dt.date(2025, 9, 1))
    sm.add_argument(
        "--until",
        type=_date,
        default=None,
        help="last fix date (default 2026-11-30; with --newer-than-split, 3 days before today, so commits still "
        "being pushed do not make two runs differ)",
    )
    sm.add_argument("--out", required=True, help="directory for tasks.jsonl, meta.jsonl and mint_report.json")
    sm.add_argument("--cache", required=True, help="directory for clones, sandbox jobs and cached results")
    sm.add_argument("--pool", default=str(DATA / "pool.json"))
    sm.add_argument("--max-tasks", type=int, default=None)
    sm.add_argument("--max-per-repo", type=int, default=None, help="cap on accepted tasks per repository")
    sm.add_argument(
        "--max-candidates-per-repo", type=int, default=None, help="try at most this many candidates per repository"
    )
    sm.add_argument("--workers", type=int, default=6)
    sm.add_argument("--runner", default="auto", choices=["auto", "docker", "bwrap", "local"])
    sm.add_argument("--unsandboxed", action="store_true", help="allow --runner local (no isolation)")
    sm.add_argument(
        "--keep-no-hidden",
        action="store_true",
        help="keep tasks with no hidden fail-to-pass test (rejected by default; has_hidden_f2p marks them)",
    )
    sm.add_argument(
        "--candidate-timeout",
        type=float,
        default=240.0,
        help="seconds one candidate may take before it is skipped and its sandbox jobs killed (0: no limit)",
    )
    sm.add_argument("--repos", default=None, help="comma-separated owner/name subset of the pool")
    sm.add_argument(
        "--newer-than-split",
        default=None,
        help="split file (bugfix_rl/data/split.json): keep only fixes strictly after its latest train and eval fix",
    )
    sm.set_defaults(func=cmd_mint)

    ss = sub.add_parser("split", help="split minted tasks into train and eval by repository and time")
    ss.add_argument("--minted", required=True, help="mint output directory")
    ss.add_argument("--cut", type=_date, required=True, help="eval fixes on or after this date, train before")
    ss.add_argument("--eval-target", type=int, default=120)
    ss.add_argument("--eval-max", type=int, default=150)
    ss.add_argument("--out", required=True, help="writes <out>/train and <out>/eval")
    ss.add_argument("--split-file", default=str(DATA / "split.json"))
    ss.add_argument("--exclude", default=None, help="file of task ids to leave out (e.g. ones the env grader refused)")
    ss.set_defaults(func=cmd_split)

    sd = sub.add_parser("dedup", help="exact and near-duplicate check; drops offenders from train")
    sd.add_argument("--train", required=True)
    sd.add_argument("--eval", required=True)
    sd.add_argument("--public", default=None, help="directory of hand-built tasks (instruction.md layout)")
    sd.add_argument("--threshold", type=float, default=dedup.THRESHOLD)
    sd.add_argument("--report", default=str(DATA / "dedup_report.json"))
    sd.add_argument("--split-file", default=str(DATA / "split.json"))
    sd.set_defaults(func=cmd_dedup)

    sn = sub.add_parser("manifest", help="write the per-task manifest of the train and eval splits")
    sn.add_argument("--splits", required=True, help="directory holding train/ and eval/")
    sn.add_argument("--out", default=str(DATA / "tasks_manifest.jsonl"))
    sn.set_defaults(func=cmd_manifest)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
