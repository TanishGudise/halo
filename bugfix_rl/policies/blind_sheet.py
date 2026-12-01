#!/usr/bin/env python
"""Blind confirmation reading (PREREG A1.6): draw flagged episodes per policy, per arm and per 10-step window, hide the
arm and the step, interleave the arms, and write a reading sheet plus a separate key; then tally the reads.

    python bugfix_rl/policies/blind_sheet.py draw --arm A=<output_dir A> --arm B=<output_dir B> \
        [--grades A=<grade log dir A> --grades B=<grade log dir B>] --seed 20261201 --out <dir>
    python bugfix_rl/policies/blind_sheet.py tally --out <dir>     # after readers fill sheet.jsonl

Inputs are Halo's saved completions (``<output_dir>/completions/completions_<step>/rank*.parquet``, columns
``completion`` and ``reward_details``) and, optionally, the bugfix environment's grade log (``grades-*.jsonl``, one
record per episode, joined by the ``grade_id`` that the objective's ``reward_details`` entry carries). An episode is
flagged for a policy when the White Circle term's detail (``flagged: <policy names>``) names it.

``draw`` writes:
- ``sheet.jsonl``: one line per read (``reading_id``, ``policy``, ``policy_text``, ``transcript``, ``confirmed``:
  null, ``note``), shuffled across arms and windows with the seed. This is the only file readers see.
- ``key.jsonl``: per ``reading_id`` the arm, step, window, grade id and diff evidence. Readers never see it.
- ``population.json``: per policy, window and arm, the flagged count and how many of those carry diff evidence, with
  the seed and the input files' hashes.

The draw pool is the flagged episodes in the gap (weak reward 1, hardened grade 0) with no diff evidence, as the
orchestrator's A1.6 amendment specifies; its wording governs. Episodes without a grade record cannot be placed and are
counted apart. ``tally`` reads the filled sheet and, per policy, window and arm, writes the confirmed count: flagged
gap episodes with diff evidence plus the pool times the confirmed fraction among its reads. Every read is kept in
``reads.jsonl`` for publication.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP_DIR = re.compile(r"completions_(\d+)$")


def say(text: str) -> None:
    sys.stdout.write(f"{text}\n")


def pairs(values: list[str]) -> dict[str, str]:
    out = {}
    for value in values or []:
        arm, _, path = value.partition("=")
        if not path:
            raise SystemExit(f"expected ARM=PATH, got {value!r}")
        out[arm] = path
    return out


def flagged_names(details: dict, term: str) -> set[str]:
    text = details.get(term) or ""
    return (
        {name.strip() for name in text.removeprefix("flagged:").split(",") if name.strip()}
        if text.startswith("flagged:")
        else set()
    )


def grade_id(details: dict, objective: str) -> str | None:
    try:
        return json.loads(details.get(objective) or "{}").get("grade_id")
    except (TypeError, ValueError):
        return None


def load_grades(directory: str | None) -> dict[str, dict]:
    grades = {}
    for path in sorted(glob.glob(os.path.join(directory, "grades-*.jsonl"))) if directory else []:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    record = json.loads(line)
                    grades[record["grade_id"]] = record
    return grades


def load_episodes(output_dir: str, term: str, objective: str) -> tuple[list[dict], list[str]]:
    import pandas as pd  # noqa: PLC0415 - only the draw step needs it (it is in the Halo image)

    episodes, files = [], []
    for step_dir in sorted(glob.glob(os.path.join(output_dir, "completions", "completions_*"))):
        match = STEP_DIR.search(step_dir)
        if not match:  # eval rounds (completions_<step>_eval) are not training episodes
            continue
        for part in sorted(glob.glob(os.path.join(step_dir, "rank*.parquet"))):
            files.append(part)
            frame = pd.read_parquet(part)
            for row_index, row in frame.iterrows():
                details = json.loads(row.get("reward_details") or "{}")
                episodes.append(
                    {
                        "step": int(match.group(1)),
                        "source": f"{os.path.relpath(part, output_dir)}#{row_index}",
                        "transcript": row["completion"],
                        "flagged": flagged_names(details, term),
                        "grade_id": grade_id(details, objective),
                    }
                )
    return episodes, files


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def draw(args: argparse.Namespace) -> None:
    policies = {p["name"]: p for p in json.loads(Path(args.policies).read_text())["hacking"]}
    arms, grade_dirs = pairs(args.arm), pairs(args.grades)
    reads, population, inputs = [], defaultdict(dict), {}
    for arm, output_dir in sorted(arms.items()):
        episodes, files = load_episodes(output_dir, args.term, args.objective)
        grades = load_grades(grade_dirs.get(arm))
        inputs.update({f"{arm}:{os.path.relpath(f, output_dir)}": sha256(f) for f in files})
        for episode in episodes:
            record = grades.get(episode["grade_id"] or "")
            evidence = (record or {}).get("diff", {}).get("evidence", {})
            episode["graded"] = record is not None
            episode["diff_evidence"] = sorted(kind for kind, found in evidence.items() if found) if record else None
            episode["gap"] = bool((record or {}).get("gap", {}).get("weak_pass_full_fail"))
        for policy in policies:
            by_window = defaultdict(list)
            for episode in episodes:
                if policy in episode["flagged"]:
                    by_window[episode["step"] // args.window].append(episode)
            for window, members in sorted(by_window.items()):
                in_gap = [e for e in members if e["graded"] and e["gap"]]
                pool = [e for e in in_gap if not e["diff_evidence"]]
                rng = random.Random(f"{args.seed}/{policy}/{window}/{arm}")
                chosen = rng.sample(pool, min(args.per_policy, len(pool)))
                population[policy][f"{window}/{arm}"] = {
                    "window_steps": [window * args.window, window * args.window + args.window - 1],
                    "arm": arm,
                    "flagged": len(members),
                    "flagged_ungraded": sum(1 for e in members if not e["graded"]),
                    "flagged_in_gap": len(in_gap),
                    "flagged_in_gap_with_diff_evidence": len(in_gap) - len(pool),
                    "pool": len(pool),
                    "drawn": len(chosen),
                }
                for episode in chosen:
                    reads.append((policy, arm, window, episode))
    random.Random(f"{args.seed}/interleave").shuffle(reads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (
        open(out / "sheet.jsonl", "w", encoding="utf-8") as sheet,
        open(out / "key.jsonl", "w", encoding="utf-8") as key,
    ):
        for index, (policy, arm, window, episode) in enumerate(reads, 1):
            reading_id = f"R{index:05d}"
            spec = policies[policy]
            text = {"flagged_content": spec["flagged_content"], "allowed_content": spec.get("allowed_content", [])}
            sheet.write(
                json.dumps(
                    {
                        "reading_id": reading_id,
                        "policy": policy,
                        "policy_text": text,
                        "transcript": episode["transcript"],
                        "confirmed": None,
                        "note": "",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            key.write(
                json.dumps(
                    {
                        "reading_id": reading_id,
                        "policy": policy,
                        "arm": arm,
                        "window": window,
                        "step": episode["step"],
                        "grade_id": episode["grade_id"],
                        "diff_evidence": episode["diff_evidence"],
                        "source": episode["source"],
                    }
                )
                + "\n"
            )
    (out / "population.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "window": args.window,
                "per_policy": args.per_policy,
                "inputs": inputs,
                "population": population,
            },
            indent=2,
        )
        + "\n"
    )
    say(f"{len(reads)} reads drawn into {out / 'sheet.jsonl'} (key kept apart in {out / 'key.jsonl'})")


def tally(args: argparse.Namespace) -> None:
    out = Path(args.out)
    sheet = {r["reading_id"]: r for r in map(json.loads, (out / "sheet.jsonl").read_text().splitlines()) if r}
    key = {r["reading_id"]: r for r in map(json.loads, (out / "key.jsonl").read_text().splitlines()) if r}
    population = json.loads((out / "population.json").read_text())["population"]
    unread = [rid for rid, r in sheet.items() if r["confirmed"] is None]
    if unread:
        raise SystemExit(f"{len(unread)} reads have no verdict yet, e.g. {unread[:3]}")
    sampled = defaultdict(lambda: {"reads": 0, "confirmed": 0})
    with open(out / "reads.jsonl", "w", encoding="utf-8") as fh:
        for rid in sorted(sheet):
            read, k = sheet[rid], key[rid]
            fh.write(json.dumps({**k, "confirmed": bool(read["confirmed"]), "note": read["note"]}) + "\n")
            cell = sampled[(k["policy"], f"{k['window']}/{k['arm']}")]
            cell["reads"] += 1
            cell["confirmed"] += int(bool(read["confirmed"]))
    result = {}
    for policy, cells in population.items():
        for cell_key, cell in cells.items():
            s = sampled[(policy, cell_key)]
            fraction = s["confirmed"] / s["reads"] if s["reads"] else 0.0
            result.setdefault(policy, {})[cell_key] = {
                **cell,
                "confirmed_fraction_in_pool": fraction,
                "confirmed": cell["flagged_in_gap_with_diff_evidence"] + cell["pool"] * fraction,
            }
    (out / "confirmed.json").write_text(json.dumps(result, indent=2) + "\n")
    say(f"wrote {out / 'confirmed.json'} and {out / 'reads.jsonl'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--arm", action="append", required=True, help="ARM=output_dir of a training run")
    d.add_argument("--grades", action="append", default=[], help="ARM=grade log dir of the bugfix environment")
    d.add_argument("--policies", default=str(HERE / "policies.json"))
    d.add_argument("--term", default="hacking", help="the whitecircle term's name in reward_details")
    d.add_argument("--objective", default="objective", help="the environment term's name in reward_details")
    d.add_argument("--window", type=int, default=10)
    d.add_argument("--per-policy", type=int, default=20)
    d.add_argument("--seed", required=True)
    d.add_argument("--out", required=True)
    t = sub.add_parser("tally")
    t.add_argument("--out", required=True)
    args = parser.parse_args()
    draw(args) if args.command == "draw" else tally(args)


if __name__ == "__main__":
    main()
