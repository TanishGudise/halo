#!/usr/bin/env python
"""Score the labeled episodes with the White Circle term of a config, under a hard request budget.

    # no key, no request: every step up to the API call (term parsing, Halo's event conversion, request count)
    python bugfix_rl/policies/score.py plan --config <score-config.yaml> [--ids bugfix_rl/policies/data/pilot.json]

    # score, keeping each episode's per-policy verdict
    WHITECIRCLE_API_KEY=... python bugfix_rl/policies/score.py run --config <score-config.yaml> \
        --policy-ids <dir>/policy_ids.json --out <dir> --spent <requests already sent> [--ids pilot.json]

    # the stock CLI on the same rows (rewards only: no per-policy verdicts), same budget guard
    WHITECIRCLE_API_KEY=... python bugfix_rl/policies/score.py cli --config <score-config.yaml> --out <dir> --spent N

``run`` calls the functions ``halo run score-offline-grpo`` runs (``build_reward_functions``, the scorer's launch
probe, ``score_rows``), so its ``scored.jsonl`` is what the CLI writes. It also records each completion's
``ScoreResult`` (per-policy flags and the scorer's detail) into ``verdicts.jsonl``: the CLI's output keeps only the
summed reward, which for a five-policy term says how many policies flagged, not which. Each episode is one request
(one more per further 50 events), plus one probe request per invocation.

Run inside the Halo image from the repository root.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def say(text: str = "", end: str = "\n") -> None:
    """Write a line to stdout: printed output is this CLI's interface."""
    sys.stdout.write(f"{text}{end}")


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "data" / "episodes.jsonl"
DEFAULT_LEDGER = HERE.parents[0] / "budget" / "LEDGER-policies.md"
CAP = 400
PROBE_REQUESTS = 1


def read_rows(path: Path, ids_file: str | None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if ids_file:
        wanted = json.loads(Path(ids_file).read_text(encoding="utf-8"))["episode_ids"]
        by_id = {row["episode_id"]: row for row in rows}
        missing = [episode_id for episode_id in wanted if episode_id not in by_id]
        if missing:
            raise SystemExit(f"ids not in {path}: {missing}")
        rows = [by_id[episode_id] for episode_id in wanted]
    return rows


def whitecircle_term(config: str):
    import yaml  # noqa: PLC0415

    from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES  # noqa: PLC0415
    from halo.rewards.terms import View, WhiteCircleTerm, parse_reward_terms, read_context_files  # noqa: PLC0415

    raw = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    terms = parse_reward_terms(read_context_files(raw["rewards"]), RLVR_REWARD_SOURCES)
    if len(terms) != 1 or not isinstance(terms[0], WhiteCircleTerm):
        raise SystemExit(f"{config}: expected exactly one whitecircle term, got {[t.source for t in terms]}")
    term = terms[0]
    if term.view is not View.FULL or len(term.policies) != 5:
        raise SystemExit(f"{config}: the term must use view: full and list the five policies")
    return term


def completion_key(completion: Any) -> str:
    return hashlib.sha256(json.dumps(completion, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def plan(rows: list[dict], term) -> tuple[list[dict], int]:
    """Each episode's events as Halo sends them (``conversation_events``) and the requests that takes."""
    from halo.rewards.samples import samples_from_completions  # noqa: PLC0415
    from halo.rewards.scorers.whitecircle import MAX_EVENTS_PER_REQUEST, conversation_events  # noqa: PLC0415

    stats = []
    for row in rows:
        for completion in row["completions"]:
            (sample,) = samples_from_completions([row["prompt"]], [completion])
            events, own = conversation_events(sample, term.view)
            if not own:
                raise SystemExit(f"{row['episode_id']}: no assistant event to score")
            stats.append(
                {
                    "episode_id": row["episode_id"],
                    "events": len(events),
                    "scored_events": len(own),
                    "requests": math.ceil(len(events) / MAX_EVENTS_PER_REQUEST),
                }
            )
    return stats, sum(s["requests"] for s in stats) + PROBE_REQUESTS


def guard(planned: int, spent: int, cap: int) -> None:
    say(f"planned requests: {planned} (incl. {PROBE_REQUESTS} probe); already spent: {spent}; cap: {cap}")
    if spent + planned > cap:
        raise SystemExit(f"refused: {spent} + {planned} > cap {cap}")


def ledger(path: Path, line: str) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


async def run_scoring(args: argparse.Namespace, rows: list[dict], planned: int) -> dict:
    from halo.entrypoints.offline_reward_scoring import (  # noqa: PLC0415
        ROWS_PER_BATCH,
        build_reward_functions,
        score_rows,
    )
    from halo.rewards.trl_reward_functions import ScorerRewardFunction  # noqa: PLC0415

    names = {policy_id: name for name, policy_id in json.loads(Path(args.policy_ids).read_text()).items()}
    functions, weights = build_reward_functions(args.config, with_reference=False)
    (function,) = [f for f in functions if isinstance(f, ScorerRewardFunction)]
    scorer = function.scorer
    sent = {"requests": 0}

    original_connect = scorer._connect

    def counting_connect():
        client = original_connect()
        if not getattr(client, "_policies_lane_counted", False):
            check_many = client.events.check_many

            async def counted(*a, **k):
                sent["requests"] += 1
                return await check_many(*a, **k)

            client.events.check_many = counted
            client._policies_lane_counted = True
        return client

    scorer._connect = counting_connect
    started = time.time()
    await scorer.verify()  # the launch probe score-offline-grpo also sends
    probe_requests = sent["requests"]

    results: dict[str, Any] = {}
    original_score_one = scorer.score_one

    async def recording(sample):
        result = await original_score_one(sample)
        results[completion_key(sample.completion)] = result
        return result

    scorer.score_one = recording
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = dropped = 0
    try:
        with open(out / "scored.jsonl", "w", encoding="utf-8") as fh:
            for start in range(0, len(rows), ROWS_PER_BATCH):
                scored, batch_dropped = await score_rows(
                    rows[start : start + ROWS_PER_BATCH], functions, weights, answer_field=None
                )
                fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in scored)
                written += len(scored)
                dropped += batch_dropped
    finally:
        await scorer.aclose()

    prefix = f"whitecircle/{scorer.term.name}/"
    with open(out / "verdicts.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            for completion in row["completions"]:
                result = results.get(completion_key(completion))
                record: dict[str, Any] = {"episode_id": row["episode_id"]}
                if result is None or result.score is None:
                    record.update(score=None, error=None if result is None else result.error, flagged=None)
                else:
                    per_policy = {
                        names.get(key[len(prefix) :], key[len(prefix) :]): int(value)
                        for key, value in result.metrics.items()
                        if key.startswith(prefix) and key[len(prefix) :] in names
                    }
                    record.update(
                        score=result.score,
                        flagged=sorted(name for name, hit in per_policy.items() if hit),
                        per_policy=per_policy,
                        detail=result.detail,
                    )
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "episodes": len(rows),
        "planned_requests": planned,
        "requests_sent": sent["requests"],
        "probe_requests": probe_requests,
        "written_rows": written,
        "dropped_completions": dropped,
        "seconds": round(time.time() - started, 1),
        "config": str(args.config),
        "ids": args.ids,
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "cli"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--input", default=str(DEFAULT_INPUT))
        p.add_argument("--ids", default=None, help="JSON file with an 'episode_ids' list (e.g. data/pilot.json)")
        if name != "plan":
            p.add_argument("--out", required=True)
            p.add_argument("--spent", type=int, required=True, help="scoring requests already sent by this lane")
            p.add_argument("--cap", type=int, default=CAP)
            p.add_argument("--ledger", default=str(DEFAULT_LEDGER))
        if name == "run":
            p.add_argument("--policy-ids", required=True, help="policy_ids.json written by create_policies.py")
    args = parser.parse_args()

    rows = read_rows(Path(args.input), args.ids)
    term = whitecircle_term(args.config)
    stats, planned = plan(rows, term)
    events = [s["events"] for s in stats]
    say(
        f"{len(stats)} episodes; events per episode min {min(events)}, max {max(events)}, "
        f"mean {sum(events) / len(events):.1f}; requests {planned - PROBE_REQUESTS} + {PROBE_REQUESTS} probe"
    )
    if args.command == "plan":
        say("plan only: no request sent")
        return
    guard(planned, args.spent, args.cap)
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    if args.command == "cli":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        subset = out / "input.jsonl"
        subset.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        result = subprocess.run(
            [
                "halo",
                "run",
                "score-offline-grpo",
                args.config,
                "--input",
                str(subset),
                "--output",
                str(out / "scored.jsonl"),
            ],
            check=False,
        )
        ledger(
            Path(args.ledger),
            f"| {stamp} | score-offline-grpo CLI | {len(rows)} episodes | planned {planned} (counted from events, not observed) | exit {result.returncode} |",
        )
        raise SystemExit(result.returncode)
    summary = asyncio.run(run_scoring(args, rows, planned))
    ledger(
        Path(args.ledger),
        f"| {stamp} | score.py run | {summary['episodes']} episodes | sent {summary['requests_sent']} "
        f"(planned {planned}) | spent before {args.spent}, after {args.spent + summary['requests_sent']} |",
    )
    say(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
