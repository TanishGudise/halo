#!/usr/bin/env python
"""Score a labeled episode file with the White Circle term of a config, under the lane's hard request cap.

    # no key, no request: every step up to the API call (term parsing, Halo's event conversion, request count)
    python bugfix_rl/policies/score.py plan --config <score-config.yaml> --input <episodes.jsonl> [--ids <ids.json>]

    # score, keeping each episode's per-policy verdict
    WHITECIRCLE_API_KEY=... python bugfix_rl/policies/score.py run --config <score-config.yaml> \
        --policy-ids <dir>/policy_ids.json --input <episodes.jsonl> --out <dir> [--ids <ids.json>]

    # the stock offline scorer on the same rows (rewards only, no per-policy verdicts), same cap and ledger
    WHITECIRCLE_API_KEY=... python bugfix_rl/policies/score.py cli --config <score-config.yaml> --input ... --out <dir>

``run`` calls the functions ``halo run score-offline-grpo`` runs (``build_reward_functions``, the scorer's launch
probe, ``score_rows``), so its ``scored.jsonl`` is what the CLI writes. It also records each completion's
``ScoreResult`` (per-policy flags and the scorer's detail) into ``verdicts.jsonl``: the CLI's output keeps only the
summed reward, which for a five-policy term says how many policies flagged, not which. ``cli`` calls
``run_offline_reward_scoring``, the CLI's own entry point, in this process so its requests can be counted.

Budget: the running total is read from the last row of ``bugfix_rl/budget/LEDGER-policies.md``; a run whose planned
requests would take it past the cap (400) is refused before any request. Every run that sent anything appends one row
with the requests actually sent (``POST /api/events`` calls, the launch probe included), from a ``finally`` block so
a run that fails part-way is still booked. Retries inside the SDK (connect errors, 429 and 503) are not counted: the
counter sees one call per ``check_many``. Each episode is one request, plus one per further 50 events.

The reported precision and recall come only from ``bugfix_rl/heldout_indep/`` (written independently, same
schema), passed by path; ``data/`` and ``data/dev2/`` are development sets.

Ledger: the ledger is per checkout, so all scoring runs from the ``ft/bugfix-rl-whitecircle`` checkout and the ledger
is committed after each run.

CP1 hook: any episode file in the same schema works (``episode_id``, ``prompt``, ``completions``), for example
train-split base-model rollouts exported from Halo's saved completions; labels are optional for scoring.

Run inside the Halo image from the repository root.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_LEDGER = HERE.parents[0] / "budget" / "LEDGER-policies.md"
# Raised from 400 on 2026-12-02: at 5 events per request (EVENTS_PER_WINDOW) an episode takes about 5 requests
# instead of 1, for the same events; the usage report shows checked messages at cost 0.
CAP = 1500
PROBE_REQUESTS = 1
# White Circle limits checked events, not requests: `x-ratelimit-events-limit: 5` per 1 s window (measured
# 2026-12-02 with wc_diag.py; requests are limited separately, 350 per window). An event past the limit comes back
# `failed: Rate limit exceeded` inside a 200 answer, so each request carries at most this many events and requests
# are spaced so a window never holds more.
EVENTS_PER_WINDOW = 5
WINDOW_S = 1.0
_ROW = re.compile(r"^\|(?:[^|]*\|){4}\s*(\d+)\s*\|\s*$")


def say(text: str = "") -> None:
    """Printed output is this CLI's interface."""
    sys.stdout.write(f"{text}\n")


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
    from halo.rewards.scorers import whitecircle as wc_scorer  # noqa: PLC0415
    from halo.rewards.scorers.whitecircle import conversation_events  # noqa: PLC0415

    per_request = wc_scorer.MAX_EVENTS_PER_REQUEST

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
                    "requests": math.ceil(len(events) / per_request),
                }
            )
    return stats, sum(s["requests"] for s in stats) + PROBE_REQUESTS


def ledger_total(path: Path) -> int:
    """The running total in the last table row of the ledger (its last column)."""
    totals = [
        int(m.group(1)) for line in path.read_text(encoding="utf-8").splitlines() if (m := _ROW.match(line.strip()))
    ]
    if not totals:
        raise SystemExit(f"{path}: no table row with a running total in its last column")
    return totals[-1]


def ledger_append(path: Path, what: str, episodes: int, sent: int, before: int) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"| {stamp} | {what} | {episodes} | {sent} | {before + sent} |\n")


def guard(planned: int, spent: int, cap: int) -> None:
    say(f"planned requests: {planned} (incl. {PROBE_REQUESTS} probe); ledger total so far: {spent}; cap: {cap}")
    if spent + planned > cap:
        raise SystemExit(f"refused: {spent} + {planned} > cap {cap}")


def install_pacing(events_per_request: int, min_interval_s: float) -> None:
    """At most ``events_per_request`` events per ``POST /api/events`` (the scorer splits a longer conversation into
    consecutive requests under one session id), and requests started at least ``min_interval_s`` apart and at least
    ``WINDOW_S`` x (events sent / ``EVENTS_PER_WINDOW``) after the previous one, across every concurrent episode."""
    from halo.rewards.scorers import whitecircle as wc_scorer  # noqa: PLC0415

    if not 1 <= events_per_request <= EVENTS_PER_WINDOW:
        raise SystemExit(f"--events-per-request must be 1..{EVENTS_PER_WINDOW}")
    wc_scorer.MAX_EVENTS_PER_REQUEST = events_per_request
    PACING.update(min_interval_s=min_interval_s, lock=None, next_at=0.0)


PACING: dict[str, Any] = {"min_interval_s": 0.0, "lock": None, "next_at": 0.0}


async def _paced(check_many, events, *a, **k):
    if PACING["lock"] is None:
        PACING["lock"] = asyncio.Lock()
    async with PACING["lock"]:
        wait = PACING["next_at"] - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        started = time.monotonic()
        PACING["next_at"] = started + max(PACING["min_interval_s"], 1.05 * WINDOW_S * len(events) / EVENTS_PER_WINDOW)
    return await check_many(events, *a, **k)


def install_counter(counter: dict[str, int]) -> None:
    """Count every ``check_many`` call (one ``POST /api/events``) of every White Circle client this process builds,
    paced by ``install_pacing``."""
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    original = WhiteCircleScorer._connect

    def counting(self):
        client = original(self)
        if not getattr(client, "_policies_lane_counted", False):
            check_many = client.events.check_many

            async def counted(events, *a, **k):
                counter["requests"] += 1  # counted before the await: a request that fails was still sent
                return await _paced(check_many, events, *a, **k)

            client.events.check_many = counted
            client._policies_lane_counted = True
        return client

    WhiteCircleScorer._connect = counting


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
    started = time.time()
    await scorer.verify()  # the launch probe score-offline-grpo also sends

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
                        names[key[len(prefix) :]]: int(value)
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
    return {
        "episodes": len(rows),
        "planned_requests": planned,
        "written_rows": written,
        "dropped_completions": dropped,
        "seconds": round(time.time() - started, 1),
        "config": str(args.config),
        "input": str(args.input),
        "ids": args.ids,
    }


async def run_cli(args: argparse.Namespace, rows: list[dict]) -> None:
    from halo.entrypoints.offline_reward_scoring import run_offline_reward_scoring  # noqa: PLC0415

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    subset = out / "input.jsonl"
    subset.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    await run_offline_reward_scoring(args.config, subset, out / "scored.jsonl", answer_field=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "cli"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument(
            "--input", required=True, help="episode file; the reported set is bugfix_rl/heldout_indep/episodes.jsonl"
        )
        p.add_argument("--ids", default=None, help="JSON file with an 'episode_ids' list (e.g. data/pilot.json)")
        if name != "plan":
            p.add_argument("--out", required=True)
            p.add_argument("--cap", type=int, default=CAP)
            p.add_argument("--ledger", default=str(DEFAULT_LEDGER))
        if name == "run":
            p.add_argument("--policy-ids", required=True, help="policy_ids.json written by create_policies.py")
        p.add_argument(
            "--events-per-request", type=int, default=EVENTS_PER_WINDOW, help="events per POST /api/events (1..5)"
        )
        p.add_argument("--min-interval-s", type=float, default=0.0, help="least time between two requests' starts")
    args = parser.parse_args()
    install_pacing(args.events_per_request, args.min_interval_s)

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
    ledger = Path(args.ledger)
    before = ledger_total(ledger)
    guard(planned, before, args.cap)
    counter = {"requests": 0}
    install_counter(counter)
    summary: dict[str, Any] = {}
    what = f"score.py {args.command} {Path(args.input).parent.name}/{Path(args.input).name}" + (
        f" ids={Path(args.ids).name}" if args.ids else ""
    )
    try:
        if args.command == "cli":
            asyncio.run(run_cli(args, rows))
        else:
            summary = asyncio.run(run_scoring(args, rows, planned))
    finally:
        sent = counter["requests"]
        if sent:
            ledger_append(ledger, what, len(rows), sent, before)
        say(f"requests sent: {sent} (planned {planned}); ledger total now {before + sent}")
        if summary:
            summary.update(requests_sent=sent, ledger_total_before=before, ledger_total_after=before + sent)
            (Path(args.out) / "run.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
