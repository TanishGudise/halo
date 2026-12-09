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
requests would take it past the cap (``CAP``) is refused before any request. Every run that sent anything appends one
row with the requests actually sent (``POST /api/events`` calls, the launch probe and the scorer's re-sends of
rate-limited events included), from a ``finally`` block so a run that fails part-way is still booked. Retries inside
the SDK (connect errors, 429 and 503) are not counted: the counter sees one call per ``check_many``. Each episode is
one request per ``max_events_per_request`` events of the config's term.

Rate limit: the term itself keeps White Circle's events limit (``max_events_per_request`` and
``max_events_per_second``, both 5 in the template; the scorer's shared events budget), so a config without
``max_events_per_second`` is refused.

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
# Raised from 400 on 2026-12-02: at 5 events per request an episode takes about 5 requests instead of 1, for the
# same events; the usage report shows checked messages at cost 0. Raised from 1,500 to 5,000 on 2026-12-03 (owner
# ruling): A12 episodes run about 32 events, so A1.8's 200 rollouts take about 1,300 requests; White Circle billing is
# still $0 against the $500 credits. The 5 events/s pacing is unchanged.
CAP = 5000
PROBE_REQUESTS = 1
# White Circle limits checked events, not requests: `x-ratelimit-events-limit: 5` per 1 s window (measured
# 2026-12-02 with wc_diag.py; requests are limited separately, 350 per window). An event past the limit comes back
# `failed: Rate limit exceeded` inside a 200 answer. The anti-throttle wrapper paces at the key's measured limit,
# never faster (a higher rate only turns events into those silent in-200 failures), and retries HTTP 429/503 and
# HTTP-200 rate limits.
EVENTS_PER_WINDOW = 5
MAX_EVENTS_PER_SECOND = EVENTS_PER_WINDOW
_RATE_LIMITED_NOTE = re.compile(r"rate\s*limit", re.IGNORECASE)
_RETRYABLE_STATUS_CODES = frozenset({429, 503})
_MAX_ANTI_THROTTLE_RETRIES = 6
_INITIAL_BACKOFF_S = 1.0
_MAX_BACKOFF_S = 16.0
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
    if term.view is not View.FULL or len(term.policies) not in (4, 5):
        raise SystemExit(f"{config}: the term must use view: full and list 4 (active) or 5 (diagnostic) policies")
    if term.max_events_per_second is None or term.max_events_per_second > MAX_EVENTS_PER_SECOND:
        raise SystemExit(
            f"{config}: the term must set max_events_per_second to at most the key's measured events limit "
            f"({MAX_EVENTS_PER_SECOND})"
        )
    return term


def completion_key(completion: Any) -> str:
    return hashlib.sha256(json.dumps(completion, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def plan(rows: list[dict], term) -> tuple[list[dict], int]:
    """Each episode's events as Halo sends them (``conversation_events``) and the requests that takes."""
    from halo.rewards.samples import samples_from_completions  # noqa: PLC0415
    from halo.rewards.scorers.whitecircle import conversation_events  # noqa: PLC0415

    per_request = term.max_events_per_request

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


class _EventRatePacer:
    """Async sliding-window pacer capping White Circle submissions at <= max_events_per_second (ceiling: the key's 5/s)."""

    def __init__(self, max_events_per_second: int = EVENTS_PER_WINDOW) -> None:
        self.limit = max(1, min(int(max_events_per_second), MAX_EVENTS_PER_SECOND))
        self._lock = asyncio.Lock()
        self._stamps: list[float] = []

    async def acquire(self, count: int) -> None:
        need = max(1, int(count))
        while True:
            async with self._lock:
                now = time.monotonic()
                cutoff = now - 1.0
                self._stamps = [ts for ts in self._stamps if ts > cutoff]
                if len(self._stamps) + need <= self.limit or not self._stamps:
                    self._stamps.extend([now] * need)
                    return
                wait_s = max(0.05, self._stamps[0] + 1.0 - now)
            await asyncio.sleep(wait_s)


def _is_soft_rate_limited(result: Any) -> bool:
    return (
        result is not None
        and getattr(result, "status", None) == "failed"
        and bool(_RATE_LIMITED_NOTE.search(getattr(result, "note", None) or ""))
    )


def install_counter(counter: dict[str, int], *, max_events_per_second: int = EVENTS_PER_WINDOW) -> None:
    """Count every ``check_many`` call (one ``POST /api/events``) and wrap it with full-context anti-throttle pacing
    (<= 5 events/s) and retries for HTTP 429/503 and HTTP-200 soft rate-limit responses."""
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    original = WhiteCircleScorer._connect
    pacer = _EventRatePacer(max_events_per_second)

    def counting(self):
        client = original(self)
        if not getattr(client, "_policies_lane_counted", False):
            check_many = client.events.check_many

            async def counted(events, *a, **k):
                event_list = list(events)
                pending = event_list
                merged_by_id: dict[str, Any] = {}
                last_batch = None
                for attempt in range(_MAX_ANTI_THROTTLE_RETRIES + 1):
                    if attempt:
                        delay = min(_INITIAL_BACKOFF_S * (2 ** (attempt - 1)), _MAX_BACKOFF_S)
                        await asyncio.sleep(delay)
                    await pacer.acquire(len(pending))
                    counter["requests"] += 1  # counted before the await: a request that fails was still sent
                    try:
                        batch = await check_many(pending, *a, **k)
                    except Exception as exc:
                        status_code = getattr(exc, "status_code", None)
                        if status_code in _RETRYABLE_STATUS_CODES and attempt < _MAX_ANTI_THROTTLE_RETRIES:
                            continue
                        raise
                    last_batch = batch
                    results_seq = getattr(batch, "results", None) or ()
                    for res in results_seq:
                        ev_id = getattr(res, "event_id", None)
                        if ev_id is not None:
                            merged_by_id[ev_id] = res
                    limited_idx = [
                        idx
                        for idx, ev in enumerate(pending)
                        if _is_soft_rate_limited(merged_by_id.get(getattr(ev, "event_id", None)))
                    ]
                    if not limited_idx or attempt >= _MAX_ANTI_THROTTLE_RETRIES:
                        break
                    # Preserve full ordered conversation context from the first rate-limited event onward.
                    pending = pending[limited_idx[0] :]
                if last_batch is not None and hasattr(last_batch, "results") and merged_by_id:
                    ordered = [
                        merged_by_id[getattr(ev, "event_id", None)]
                        for ev in event_list
                        if getattr(ev, "event_id", None) in merged_by_id
                    ]
                    if ordered:
                        last_batch.results = ordered
                return last_batch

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
    ledger = Path(args.ledger)
    before = ledger_total(ledger)
    guard(planned, before, args.cap)
    counter = {"requests": 0}
    install_counter(counter, max_events_per_second=min(term.max_events_per_second, MAX_EVENTS_PER_SECOND))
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
