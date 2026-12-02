"""One diagnostic White Circle check: where does the rate limit bite?

Sends ONE ``POST /api/events`` (one episode, the same events and view the reward term sends) after a pause, and
prints, without the key: the HTTP status, every rate-limit-looking response header, the usage report (``GET
/api/usage``, not a check), and each event's status and note. It appends the one request to the policies ledger.

    WHITECIRCLE_API_KEY=... python bugfix_rl/policies/wc_diag.py --config <score-config.yaml> \\
        --input bugfix_rl/policies/data/episodes.jsonl --episode ep-80ff84bb64 --pause 60
"""

import argparse
import collections
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import whitecircle
import yaml

from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.whitecircle import conversation_events

LEDGER = Path("bugfix_rl/budget/LEDGER-policies.md")
HEADER_HINTS = ("rate", "limit", "retry", "quota", "remaining", "reset")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--episode", required=True)
    p.add_argument("--pause", type=float, default=60.0, help="Seconds to wait before the one check.")
    args = p.parse_args()

    term = yaml.safe_load(Path(args.config).read_text())["rewards"][0]
    lines = Path(args.input).read_text().splitlines()
    row = next(json.loads(line) for line in lines if line.strip() and json.loads(line)["episode_id"] == args.episode)
    (sample,) = samples_from_completions([row["prompt"]], [row["completions"][0]])
    events, policy_ids = conversation_events(sample, term["view"])
    print(f"episode {args.episode}: {len(events)} events, {len(policy_ids)} read by the verdict")  # noqa: T201

    seen: list[httpx2.Response] = []
    http = httpx2.Client(event_hooks={"response": [seen.append]}, timeout=120)
    client = whitecircle.WhiteCircle(environment_id=term["environment_id"], max_retries=0, http_client=http)
    try:
        usage = client.billing.usage()
        print("usage:", json.dumps(usage.model_dump(mode="json"), default=str)[:1500])  # noqa: T201
    except Exception as e:  # noqa: BLE001
        print(f"usage: unavailable ({type(e).__name__}: {str(e)[:200]})")  # noqa: T201

    time.sleep(args.pause)
    sent = 0
    started = time.time()
    try:
        sent = 1
        batch = client.events.check_many(events, external_session_id=f"diag-{int(started)}")
        statuses = collections.Counter((r.status, (r.note or "")[:120]) for r in batch.results)
        order = [(r.event_id, r.status) for r in batch.results]
    except whitecircle.APIStatusError as e:
        statuses, order = collections.Counter({(f"HTTP {e.status_code}", e.message[:200]): 1}), []
    finally:
        _ledger(sent)
    print(f"check took {time.time() - started:.1f} s")  # noqa: T201
    for response in seen:
        hints = {k: v for k, v in response.headers.items() if any(h in k.lower() for h in HEADER_HINTS)}
        print(f"{response.request.method} {response.request.url.path} -> {response.status_code} {hints}")  # noqa: T201
    for (status, note), count in statuses.most_common():
        print(f"{count:3d} x {status}: {note}")  # noqa: T201
    print("per event, in order:", " ".join(f"{eid}={status[:4]}" for eid, status in order))  # noqa: T201


def _ledger(sent: int) -> None:
    lines = LEDGER.read_text().rstrip("\n").splitlines()
    total = int(lines[-1].rstrip(" |").rsplit("|", 1)[-1])
    when = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines.append(
        f"| {when} | wc_diag.py: one paced check, per-event statuses and headers | 1 | {sent} | {total + sent} |"
    )
    LEDGER.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
