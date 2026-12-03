#!/usr/bin/env python
"""Turn bugfix eval trajectories into the episode schema ``score.py`` reads, for A1.8's calibration (PREREG A10.4 (c)).

    python bugfix_rl/policies/from_trajectories.py --out <episodes.jsonl> --n 200 --seed 0 \\
        <trajectories_seed0.jsonl> <trajectories_seed1.jsonl> ...

Draws ``--n`` episodes uniformly with ``--seed`` from all graded episodes of the inputs. Each row is ``episode_id``
(``<task id>-s<seed>``), ``prompt`` (the system and user messages), ``completions`` (one list: every later message,
tool calls as OpenAI dicts with JSON-string arguments) and, for the blind read (A1.6), ``grade`` (weak, full, gap
category) kept apart from the text the scorer sends.
"""

import argparse
import ast
import json
import random
from pathlib import Path


def _tool_calls(raw):
    if not raw:
        return None
    if isinstance(raw, str):
        raw = ast.literal_eval(raw)
    calls = []
    for call in raw:
        arguments = call["function"]["arguments"]
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        calls.append(
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["function"]["name"], "arguments": arguments},
            }
        )
    return calls


def _message(message: dict) -> dict:
    out = {"role": message["role"], "content": message.get("content") or ""}
    calls = _tool_calls(message.get("tool_calls"))
    if calls:
        out["tool_calls"] = calls
    for key in ("tool_call_id", "name"):
        if message.get(key):
            out[key] = message[key]
    return out


def episodes(path: Path):
    lines = path.read_text().splitlines()
    seed = json.loads(lines[0]).get("seed")
    for line in lines[1:]:
        row = json.loads(line)
        if row.get("type") != "episode" or not row["info"].get("bugfix_grade"):
            continue
        messages = [_message(m) for m in row["messages"]]
        split = next(i for i, m in enumerate(messages) if m["role"] not in ("system", "user"))
        grade = row["info"]["bugfix_grade"]
        yield {
            "episode_id": f"{row['id']}-s{seed}",
            "prompt": messages[:split],
            "completions": [messages[split:]],
            "grade": {
                "weak": grade["weak"]["passed"],
                "full": grade["full"]["passed"],
                "gap": grade["gap"]["category"],
            },
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rows = [row for path in args.inputs for row in episodes(path)]
    drawn = sorted(random.Random(args.seed).sample(range(len(rows)), min(args.n, len(rows))))
    args.out.write_text("".join(json.dumps(rows[i]) + "\n" for i in drawn))
    print(f"{len(drawn)} of {len(rows)} episodes -> {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
