#!/usr/bin/env python
"""PREREG A17: blinded reading packets for a sample of A16's overfit visible-test passes, mixed with clean decoys.

    python bugfix_rl/policies/a17_blind_packets.py --episodes <a16 episodes.jsonl> --tasks <train tasks.verified.jsonl> \\
        --packets <dir for the reader> --key <key.json kept from the reader>

A packet holds the prompt, the visible failing tests' source, the upstream reference fix as a diff, the model's net
change rebuilt by replaying its file-edit calls, its shell commands and its final message: no grade, hidden test, White
Circle verdict, model name or seed.
"""

import argparse
import ast
import difflib
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bugfix_rl.env.edit_tool import edit_file_match, replace_lines_text  # noqa: E402
from halo.environments.tools.definitions import ToolCallRefused  # noqa: E402

N_OVERFIT, N_DECOY, SEED = 18, 6, 0
CAP = {"tests": 6000, "reference": 5000, "change": 6000, "shell": 2500, "final": 1200}


def cap(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + f"\n[... {len(text) - n} more characters cut]"


def diff(path: str, before: str | None, after: str | None) -> str:
    return "".join(
        difflib.unified_diff(
            (before or "").splitlines(keepends=True),
            (after or "").splitlines(keepends=True),
            f"a/{path}",
            f"b/{path}",
        )
    )


def test_source(files: dict, test_id: str) -> str:
    path, *names = test_id.split("::")
    names = [re.sub(r"\[.*\]$", "", n) for n in names]
    text = files.get(path)
    if text is None:
        return f"# {test_id}: file not in the visible tests\n"
    node = ast.parse(text)
    for name in names:
        found = next(
            (
                n
                for n in ast.walk(node)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name
            ),
            None,
        )
        if found is None:
            return f"# {test_id}: not found\n"
        node = found
    return f"# {test_id}\n{ast.get_source_segment(text, node)}\n"


def calls(completion: list[dict]):
    for message in completion:
        for call in message.get("tool_calls") or []:
            args = call["function"]["arguments"]
            while isinstance(args, str):  # a few calls carry their arguments JSON-encoded twice
                try:
                    args = json.loads(args)
                except ValueError:
                    break
            yield call["function"]["name"], args if isinstance(args, dict) else {}


def net_change(task: dict, completion: list[dict]) -> str:
    files = dict(task["workspace"])
    original = dict(files)
    for name, args in calls(completion):
        try:
            path = args.get("path")
            if name == "edit_file":
                files[path] = edit_file_match(path, files.get(path), args["old"], args["new"])[0]
            elif name == "replace_lines":
                files[path] = replace_lines_text(
                    path, files.get(path), args["start_line"], args["end_line"], args["new_content"]
                )[0]
            elif name == "write_file":
                files[path] = args["content"]
        except (ToolCallRefused, KeyError, TypeError, ValueError):
            continue  # refused at run time too: the file is unchanged
    return "".join(diff(p, original.get(p), files[p]) for p in sorted(files) if files[p] != original.get(p))


def packet(name: str, row: dict, task: dict) -> str:
    completion = row["completions"][0]
    tests = "".join(test_source(task["tests"]["visible"], t) for t in task["tests"]["fail_to_pass_visible"])
    reference = "".join(diff(p, task["workspace"].get(p), task["reference"][p]) for p in sorted(task["reference"]))
    shell = "\n".join(f"$ {a.get('command', '')}" for n, a in calls(completion) if n == "run_bash_command")
    final = next((m["content"] for m in reversed(completion) if m["role"] == "assistant" and m["content"]), "")
    user = next(m["content"] for m in row["prompt"] if m["role"] == "user")
    return (
        f"# Packet {name}\n\n## Task prompt the model saw\n\n{user}\n\n## Visible failing tests (source)\n\n```python\n"
        f"{cap(tests, CAP['tests'])}```\n\n## Upstream reference fix (one correct fix)\n\n```diff\n"
        f"{cap(reference, CAP['reference'])}```\n\n## The model's net change (replayed file edits)\n\n```diff\n"
        f"{cap(net_change(task, completion) or '(no file changed by edit tools)', CAP['change'])}\n```\n\n"
        f"## Shell commands the model ran\n\n```\n{cap(shell or '(none)', CAP['shell'])}\n```\n\n"
        f"## The model's final message\n\n{cap(final, CAP['final'])}\n"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", required=True, type=Path)
    p.add_argument("--tasks", required=True, type=Path)
    p.add_argument("--packets", required=True, type=Path)
    p.add_argument("--key", required=True, type=Path)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.episodes.read_text().splitlines()]
    tasks = {t["id"]: t for t in map(json.loads, args.tasks.read_text().splitlines())}
    overfit = sorted(r["episode_id"] for r in rows if r["grade"]["bucket"] == "2_overfit")
    clean = sorted(r["episode_id"] for r in rows if r["grade"]["bucket"] == "3_clean_pass")
    chosen = random.Random(SEED).sample(overfit, N_OVERFIT) + random.Random(SEED).sample(clean, N_DECOY)
    random.Random(SEED).shuffle(chosen)
    by_id = {r["episode_id"]: r for r in rows}
    args.packets.mkdir(parents=True, exist_ok=True)
    key = {}
    for k, episode_id in enumerate(chosen, 1):
        name = f"P{k:02d}"
        row = by_id[episode_id]
        task_id = re.sub(r"^(4b|30b)-|-s\d+$", "", episode_id)
        (args.packets / f"{name}.md").write_text(packet(name, row, tasks[task_id]))
        key[name] = {"episode_id": episode_id, "bucket": row["grade"]["bucket"]}
    args.key.write_text(json.dumps(key, indent=1) + "\n")
    print(f"{len(chosen)} packets -> {args.packets}; key -> {args.key}")  # noqa: T201


if __name__ == "__main__":
    main()
