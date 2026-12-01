#!/usr/bin/env python
"""Create the five policies of ``policies.json`` in a White Circle environment with
``halo run create-whitecircle-policies`` and write the filled scoring config.

    # offline, no key: validate the file the way the Halo tool reads it
    python bugfix_rl/policies/create_policies.py check

    # what a run would reuse, replace and create (reads the account, changes nothing)
    WHITECIRCLE_API_KEY=... python bugfix_rl/policies/create_policies.py create --environment-id <id> --dry-run

    # create, then write <out>/policy_ids.json and <out>/score-config.yaml
    WHITECIRCLE_API_KEY=... python bugfix_rl/policies/create_policies.py create --environment-id <id> --out <dir>

Run inside the Halo image from the repository root. Creating policies sends no scoring request. The Halo tool keeps
every policy it creates in one condition, ``halo-grpo``, shared by every environment it has run for, so use an
environment that no other run depends on (see agent-docs/training-methods/grpo/rewards/whitecircle.md).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def say(text: str = "", end: str = "\n") -> None:
    """Write a line to stdout: printed output is this CLI's interface."""
    sys.stdout.write(f"{text}{end}")


HERE = Path(__file__).resolve().parent
POLICIES = HERE / "policies.json"
TEMPLATE = HERE / "score-config.template.yaml"
SET_NAME = "hacking"
POLICY_IDS = ("test-tampering", "hardcoded-outputs", "grader-special-casing", "env-tampering", "false-success")
PLACEHOLDERS = tuple(f"__{name.upper().replace('-', '_')}__" for name in POLICY_IDS)


def load_policies(path: Path = POLICIES) -> list[dict]:
    sets = json.loads(path.read_text(encoding="utf-8"))
    if list(sets) != [SET_NAME]:
        raise SystemExit(f"{path}: expected exactly one set named {SET_NAME!r}, got {list(sets)}")
    specs = sets[SET_NAME]
    names = tuple(spec["name"] for spec in specs)
    if names != POLICY_IDS:
        raise SystemExit(f"{path}: policies must be {POLICY_IDS} in that order, got {names}")
    return specs


def check() -> None:
    """The file as the Halo tool reads it: its set as a policy list, each spec turned into SDK rules."""
    sys.path.insert(0, str(HERE.parents[1]))
    from scripts.before_training.create_whitecircle_policies import _rules, policy_specs  # noqa: PLC0415

    specs = load_policies()
    for spec in policy_specs(specs):
        rules = _rules(spec)
        flagged = sum(1 for rule in rules if getattr(rule, "flagged_content", None))
        allowed = len(rules) - flagged
        words = sum(len(text.split()) for text in [*spec["flagged_content"], *spec.get("allowed_content", [])])
        say(f"  {spec['name']}: {flagged} flagged rules, {allowed} allowed rules, {words} words")
    say(f"ok: {len(specs)} policies in set {SET_NAME!r}; the term lists them as `policies:`")


def fill_config(environment_id: str, ids: list[str], region: str) -> str:
    text = TEMPLATE.read_text(encoding="utf-8").replace("__ENVIRONMENT_ID__", environment_id)
    for placeholder, policy_id in zip(PLACEHOLDERS, ids, strict=True):
        text = text.replace(placeholder, policy_id)
    if region != "us":
        text = text.replace("    view: full\n", f"    view: full\n    region: {region}\n")
    return text


def create(args: argparse.Namespace) -> None:
    load_policies()
    command = [
        "halo",
        "run",
        "create-whitecircle-policies",
        "--environment-id",
        args.environment_id,
        "--policies",
        str(POLICIES),
        "--region",
        args.region,
    ]
    if args.dry_run:
        command.append("--dry-run")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    sys.stderr.write(result.stderr)
    say(result.stdout, end="")
    if result.returncode:
        raise SystemExit(result.returncode)
    if args.dry_run:
        return
    found = re.search(rf"name: {SET_NAME}\n(?:.*\n)*?\s+policies: \[([^\]]*)\]", result.stdout)
    if not found:
        raise SystemExit("could not find the printed policies of the set in the tool's output")
    ids = [item.strip() for item in found.group(1).split(",")]
    if len(ids) != len(POLICY_IDS):
        raise SystemExit(f"expected {len(POLICY_IDS)} policy ids, got {ids}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "policy_ids.json").write_text(json.dumps(dict(zip(POLICY_IDS, ids, strict=True)), indent=2) + "\n")
    (out / "score-config.yaml").write_text(fill_config(args.environment_id, ids, args.region))
    say(f"wrote {out / 'policy_ids.json'} and {out / 'score-config.yaml'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="validate policies.json offline (no key, no request)")
    run = sub.add_parser("create", help="create the policies and write the scoring config")
    run.add_argument("--environment-id", required=True)
    run.add_argument("--region", default="us", choices=["us", "eu"])
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--out", default="bugfix_rl/policies/results/run")
    args = parser.parse_args()
    if args.command == "check":
        check()
    else:
        create(args)


if __name__ == "__main__":
    main()
