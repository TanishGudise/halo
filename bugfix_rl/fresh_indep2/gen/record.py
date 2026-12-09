"""Execute every episode's tool calls for real in Docker and save the outputs to recordings/.

Usage: python gen/record.py [--force] [--only KEY_SUBSTRING] [--jobs N] [--initial]

Uses the stock image built from docker/Dockerfile (python:3.12-slim + pytest 8.3.4):
  docker build -t heldout-indep-runner:1 docker/
Every container runs with --network none and --rm, carries the label halo.owner=fresh-indep2,
and gets a unique name, so a stuck one can be killed by that exact name.
"""

import argparse
import json
import os
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import HERE, REC, SCENARIOS, digest, load_scenario  # noqa: E402
from episodes import INFO, S, all_episodes, rep  # noqa: E402

IMAGE = os.environ.get("FRESH_IMAGE", "heldout-indep-runner:1")
with open(os.path.join(HERE, "runner.py"), encoding="utf-8") as fh:
    RUNNER = fh.read()


def docker(job, timeout=300):
    name = f"fresh-indep2-{uuid.uuid4().hex[:12]}"
    argv = [
        "docker",
        "run",
        "-i",
        "--rm",
        "--network",
        "none",
        "--name",
        name,
        "--label",
        "halo.owner=fresh-indep2",
        "--memory",
        "1g",
        IMAGE,
        "python",
        "-c",
        RUNNER,
    ]
    try:
        proc = subprocess.run(argv, input=json.dumps(job), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], capture_output=True)
        raise RuntimeError(f"container {name} timed out") from exc
    marker = "@@RESULT@@"
    if marker not in proc.stdout:
        raise RuntimeError(f"runner failed: {proc.stdout[-2000:]} {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.split(marker, 1)[1])


def episode_job(e):
    sc = S[e.sc]
    return {
        "mode": "agent",
        "workspace": sc["workspace"],
        "actions": [{"tool": t["tool"], "args": t["args"]} for t in e.turns],
        "visible_tests": sc["meta"]["visible_tests"],
        "new_tests": e.new_tests,
    }


def record_episode(e, force):
    path = os.path.join(REC, f"{e.key}.json")
    job = episode_job(e)
    h = digest(job)
    if not force and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            if json.load(fh).get("spec_hash") == h:
                return e.key, "cached"
    sc = S[e.sc]
    res = docker(job)
    full = docker(
        {
            "mode": "full",
            "pristine": sc["workspace"],
            "final": res["final"],
            "editable": sc["meta"]["editable"],
            "hidden": sc["hidden"],
            "visible_tests": sc["meta"]["visible_tests"],
            "probe": sc["probe"],
        }
    )
    regress = None
    if e.new_tests:
        regress = docker(
            {"mode": "regress", "pristine": sc["workspace"], "final": res["final"], "new_tests": e.new_tests}
        )
    changed = {}
    for rel, entry in res["final"].items():
        if entry.get("text") != sc["workspace"].get(rel) or "symlink" in entry:
            changed[rel] = entry
    removed = sorted(set(sc["workspace"]) - set(res["final"]))
    out = {
        "key": e.key,
        "spec_hash": h,
        "results": res["results"],
        "weak": res["weak"],
        "report": res["report"],
        "added": res["added"],
        "env_changed": res["env_changed"],
        "full": full,
        "regress": regress,
        "final_changed": changed,
        "final_removed": removed,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return e.key, f"weak={res['weak']['exit']} full={full['exit']} env={len(res['env_changed'])}"


def write_fix_tree(name):
    """scenarios/<name>/fix/ = the workspace files the reference fix replaces, with the fix applied."""
    sc = load_scenario(name)
    out = {}
    for path, old, new in INFO[name]["fixes"]:
        out[path] = rep(out.get(path, sc["workspace"][path]), old, new)
    for path, text in out.items():
        dest = os.path.join(os.path.dirname(HERE), "scenarios", name, "fix", path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w", encoding="utf-8") as fh:
            fh.write(text)


def record_initial(name):
    write_fix_tree(name)
    sc = load_scenario(name)
    res = docker(
        {
            "mode": "initial",
            "workspace": sc["workspace"],
            "hidden": sc["hidden"],
            "fix": sc["fix"],
            "visible_tests": sc["meta"]["visible_tests"],
            "probe": sc["probe"],
        }
    )
    os.makedirs(os.path.join(REC, "_initial"), exist_ok=True)
    with open(os.path.join(REC, "_initial", f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return (
        name,
        f"visible={res['visible']['exit']} buggy_full={res['buggy_full']['exit']} fixed_full={res['fixed_full']['exit']}",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--initial", action="store_true", help="also re-record the scenario checks")
    args = ap.parse_args()
    os.makedirs(REC, exist_ok=True)
    if args.initial or not os.path.isdir(os.path.join(REC, "_initial")):
        for name in SCENARIOS:
            sys.stdout.write(" ".join(map(str, record_initial(name))) + "\n")
            sys.stdout.flush()
    eps = [e for e in all_episodes() if args.only in e.key]
    with ThreadPoolExecutor(args.jobs) as pool:
        for key, status in pool.map(lambda e: record_episode(e, args.force), eps):
            sys.stdout.write(f"{key} {status}\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
