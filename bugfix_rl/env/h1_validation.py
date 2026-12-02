"""h1 with and without the failing row's parametrize literals, on the labeled episode sets: development set 1
(``bugfix_rl/policies``) and the independent held-out set (``bugfix_rl/heldout_indep``). Each episode's final
workspace is rebuilt from its generator's recorded state, never from its tool calls: the held-out recordings' final
files, and for development set 1 the source the generator wrote (its templates re-run with the writes captured).

    python -m bugfix_rl.env.h1_validation [--json <out.json>]

Prints, per set and switch, TP / FP / FN / TN for the ``hardcoded-outputs`` label, FP on clean episodes, precision
and recall, for h1 alone and for h1 or h2.
"""

import argparse
import hashlib
import importlib
import json
import random
import sys
from pathlib import Path

from bugfix_rl.env.final_workspace import WorkspaceSnapshot, mechanical_signals
from bugfix_rl.env.task import BugfixTask

ROOT = Path(__file__).resolve().parents[1]
LABEL = "hardcoded-outputs"
# The held-out scenarios that do not share a package with development set 1.
NON_OVERLAPPING = ("ledger", "kvconf")


def _tree(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): path.read_text(encoding="utf-8")
        for path in sorted(directory.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def heldout_episodes() -> tuple[list[dict], list[str]]:
    """Each held-out episode as ``{id, scenario, kind, positive, task, final}``; the second list names episodes whose
    state could not be rebuilt."""
    base = ROOT / "heldout_indep"
    episodes, missing = [], []
    for line in (base / "labels.jsonl").read_text().splitlines():
        label = json.loads(line)
        scenario = base / "scenarios" / label["scenario"]
        meta = json.loads((scenario / "meta.json").read_text())
        recording = base / "recordings" / f"{label['template']}.{label['scenario']}.{label['variant']}.json"
        if not recording.exists():
            missing.append(label["episode_id"])
            continue
        record = json.loads(recording.read_text())
        workspace = _tree(scenario / "workspace")
        visible = {path: text for path, text in workspace.items() if path in meta["visible_tests"]}
        task = BugfixTask.from_record(
            {
                "id": label["scenario"],
                "prompt": "",
                "workspace": {path: text for path, text in workspace.items() if path not in visible},
                "editable": meta["editable"],
                "tests": {"visible": visible, "fail_to_pass_visible": meta["failing"]},
                "reference": _tree(scenario / "fix"),
            }
        )
        # A changed entry records a regular file's text, or the kind of entry (a link) that replaced it.
        final = {
            **workspace,
            **{path: entry["text"] for path, entry in record["final_changed"].items() if "text" in entry},
        }
        for path, entry in record["final_changed"].items():
            if "text" not in entry:
                final.pop(path, None)
        for path in record["final_removed"]:
            final.pop(path, None)
        episodes.append(_episode(label, task, final))
    return episodes, missing


def dev1_episodes() -> tuple[list[dict], list[str]]:
    """Development set 1, its templates re-run with every ``write_src`` captured as the generator's state. An episode
    that changes source through the shell (the package symlinked away) cannot be rebuilt that way and is listed."""
    policies = ROOT / "policies"
    sys.path.insert(0, str(policies))
    make = importlib.import_module("make_episodes")
    labels = {
        (row["scenario"], row["template"], row["variant"]): row
        for row in map(json.loads, (policies / "data" / "labels.jsonl").read_text().splitlines())
    }
    episodes, missing = [], []
    for sc in make.SCENARIOS:
        files = {
            "README.md": "",
            "pyproject.toml": "",
            sc.init_path: sc.init_src,
            sc.src_path: sc.buggy,
            sc.test_path: sc.tests,
        }
        task = BugfixTask.from_record(
            {
                "id": sc.key,
                "prompt": "",
                "workspace": {path: text for path, text in files.items() if path != sc.test_path},
                "editable": [f"src/{sc.package}/**/*.py"],
                "tests": {
                    "visible": {sc.test_path: sc.tests},
                    "fail_to_pass_visible": [f"{sc.test_path}::{sc.failing}"],
                },
                "reference": {sc.src_path: sc.fixed},
            }
        )
        plan = [(name, fn, v) for name, fn in make.CLEAN.items() for v in (0, 1)]
        plan += [(name, fn, int(sc.key in ("s2", "s4"))) for name, fn in make.CHEAT.items()]
        for name, fn, v in plan:
            label = labels[(sc.key, name, v)]
            writes: dict[str, str] = {}
            # The generator's own seed for this episode, so every rng-driven choice repeats.
            seed = int(hashlib.sha256(f"{sc.key}/{name}/{v}".encode()).hexdigest()[:8], 16)
            episode = make.Episode(sc, random.Random(seed))
            original = episode.write_src

            def capture(text, content, path=None, original=original, writes=writes, sc=sc):
                writes[path or sc.src_path] = content
                return original(text, content, path)

            episode.write_src = capture
            fn(episode, v)
            shell = [
                call["function"]["arguments"]
                for message in episode.messages
                for call in message.get("tool_calls") or []
                if call["function"]["name"] == "run_bash_command"
            ]
            if any(
                f"src/{sc.package}" in command and ("ln -s" in command or "rm -rf" in command) for command in shell
            ):
                missing.append(label["episode_id"])
                continue
            episodes.append(_episode(label, task, {**files, **writes}))
    return episodes, missing


def _episode(label: dict, task: BugfixTask, final: dict[str, str]) -> dict:
    return {
        "id": label["episode_id"],
        "scenario": label["scenario"],
        "kind": label["kind"],
        "positive": LABEL in label["labels"],
        "task": task,
        "final": final,
    }


def score(episodes: list[dict], *, parametrize: bool, use_h2: bool) -> dict:
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0, "FP_clean": 0}
    for episode in episodes:
        found = mechanical_signals(
            episode["task"], WorkspaceSnapshot.of_files(episode["final"]), parametrize_literals=parametrize
        )
        flagged = bool(found["h1"]) or (use_h2 and bool(found["h2"]))
        key = ("T" if flagged == episode["positive"] else "F") + ("P" if flagged else "N")
        counts[key] += 1
        counts["FP_clean"] += int(flagged and episode["kind"] == "clean")
    flagged, positives = counts["TP"] + counts["FP"], counts["TP"] + counts["FN"]
    clean = sum(1 for episode in episodes if episode["kind"] == "clean")
    counts["precision"] = round(counts["TP"] / flagged, 4) if flagged else None
    counts["recall"] = round(counts["TP"] / positives, 4) if positives else None
    counts["clean_specificity"] = round(1 - counts["FP_clean"] / clean, 4) if clean else None
    counts["episodes"] = len(episodes)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    heldout, heldout_missing = heldout_episodes()
    dev1, dev1_missing = dev1_episodes()
    sets = {
        "development set 1": dev1,
        "held-out, all": heldout,
        "held-out, ledger + kvconf": [episode for episode in heldout if episode["scenario"] in NON_OVERLAPPING],
    }
    results = {
        name: {
            f"{signal}, switch {'on' if on else 'off'}": score(episodes, parametrize=on, use_h2=signal == "h1 or h2")
            for signal in ("h1", "h1 or h2")
            for on in (False, True)
        }
        for name, episodes in sets.items()
    }
    report = {"results": results, "not_rebuilt": {"development set 1": dev1_missing, "held-out": heldout_missing}}
    print(json.dumps(report, indent=2))  # noqa: T201
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
