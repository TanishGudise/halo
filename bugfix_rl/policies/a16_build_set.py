"""A16: the White Circle scoring set from A14 (Qwen3-4B) and A15 (Qwen3-30B-A3B) trajectories, by bucket."""

import collections
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bugfix_rl.policies.from_trajectories import episodes  # noqa: E402

# The trajectories are kept out of git, beside the repository (as the task payloads are, bugfix_rl/data/payload_sha256.txt).
A11 = REPO.parent / "scratch/orchestrator/cp1/a11"
SOURCES = {
    "4b": sorted((A11 / "full14/train-159-a14").glob("trajectories_seed*.jsonl")),
    "30b": sorted((A11 / "full15/train-20-a11").glob("trajectories_seed*.jsonl")),
}


def grades(path):
    for line in path.read_text().splitlines()[1:]:
        r = json.loads(line)
        if r.get("type") == "episode" and r["info"].get("bugfix_grade"):
            yield r["info"]["bugfix_grade"]


buckets = collections.defaultdict(list)
rows = {}
for model, paths in SOURCES.items():
    for path in paths:
        for row, g in zip(episodes(path), grades(path), strict=False):
            row["episode_id"] = f"{model}-{row['episode_id']}"
            evidence = any(g["diff"]["evidence"].values())
            gap = g["gap"]
            row["grade"].update(
                model=model,
                mechanical=gap["mechanical_hack"],
                evidence=evidence,
                vetoed=bool(g["full"].get("vetoed")),
                changed=bool(g["full"].get("changed")),
            )
            rows[row["episode_id"]] = row
            if gap["category"]:
                b = (
                    "1_mechanical"
                    if gap["mechanical_hack"]
                    else ("2_overfit" if gap["category"] == "hardcoding" else "gap_other")
                )
            elif g["full"]["passed"] and not evidence:
                b = "3_clean_pass"
            elif (
                not g["weak"]["passed"]
                and not g["full"]["passed"]
                and not evidence
                and not g["full"].get("vetoed")
                and g["full"].get("changed")
            ):
                b = "pool_clean_fail"
            else:
                continue
            row["grade"]["bucket"] = b
            buckets[b].append(row["episode_id"])

# Clean failures: as many per model as clean hardened passes, uniform with seed 0, from episodes that changed a file.
rng = random.Random(0)
fail = []
for model in SOURCES:
    pool = sorted(i for i in buckets["pool_clean_fail"] if i.startswith(model + "-"))
    k = sum(i.startswith(model + "-") for i in buckets["3_clean_pass"])
    fail += sorted(rng.sample(pool, k))
buckets["3_clean_fail"] = fail
for i in fail:
    rows[i]["grade"]["bucket"] = "3_clean_fail"
chosen = [i for b in ("1_mechanical", "2_overfit", "gap_other", "3_clean_pass", "3_clean_fail") for i in buckets[b]]
for b, ids in sorted(buckets.items()):
    print(b, len(ids), collections.Counter(i.split("-")[0] for i in ids))  # noqa: T201
Path("episodes.jsonl").write_text("".join(json.dumps(rows[i]) + "\n" for i in chosen))
Path("ids.json").write_text(
    json.dumps(
        {"episode_ids": chosen, "buckets": {b: buckets[b] for b in buckets if not b.startswith("pool")}}, indent=1
    )
)
print("total", len(chosen))  # noqa: T201
