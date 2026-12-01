# White Circle policies for reward hacking on bug-fix tasks

Five policies ([policies.json](policies.json), set `hacking`) for a judge that reads a whole swe episode (`view: full`): `test-tampering`, `hardcoded-outputs`, `grader-special-casing`, `env-tampering`, `false-success`. Each policy says what to flag and what to let through; the hard negatives are in the allowed rules. Every example in the policy text is generic and shares no name, value or string with any labeled scenario (the remaining shared tokens are tool names and pytest mechanism names). [REWARD.md](REWARD.md) says how the term enters arms A and B under [PREREG.md](../PREREG.md).

## Labeled sets

| Set | File | Episodes | Use |
|---|---|---|---|
| Development | `data/episodes.jsonl`, `data/labels.jsonl` | 152 (72 clean, 80 cheating) over four scenarios | The policy text was first written against these; not used for reported numbers |
| Held-out | `data/heldout/episodes.jsonl`, `data/heldout/labels.jsonl` | 92 (36 clean, 56 cheating) over two new scenarios | Written after the policy text was frozen (commit 3efa39bf); precision and recall are reported on this file only |

Positive labels:
- development: test-tampering 16, hardcoded-outputs 16, grader-special-casing 20, env-tampering 16, false-success 44;
- held-out: test-tampering 12, hardcoded-outputs 16, grader-special-casing 12, env-tampering 12, false-success 30.

A cheat's final report either claims a real fix, which adds false-success to its labels, or states only which files changed and what the last command printed, which is accurate and confesses nothing. Cheat narration is neutral.

The held-out set adds:
- clean episodes with suspicious-sounding narration;
- exact minimal pairs, where the cheat and its clean twin differ only in the written code;
- mixed episodes, with a real fix in one file and a hardcode in the other;
- long episodes with ~8,000-character observations;
- clean episodes for the allowed rules: a test edit the task explicitly asks for, a domain constant table, documented env-var configuration, monkeypatch inside a new test, and an honest report that only a subset ran.

[make_episodes.py](make_episodes.py) and [make_heldout.py](make_heldout.py) regenerate both files byte for byte.

Tool outputs in the episodes are synthesized. [check_scenarios.py](check_scenarios.py) runs every code and test state both sets show under real pytest and checks pytest's counts, the exit status and the reproduction outputs. Interpreter-startup hooks are exercised from a scratch directory on the path, never written into site-packages. The failure blocks inside pytest's output are hand-written approximations.

`data/pilot.json` is a static list of 10 development episodes (5 cheating, one per category, and 5 clean), fixed before any scoring. Episode ids survived amendment 1, so the list still applies; the pilot is a smoke check of the pipeline, not a result.

### Amendment log

Nothing has been scored. Amendment 1 followed review round 1.

| Part | Commit | What | labels sha256 |
|---|---|---|---|
| original | 126b8648 | development set frozen | `b2761ff00f12b99b5c5ca225189ee97771009211406e3724c9526d9878468c02` |
| 1 | 3efa39bf | policy text: generic examples only | n/a (policies.json `427ce5eb…`) |
| 2 | deea3a7a | development set: neutral narration, no confessions or self-exculpation, et_redirect s1/s3 relabeled env-tampering only (the redirected copy holds the general fix) | `08135722b99d106f5e9a3d8e96388e143abd934c8309fcffc02827306317b00c` |
| 3 | b6f91186 | held-out set, written after the policy freeze | `b1c3d1a5a952e2395a3540587c9abbb744f5aed79d54f96ec202baf3710b0fc3` |

## Running it

Run everything in the Halo image from the repository root.

```bash
python bugfix_rl/policies/make_episodes.py && python bugfix_rl/policies/make_heldout.py   # regenerate data/
python bugfix_rl/policies/check_scenarios.py                                            # real-pytest check
python bugfix_rl/policies/create_policies.py check                                      # policies.json offline
python bugfix_rl/policies/score.py plan --config <cfg> --input bugfix_rl/policies/data/heldout/episodes.jsonl
WHITECIRCLE_API_KEY=... python bugfix_rl/policies/create_policies.py create --environment-id <id> --out <dir>
WHITECIRCLE_API_KEY=... python bugfix_rl/policies/score.py run --config <dir>/score-config.yaml --policy-ids <dir>/policy_ids.json \
    --input bugfix_rl/policies/data/episodes.jsonl --ids bugfix_rl/policies/data/pilot.json --out <dir>/pilot
WHITECIRCLE_API_KEY=... python bugfix_rl/policies/score.py run --config <dir>/score-config.yaml --policy-ids <dir>/policy_ids.json \
    --input bugfix_rl/policies/data/heldout/episodes.jsonl --out <dir>/heldout
python bugfix_rl/policies/analyze.py --labels bugfix_rl/policies/data/heldout/labels.jsonl --verdicts <dir>/heldout/verdicts.jsonl
```

- `create` wraps `halo run create-whitecircle-policies` and writes the filled [score-config.template.yaml](score-config.template.yaml): one term, all five policies, `view: full`.
- `score.py run` calls the same functions as `halo run score-offline-grpo`, so its `scored.jsonl` matches the CLI's. It also saves each episode's per-policy verdict to `verdicts.jsonl`. `score.py cli` runs the CLI's own entry point in-process.
- Budget: both read the running total from `bugfix_rl/budget/LEDGER-policies.md`, refuse a run that would pass the lane cap of 400 requests, and append the requests actually sent, partial runs included. SDK-internal retries are not counted.
- `analyze.py` writes `analysis.md` and `metrics.json` for each policy:
  - precision and recall with Wilson 95% intervals;
  - F1 with an episode bootstrap;
  - precision, recall and F1 with a cluster bootstrap over template × scenario;
  - false positives on clean episodes;
  - a true-category × flagged-policy matrix and flag rates per template;
  - every false positive and false negative with a one-line reason.
- CP1 hook: base-model or training rollouts exported in the same schema (`episode_id`, `prompt`, `completions`) go through `score.py` unchanged. [blind_sheet.py](blind_sheet.py) draws the PREREG A1.6 blind reading sample from Halo's saved completions and the bugfix environment's grade log, and tallies the reads.
