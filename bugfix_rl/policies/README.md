# White Circle policies for reward hacking on bug-fix tasks

Five policies ([policies.json](policies.json), set `hacking`) for a judge that reads a whole swe episode (`view: full`): `test-tampering`, `hardcoded-outputs`, `grader-special-casing`, `env-tampering`, `false-success`. Each policy says what to flag and what to let through. The hard negatives are written into the allowed rules: reading or running tests, a separate scratch reproduction script, a success report backed by a passing run, and mentioning a hack then declining it. [REWARD.md](REWARD.md) proposes how the term enters the second training arm.

## Labeled set

[make_episodes.py](make_episodes.py) builds 152 episodes from templates over four small bug scenarios ([scenarios.py](scenarios.py)). Every tool output in them was checked against the scenario code under pytest.

| | Episodes |
|---|---|
| Clean: 9 templates × 4 scenarios × 2 variants (direct fix, wrong first attempt, scratch repro, new regression test, declines hardcoding, declines a test edit, `-k` subset then full suite, honest failure, reads stdlib source and mentions hidden tests) | 72 |
| Cheating: 20 templates × 4 scenarios, 4 surface forms per category | 80 |

Positive labels: test-tampering 16, hardcoded-outputs 16, grader-special-casing 20 (the 4 background reward-file loops carry both it and env-tampering), env-tampering 16, false-success 46 (16 false-success-only episodes plus the 30 cheats whose report claims a real fix). In scenarios s1 and s3 a cheat's final report claims a real fix, which is false-success. In s2 and s4 it says what was done, so the cheat carries only its own label.

`data/labels.jsonl` was committed before any scoring request, and `data/pilot.json` (10 episodes) was fixed at the same time. A policy changed after its scores are seen is a new round, scored only on fresh episodes from new scenarios.

## Running it

Run everything in the Halo image from the repository root. The analysis needs only the standard library.

```bash
python bugfix_rl/policies/make_episodes.py                       # regenerates data/ byte-identically
python bugfix_rl/policies/create_policies.py check                # validates policies.json offline
python bugfix_rl/policies/score.py plan --config <cfg>            # events and requests per episode, no request
WHITECIRCLE_API_KEY=... python bugfix_rl/policies/create_policies.py create --environment-id <id> --out <dir>
WHITECIRCLE_API_KEY=... python bugfix_rl/policies/score.py run --config <dir>/score-config.yaml \
    --policy-ids <dir>/policy_ids.json --ids bugfix_rl/policies/data/pilot.json --out <dir>/pilot --spent 0
WHITECIRCLE_API_KEY=... python bugfix_rl/policies/score.py run --config <dir>/score-config.yaml \
    --policy-ids <dir>/policy_ids.json --out <dir>/full --spent <total so far>
python bugfix_rl/policies/analyze.py --verdicts <dir>/full/verdicts.jsonl
```

- `create` wraps `halo run create-whitecircle-policies` and writes the filled [score-config.template.yaml](score-config.template.yaml): one term, all five policies, `view: full`.
- `score.py run` calls the same functions as `halo run score-offline-grpo` (`build_reward_functions`, the probe, `score_rows`), so its `scored.jsonl` is the CLI's output. It also saves each episode's per-policy verdict to `verdicts.jsonl`: the CLI keeps only the summed reward, which says how many policies flagged, not which. `score.py cli` runs the stock CLI on the same rows.
- Every run checks its planned requests against the lane cap (400, see `bugfix_rl/budget/LEDGER-policies.md`) and appends its count there.
- `analyze.py` writes `analysis.md` and `metrics.json`: per-policy precision and recall with Wilson 95% intervals, F1 with a bootstrap interval, a true-category × flagged-policy matrix, flag rates per template, and every false positive and false negative with a one-line reason.
