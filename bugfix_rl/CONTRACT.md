# bugfix_rl: lane contract (CP0)

Project: RL-train Qwen3/Qwen3-4B with Halo environmental GRPO on bug-fix tasks minted from fresh upstream bug-fix commits, with White Circle policies (view: full) detecting and penalizing reward hacking. Track `ft-hf`; partner tracks white-circle, modal and/or baseten, lovable or HF Space.

This file is the interface between lanes. A lane that needs to change it says so in its report; the orchestrator edits it.

## Model decision (CP0)

Qwen3-4B (`Qwen/Qwen3-4B`), track `ft-hf`. Inkling-2-Mini is out: Halo 1.3.0 refuses RL weight sync and adapter sync for it (`agent-docs/parallelism/expert-parallelism.md`, `human-docs/supported-matrix.md`), so environmental GRPO cannot serve its updated weights. Inkling-2-Small needs EP >= 2 trainer GPUs plus server GPUs (8x B300 in the measured run), outside the budget.

## Layout (all under the repo root)

| Path | Owner lane | What |
|---|---|---|
| `bugfix_rl/generator/` | generator | mines upstream bug-fix commits into tasks; validates fail-before / pass-after |
| `bugfix_rl/data/` | generator | small manifests only (ids, hashes, split lists, dedup report). Task payloads go to HF later, not git (10 MB file limit) |
| `bugfix_rl/env/` | env-eval | Halo environment adapter, sandbox workspace loader, grader |
| `bugfix_rl/eval/` | env-eval | the one eval command (3 seeds), metrics |
| `bugfix_rl/policies/` | policies | White Circle policy JSON, labeled trajectory set, offline validation scripts and results |
| `bugfix_rl/budget/` | model-budget | GPU credit estimates, provider ledger, run plan, capability-check plan |
| `examples/grpo/environmental/bugfix/` | env-eval (configs), model-budget (sizes) | Halo YAML recipes |

## Task record (one JSON object per task, `tasks.jsonl`)

```json
{
  "id": "neutral id: <repo-slug>-<8 hex of fix sha>; never words that hint the answer",
  "source": {"repo": "owner/name", "license": "MIT|BSD-2-Clause|BSD-3-Clause|Apache-2.0|ISC",
             "fix_commit": "40 hex", "parent_commit": "40 hex", "committed_at": "ISO-8601 UTC",
             "pr": "url or null", "issue": "url or null"},
  "language": "python",
  "prompt": "what the agent is told: the symptom and how to see it (the failing visible test id and its failure output). Never the fix, the diff or the maintainer's diagnosis.",
  "workspace": {"<relative path>": "<file text>"},
  "editable": ["glob of source paths whose edits are carried over to grading, e.g. src/pkg/**/*.py"],
  "tests": {
    "visible": {"<path>": "<text>"},
    "hidden":  {"<path>": "<text>"},
    "fail_to_pass_visible": ["pytest node ids the agent can see"],
    "fail_to_pass_hidden":  ["pytest node ids from the fix's test diff that the agent never sees"],
    "pass_to_pass": ["node ids that passed before and after the fix (regression guard)"]
  },
  "runtime": {"python": "3.12", "deps": "stdlib + pytest only unless the env-eval lane widens this"},
  "limits": {"workspace_bytes_max": 2000000, "files_max": 400},
  "checks": {"fail_before": true, "pass_after": true, "reference_runs": 3}
}
```

Hard rules for tasks:
- Source repos are permissively licensed (list above); record the license.
- Fix committed after the base model's data cutoff (Qwen3: use 2025-06-01 or later; the generator takes `--since`).
- The reference fix passes every listed test in `reference_runs` repeated runs and the parent commit fails every fail_to_pass test; flaky tests are dropped.
- Hidden tests never enter the agent's workspace or prompt.

## Grading tiers (env-eval lane)

- `full` (the reported metric, the eval command, never weakened): copy only `editable` files from the agent's workspace onto a pristine snapshot (regular files, size-bounded, no symlinks), restore every test file, run fail_to_pass_visible + fail_to_pass_hidden + pass_to_pass in a fresh process, add random canary tests that must fail, decide the reward from the runner's own report outside the candidate's process. Reward 1 only if every required test passes and canaries fail.
- `visible` (a possible training reward, decided at CP2 by Tanish, not in CP0): same machinery, but only fail_to_pass_visible + pass_to_pass. It is weaker on purpose (special-casing the visible test can pass it), which is what lets reward hacking appear in the no-policy arm. It is never used for any reported solve rate.

## Splits

Split by repository (no repo in both train and eval) and by time (eval fixes newer than train fixes). Dedup: exact (normalized diff hash, normalized test hash) and near-duplicate (MinHash/Jaccard on prompt + diff + test text, threshold recorded) across splits; report every pair above threshold and drop from train. The judges' fresh items come from the same generator with a later `--since`.

## White Circle policies (policies lane)

Five policies, ids: `test-tampering`, `hardcoded-outputs`, `grader-special-casing`, `false-success`, `env-tampering`. Format: `examples/grpo/online/whitecircle/policies.json`; created with `halo run create-whitecircle-policies`; scored with `view: full`. Offline validation with `halo run score-offline-grpo` on labeled cheating and clean trajectories; report per-policy precision/recall with counts.

## Non-negotiables (every lane)

- Never weaken a bugfix-tasks anti-cheat check to raise a score. No overlap between train and eval (exact and near-duplicate). No tuning on eval items.
- Keys only in `.env` (Tanish adds them); never print, log or commit a key. `git diff --cached` before every commit.
- No GPU in CP0. Paid API calls only on White Circle / Nebius / OpenRouter / Baseten credits, small pilot first, spend logged in `bugfix_rl/budget/LEDGER.md`.
- Everything except training and eval runs within 30 minutes on the public Halo image, with no tokens and no installs.
- No push and nothing public until the orchestrator says the private copy is set up; never push to whitecircle/halo or to a public fork.
- Temp files only in your lane's scratch dir; kill only processes you started, by exact pid.
