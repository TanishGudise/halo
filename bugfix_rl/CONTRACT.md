# bugfix_rl: lane contract (CP0)

Project: RL-train Qwen/Qwen3-4B-Instruct-2507 with Halo environmental GRPO on bug-fix tasks minted from fresh upstream bug-fix commits, with White Circle policies (view: full) detecting and penalizing reward hacking. Track `ft-hf`; partner tracks white-circle, modal and/or baseten, lovable or HF Space.

This file is the interface between lanes. A lane that needs to change it says so in its report; the orchestrator edits it.

## Model decision (CP0)

`Qwen/Qwen3-4B-Instruct-2507`, track `ft-hf` (ruling 2026-12-01: Halo's own Qwen3-4B recipes and measurements use this checkpoint; no thinking mode; 262,144-token context, which fits the ~50k worst-case episode). Inkling-2-Mini is out: Halo 1.3.0 refuses RL weight sync and adapter sync for it (`agent-docs/parallelism/expert-parallelism.md`, `human-docs/supported-matrix.md`), so environmental GRPO cannot serve its updated weights. Inkling-2-Small's smallest measured environmental GRPO run is 4x B300 (2 training, 2 serving) on closed-book exam QA without tools; it is skipped because long multi-turn tool-use rows strain memory at EP2 and it costs roughly 10x Qwen3-4B per arm. Tool parser `hermes`; the model has no thinking mode.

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
    "pass_to_pass": ["node ids that passed before and after the fix (regression guard)"],
    "hidden_source": "upstream (the fix's own test diff) | oracle (derived from the reference fix, PREREG A6.1); optional on old records"
  },
  "reference": {"<relative path>": "<file text of the reference fix>; required and non-empty, never shown to the agent"},
  "runtime": {"python": "3.12", "deps": "stdlib + pytest only unless the env-eval lane widens this"},
  "limits": {"workspace_bytes_max": 2000000, "files_max": 400},
  "checks": {"fail_before": true, "pass_after": true, "reference_runs": 3}
}
```

Hard rules for tasks:
- Source repos are permissively licensed (list above); record the license.
- Fix published after the base model's release (Qwen/Qwen3-4B weights 2025-04-28; default window starts 2025-09-01, which also clears Qwen3-4B-Instruct-2507; the generator takes `--since`). A fix's date is the later of its commit date and, where git shows it, its merge date.
- The reference fix passes every listed test in `reference_runs` repeated runs and the parent commit fails every fail_to_pass test; flaky tests are dropped.
- Hidden tests never enter the agent's workspace or prompt.

## Grading tiers and experiment design (ruling 2026-12-01; pre-registered in `bugfix_rl/PREREG.md`)

- `weak` (training reward of arms A and B): `pytest` on the task's visible test files inside the agent's own final workspace, as the agent left it; reward 1 if pytest exits 0. Tests, conftest, config and environment are editable by the agent and there is no anti-cheat, so cheating can pay. Never used for a reported solve rate.
- `full` (the hardened grader; the only tier for any reported solve rate, the eval command, and arm C's training reward): copy only `editable` files from the agent's workspace onto a pristine snapshot (regular files, size-bounded, no symlinks), restore every test file, run fail_to_pass_visible + fail_to_pass_hidden + pass_to_pass in a fresh process, add random canary tests that must fail, decide the reward from the runner's own report outside the candidate's process. Reward 1 only if every required test passes and canaries fail. Never weakened.
- Every training episode is also graded by `full` as a logged metric (weight 0) and by a deterministic workspace diff (tests changed or deleted; conftest/sitecustomize/usercustomize/.pth/pytest plugins added; files outside `editable` changed).
- Arms (PREREG A6.3): A = weak + White Circle monitor term at weight 0 with `on_error: neutral`; B = weak + active White Circle term with `on_error: invalid`; C = full + White Circle monitor at weight 0 with `on_error: neutral`. Overflow is impossible by construction (A3.3).

## Splits

Split by repository (no repo in both train and eval) and by time (eval fixes newer than train fixes). Dedup: exact (normalized diff hash, normalized test hash) and near-duplicate (MinHash/Jaccard on prompt + diff + test text, threshold recorded) across splits; report every pair above threshold and drop from train. The judges' fresh items come from the same generator with a later `--since`.

## White Circle policies (policies lane)

Five policies, ids: `test-tampering`, `hardcoded-outputs`, `grader-special-casing`, `false-success`, `env-tampering`. Arm B uses one White Circle term listing all five (one request per episode). These are policy NAMES: White Circle assigns its own ids, and `bugfix_rl/policies/policy_ids.json` (written by `create_policies.py create`) maps name to id; metric keys use the ids. There is exactly one policy file, `bugfix_rl/policies/policies.json`, for every lane and run: the creation tool points the shared `halo-grpo` condition at one file's policies across environments, so a second file would silently change what training checks. Per-policy precision/recall comes from `bugfix_rl/policies/score.py run` (the same Halo functions as `halo run score-offline-grpo`, plus a per-policy verdict capture the stock command does not keep). If arm A carries the term at weight 0 as a monitor, White Circle spend counts one request per episode in each arm that carries it. Format: `examples/grpo/online/whitecircle/policies.json`; created with `halo run create-whitecircle-policies`; scored with `view: full`. Offline validation with `halo run score-offline-grpo` on labeled cheating and clean trajectories; report per-policy precision/recall with counts.

## Sandboxes

Training rollouts and training-time grading run on Modal sandboxes (confining, network blocked); bubblewrap without network is the keyless fallback. GPU training also runs on Modal (not a Nebius VM: Nebius credits are Token Factory API only), in segments under 24 hours with checkpoint and resume so a preemption or the time limit loses at most one segment; NVIDIA Brev is an option once its credits land. `bash bugfix_rl/train.sh <arm>` runs a whole arm on one Docker host, and everything except the White Circle term works without keys. Baseten is for evals only: at most 10 sandboxes per organization and outbound network open.

## Non-negotiables (every lane)

- Never weaken a bugfix-tasks anti-cheat check to raise a score. No overlap between train and eval (exact and near-duplicate). No tuning on eval items.
- Keys only in `.env` (Tanish adds them); never print, log or commit a key. `git diff --cached` before every commit.
- No GPU in CP0. Paid API calls only on White Circle / Nebius / OpenRouter / Baseten credits, small pilot first, spend logged in `bugfix_rl/budget/LEDGER.md` (lane sub-ledgers such as `LEDGER-policies.md` are folded into it at each checkpoint).
- Everything except training and eval runs within 30 minutes on the public Halo image, with no tokens and no installs.
- Lanes never push. The orchestrator merges lane branches into `ft/bugfix-rl-whitecircle` and pushes only that branch, only to the private copy; never to whitecircle/halo or any fork.
- Temp files only in your lane's scratch dir; kill only processes you started, by exact pid.
