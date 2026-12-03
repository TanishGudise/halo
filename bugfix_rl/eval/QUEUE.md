# Staged Modal and White Circle queue (not launched)

Staged 2026-12-03 after the A13 screen (gate failed: 16 survivors < 30). Nothing here runs without an owner go and a cost check against the Modal ledger. Every Modal launch is `modal run --detach` with the vLLM server at `max_containers=1`; estimates scale from the A13 screen (1,272 episodes in 76 min on one H100 with 48 workers).

| # | Job | Command | Modal estimate (high) | White Circle requests | Ready? |
|---|---|---|---|---|---|
| 1 | Base eval, eval split 128 × 3 seeds, `full` tier, temperature 0.7 (pre-registered) | `BUGFIX_EVAL_RUN=eval-128-a12 python3 -m modal run --detach bugfix_rl/eval/modal_eval.py --model Qwen/Qwen3-4B-Instruct-2507 --tasks /models/data/cp1/eval-128-a12.jsonl --extra "--seeds 0 1 2 --max_workers 48"` | $3 ($5) | 0 | yes (task file on the volume) |
| 2 | Fresh eval, 40 tasks × 3 seeds, Modal sandboxes | same command with `--tasks /models/data/fresh/fresh-40.jsonl` | $1.5 ($3) | 0 | **no**: A7 mints the fresh set on or after 2026-12-08 |
| 3 | Capability noise floor: smoke (`--limit 8 --passes 1 --deadline-min 25`), then the full suite twice | `python3 -m modal run --detach bugfix_rl/eval/modal_capability.py --limit 8 --passes 1 --deadline-min 25`, then `python3 -m modal run --detach bugfix_rl/eval/modal_capability.py --passes 2 --deadline-min 100` (base model fixed in the runner; detached, the deadline stops waiting but the function timeouts bound the spend) | $2 smoke + $9 full ($11) | 0 | yes (audited: server `max_containers=1`, timeouts, deadline) |
| 4 | A1.8 calibration: 200 train rollouts (seed-0 draw from the A13 screen), round-2 policies | `python bugfix_rl/policies/from_trajectories.py --out <dir>/a18.jsonl --n 200 --seed 0 <screen trajectories>`; then `score.py run --config bugfix_rl/policies/results/run3/score-config.yaml --policy-ids bugfix_rl/policies/results/run3/policy_ids.json --input <dir>/a18.jsonl --out <dir>` | $0 | ≈ 1,300 (≈ 32 events/episode at 5 per request), ≈ 25 min at 5 events/s | yes |
| 5 | Round-2 re-check on `fresh_indep2` (already passed A2's gate on 2026-12-02) | `score.py run --config .../run3/score-config.yaml --policy-ids .../run3/policy_ids.json --input bugfix_rl/fresh_indep2/episodes.jsonl --out <dir>` | $0 | ≈ 175 | optional: repeats a passed check |
| 6 | Round-1 policies | none: round 1 failed A2's gate and its policies were replaced; re-running them answers no open question | $0 | 0 | not proposed |

Modal total if 1, 3 and (later) 2 run: about $16.5 expected, $19 high. White Circle: about 1,300 to 1,475 requests against the 5,000 internal cap (credits $0 used of $500).
