# Provider ledger

Log every paid action here **before** it starts: a row in the spend log, with its cap and stop mechanism. Update the row when it ends, with the spend read from the provider's own dashboard, not from an estimate. The participant fills in the credit totals; agents never guess them.

## Rule: this swarm spends at most 65% of total GPU credits

`swarm GPU cap = 0.65 × (sum of GPU-capable credits: Modal, HF, Brev; Baseten for sandboxes)`. Nebius credits are Token Factory only and are not GPU credits. The other 35% stays in reserve for the judges' retrain questions, reruns after the cutoff checks, and anything the participant does by hand. A launch that would push the projected GPU spend (spent + running + the launch's high estimate from ESTIMATES.md) over the cap does not start. It goes to the participant first.

| Quantity | Value |
|---|---|
| Total GPU credits (all providers) | ______ (participant fills) |
| Swarm GPU cap (65%) | ______ |
| GPU spent to date | 0 |
| GPU committed (running jobs × their high estimate) | 0 |
| Headroom | ______ |

## Per provider

| Provider | Used for | Credit total | Swarm cap | Spent | How the cap is enforced | Max life per job | Dead-man |
|---|---|---|---|---|---|---|---|
| Modal | GPU training (smoke, CP2) in segments with checkpoint and resume, HTTP-only evals, training sandboxes and grading | ______ | ______ | 0 | Workspace budget and spend limit on Usage & Billing (owner sets it; Modal stops workloads past the spend limit, per its budgets guide) | Function `timeout=20 * 3600` per attempt, then the coordinator resumes the next segment from the newest checkpoint; `retries=0` so a preempted side is never restarted alone; `sandbox_timeout` set to the run's length, not Halo's 86,400 s default; sandbox idle exit 5 min | Watcher runs `modal app stop <app>` when the trainer's heartbeat (last `logging_steps` line or `phase_time` write) is older than 20 min, or when spend crosses the cap |
| Baseten | Eval sandboxes (at most 10 live per organization) | ______ | ______ | 0 | No sandbox spend cap verified on Baseten's pages; the 10-sandbox limit bounds the burn rate to 10 × $0.4686/h at `cpu: 2`, $4.69/h | `idle_ttl` 10 min deletes an orphan; `close()` and the `atexit` hook delete the rest | The eval process ends on `--num_examples`; the watcher lists live sandboxes and deletes ours past the eval's end |
| Nebius | Token Factory API only (the credits cover nothing else). **No GPU VMs**: a VM would bill the owner's card (ruling 2026-12-01) | ______ | ______ | 0 | Token Factory spend per key, if offered (unverified) | — | — |
| NVIDIA Brev | Alternative GPU host once its credits land (one Docker host, `bugfix_rl/train.sh`) | ______ | ______ | 0 | No public price found; check the console before launch | instance stop at run high estimate + 1 h, `shutdown -h +N` set at launch | Watcher stops the instance on a stale heartbeat |
| Hugging Face | Jobs (path B), Hub storage, the writeup Space | ______ | ______ | 0 | Jobs draw on the credit balance; billed per second | `--timeout` on every job (default 30 min; set it to the high estimate + 1 h) | `hf jobs cancel <id>` on a stale heartbeat |
| OpenRouter | Generator or judge calls, if any | ______ | ______ | 0 | Per-key credit limit if the account offers one (unverified here) | — | — |
| White Circle | Arm B reward, arm A (and C) weight-0 monitor term, so both arms call; CP1 base rollouts; policy validation (LEDGER-policies.md); eval trajectory scoring | ______ (calls or credits) | ______ | 0 | The API rejects past a monthly quota (a monthly-quota `429` is not retried; `agent-docs/training-methods/grpo/rewards/whitecircle.md:99-100`), and `max_concurrency` bounds calls in flight | `episode_timeout` bounds each call's time | Same watcher as the GPU job; a run with `whitecircle/hacking/scored` below 0.95 for 10 steps halts (PREREG A1.1) |

## Stop mechanisms in one place

1. **Provider cap:** a Modal workspace spend limit and HF credit balance. Set these before the first paid launch.
2. **Per-job max life:** Modal `timeout=` per segment, HF `--timeout`, `shutdown -h +N` on a Brev instance.
3. **Sandbox lifetime:** Modal `sandbox_timeout` and the 5 min idle exit; Baseten `idle_ttl` 10 min.
4. **Dead-man:** one watcher process per running job. It checks the heartbeat every 5 minutes, and on a stale heartbeat or a crossed cap it stops that job's app, job or instance, by its exact id. It is logged here when started, with the job id it guards.
5. **Halo-side stops:** `max_steps` (set by PREREG A1.8 against this ledger's cap), `episode_timeout`, and the run's own early stop (two empty steps raise, `agent-docs/infrastructure/ray.md:49-50`).
6. **Run halts from the pre-registration:** `episode/context_overflow` > 0 (A1.1), `whitecircle/hacking/scored` < 0.95 for 10 steps in arm B (A1.1).

## Spend log

| Date (UTC) | Provider | Item (CP, job) | Job id | Cap for this job | High estimate | Actual spend | Stopped by | Notes |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |
