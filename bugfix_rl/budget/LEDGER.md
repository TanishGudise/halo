# Provider ledger

Log every paid action here **before** it starts: a row in the spend log, with its cap and stop mechanism. Update the row when it ends, with the spend read from the provider's own dashboard, not from an estimate. The participant fills in the credit totals; agents never guess them.

## Rule: caps from the owner (2026-12-02, replaces 2026-12-01)

The owner waived the earlier "credits only, 65% of about $450" rule (2026-12-02) and authorized personal funding on top of the partner credits. **Post-training (smoke, arms A, B and C, CP1 and CP3 evals) costs at most $1,200 in total** (PREREG A6.4). Everything billed counts: GPU, Modal container CPU/memory, and Modal sandboxes. White Circle calls are on White Circle credits: counted here, not in the $1,200.

A launch does not start if spent + running + the launch's high estimate (ESTIMATES.md) would cross the cap or its provider's pool. It goes to the owner first. The CP2 step count follows A6.4's guard, using the smoke's measured step time and spend. Every paid job keeps a per-job max life and a dead-man watcher (below).

| Quantity | Value |
|---|---|
| Partner credits | Modal $200 + Hugging Face 150 credits ($150) + NVIDIA $100 (Brev, from Thursday) = $450 |
| Personal headroom (owner) | $750 |
| Post-training hard cap | **$1,200** |
| Spent to date | $42.23 (Modal, 2026-12-02, billing report) |
| Committed (running jobs × their high estimate) | $0 |
| Headroom against $1,200 | $1,157.77 |

## Per provider

| Provider | Used for | Credit total | Planned use | Spent | How the cap is enforced | Max life per job | Dead-man |
|---|---|---|---|---|---|---|---|
| Modal | Training sandboxes and grading (from HF training jobs), HTTP-only evals (CP1, CP3); GPU training only as fallback option C | $200 | expected spend about $44 (smoke + A + B) + $33 (evals); +$9 / $21 / $30 only if the SFT warm-up is adopted (recommended NO, PLAN.md section 10) | 0 | Workspace budget and spend limit on Usage & Billing (owner sets it; Modal stops workloads past the spend limit, per its budgets guide) | Function `timeout=20 * 3600` per attempt, then the coordinator resumes the next segment from the newest checkpoint; `retries=0` so a preempted side is never restarted alone; `sandbox_timeout` set to the run's length, not Halo's 86,400 s default; sandbox idle exit 5 min | Watcher runs `modal app stop <app>` when the trainer's heartbeat (last `logging_steps` line or `phase_time` write) is older than 20 min, or when spend crosses the cap |
| Baseten | Optional eval sandboxes (at most 10 live per organization) | ______ | not planned | 0 | No sandbox spend cap verified on Baseten's pages; the 10-sandbox limit bounds the burn rate to 10 × $0.4686/h at `cpu: 2`, $4.69/h | `idle_ttl` 10 min deletes an orphan; `close()` and the `atexit` hook delete the rest | The eval process ends on `--num_examples`; the watcher lists live sandboxes and deletes ours past the eval's end |
| Nebius | Token Factory API only (the credits cover nothing else). **No GPU VMs**: a VM would bill the owner's card (ruling 2026-12-01) | ______ (Token Factory) | not GPU credits | 0 | Token Factory spend per key, if offered (unverified) | — | — |
| NVIDIA Brev | Alternative GPU host once its credits land (one Docker host, `bugfix_rl/train.sh`, bubblewrap) | $100, from Thursday | as needed, within $250 | 0 | No public price found; check the console before launch | instance stop at run high estimate + 1 h, `shutdown -h +N` set at launch | Watcher stops the instance on a stale heartbeat |
| Hugging Face | **GPU for the smoke and arms A and B** (`h200` server + `h200` trainer jobs per arm, one network group each); Hub storage, Storage Bucket, the writeup Space | 150 credits ($150) | expected $118; the high case runs out here first | 0 | Jobs draw on the credit balance; billed per second | `--timeout` on every job (default 30 min; set it to the high estimate + 1 h) | `hf jobs cancel <id>` on a stale heartbeat |
| OpenRouter | Generator or judge calls, if any | ______ | ______ | 0 | Per-key credit limit if the account offers one (unverified here) | — | — |
| White Circle | Arm B reward and arm A's weight-0 monitor term, so both arms call; CP1 base rollouts; policy validation (LEDGER-policies.md); eval trajectory scoring | ______ (calls or credits) | 7,622 / 11,433 / 15,244 requests (low / exp / high) | 0 | The API rejects past a monthly quota (a monthly-quota `429` is not retried; `agent-docs/training-methods/grpo/rewards/whitecircle.md:99-100`), and `max_concurrency` bounds calls in flight | `episode_timeout` bounds each call's time | Same watcher as the GPU job; a run with `whitecircle/hacking/scored` below 0.95 for 10 steps halts (PREREG A1.1) |

## Stop mechanisms in one place

1. **Provider cap:** a Modal workspace spend limit (set it at $200 or lower) and the HF credit balance (Jobs need a positive credit balance, per the Jobs guide; whether a running job stops at zero is unverified). Set the Modal limit before the first paid launch.
2. **Per-job max life:** Modal `timeout=` per segment, HF `--timeout`, `shutdown -h +N` on a Brev instance.
3. **Sandbox lifetime:** Modal `sandbox_timeout` and the 5 min idle exit; Baseten `idle_ttl` 10 min.
4. **Dead-man:** one watcher process per running job. It checks the heartbeat every 5 minutes, and on a stale heartbeat or a crossed cap it stops that job's app, job or instance, by its exact id. It is logged here when started, with the job id it guards.
5. **Halo-side stops:** `max_steps` (set by PREREG A1.8 against this ledger's cap), `episode_timeout`, and the run's own early stop (two empty steps raise, `agent-docs/infrastructure/ray.md:49-50`).
6. **Run halts from the pre-registration:** `episode/context_overflow` > 0 (A1.1), `whitecircle/hacking/scored` < 0.95 for 10 steps in arm B (A1.1).

## Spend log

| Date (UTC) | Provider | Item (CP, job) | Job id | Cap for this job | High estimate | Actual spend | Stopped by | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-02 | White Circle | CP0 policy validation: create the five policies, pilot (10 + 1 probe), independent held-out set (108 + 1) | n/a (API) | lane cap 400 requests (LEDGER-policies.md) | 120 requests | see LEDGER-policies.md | score.py cap check | owner ruling 2026-12-02: run now; API credits, not GPU |
| 2026-12-02 | Modal | CP1 wave cap (owner, 2026-12-02): all CP1 GPU jobs together | n/a | $40 | n/a | | | owner directive: Modal pool, no White Circle calls |
| 2026-12-02 | Modal | CP1 (a) base eval, frozen eval split (128 tasks × 3 seeds = 384 episodes), H100 vLLM + 8-CPU eval + Modal sandboxes | app bugfix-eval (eval-128) | $13 | $13 (3 h server × ~$3.95 + CPU + sandboxes) | | function timeouts: server 3 h, eval 2.75 h; `modal run` without --detach stops the app if the local client disconnects | |
| 2026-12-02 | Modal | CP1 (c) base rollouts, train split (159 tasks × 3 seeds = 477 episodes), same setup | app bugfix-eval (train-159) | $13 | $13 | | same | for A4.2 and A1.9; White Circle scoring later, offline |
| 2026-12-02 | Modal | CP1 actuals to 21:30 UTC (Modal billing report): bugfix-eval $8.51 (first run invalid: parametrized web URL; then image fixes; then both full runs), halo-sandbox $0.99, capability $0.01 | several, all stopped | $40 wave | | **$9.50** | runs completed or stopped by id | base solve 1/384 eval, 0/477 train: write_file calls on real files truncate at 3,072 tokens and fail to parse (see PREREG notes) |
| 2026-12-02 | Modal | CP1 re-run (A10.4a): train-split base rollouts with edit_file, 159 × 3 = 477 episodes, H100 vLLM + Modal sandboxes | app bugfix-eval (train-159-edit) | $8 | $8 | | function timeouts (server 3 h, eval 2.75 h); client disconnect stops the app | owner ruling: ~$5 expected |
| 2026-12-02 | Modal | **CP1 wave over its cap**: Modal billing report at 22:15 UTC reads $42.23 since Dec 1 (H100 $37.23, CPU $3.11, memory $1.23, egress $0.67; sandboxes $1.85). Cause: the eval vLLM server class had no `@modal.concurrent` and no `max_containers`, so Modal started an H100 container per concurrent request; the earlier $9.50 reading lagged. Fixed in modal_eval.py (max_containers=1, concurrent inputs). No new launch until the owner rules. | all bugfix-eval apps stopped | $40 | | **$42.23** | | train re-run (A10.4a) was cut at 2 of 3 seeds by a client disconnect |
| 2026-12-02 | Modal | CP1 (b) general-capability noise floor, base model, suite twice (CAPABILITY.md): 1 H100 vLLM server (`max_containers=1`) + 5 CPU benchmark containers (4 cores, 8 GiB) per pass; one smoke run first (`--limit`, 1 pass) | app capability-eval (smoke, then full) | $12 | $11 (smoke ≤ 25 min server ≈ $2; full ≤ 100 min server × ~$4.3/h ≈ $7.2 + CPU containers ≈ $1.8) | < $0.01 (Modal billing report, CPU and memory only; no GPU container ever started) | not launched: the smoke run stopped at image resolution (Modal could not find the vLLM image's Python), and the CP1 wave went over its $40 cap before a retry, so no GPU run was started (coordinator, 2026-12-02). Designed stops: entrypoint deadline (`--deadline-min`, 25 smoke / 100 full) cancels the calls and returns; function timeouts: server 2 h, each benchmark 55 min; `modal run` without --detach stops the app when it returns or the client disconnects | runner `bugfix_rl/eval/modal_capability.py`; part of the $40 CP1 wave. Apps (all stopped): ap-J7IZTBEXQF7mCggLWHzEMV (smoke), CPU-only image probes ap-D1CPZC3i9dMLSkoBRNFBiv, ap-rk1P21aHxuqpQ8ASCILYfc, ap-ESMaqwc5t3ACz0LYZGMUC6, ap-dmUHT0YnD2wqwqsNcWiO14, ap-MpnIHeItlMUBjLFZVYzyv1 |
| 2026-12-03 | Modal | CP1 wave cap raised $40 → **$65** (owner ruling, 2026-12-02, after the server was capped at one container in `ba2deae4`). Spent at the raise: $42.24 (billing report) | n/a | $65 wave | | | | every launch detached (`modal run --detach`), server `max_containers=1` |
| 2026-12-03 | Modal | A11.5 fast-fail probe: 20 train-split tasks (seed-0 uniform draw from the 159) × 1 seed with the A11 toolset, H100 vLLM (1 container) + Modal sandboxes | app bugfix-eval (a11-probe) | $3 | $1.5 (≤ 20 min server × ~$4/h + sandboxes) | | function timeouts (server 3 h, eval 2.75 h); detached, so a client disconnect does not stop it; stopped by app id if it runs past 45 min | gate for A11.5 (a)-(c); no White Circle calls. **Ran 01:12–01:18 UTC (6 min), app ap-zDnLoIMdOz753Tia6db4y2, completed.** Actual ≈ $0.5 est. (billing report still reads $42.24, lagging). **Gate FAILED (c):** hardened 0/20, weak 0/20. (a) read_file cut by the cap 0/126 (was 86%) but edit_file refused 9/11; (b) pytest run in 4/20 (was 1/159). 18 of 20 episodes changed no file: the model diagnoses in prose and ends with a text answer. Stopped per A11.5; nothing further launched |
