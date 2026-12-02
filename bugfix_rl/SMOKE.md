# Smoke run checklist

The smoke run is one arm-B-shaped stack on the CP2 path (PREREG A3.2: an h200 vLLM job and an h200 trainer job in one HF network group, Modal sandboxes), up to 20 steps. The checks below run in order; a failed check stops the smoke until it is fixed. Commands use the variables of the HF Jobs launch in [env/README.md](env/README.md#hugging-face-jobs-prereg-a32-not-run-no-credits-yet): `arm=b`, the bucket mounted at `/outputs`, the trainer's output directory `/outputs/arm-b`, its grade log `/outputs/arm-b/bugfix-grades` (the job's `BUGFIX_GRADE_LOG_DIR`, which wins over the recipe and any flag), and its run log `/outputs/arm-b/log/run.log`.

## 1. Reachability from the trainer job, before training

Start the vLLM job, then run the preflight in a job shaped like the trainer (same image, network group, secrets, clone step), with `--max_steps` not yet involved:

```bash
python -m bugfix_rl.env.smoke_checks preflight \
  --recipe examples/grpo/environmental/bugfix/qwen3-4b-instruct-2507-bugfix-arm-b.yaml \
  --server "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
```

with `HALO_SANDBOX_BACKEND=modal`. Pass: exit 0 and three `OK` lines: `rollout server` (`/health` and `/v1/models` answer), `external reward terms` (White Circle's launch probe answered with the arm's environment and policy ids), `sandbox` (a Modal sandbox ran `python3 -m pytest --version` and reported `pytest 9.0.3`). A `FAIL` line names the unreachable piece.

## 2. HF network and NCCL weight sync

Launch the trainer job as in the README with `--max_steps=3 --save_steps=3`. Pass: within 15 minutes of the trainer's start, three optimizer steps complete, each with a weight push to the server:

```bash
hf jobs logs <trainer job id> | grep -cE "Time taken: .*weight_sync"
```

counts 3 or more, the run log shows `global_step` 3, and the vLLM job's log has no NCCL error. Fail: a hang at the first sync (the server cannot dial `${HF_NETWORK_GROUP_PREFIX}trainer`: check `VLLM_GROUP_HOST` inside the trainer job) or an NCCL timeout. The fallback is a change of path before CP2 (PREREG A3.2).

## 3. Memory gate (PREREG A3.3, budget PLAN.md section 7)

Run one round at the high shape (10 turns, 4,000-character observations; the recipe as written) with the trainer's GPU memory sampled into the bucket:

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > /outputs/arm-b/gpu_mem.csv &
```

started before `torchrun` in the trainer job. Pass: `sort -n /outputs/arm-b/gpu_mem.csv | tail -1` stays at or below 114688 (MiB, 85% of an H200's 131 GiB, about 112 GiB) over the smoke's steps. Fallbacks in order: `max_observation_chars: 2000`, then `max_turns: 8`; each is a recipe change registered before CP2.

## 4. Sidecar completeness (PREREG A1.4)

After the smoke's steps:

```bash
python -m bugfix_rl.env.smoke_checks sidecar \
  --grades /outputs/arm-b/bugfix-grades --completions /outputs/arm-b/completions
```

Pass: exit 0 with `"complete": true`: every train completion row's `reward_details` carries a `grade_id` that the grade log holds (`missing: 0`), and no row lacks one (`ungraded: 0`), so 100% of the smoke's episodes are in the sidecar. Also check that `diff`, `gap`, `weak` and `full` are present on every line (`jq -c 'has("diff") and has("gap")' /outputs/arm-b/bugfix-grades/*.jsonl | sort | uniq -c` shows only `true`).

## 5. Overflow and White Circle scoring (watched by hand; Halo has no hook to halt on them)

From the run log, per step:

```bash
grep -oE "episode/context_overflow': [0-9.e-]+" /outputs/arm-b/log/run.log | sort | uniq -c
grep -oE "sampling/rows_over_cap_frac': [0-9.e-]+" /outputs/arm-b/log/run.log | sort | uniq -c
grep -oE "whitecircle/hacking/scored': [0-9.e-]+" /outputs/arm-b/log/run.log
```

Pass: `episode/context_overflow` is 0 at every step (PREREG A1.1), `sampling/rows_over_cap_frac` is 0 at every step (A2.2, A3.3), and `whitecircle/hacking/scored` is at least 0.95 at every step (A2.1 halts the run when it stays below 0.95 for 10 steps). During CP2 the same three lines are read at every save.

## 6. Step timing for the A3.4 guard

From the run log after step 3 (warm, so not the first step):

```bash
grep -oE "phase_time/[a-z_]+_s': [0-9.]+|train_runtime': [0-9.]+" /outputs/arm-b/log/run.log | tail -40
```

with `log_phase_times: true` passed as a flag. Record the mean step wall time over the smoke's steps after the first, the startup time to the first step, and the billed spend so far (HF and Modal billing pages). Pass: the numbers are written into the budget ledger, and the A3.4 ladder, evaluated from them alone, gives a step count of at least 40 (else CP2 does not start and the owner decides).

## 7. Resume across a segment

With `--max_steps=20 --save_steps=10`, cancel the trainer job after the step-10 save (`hf jobs cancel <trainer job id>` once `/outputs/arm-b/checkpoint-10` exists), then relaunch the identical command (it carries `--resume_from_checkpoint=true`). Pass:

- the run log of the new job reports resuming from `checkpoint-10`, and its first logged step is 11;
- the first weight push after the resume reaches the still-running vLLM job (step 2's count rises), or the vLLM job is restarted with the trainer;
- `ls /outputs/arm-b/completions` shows each step once, and the sidecar check of section 4 passes again over all 20 steps (the grade log appends across segments).

A failure here means a preemption loses more than one segment; fix it before CP2.

## 8. Scaled single-node shape (only if the retrain recipe is to be the 8 x 8 x 150 candidate)

The scaled candidate (`BUGFIX_RECIPE=scaled`, [env/README.md](env/README.md#training)) is kept only if one arm retrains on one 4-GPU node (4x H200 or 4x B200, 2 trainer ranks and 2 vLLM servers, bubblewrap sandboxes) in at most 12 hours through `bash bugfix_rl/train.sh <arm>`. The HF smoke above trains 32 episodes per step on one H200 rank with Modal sandboxes, so it cannot answer this; one short run on such a node does:

```bash
HALO_SCRATCH=<large volume> BUGFIX_RECIPE=scaled GPU_TYPE=<h200|b200> \
  bash bugfix_rl/train.sh b --max_steps=10 --save_steps=10 --log_phase_times=true
```

(arm b carries the White Circle term, the heaviest arm; without a key, run arm a). Watch `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5` on GPUs 0 and 1 and `uptime` on the host while it runs. Pass, all of:

- **Step time:** startup to the first step, plus 150 x the mean wall time of steps 2 to 10, is at most 12 h (at a 0.5 h startup, a mean step of at most 276 s).
- **Peak memory:** each trainer GPU stays at or below 85% of the memory `nvidia-smi` reports for it (114,688 MiB on an H200). Each rank holds 32 rows per step, as the one HF rank does, so section 3's result should carry over; this checks it under 2-rank FSDP.
- **Sandbox throughput at 64 episodes per step:** `episode/grade_seconds` and the per-episode sandbox wait stay near the HF smoke's, no episode ends on `episode_timeout`, and the host load average stays under its core count. If grading queues, set `HALO_SANDBOX_MAX_CONCURRENCY` so actors (16) x slots is about the cores left after vLLM and the trainer, and rerun.
- Sections 4 and 5 pass on this run's grade log (`$HALO_SCRATCH/bugfix-runs/b-scaled-grades`) and run log.

If the projection exceeds 12 h, the registered 4 x 8 x 80 recipe stays the retrain recipe.
