# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): muse-glimmer-30b-weight-sync-fsdp2
- Best-use tracks: none
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

Four model-agnostic optimizations accelerate Halo's trainer-to-vLLM weight push while keeping all training forward, backward, and optimizer math bit-identical to `base_commit`. (1) **Multi-buffer async vLLM streaming** (`halo/weight_sync/clients/vllm.py`, `packed_broadcast.py`, `bounded_waits.py`, `clients/base.py`): pre-declares up to 64 GiB per `/update_weights` RPC instead of ~60 sequential 1 GiB RPCs, overlaps `/pause` + `/start_weight_update` with first-buffer gathering, offloads double-buffered NCCL broadcasts onto a bounded per-sync worker thread with zero-copy contiguous views, lowers `bounded_event_sync` polling ceiling to 100 us, and reuses a keep-alive HTTP session for single-shot RPCs. (2) **Pipelined 1 GiB FSDP2 gather** (`halo/trainers/grpo/rollout/weight_gather.py`, `weight_push.py`): coalesces 1D `Shard(0)` FSDP2 parameters into 1 GiB `broadcast_cat_to_rank` collectives pipelined `ahead=2` on `collective_side_stream` and unpacks into contiguous buffers so downstream packing copies zero bytes. (3) **Bit-exact incremental dirty-skip** (`halo/trainers/grpo/rollout/weight_dirty_tracker.py`): tracks rank-agreed `_version`/storage fingerprints across confirmed syncs to the same live vLLM session, skipping untouched sub-towers (809 frozen vision-tower and projector tensors = 3.84 GB on Muse-Glimmer-30B) while preserving atomic reload groups and falling back to 100% full pushes on step 1, failure, or server restart. (4) **Static sync metadata caching and collapsed sync-boundary collectives** (`WeakKeyDictionary` layout cache and single `all_reduce` for flush status + session rotation).

## Result

Official `compare.py rl muse-glimmer-30b-weight-sync-fsdp2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32` on 3x NVIDIA B300 (1 vLLM server GPU + 2 FSDP2 trainer GPUs, `public.ecr.aws/whitecircle/halo:blackwell` and `halo:vllm-0.32.0`, 20 steps, seed 42, 3 interleaved repeats per side, `kit_modified: false`): **0.939 → 2.96 syncs/s**, a **3.149x (+214.90%)** speedup (median push time **1065.5 ms → 338.4 ms**, +/-1.9 ms spread across head repeats).

| Point | Base syncs/s | Head syncs/s | Speedup | Checks |
|---|---|---|---|---|
| steps 3 to 20 | 0.939 | 2.96 | 3.149x (+214.90%) | workload ok, reward ok, logprob_gap ok, generation_length ok |

- **Per-repeat push medians (steps 3 to 20):** base `1062.9 / 1091.9 / 1065.5 ms` (rewards `0.9236 / 0.9097 / 0.7292`); head `338.4 / 340.0 / 336.1 ms` (rewards `0.8542 / 0.9028 / 0.9792`).
- **Bit-exact live push gate (`test_weight_push_exact.py --family muse_glimmer --backend vllm`, `HALO_TEST_PUSH_EXACT_FRESH=1`):** **10/10 PASS** (`unchanged/max = 0.0`, `unchanged/differ = 0`, `restored_after_scaling/max = 0.0`, `restored_after_the_real_step/max = 0.0`, `server_answers_after_the_close = PASS`).

## How to reproduce

Start a fresh `halo:vllm-0.32.0` server on GPU 0 per `scripts/benchmarks/reference/rows.yaml` (`muse-glimmer-30b-weight-sync-fsdp2`), wait for `/health`, then run on GPUs 1 and 2:

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml --output_dir=checkpoints/opt-meta-sync-$(date +%s)
```

Each launch writes a new git-ignored directory `checkpoints/opt-meta-sync-<unix time>`. Requires 3x B300 GPUs. In the measured run a launch took about 10 minutes with the fresh server's restart (the trainer itself 6.5 to 9.5 minutes, the restart 3.1 to 3.4), on a warm model cache, so the rerun's 2 base + 2 head launches take about 40 minutes. The README lists this row among those whose four launches take more than 30 minutes and allows 2 repeats per side through `competition/relaxed_repeats.py`; the result above is at 3. Score each interleaved base/head launch with `base_commit`'s `scripts/benchmarks/reference/rl_metrics.py grpo-online <launch_dir> --sync --config scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml --gpus 3 --log <launch_dir>/log/run.log --out <launch_dir>/sync_result.json --tree <measured_tree>`, where `<launch_dir>` is that launch's directory, and aggregate 3 repeats per side with `python scripts/benchmarks/reference/compare.py rl muse-glimmer-30b-weight-sync-fsdp2`. The measured run's `result.json` and report are in `competition/artifacts/opt-meta/`.

## What it builds on

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and its existing dependencies (PyTorch, NCCL, vLLM 0.32.0).

## Limits

- Measured on 3x B300 only; Muse-Glimmer-30B peaks at ~192 GiB/trainer GPU (>180 GiB B200), and H100/H200/multi-node EFA/SGLang were not benchmarked on this row.
- Multi-buffer manifest streaming targets vLLM's packed NCCL receiver; SGLang and `fp8_block` pushes fall back to the existing path.
- Incremental dirty-skip relies on PyTorch `_version`/storage tracking (call `clear_confirmed_sync_state` after out-of-band `.data` writes); step 1 always pushes 100% of parameters, and the remaining ~338 ms floor is set by 2-GPU NVLink broadcast plus fixed `halo:vllm-0.32.0` `load_weights`/layerwise-reload time.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @TanishGudise, 2026-12-05
