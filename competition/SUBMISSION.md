# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): muse-glimmer-30b-weight-sync-fsdp2
- Best-use tracks: modal, lovable
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: submit/opt-meta

## What changed and why

In short: the trainer streams its weights to the vLLM server through one pre-declared update and a background broadcast thread, instead of one blocking request per chunk. Why it matters: online RL spends less time waiting on weight syncs, and the training forward, backward and optimizer math stay bit-identical to the base commit. Model-agnostic optimizations to Halo's trainer-to-vLLM weight push (db5cca3f..db9e7317), leaving the training forward, backward and optimizer math bit-identical to base_commit. (1) Multi-buffer manifest streaming with a bounded async broadcast worker (halo/weight_sync/clients/vllm.py, halo/weight_sync/transport/packed_broadcast.py, halo/weight_sync/transport/bounded_waits.py, halo/weight_sync/clients/base.py): one /update_weights RPC pre-declares up to 64 GiB of weights instead of one synchronous RPC per 1 GiB chunk, the session open (/pause + /start_weight_update) overlaps the first gathers, a strictly joined per-sync worker thread runs the NCCL broadcasts, and the packed geometry is set by HALO_WEIGHT_SYNC_PACKED_MB and HALO_WEIGHT_SYNC_PACKED_BUFFERS, which the trainer sends to the engine at /init_weight_transfer_engine. (2) Direct-to-buffer FSDP2 gather (halo/trainers/grpo/rollout/weight_gather.py, halo/trainers/grpo/rollout/weight_push.py): each batch of 1D Shard(0) parameters is gathered with grouped point-to-point sends straight into its slot of the packed send buffer on the forwarding rank (HALO_WEIGHT_SYNC_DIRECT_GATHER, on by default), batches are cut where the packed vLLM buffers close so packing copies nothing, and gathers run ahead of the batch being sent up to a byte cap (HALO_WEIGHT_SYNC_DENSE_AHEAD_MB) and the free memory. (3) Bit-exact incremental dirty-skip (halo/trainers/grpo/rollout/weight_dirty_tracker.py): rank-agreed parameter _version/storage fingerprints across confirmed pushes to the same live vLLM session skip unchanged tensors (on Muse-Glimmer-30B, 809 of 1,436 dense parameters every step after the first), with atomic reload groups and a full push on the first sync, after any failure and after a server restart. (4) Fewer round trips at the sync boundary: the engine identity read runs during the dirty-skip vote, each manifest slice's declaration is encoded once and reused, the static sync layout is cached, and the flush-error and session-rotation checks share one all_reduce. (5) Wave 2 (774c449d): on a training round the next push's engine open (identity read, /pause, /start_weight_update) starts right after generation, alongside the loss, backward and optimizer step, and the push adopts it; it is HTTP only and reads no tensor (HALO_WEIGHT_SYNC_EARLY_OPEN, on by default, governs when a synchronous push opens the update). Each gather batch lands in one coalesced slab through 128-bit Triton pack and scatter kernels with a scoped scratch buffer, so no batch allocates; the topology and manifest are cached, the exit vote is one pinned host all_reduce, and Python's thread switch interval is lowered while a push streams and restored after (halo/weight_sync/clients/vllm.py, halo/trainers/grpo/rollout/weight_gather.py, weight_push.py). (6) Wave 2b (db9e7317): the packed broadcasts run on default-priority streams with a 3-buffer ring that matches vLLM's 3-buffer receive ring, which removes a bimodal drain where most steps serialized the NCCL send and the engine's load (halo/weight_sync/clients/vllm.py, halo/weight_sync/transport/packed_broadcast.py). On muse-glimmer-30b-weight-sync-fsdp2 (3x B300) the official 3-repeat compare.py rl lock measured 1.47 -> 6.38 syncs/s (4.3465x) with every kit check passing. Its interleaved base ran faster than the e543473e lock's (1.47 vs 0.89 syncs/s), so the gain is quoted against this lock's own base; head to head across the two locks, a push went from 0.326 to 0.157 s.

## Result

`compare.py` on the reference row `muse-glimmer-30b-weight-sync-fsdp2`, 3 interleaved repeats per side, seed 42, 3 GPUs (head `db9e7317e0ad`). Headline weight pushes per second, 1 / the median seconds per push, over steps 3 to 20, by each run's event file: 1.47 without the change, 6.38 with it (syncs/s).

| Point | Base syncs/s | Head syncs/s |
|---|---|---|
| steps 3 to 20 | 1.47 | 6.38 |

The `result:` block as `compare.py report` printed it, unchanged (`competition/artifacts/opt-meta/compare-report.txt`):

```yaml
result:
  metric: weight pushes per second, 1 / the median seconds per push, over steps 3 to 20, by each run's event file
  unit: syncs/s
  repeats: 3
  seed: 42
  baseline: 1.47
  value: 6.38
  conditions: 'reference row muse-glimmer-30b-weight-sync-fsdp2 (scripts/benchmarks/reference/rows.yaml), 20 steps on 3 GPUs,
    each launch scored by rl_metrics.py, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain
    4.3465 (+334.65%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as
    1.0 (none). Not measured: none. Checks passed on every repeat: workload, reward, logprob_gap, generation_length.'
  points:
  - label: steps 3 to 20
    baseline: 1.47
    value: 6.38
```

## How to reproduce

Start a fresh `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` server on GPU 0 per `scripts/benchmarks/reference/rows.yaml` (`muse-glimmer-30b-weight-sync-fsdp2`), wait for `/health`, then run on GPUs 1 and 2:

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml --output_dir=checkpoints/opt-meta-sync-$(date +%s)
```

Each launch writes a new git-ignored directory `checkpoints/opt-meta-sync-<unix time>`. It needs 3x B300. In the lock a head launch took 7.7 minutes at the median from server start to its score; the README notes that four launches of this row take more than 30 minutes.

## What it builds on

Nothing beyond Halo at `base_commit` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and its existing dependencies (PyTorch, NCCL, vLLM 0.32.0).

## Limits

- Measured on 3x B300 only; in the lock nvidia-smi peaked at 248.8 GiB on the vLLM GPU and 231.1 GiB on a trainer GPU, and H100, H200, B200, multi-node and SGLang were not benchmarked on this row.
- Manifest streaming and the direct gather target vLLM's packed NCCL receiver; SGLang and `fp8_block` pushes take the existing path, and `HALO_WEIGHT_SYNC_DIRECT_GATHER=0` restores the coalesced broadcast.
- Dirty-skip relies on PyTorch `_version`/storage tracking (call `clear_confirmed_sync_state` after an out-of-band `.data` write); the first sync always pushes every parameter.
- The engine open is pre-opened during the training step on training rounds and opens in line on others (a non-streaming push, a failed pre-open, or a generation that reaches the engine first).
- The packed ring holds 3 buffers by default; `HALO_WEIGHT_SYNC_PACKED_BUFFERS=2` restores the 2-buffer ring.

## Platforms used

| Platform | What ran there and how much |
|---|---|
| Modal | Every 3x B300 measurement for this track (the gates, the bit-exact push test and the official 3-repeat compare.py rl lock); the lock run (db9e7317, 2026-12-12, app ap-umw5ZkXMTx8XIm9Y9LT0Vl) billed $23.39 |
| HuggingFace (not a best-use track) | The scrubbed agent trajectories archive linked in `trajectories` |
| Lovable | The public, sign-in-free results dashboard and writeup for every track (locks, per-phase breakdowns, the trajectories audit) |

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
