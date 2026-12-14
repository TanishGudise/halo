# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: modal, lovable
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: submit/opt-gpt-oss

## What changed and why

In short: gathered weights go straight into reusable send buffers and stream to the vLLM server in a buffered broadcast pipeline. Why it matters: each weight push to vLLM takes less time, and the pushed weights are bit-exact. Six model-agnostic optimizations to Halo's EP2 trainer-to-vLLM weight-sync path (db5cca3f..55bd7412) against unmodified public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0. The pushed weights are bit-exact (the live exact-push gate passes 10/10), and the lock's workload, reward, logprob_gap and generation_length checks pass on every repeat, leaving training forward, backward, and optimizer math unchanged: (1) Direct-to-slab EP2 gather with packed-boundary alignment (halo/trainers/grpo/rollout/weight_gather.py, halo/trainers/grpo/rollout/weight_push.py; 9d2eb381, d9677a8a, 12a129cc, 1a2184e1): writes gathered dense and EP2 expert weights directly into reusable pinned slabs via _PackedBufferSlabCursor, globals_close_cleanly, and coalesced _copy_prefix_into_slab() (6.5x fewer prefix copy launches), streaming layers in ascending size order aligned to vLLM 0.32.0 packed buffer boundaries for zero torch.cat copies across 1-4 GiB buffers. (2) Triple-buffered 1024 MiB async NVLink broadcast pipeline (halo/weight_sync/clients/vllm.py, halo/weight_sync/transport/packed_broadcast.py, halo/weight_sync/transport/bounded_waits.py, halo/distributed/rank_uniform_env.py; 9d2eb381, d9677a8a, 7a11d6a3): pre-declares up to 64 GiB per /update_weights manifest RPC, offloads triple-buffered NCCL broadcasts to a strictly joined per-sync worker with zero-copy contiguous views, enforces rank-uniform packed cuts, caps pre-gather queue depth to 20% free VRAM, and lowers bounded_event_sync polling ceiling to 100 us. (3) Fresh per-push engine identity prefetch and guaranteed teardown (halo/weight_sync/clients/base.py, weight_push.py; d9677a8a, 27853192): hides engine identity RPC latency while preventing stale identity reuse across server restarts. (4) Bit-exact incremental dirty-skip and queue wait diagnostics (halo/trainers/grpo/rollout/weight_dirty_tracker.py, vllm.py, weight_push.py; 3b1aff17, 12a129cc): tracks rank-agreed _version/storage fingerprints with automatic full-sync fallback and logs producer_wait vs sender_wait timers. On 55bd7412 (gate train logs, 3 head launches on Modal 3x B300, medians over steps 3 to 20) a push takes 181-182 ms and sender_wait is 25-26 ms: with the open now pre-opened, vLLM waits about 21-25 ms for the trainer's first gathered buffers, so the gather is back on the critical path (1a2184e1, where the open hid it, measured 0.3 ms). The 3-repeat lock's head ran 5.47 syncs/s, 15.3% above 1a2184e1's locked head (4.74); its base also ran 12.8% faster, so the gain over base rose 2.2% (2.737x to 2.798x). (5) Varlen unpadded GRPO scoring hygiene (halo/trainers/grpo/logprob_scoring.py, step_batch.py, packed_forward.py, trl_vllm_client.py; 69d5ba42, c15a1ac2) without altering Phase.SYNC boundaries. (6) Pre-opened vLLM update: on a training round the forwarding rank starts the next push's engine open (identity read, /pause, /start_weight_update; 45-49 ms a push in the 1a2184e1 lock) right after generation, alongside the loss, backward and optimizer step, and the next streaming push adopts it. It is HTTP only, reads no tensor and launches no CUDA work, so the pushed bytes are unchanged (halo/weight_sync/clients/vllm.py, grpo/online.py, rollout/weight_push.py; 55bd7412).

## Result

`compare.py` on the reference row `gpt-oss-20b-weight-sync-ep2`, 3 interleaved repeats per side, seed 42, 3 GPUs (head `55bd7412dc06`). Headline weight pushes per second, 1 / the median seconds per push, over steps 3 to 20, by each run's event file: 1.95 without the change, 5.47 with it (syncs/s).

| Point | Base syncs/s | Head syncs/s |
|---|---|---|
| steps 3 to 20 | 1.95 | 5.47 |

The `result:` block as `compare.py report` printed it, unchanged (`competition/artifacts/opt-gpt-oss/compare-report.txt`):

```yaml
result:
  metric: weight pushes per second, 1 / the median seconds per push, over steps 3 to 20, by each run's event file
  unit: syncs/s
  repeats: 3
  seed: 42
  baseline: 1.95
  value: 5.47
  conditions: 'reference row gpt-oss-20b-weight-sync-ep2 (scripts/benchmarks/reference/rows.yaml), 20 steps on 3 GPUs, each
    launch scored by rl_metrics.py, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 2.7979
    (+179.79%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none).
    Not measured: none. Checks passed on every repeat: workload, reward, logprob_gap, generation_length.'
  points:
  - label: steps 3 to 20
    baseline: 1.95
    value: 5.47
```

## How to reproduce

Start a fresh `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` server on GPU 0 per `scripts/benchmarks/reference/rows.yaml` (`gpt-oss-20b-weight-sync-ep2`), wait for `/health`, then run on GPUs 1 and 2:

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=checkpoints/opt-gpt-oss-sync-$(date +%s)
```

3 x B300, 2.5 minutes for one launch.

## What it builds on

Nothing beyond Halo at base_commit (db5cca3f2f529557a50dc9c76d116469dfbbdb32) and its existing dependencies (PyTorch, NCCL, vLLM 0.32.0).

## Limits

Measured on 3x B300 only (1 vLLM GPU + 2 EP=2 trainer GPUs); H100, H200, B200, multi-node EFA, and SGLang backends were not benchmarked on gpt-oss-20b-weight-sync-ep2. Multi-buffer manifest streaming and zero-copy slab packing target vLLM 0.32.0's packed NCCL receiver; non-streaming backends and fp8_block pushes take Halo's existing per-chunk send path. All 411 parameters (~41.82 GB) update every GRPO step; on 55bd7412 a push takes about 181 ms, of which vLLM waits about 21-25 ms for the trainer's first gathered buffers (sender_wait 25-26 ms); the rest is bounded by NVLink transfer and server load_weights; the public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 session open (/pause + /start_weight_update) is pre-opened during the training step on training rounds, and opens in line on others (a non-streaming push, a failed pre-open, or a generation that reaches the engine first).

## Platforms used

| Platform | What ran there and how much |
|---|---|
| Modal | The 3x B300 gates and the official 3-repeat compare.py rl lock; the lock run (55bd7412, 2026-12-10, app ap-kSugqW0mgCzp6DUgrVk7eC) billed $9.36 |
| HuggingFace (not a best-use track) | The scrubbed agent trajectories archive linked in `trajectories` |
| Lovable | The public, sign-in-free results dashboard and writeup for every track (locks, per-phase breakdowns, the trajectories audit) |

## Acknowledgment

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
