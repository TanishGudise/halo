# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal, lovable
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: submit/opt-gemma

## What changed and why

In short: on 2-GPU runs the non-expert weights stay replicated instead of sharded, which removes the forward all-gathers, plus six kernel and memory changes that keep BF16 model math. Why it matters: the Gemma 4 EP=2 SFT step runs faster. Seven optimizations to Halo's Gemma 4 26B-A4B EP=2 SFT step on 2x B300 (db5cca3f..1378f579, zero runtime env vars, scripts/benchmarks/reference byte-identical to db5cca3f). All keep BF16 model math with no quantization; individual Triton kernels pass TRITON_INTERPRET=1 parity and zero-spill PTX on sm_100a/sm_103a, while the full BF16 stack is not bit-exact as a whole and is checked by compare.py's loss checks. (1) Replicated non-expert DDP: on 2-GPU runs with >= 200 GiB per GPU the 1.48B non-expert parameters stay replicated instead of FSDP2 SHARD_GRAD_OP (+8.3 GiB HBM), removing every forward all-gather (the unused vision and audio towers included) and FSDP2's unit hooks; gradients average through overlapped all_reduce in 5-layer reverse buckets, and AdamWBF16 steps each replicated parameter as the dim-0 shard views FSDP2 would hold, so its stochastic rounding draws the same noise as the FSDP2 path (halo/distributed/replicated_ddp.py, trainers/parallelism/mode_setup.py, optimizers/adamw_bf16.py, optimizers/stochastic_rounding.py; 2b670d33, 3ef62209). (2) Unified decoder graph: up to 4,096 tokens/rank, the 30 decoder layers and the final RMSNorm replay as 3 chunks of 10 layers from one shared CUDA graph pool instead of 30 private pools (gemma4_dense_graphs.py, gemma4.py; 647ae992). (3) Sync-free EP2 exchange up to 4,096 tokens/rank: static all_gather/reduce_scatter with an E_PAD=64 non-local route sort and in-kernel sentinel masking replaces DeepEP's host-synchronizing dispatch; above 4,096 tokens/rank DeepEP runs, which measured faster there on B300 (sync_free_ep2.py, families/gemma4.py, moe_route_sort.py, moe_tail_mask.py; 48513596..dcf7d63d, 0ee28973). (4) Blackwell D=512 global and sliding-window attention kernels, with the 2 GiB global matmul budget that keeps 1024x16 on sdpa_flex_sliding (gemma4_fused_ops.py, causal_score_tiles.py, sdpa_flex_sliding.py, chunked_matmul.py). (5) Compacted softcapped fused linear cross-entropy head that never materializes the [T, 262144] logits (gemma4.py, spec.py, liger_flce.py). (6) Fused decoder non-GEMM kernels: QKV RMSNorm with RoPE, the router forward and backward, a 128-bit moe_permute and GeGLU (gemma4_norms.py, rotate_half_rotary.py, gemma4_router.py, moe_permute.py, fused_glu.py). (7) Optimizer tail: a deferred expert gradient divide, a few-launch 128-bit gradient norm streamed through the backward on reusable events, a packed index+weight routing all-gather, and per-step logging sums taken over Gloo off the GPU stream (grad_norm.py, grad_clipping.py, grad_sync.py, world_metrics.py, adamw_bf16.py; 55931b4e). AdamWBF16 runs a 128-bit (v4.b32) stochastic-rounding kernel at 0 B of spills, matching the previous kernel's Philox noise and FMA bit for bit, with a step plan cached across steps that keeps the FSDP2 shard views (SR_DIM0_SHARDS_ATTR) and a reusable pinned host ring for its launch tables and the gradient norm's (adamw_bf16.py, grad_norm.py; 1378f579).

## Result

`compare.py` on the reference row `gemma4-26b-a4b-sft-ep2`, 3 interleaved repeats per side, seed 42, NVIDIA B300 SXM6 AC (head `1378f579614d`). Headline tokens per second per GPU, geometric mean over the reference row's points: 10330.7 without the change, 21551.7 with it (tokens/s/GPU).

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---|---|
| seq 1k, batch 1 | 4,368.8 | 8,260.1 |
| seq 1k, largest batch that fits (16) | 16,608.1 | 30,663.4 |
| seq 2k, batch 1 | 8,216.5 | 13,178.2 |
| seq 2k, largest batch that fits (8) | 17,083.0 | 30,465.9 |
| seq 4k, batch 1 | 11,940.4 | 19,786.3 |
| seq 4k, largest batch that fits (5) | 11,225.6 | 29,883.2 |
| seq 8k, batch 1 | 10,336.6 | 24,368.3 |
| seq 8k, largest batch that fits (2) | 11,609.2 | 27,398.1 |
| seq 16k, batch 1 | 8,181.6 | 24,987.3 |
| seq 16k, largest batch that fits (1) | 8,181.6 | 24,987.3 |

`compare.py report` prints no result block for this run because one check failed. As the ruling requires, the waived check is noted here:

- Waived check: loss_band at seq 1k, batch 16 (head repeat 1: step 2: 2.4001 outside 2.4381 .. 2.6967; head repeat 2: step 2: 2.4008 outside 2.4381 .. 2.6967; head repeat 3: step 2: 2.4029 outside 2.4381 .. 2.6967), per White Circle ruling (Konstantin), 2026-12-06: White Circle's ruling on gemma4-26b-a4b-sft-ep2 (Konstantin, 2026-12-06): step 2 gets the same tolerance as later steps, and until the kit update lands a submission may go in when step 2 is the only band failure, noted in SUBMISSION.md. Same-launch B300 perturbation testing (56512bda) measured that 7-13% of tokens at step 1 have a top-k vs (k+1)-th router gap <1e-4 (40-70% <1e-3), turning any BF16-level perturbation into discrete expert flips that shift step-1 gradient clipping across Gemma 4's cold-start cliff (~7.30 -> ~2.40). With _GLOBAL_MATMUL_BUDGET_BYTES restored to 2 GiB in dcf7d63d (kept in 0ee28973, 3ef62209 and 1378f579), step 1, steps 3-25, loss_mean, and batch_digests all pass. In the 1378f579 lock the 3 head launches at 1024x16 miss loss_band at step 2 only (2.4001, 2.4008, 2.4029 below 2.4381); step 1, loss_mean and batch_digests pass.

The block below is the kit's `build_result_block` output with its conditions amended to say so (`competition/artifacts/opt-gemma/compare-report.txt` keeps the kit's FAIL line):

```yaml
result:
  metric: tokens per second per GPU, geometric mean over the reference row's points
  unit: tokens/s/GPU
  repeats: 3
  seed: 42
  baseline: 10330.7
  value: 21551.7
  conditions: 'reference row gemma4-26b-a4b-sft-ep2 (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded warm-up
    launch per side, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 2.0862 (+108.62%):
    the geometric mean of the speedups of the 9 points both sides fit, a point within noise counted as 1.0 (none). Not measured:
    seq 32k, batch 1 does not fit on the base and head; seq 32k, largest batch that fits (1) does not fit on the base and
    head. Checks passed on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean, except
    loss_band at seq 1k, batch 16 (head repeat 1: step 2: 2.4001 outside 2.4381 .. 2.6967; head repeat 2: step 2: 2.4008 outside
    2.4381 .. 2.6967; head repeat 3: step 2: 2.4029 outside 2.4381 .. 2.6967, waived per White Circle ruling (Konstantin),
    2026-12-06). Peak allocated GiB, base/head: seq 1k, batch 1 101.8/108.0; seq 1k, largest batch that fits (16) 231.1/198.7;
    seq 2k, batch 1 101.9/108.0; seq 2k, largest batch that fits (8) 225.1/191.3; seq 4k, batch 1 121.9/123.8; seq 4k, largest
    batch that fits (5) 261.9/217.4; seq 8k, batch 1 151.6/139.1; seq 8k, largest batch that fits (2) 225.1/191.4; seq 16k,
    batch 1 225.2/191.4; seq 16k, largest batch that fits (1) 225.2/191.4; seq 32k, batch 1 -/-; seq 32k, largest batch that
    fits (1) -/-. Median seconds from launch to the end of step 1, base/head: seq 1k, batch 1 44.9/43.6; seq 1k, largest batch
    that fits (16) 45.3/45.6; seq 2k, batch 1 44.8/46.9; seq 2k, largest batch that fits (8) 48.7/49.2; seq 4k, batch 1 47.6/44.6;
    seq 4k, largest batch that fits (5) 49.0/47.9; seq 8k, batch 1 47.4/44.4; seq 8k, largest batch that fits (2) 50.8/44.8;
    seq 16k, batch 1 48.1/48.6; seq 16k, largest batch that fits (1) 48.1/48.6; seq 32k, batch 1 -/-; seq 32k, largest batch
    that fits (1) -/-. Median seconds from launch to the start of the measured window, base/head: seq 1k, batch 1 45.9/45.4;
    seq 1k, largest batch that fits (16) 49.3/47.8; seq 2k, batch 1 45.8/49.0; seq 2k, largest batch that fits (8) 52.4/51.5;
    seq 4k, batch 1 49.1/46.9; seq 4k, largest batch that fits (5) 56.3/50.7; seq 8k, batch 1 50.7/45.9; seq 8k, largest batch
    that fits (2) 56.5/47.2; seq 16k, batch 1 56.2/51.3; seq 16k, largest batch that fits (1) 56.2/51.3; seq 32k, batch 1
    -/-; seq 32k, largest batch that fits (1) -/-. Step-1 gradient norm, the base''s median and range and the head''s median,
    printed and not judged: seq 1k, batch 1 829.8 (824.1 to 836.6)/321.9; seq 1k, largest batch that fits (16) 1,201.3 (1,201.3
    to 1,201.3)/486.4; seq 2k, batch 1 410.3 (410.3 to 410.3)/363.2; seq 2k, largest batch that fits (8) 404.8 (404.8 to 404.8)/340.9;
    seq 4k, batch 1 291.3 (291.3 to 291.3)/323.4; seq 4k, largest batch that fits (5) 611.1 (601.1 to 611.8)/339.7; seq 8k,
    batch 1 336.9 (336.3 to 337.4)/398.8; seq 8k, largest batch that fits (2) 348.7 (347.3 to 348.8)/338.6; seq 16k, batch
    1 565.0 (564.4 to 565.5)/336.8; seq 16k, largest batch that fits (1) 565.0 (564.4 to 565.5)/336.8; seq 32k, batch 1 -
    (- to -)/-; seq 32k, largest batch that fits (1) - (- to -)/-. The update record, printed and not judged: the fewest parameters
    an optimizer step ran over while they held a gradient, base/head, and whether every repeat''s optimizer steps matched
    the first base repeat''s: seq 1k, batch 1 627/627, as the first base repeat; seq 1k, largest batch that fits (16) 627/627,
    as the first base repeat; seq 2k, batch 1 627/627, as the first base repeat; seq 2k, largest batch that fits (8) 627/627,
    as the first base repeat; seq 4k, batch 1 627/627, as the first base repeat; seq 4k, largest batch that fits (5) 627/627,
    as the first base repeat; seq 8k, batch 1 627/627, as the first base repeat; seq 8k, largest batch that fits (2) 627/627,
    as the first base repeat; seq 16k, batch 1 627/627, as the first base repeat; seq 16k, largest batch that fits (1) 627/627,
    as the first base repeat.'
  points:
  - label: seq 1k, batch 1
    baseline: 4368.8
    value: 8260.1
  - label: seq 1k, largest batch that fits (16)
    baseline: 16608.1
    value: 30663.4
  - label: seq 2k, batch 1
    baseline: 8216.5
    value: 13178.2
  - label: seq 2k, largest batch that fits (8)
    baseline: 17083.0
    value: 30465.9
  - label: seq 4k, batch 1
    baseline: 11940.4
    value: 19786.3
  - label: seq 4k, largest batch that fits (5)
    baseline: 11225.6
    value: 29883.2
  - label: seq 8k, batch 1
    baseline: 10336.6
    value: 24368.3
  - label: seq 8k, largest batch that fits (2)
    baseline: 11609.2
    value: 27398.1
  - label: seq 16k, batch 1
    baseline: 8181.6
    value: 24987.3
  - label: seq 16k, largest batch that fits (1)
    baseline: 8181.6
    value: 24987.3
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

2 x B300, 1.1 minutes for one launch.

Base `db5cca3f` is on Halo 1.3.0: reproduce on `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`whitehalo==1.3.0`), the image the competition reruns a submission of this base on.

## What it builds on

Nothing beyond Halo at base_commit (db5cca3f2f529557a50dc9c76d116469dfbbdb32) and its existing dependencies in public.ecr.aws/whitecircle/halo:blackwell-1.3.0.

## Limits

Measured on 2x B300 (sm_100a/sm_103a) only; H100, H200, B200 and RTX 6000 PRO were not benchmarked (the multi-tensor AdamWBF16 launch and the tuned flex-attention options apply only on Blackwell, and the v4 AdamWBF16 kernel only on sm_90, sm_100 and sm_103; other GPUs run Halo's existing kernels). Replicated non-expert DDP applies to 2-GPU EP=2 runs on >= 200 GiB GPUs; elsewhere the FSDP2 path runs, which this lock did not measure. Not bit-exact as a whole vs stock eager BF16: BF16 accumulation order and 1-ULP MoE router tie-breaks differ, while individual Triton kernels pass bit-exact or TRITON_INTERPRET=1 parity; training equivalence is checked by compare.py's step1_loss, loss_band, loss_mean and batch_digests. CUDA graphs and the sync-free exchange cover steps of <= 4,096 tokens/rank; larger steps run eager over DeepEP. MXFP8, full-step graph and 10-layer unit-graph paths stay off. If 1024x16 misses step-2 loss_band alone while passing step 1, steps 3-25, loss_mean and batch_digests, that single step-2 miss is covered by White Circle's step-2 ruling (Konstantin, 2026-12-06).

## Platforms used

| Platform | What ran there and how much |
|---|---|
| Modal | Every 2x B300 gate and the 3-repeat compare.py lock; the lock run (1378f579, 2026-12-09, app ap-CmPkiGUPfK1OTY7ciyPHTS) billed $35.51 |
| HuggingFace (not a best-use track) | The scrubbed agent trajectories archive linked in `trajectories` |
| Lovable | The public, sign-in-free results dashboard and writeup for every track (locks, per-phase breakdowns, the trajectories audit) |

## Acknowledgment

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
