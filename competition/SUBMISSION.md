# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: lovable
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: submit/opt-nemotron

## What changed and why

In short: a new Triton kernel for Nemotron's Mamba-2 scan, plus packed scoring and memory changes, all keeping strict FP32/BF16 model math. Why it matters: the EP=8 offline GRPO step runs faster with the same model math. Nineteen optimizations preserving Nemotron-3.5-Lightning-30B-A3B's exact BF16/FP32 model math (zero weight/activation quantization, zero precision lowering vs Halo's HALO_FP32_MATMUL_PRECISION=highest strict-IEEE FP32 baseline, zero changes to optimizer/data/loss) on Halo's offline GRPO EP=8 stack (db5cca3f..f4686608), all defaulting ON with zero runtime env flags and zero changes to scripts/benchmarks/reference: (1) Zero-spill strict IEEE-754 pure-Triton Mamba-2 SSD chunk scan, zero-copy strided inputs & direct-BF16 backward stores (halo/kernels/nemotron_ssd.py, nemotron_h.py; 7d7d33ee, 16826f43, 94bc945b, 63fb745a): 12 zero-atomic Triton kernels with native packed seq_idx resets, ragged tails, pure IEEE-754 FP32 inter-chunk state passing, strict input_precision='ieee' on all 10 FP32-operand contractions (lossless tf32 only on the 2 strictly BF16-sourced dots), _ensure_inner_contiguous eliminating 184 HBM copies/step, direct-BF16 dx/ddt/dB/dC stores eliminating 92 FP32->BF16 cast launches/step, and unified 64x64 num_warps=8 num_stages=1 strict-ieee tiling eliminating 800B/776B sm_90a register spills and 46 .sum(dim=3) reduction launches/step (42/42 cubins at 0 spills across sm_90a/sm_100a/sm_103a). (2) Fused per-group NemotronHRMSNormGated Triton kernel across all 23 Mamba layers (halo/kernels/nemotron_fused_ops.py, nemotron_h.py; 16826f43): 3 zero-atomic, 0-spill kernels replacing 8+ eager ops and 5 FP32 intermediates/layer. (3) Single-pass packed varlen Offline GRPO scoring with Hopper FA3 varlen selection (offline/trainer.py, logprob_scoring.py, model_setup.py, scripts/training/grpo/offline.py, halo/env.py; 7d7d33ee, 94bc945b): prefer_varlen_flash=True lets Hopper load flash_attention_3 on packable checkpoints instead of pinning SDPA, unlocking _packed_logps, Hopper FA3 attention, and 1-int all_reduce(MAX) rank-uniform GC token scoping. (4) VRAM-aware 3-tier adaptive GC/SAC matching transformers 5.24.1's normalized linear_attention/full_attention block types (nemotron_h_sac.py, nemotron_h.py; 7d7d33ee, 94bc945b). (5) Fused 128-bit relu2, single-launch sigmoid+bias top-6 router (taken when the router's selection bias is a plain 1-D tensor on the logits' device, else the stock router; the run log names the path taken, d9999327), and default-ON bidirectional shared-expert overlap (nemotron_fused_ops.py, ep/families/nemotron_h.py, moe_layer/layer.py; 7d7d33ee). (6) SM90 bit-exact multi-tensor AdamWBF16 (~450->3 launches), 4-layer ZeRO-2 FSDP2 unit grouping on 52L models (26->13 groups), and 128-bit v4.b32 grad_norm / moe_permute (adamw_bf16.py, fsdp.py, grad_norm.py, grad_clipping.py, moe_permute.py; 7d7d33ee, 16826f43). (7) Sync-free EP8 exchange: zero-sync NVLink all_gather/reduce_scatter exchange with a fixed-capacity zero-sentinel sort, the all_gather packed into one collective and the backward reduce_scatter run concurrently and asynchronously, on EPConfig.dispatch_ep_group, with the all_gather split zero-copy and async (98754ac9) (halo/distributed/expert_parallel/sync_free_ep.py, families/nemotron_h.py; e5873fce, 56616d76, e0a103a0). (8) Hybrid SSD: strict-IEEE cuBLAS SGEMM for the inter-chunk contractions and a triangular Triton kernel, with the diagonal blocks (y_diag and dx_diag) also on cuBLAS strict-IEEE bmm with a transient M (33d507c7) (halo/kernels/nemotron_ssd.py; 6445b48f). (9) Replicated non-expert DDP on EP ranks with >= 120 GiB, with the lm_head in its own first bucket (d9999327). (10) Adaptive GC reads each layer's gradient_checkpointing flag, so it engages on transformers 5.x (b1b2a383). (11) A reusable pinned host ring for AdamWBF16's launch tables, and the settled grad_norm float reused for logging (6506fd43). (12) Wave 8: AdamWBF16 on a 128-bit (v4.b32) Hopper kernel at 0 B of spills, bit-identical to the previous kernel, with a cached step plan; a pinned host ring for the gradient norm's index tables; and residual-add + RMSNorm fused into one Triton launch at the 52 decoder boundaries, and the standalone NemotronHRMSNorm likewise (halo/kernels/fused_residual_rms_norm.py, adamw_bf16.py, grad_norm.py, nemotron_h.py; 46ba7094; default on, `HALO_FUSED_RESIDUAL_RMS_NORM=0` turns the fusion off). (13) Wave 9: the LM-head log-probs on single-pass 128-bit Triton online-softmax tiles in place of compiled tiles, skipping rows whose gradient is exactly zero, with the weight gradient written by one fp32-accumulating cuBLAS GEMM straight to its own dtype when one tile covers every row; 512-token bucketing in the EP exchange, and the unused tail of a fixed-capacity buffer skipped (halo/kernels/head_logprobs.py, nemotron_fused_ops.py, moe_permute.py, sync_free_ep.py; 102ec242; default on, `HALO_FAST_HEAD_LOGPROBS=0` restores the compiled tiles). Wave 10b (f4686608), keeping replicated non-expert DDP (the 102ec242 reduction order): (14) The EP router and shared-expert weight-gradient all-reduces run asynchronously during backward and are awaited once at its end, instead of 69 blocking all-reduces (halo/distributed/grad_reduce.py, expert_parallel/moe_layer/grad_sync.py). (15) On GPUs with at least 100 GiB and at most 320 MiB a layer, the hybrid SSD saves its forward intermediates (m_decay, b_fp32, c_fp32, x_scaled) for backward instead of recomputing them, bit-identically (halo/kernels/nemotron_ssd.py; `HALO_NEMOTRON_SSD_CACHE_FWD=0` recomputes). (16) The single-EP-group power-of-two divide of the expert gradients is folded into the next AdamWBF16 step, and the expert gradient-norm reductions stream in 3 chunks on a side stream as expert backward completes (halo/optimizers/adamw_bf16.py, halo/trainers/parallelism/grad_clipping.py, grad_sync.py, halo/distributed/host_sync.py; `HALO_DEFER_EXPERT_DIVIDE=0`, `HALO_ASYNC_GRAD_NORM_OVERLAP=0`). (17) Cached tail sync: the post-backward parameter slot table is cached, host-only logging sums go over a gloo host mirror so logging_steps=1 does not wait on GPU kernels, and the per-step train() walk is skipped when no module changed mode (param_slots.py, host_sync.py, world_metrics.py, halo/trainers/loop/train_mode.py; `HALO_CACHED_TAIL_SYNC=0`). (18) The sync-free EP exchange buckets step lengths to 256 tokens instead of 512 and unpacks expert ids straight to int32 (sync_free_ep.py). (19) With more than one rank the head log-probs skip the zero-gradient row compaction (a mid-backward host sync), and replicated DDP reuses one persistent flat comm buffer per dtype instead of allocating each bucket (head_logprobs.py, halo/distributed/replicated_ddp.py). AdamWBF16 also caches its multi-tensor launch plan across steps.

## Result

`compare.py` on the reference row `nemotron-3.5-lightning-offline-grpo-ep8`, 3 interleaved repeats per side, seed 42, NVIDIA H200 (head `f4686608904c`). Headline samples per second per GPU, geometric mean over the reference row's points: 5.01 without the change, 21.3 with it (samples/s/GPU).

| Point | Base samples/s/GPU | Head samples/s/GPU |
|---|---|---|
| seq 6k, batch 8 | 5.01 | 21.3 |

The `result:` block as `compare.py report` printed it, unchanged (`competition/artifacts/opt-nemotron/compare-report.txt`):

```yaml
result:
  metric: samples per second per GPU, geometric mean over the reference row's points
  unit: samples/s/GPU
  repeats: 3
  seed: 42
  baseline: 5.01
  value: 21.3
  conditions: 'reference row nemotron-3.5-lightning-offline-grpo-ep8 (scripts/benchmarks/reference/rows.yaml), 100 steps,
    one discarded warm-up launch per side per point, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32,
    gain 4.2578 (+325.78%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted
    as 1.0 (none). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. Peak
    allocated GiB, base/head: seq 6k, batch 8 44.1/79.6. Median seconds from launch to the end of step 1, base/head: seq 6k,
    batch 8 55.1/52.6. Median seconds from launch to the start of the measured window, base/head: seq 6k, batch 8 61.9/54.3.
    Step-1 gradient norm, the base''s median and range and the head''s median, printed and not judged: seq 6k, batch 8 0.5
    (0.5 to 0.5)/0.5. The update record, printed and not judged: the fewest parameters an optimizer step ran over while they
    held a gradient, base/head, and whether every repeat''s optimizer steps matched the first base repeat''s: seq 6k, batch
    8 378/378, as the first base repeat.'
  points:
  - label: seq 6k, batch 8
    baseline: 5.01
    value: 21.3
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

8 x H200, 1.6 minutes for one launch.

Base `db5cca3f` is on Halo 1.3.0: reproduce on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`whitehalo==1.3.0`), the image the competition reruns a submission of this base on.

## What it builds on

Nothing beyond Halo at base_commit (db5cca3f2f529557a50dc9c76d116469dfbbdb32) and its existing dependencies (PyTorch, Triton, FlashAttention, DeepEP).

## Limits

Target lock hardware is 8x H200 (141 GiB HBM3e) on nemotron-3.5-lightning-offline-grpo-ep8 (6144x8); H100 (80 GiB), B200/B300, multi-node EFA, and sft-ep8 are not separately locked under this submission. Triton SSD requires a power-of-2 chunk_size from 8 to 256 and n_heads % n_groups == 0; otherwise the scan runs on the eager _grouped_chunk_scan path. Packed Offline GRPO requires a document-isolating FlashAttention backend (FA2/FA3/FA4) without CP/PP; otherwise scoring runs dense per row. Replicated non-expert DDP applies on EP ranks with >= 120 GiB; the SSD forward cache applies on GPUs with >= 100 GiB when a layer needs <= 320 MiB; the deferred expert divide is divide-then-step bit for bit except for a gradient the divide would round into the subnormals; the sync-free exchange applies within its token cap (HALO_NEMOTRON_SYNC_FREE_EP_MAX_TOKENS), and other steps take the existing EP exchange. The sync-free exchange's default capacity factor is 1.5 (per-rank routing skew up to +50% within the fixed-capacity sort). The Triton head log-probs reduce the softmax in fp32 in one pass and match the compiled tiles to fp32 rounding. The fused residual-RMSNorm kernels reduce in fp32 in one pass and match the eager pair to fp32 rounding. The cuBLAS SSD contractions run FP32 GEMMs at HALO_FP32_MATMUL_PRECISION=highest and reorder FP32 sums against the Triton kernels they replace. Numerical exactness: Halo 1.3.0 baseline enforces HALO_FP32_MATMUL_PRECISION=highest (strict IEEE-754 FP32); all optimizations preserve exact BF16/FP32 model math with zero precision lowering (inter-chunk state passing is pure IEEE-754 FP32, all 10 FP32-operand SSD dots run strict IEEE-754 ieee under auto, only the 2 strictly BF16-sourced dots C@B^T and dout@x^T use lossless tf32, direct-BF16 backward dx/ddt/dB/dC stores round identically to post-store .to(bf16), and SM90 multi-tensor AdamWBF16 is bit-exact to lone-tensor launches; grad_norm._sum_squares_kernel and chunked reductions reorder FP32 sums within standard FP32 rounding).

## Platforms used

| Platform | What ran there and how much |
|---|---|
| HuggingFace (not a best-use track) | The official 3-repeat compare.py lock on 8x H200 through HF Jobs (f4686608, 2026-12-12, job nl-f4686608, $15.39); and the scrubbed agent trajectories archive linked in `trajectories` |
| Lovable | The public, sign-in-free results dashboard and writeup for every track (locks, per-phase breakdowns, the trajectories audit) |

## Acknowledgment

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
