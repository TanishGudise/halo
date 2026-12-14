# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: lovable
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: submit/opt-inkling

## What changed and why

In short: attention, LM-head and SwiGLU kernels, per-layer CUDA graphs and a three-tier checkpointing plan for Inkling 2. Why it matters: LoRA SFT of Inkling 2 Mini on one H200 runs faster, and the kit's loss checks pass on every measured point. Changes to Halo's Inkling 2 family, measured together on inkling2-mini-sft-lora-1gpu. (1) Batched FlexAttention, Triton attention-residual kernels, fused softcapped SwiGLU and weightless RMSNorm (the v3b stack). (2) Wave 1 (`halo/models/families/inkling2_wave1.py`): a fused frozen LM-head cross-entropy over supervised tokens only, per-layer CUDA graphs when every call runs uncheckpointed, and an adaptive checkpointing plan. (3) Wave 2 (`inkling2_wave2.py`, `halo/kernels/inkling2_ops.py`): fused convolutions, message gate, packed LoRA attention projections, H=2304 permute, int32 sort and fused router. (4) A three-tier memory plan (`inkling2_wave1.py`, `inkling2_sac.py`). Each layer call runs uncheckpointed, under selective checkpointing that keeps its long matmuls' outputs, or fully checkpointed with its attention kept (`AttentionKeep` in `halo/models/attention/inkling2_relative_flex.py`), so the recompute never reruns attention. It's priced by a memory model fit on the H200 and by what each kept call measures holding, both by its saved-tensor hooks and by the CUDA allocator. `HALO_INKLING2_SAC=0` and `HALO_INKLING2_KEEP_ATTENTION=0` turn the tiers off. (5) Strided reads in place of copies: message, gate and q/k/v rows; a one-pass sink epilogue; L2Clip and residual launches sized to their work. (6) On Hopper: FlexAttention backward tiles 32/128/128/32 (bit for bit), a 128 x 128 two-stage TMA forward (fp32 summation order only), and `HALO_INKLING2_FLEX_KERNEL_OPTIONS` to override them; full-attention layers split at the 1,024-token relative extent: FlexAttention within it, FlashAttention-3 past it, merged through one log-sum-exp (`HALO_INKLING2_SPLIT_FA3`); an LM head whose logits chunk rows are padded to 64 elements, so cuBLAS leaves its sm80 align2 kernels (`HALO_INKLING2_ALIGNED_HEAD`); AdamWBF16 stepping up to 256 tensors a launch (`halo/optimizers/adamw_bf16.py`). (7) Wave 5: the attention-residual partial upcast to fp32 in registers, ShortConv with its residual add and the fp32 RMSNorm with its bf16 cast fused across decoder layers, the softcapped SwiGLU at BLOCK_M=128, one shared-pool CUDA graph of 48 calls (`HALO_INKLING2_UNIFIED_GRAPH`), and 128-bit (v4.b32) MessageGate and MoE permute kernels. (8) Wave 6: on Hopper, attention with the relative-position bias runs as wgmma FlashAttention kernels that build the bias from the frozen rank-16 relative projection inside the tile instead of materializing the relative logits (`halo/kernels/inkling2_wgmma_attention.py`, `HALO_INKLING2_WGMMA_ATTN`). (9) Wave 7: 128-bit attention-residual, ShortConv and elementwise kernels, and a checkpointing plan refit on the H200 with less headroom, so more layer calls stay uncheckpointed (`HALO_INKLING2_GC_SAFETY_GIB`). (10) Wave 8: LoRA projections accumulated in place into the packed base output, MessageGate as one autograd function, and a router that reads BF16 and computes in FP32. (11) Wave 9: the frozen-expert grouped matmul saves no input, the message-attention inputs are built inside the checkpointed calls, the message gate saves its rank-64 input, 8192x1 runs all 48 calls in one unified CUDA graph, and SFT input prep has no step-boundary device syncs. (12) Wave 10: a 2D-tiled 128-bit SwiGLU at width 1,152, the MessageGate and attention-residual inputs fused with their frozen RMSNorm and bf16 cast, the sigmoid gate fused with o_proj, a router that saves only its top-k scores, and a memory model refit with separate looped and non-looped costs and 4.5 GiB of headroom. (13) Wave 11: with frozen experts, the MoE GLU, down projection and weighted unpermute run as one autograd function whose backward gets the router-weight gradient from the adjoint identity, so the expert output is not saved; the sink scaling fused into the sigmoid gate + o_proj kernel on unsplit attention calls; a fused Split-FA3 merge; the fused attention-residual norm extended to 8-input stacks; and a memory model refit to those savings (headroom still 4.5 GiB). (14) Waves 12 to 14 (48afea9b, the locked candidate, 4.3117x): backward rebuilds the message gate and RMSNorm outputs from their recipe instead of saving them, and checkpointed layers skip that recipe; L2Clip above 8,192 rows saves its output instead of x_s; the GLU backward uses 4-row tiles; the residual-query reconstruction runs one CTA per token; and the memory plan runs all 48 layers uncheckpointed at 16k (halo/kernels/attention_residual.py, fused_glu.py, inkling2_ops.py, halo/models/families/inkling2.py, inkling2_wave1.py, inkling2_wave2.py; d563a0e2, 4c0a5030, 48afea9b). Wave 14 restores Wave 11's attention-residual reduction order, so step-1 loss matches Wave 11 bit for bit at every gate point; later steps differ, and the kit's loss checks pass at all 9 points. submission.yaml lists every file and switch. The stack preserves exact BF16/FP32 model math (zero quantization or approximation), and the kit's batch-digest, order, data and loss checks pass at every point.

## Result

`compare.py` on the reference row `inkling2-mini-sft-lora-1gpu`, 3 interleaved repeats per side, seed 42, NVIDIA H200 (head `48afea9bc2fb`). Headline tokens per second per GPU, geometric mean over the reference row's points: 2467.6 without the change, 10639.5 with it (tokens/s/GPU).

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---|---|
| seq 1k, batch 1 | 1,215.3 | 6,548.8 |
| seq 1k, largest batch that fits (16) | 2,707.8 | 13,143.2 |
| seq 2k, batch 1 | 2,286.3 | 8,559.3 |
| seq 2k, largest batch that fits (8) | 2,868.7 | 12,651.8 |
| seq 4k, batch 1 | 2,679.2 | 10,632.7 |
| seq 4k, largest batch that fits (5) | 2,903.9 | 10,789.6 |
| seq 8k, batch 1 | 2,743.9 | 11,599.1 |
| seq 8k, largest batch that fits (2) | 2,816.2 | 12,043.7 |
| seq 16k, batch 1 | 2,613.9 | 11,695.2 |
| seq 16k, largest batch that fits (1) | 2,613.9 | 11,695.2 |

The `result:` block as `compare.py report` printed it, unchanged (`competition/artifacts/opt-inkling/compare-report.txt`):

```yaml
result:
  metric: tokens per second per GPU, geometric mean over the reference row's points
  unit: tokens/s/GPU
  repeats: 3
  seed: 42
  baseline: 2467.6
  value: 10639.5
  conditions: 'reference row inkling2-mini-sft-lora-1gpu (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded
    warm-up launch per side, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 4.3117 (+331.17%):
    the geometric mean of the speedups of the 9 points both sides fit, a point within noise counted as 1.0 (none). Not measured:
    seq 32k, batch 1 does not fit on the base; seq 32k, largest batch that fits (1) does not fit on the base. Checks passed
    on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. Peak allocated GiB, base/head:
    seq 1k, batch 1 53.6/57.5; seq 1k, largest batch that fits (16) 119.2/131.1; seq 2k, batch 1 58.0/63.7; seq 2k, largest
    batch that fits (8) 119.2/131.1; seq 4k, batch 1 66.7/76.6; seq 4k, largest batch that fits (5) 136.6/133.2; seq 8k, batch
    1 84.2/101.9; seq 8k, largest batch that fits (2) 119.2/131.9; seq 16k, batch 1 119.2/131.9; seq 16k, largest batch that
    fits (1) 119.2/131.9; seq 32k, batch 1 -/129.8; seq 32k, largest batch that fits (1) -/129.8. Median seconds from launch
    to the end of step 1, base/head: seq 1k, batch 1 40.3/35.0; seq 1k, largest batch that fits (16) 45.1/37.2; seq 2k, batch
    1 41.5/35.7; seq 2k, largest batch that fits (8) 44.9/36.6; seq 4k, batch 1 40.2/35.5; seq 4k, largest batch that fits
    (5) 45.9/37.5; seq 8k, batch 1 41.3/35.6; seq 8k, largest batch that fits (2) 45.2/37.1; seq 16k, batch 1 44.1/36.5; seq
    16k, largest batch that fits (1) 44.1/36.5; seq 32k, batch 1 -/39.0; seq 32k, largest batch that fits (1) -/39.0. Median
    seconds from launch to the start of the measured window, base/head: seq 1k, batch 1 43.8/37.2; seq 1k, largest batch that
    fits (16) 69.4/42.7; seq 2k, batch 1 45.1/38.3; seq 2k, largest batch that fits (8) 67.8/42.2; seq 4k, batch 1 46.4/39.1;
    seq 4k, largest batch that fits (5) 74.6/45.4; seq 8k, batch 1 53.2/41.5; seq 8k, largest batch that fits (2) 68.5/43.0;
    seq 16k, batch 1 69.2/42.5; seq 16k, largest batch that fits (1) 69.2/42.5; seq 32k, batch 1 -/53.5; seq 32k, largest
    batch that fits (1) -/53.5. Step-1 gradient norm, the base''s median and range and the head''s median, printed and not
    judged: seq 1k, batch 1 0.5 (0.5 to 0.5)/0.6; seq 1k, largest batch that fits (16) 0.3 (0.3 to 0.3)/0.3; seq 2k, batch
    1 0.4 (0.4 to 0.4)/0.6; seq 2k, largest batch that fits (8) 0.2 (0.2 to 0.2)/0.2; seq 4k, batch 1 0.3 (0.3 to 0.3)/0.3;
    seq 4k, largest batch that fits (5) 0.2 (0.2 to 0.2)/0.2; seq 8k, batch 1 0.2 (0.2 to 0.2)/0.2; seq 8k, largest batch
    that fits (2) 0.2 (0.2 to 0.2)/0.2; seq 16k, batch 1 0.2 (0.2 to 0.2)/0.2; seq 16k, largest batch that fits (1) 0.2 (0.2
    to 0.2)/0.2; seq 32k, batch 1 - (- to -)/0.2; seq 32k, largest batch that fits (1) - (- to -)/0.2. The update record,
    printed and not judged: the fewest parameters an optimizer step ran over while they held a gradient, base/head, and whether
    every repeat''s optimizer steps matched the first base repeat''s: seq 1k, batch 1 240/240, as the first base repeat; seq
    1k, largest batch that fits (16) 240/240, as the first base repeat; seq 2k, batch 1 240/240, as the first base repeat;
    seq 2k, largest batch that fits (8) 240/240, as the first base repeat; seq 4k, batch 1 240/240, as the first base repeat;
    seq 4k, largest batch that fits (5) 240/240, as the first base repeat; seq 8k, batch 1 240/240, as the first base repeat;
    seq 8k, largest batch that fits (2) 240/240, as the first base repeat; seq 16k, batch 1 240/240, as the first base repeat;
    seq 16k, largest batch that fits (1) 240/240, as the first base repeat.'
  points:
  - label: seq 1k, batch 1
    baseline: 1215.3
    value: 6548.8
  - label: seq 1k, largest batch that fits (16)
    baseline: 2707.8
    value: 13143.2
  - label: seq 2k, batch 1
    baseline: 2286.3
    value: 8559.3
  - label: seq 2k, largest batch that fits (8)
    baseline: 2868.7
    value: 12651.8
  - label: seq 4k, batch 1
    baseline: 2679.2
    value: 10632.7
  - label: seq 4k, largest batch that fits (5)
    baseline: 2903.9
    value: 10789.6
  - label: seq 8k, batch 1
    baseline: 2743.9
    value: 11599.1
  - label: seq 8k, largest batch that fits (2)
    baseline: 2816.2
    value: 12043.7
  - label: seq 16k, batch 1
    baseline: 2613.9
    value: 11695.2
  - label: seq 16k, largest batch that fits (1)
    baseline: 2613.9
    value: 11695.2
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

One H200 (measured there). Run it in a checkout of `base_commit` and in this branch, each with its own `--root`. The full row is `compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Base `db5cca3f` is on Halo 1.3.0: reproduce on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`whitehalo==1.3.0`), the image the competition reruns a submission of this base on.

## What it builds on

Nothing beyond Halo at the base commit. The idea of splitting full-attention layers at the relative extent (rel_extent=1024) onto FlashAttention-3 was previously described publicly in Rooster-Cogburn77/halo (fc79cd15); this implementation (the autograd merge, the sink handling and the kept-attention/SAC integration) is clean-room: no code from it was read or used.

## Limits

One H200 (SM 9.0) only, with the checkpointing plan's default headroom (4.5 GiB) calibrated to its 139.8 GiB; the wgmma attention covers 16-bit CUDA calls with a frozen rank-16 relative projection and head dim 64 or 128, and other calls take FlexAttention. The stack preserves exact BF16/FP32 model math (zero quantization or approximation); it is not bit-exact as a whole. Bit-exact: the FlexAttention backward tiles, TMA forward loads, strided reads, the sink epilogue's forward and its backward's d_out, kept attention, AdamWBF16's multi-tensor launch, Wave 8's packed-slice reads and pack/stack4 kernels, and Wave 9's frozen-weight grouped-matmul save and zero-sync SFT input prep. fp32 summation order only: the wgmma relative-bias attention, the fused ShortConv/residual and RMSNorm kernels, the single-pass MessageGate norms, the 128 x 128 two-stage FlexAttention forward tile, Split-FA3, the padded-vocabulary LM head, the sink backward's d_share, the L2Clip and attention-residual launch sizes, Wave 8's in-place LoRA accumulation, single-autograd MessageGate and FP32 router, Wave 9's recomputed message-gate input and the gradients under deferred message inputs (the loss itself is unchanged), Wave 10's 2D SwiGLU tiles, fused MessageGate and attention-residual RMSNorm casts, fused sigmoid gate + o_proj and compact router save (tests/cpu/models/test_inkling2_wave10.py checks them within BF16 tolerances, not bit for bit; the router's expert choice is exact), Wave 11's adjoint frozen-MoE backward, fused sink + sigmoid gate + o_proj, fused Split-FA3 merge and 8-input attention-residual norm (tests/cpu/kernels/test_inkling2_wave11.py checks them against references under the Triton interpreter within tolerances, not bit for bit), and the planner's tier choices, which agree to rounding and pass the loss checks. Waves 12 to 14 are not bit-exact past step 1: tests/cpu/kernels/test_inkling2_wave12.py checks forward outputs for exact equality and gradients to a tolerance (1e-4 in FP32, 2e-2 in BF16).

## Platforms used

| Platform | What ran there and how much |
|---|---|
| HuggingFace (not a best-use track) | The official 3-repeat compare.py lock on 1x H200 through HF Jobs (48afea9b, 2026-12-13, job ik-lock-48afea9b, $12.52); and the scrubbed agent trajectories archive linked in `trajectories` |
| Lovable | The public, sign-in-free results dashboard and writeup for every track (locks, per-phase breakdowns, the trajectories audit) |

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
