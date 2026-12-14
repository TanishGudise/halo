# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: lovable
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: submit/opt-hf

## What changed and why

In short: scoring forwards each batch as one packed row on FlashAttention 3, plus fused kernels and memory changes, for dense Qwen3 offline GRPO on one H200. Why it matters: the same training step runs faster with the BF16/FP32 model math kept. Fifteen optimizations to Halo's single-H200 offline GRPO step on dense Qwen3 (db5cca3f..5550e4c3, 28 non-test files, zero runtime env vars, scripts/benchmarks/reference byte-identical to db5cca3f). All keep BF16/FP32 model math (same dtypes, llama casting mode, fp32 accumulation; no FP8). (1) Packed scoring on FlashAttention 3: every batch, a batch of one row included, is forwarded as one packed row of its attended tokens in transformers' unpadding order, each at its padded column's position, with the per-row varlen lengths, so attention reads the inputs the padded forward unpads to and no attention layer syncs to test for packing; only completion-predicting positions reach the LM head, through the same logits_to_keep call and TRL kernel; the collated batch the digests read is unchanged. The offline GRPO script requests the loader's flash pick (FA3 on Hopper) where packing applies (halo/trainers/grpo/offline/completion_packing.py, trainer.py, scripts/training/grpo/offline.py; f99fb7a4, ece9edea, ece62e8a). (2) One unified decoder CUDA graph per bucket: all dense Qwen3 decoder layers plus the final norm are captured into one shared-pool make_graphed_callables graph per bucket (HALO_UNIFIED_DECODER_GRAPH), cutting 72 per-layer launches to 2, with transformers' create_causal_mask passed into the graph and the rotary embedding computed inside it. A row of one pads its packed call to the shortest of eight lengths (384 to 1,600 tokens, in 128-token steps from 384 to 1,024); on GPUs with at least 120 GiB, packed batches of 2 to 8 rows pad to multi-row buckets of 2,048 to 8,192 tokens and replay through the same graph (HALO_MULTI_ROW_GRAPHS), with multi-row buckets refined to 512-token steps, 256-token steps in the most used range, and a faster dispatch into the unified graph (d91dbd70); every captured bucket writes each linear layer's weight gradient into one shared buffer through the same aten::mm instead of holding its own (27 GiB less); all are captured before the measured steps (halo/models/decoder_layer_graphs.py, completion_packing.py, trainer.py; 5ca22ae7, 38de5070, f4c7c618, 3e964c7a, b7286cc3, c0439f16). (3) Fused projections: dense Qwen3's q/k/v projections run as one qkv_proj GEMM and gate/up as one gate_up_proj GEMM feeding a zero-copy Triton SwiGLU, on single-process non-PEFT runs, with state_dict and load_state_dict still on the unfused HF keys (HALO_QWEN3_FUSED_PROJECTIONS; halo/models/families/qwen3_fused_projections.py, halo/kernels/fused_gate_up_silu.py; 3011a307). (4) Fused QK-norm and RoPE: the qkv split, q_norm/k_norm (llama mode), the head transposes and RoPE run as one Triton forward and one persistent backward launch (216 kernels a step to 72), its backward head-parallel and 2D-tiled (BLOCK_T=16) (HALO_QWEN3_FUSED_QK_NORM_ROPE; halo/kernels/fused_qk_norm_rope.py; 9d539bda, 1e5ecdf2). (5) Memory-budgeted checkpointing: each training forward runs as many first decoder layers uncheckpointed as its tokens fit in 85% of the device, priced from the config and the bytes allocated as it starts; full checkpointing's losses and gradients (halo/models/budgeted_checkpointing.py; f99fb7a4). (6) Exact RMSNorm backward, Liger's bits with every row block in flight (halo/kernels/rms_norm_backward.py; e52b9060). (7) Norm routing: on CUDA, hidden-width norms of 256 tokens or more take the single-pass Liger/exact kernel instead of F.rms_norm's four-kernel backward; smaller norms keep torch's fused F.rms_norm (halo/model_loading/liger/family_specs.py, fused_modules.py; 794ab32b, 3cddf8bc, fa17e68b, 9d539bda). (8) Fused fp32 gradient norm with 128-bit loads (halo/kernels/grad_norm.py; 27b88739, e52b9060). (9) Single-process clip through that norm, AdamWBF16 applying the coefficient in its step (halo/trainers/parallelism/grad_clipping.py, mode_setup.py; 4cf9007c). (10) sm_90 multi-tensor AdamWBF16, bit for bit with per-tensor launches, with 128-bit (v4.b32) loads and stores at 0 B of spills and a step launch plan cached across steps (halo/optimizers/adamw_bf16.py; a751d8de, 967b31b6, a2c73394, b723a9cf). (11) Batches with a prompt-less row take the padded call instead of raising (ef1dd427). (12) Fused residual-add and RMSNorm at all 72 decoder boundaries: one forward and one persistent backward Triton kernel (HALO_FUSED_RESIDUAL_RMS_NORM; halo/kernels/fused_residual_rms_norm.py, qwen3_fused_projections.py; af31fbb7). (13) A reusable pinned host ring stages AdamWBF16's and the gradient norm's launch tables, so no step allocates pinned memory (halo/optimizers/adamw_bf16.py, halo/kernels/grad_norm.py; 37fc9399). (14) Host-side packing lengths: the offline GRPO trainer reads each row's prompt and completion lengths from the collated CPU masks before the host-to-device copy and hands them to the packer, so packing a batch no longer waits on a device-to-host read behind the previous step's optimizer; the collated batch the digests read is unchanged, and without CPU masks the packer reads the lengths from the device as before; pad positions come from a cached arange (halo/trainers/grpo/offline/completion_packing.py, trainer.py; 5550e4c3). (15) FlashAttention 3 varlen max_seqlen capped at 1,600 tokens on multi-row buckets whose rows and padding segment all fit under 1,600, instead of the bucket length, so FA3's backward launches no empty tiles past the longest segment; other batches keep the bucket length, and the capture uses the same cap, so no graph keys are added (completion_packing.py, trainer.py; 5550e4c3).

## Result

`compare.py` on the reference row `qwen3-4b-offline-grpo-1gpu`, 3 interleaved repeats per side, seed 42, NVIDIA H200 (head `5550e4c3430b`). Headline samples per second per GPU, geometric mean over the reference row's points: 7.15 without the change, 28.5 with it (samples/s/GPU).

| Point | Base samples/s/GPU | Head samples/s/GPU |
|---|---|---|
| seq 6k, batch 1 | 4.48 | 19.3 |
| seq 6k, batch 8 | 11.4 | 42.0 |

The `result:` block as `compare.py report` printed it, unchanged (`competition/artifacts/opt-hf/compare-report.txt`):

```yaml
result:
  metric: samples per second per GPU, geometric mean over the reference row's points
  unit: samples/s/GPU
  repeats: 3
  seed: 42
  baseline: 7.15
  value: 28.5
  conditions: 'reference row qwen3-4b-offline-grpo-1gpu (scripts/benchmarks/reference/rows.yaml), 100 steps, one discarded
    warm-up launch per side per point, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain
    3.9887 (+298.87%): the geometric mean of the speedups of the 2 points both sides fit, a point within noise counted as
    1.0 (none). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. Peak
    allocated GiB, base/head: seq 6k, batch 1 31.5/32.2; seq 6k, batch 8 31.6/45.7. Median seconds from launch to the end
    of step 1, base/head: seq 6k, batch 1 43.3/46.4; seq 6k, batch 8 45.1/67.7. Median seconds from launch to the start of
    the measured window, base/head: seq 6k, batch 1 44.4/46.7; seq 6k, batch 8 47.8/68.4. Step-1 gradient norm, the base''s
    median and range and the head''s median, printed and not judged: seq 6k, batch 1 3.3 (3.3 to 3.3)/3.3; seq 6k, batch 8
    1.4 (1.4 to 1.4)/1.4. The update record, printed and not judged: the fewest parameters an optimizer step ran over while
    they held a gradient, base/head, and whether every repeat''s optimizer steps matched the first base repeat''s: seq 6k,
    batch 1 398/290, as the first base repeat; seq 6k, batch 8 398/290, as the first base repeat.'
  points:
  - label: seq 6k, batch 1
    baseline: 4.48
    value: 19.3
  - label: seq 6k, batch 8
    baseline: 11.4
    value: 42.0
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

1 x H200, 1.2 minutes for one launch.

Base `db5cca3f` is on Halo 1.3.0: reproduce on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`whitehalo==1.3.0`), the image the competition reruns a submission of this base on.

## What it builds on

Nothing beyond Halo at base_commit (db5cca3f2f529557a50dc9c76d116469dfbbdb32) and its existing dependencies.

## Limits

Measured on 1x H200 (sm_90a) only. Attention runs FlashAttention 3 where the base runs SDPA: the same attention through another kernel, so values can differ in their last bits. Bit-exact against what they replace: budgeted checkpointing (full checkpointing on deterministic kernels), exact RMSNorm backward, multi-tensor AdamWBF16, the 128-bit sum-of-squares path, and graph replay (a replay launches the eager call's kernels). Last bits only: packed scoring and bucket padding (GEMMs and head over another row count), the fused qkv and gate_up GEMMs (another GEMM shape), the fused QK-norm+RoPE kernel, the fused residual-add + RMSNorm kernel, the norm routing, the fused grad norm and single-process clip, and the FA3 varlen max_seqlen cap (another tile schedule over the same segments). Graphs apply to dense Qwen3 on one process: rows of one under 1,600 tokens that have a prompt, and on GPUs with at least 120 GiB, batches of 2 to 8 rows up to 8,192 tokens; anything else runs eager. Fused projections apply to single-process non-PEFT runs. Packing falls back to the padded call without a varlen flash backend and under HALO_OFFLINE_GRPO_PACKING=0, chunked log-probs, CP, PP, TP or EP. Budgeted checkpointing applies to one process with dense layers and never overrides an explicit every_n_layers, gradient_checkpointing_plan: auto, offload or torch_compile. Host-normalized gain: about 3.77x. This lock's base ran slower at 6144x1 (4.48 samples/s/GPU) than in c0439f16's lock (4.98); scoring 5550e4c3's head rates against c0439f16's lock base rates gives 6144x1 3.88x and 6144x8 3.66x, a geometric mean of 3.77x. The official 3-repeat compare.py gain is 3.9887x.

## Platforms used

| Platform | What ran there and how much |
|---|---|
| HuggingFace (not a best-use track) | The official 3-repeat compare.py lock on 1x H200 through HF Jobs (5550e4c3, 2026-12-12, job hf-lock-5550e4c3, $1.92); and the scrubbed agent trajectories archive linked in `trajectories` |
| Lovable | The public, sign-in-free results dashboard and writeup for every track (locks, per-phase breakdowns, the trajectories audit) |

## Acknowledgment

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
