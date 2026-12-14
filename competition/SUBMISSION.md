# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): mistral-small-4-offline-grpo-ep8
- Best-use tracks: modal, lovable
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: submit/opt-mistral

## What changed and why

In short: offline GRPO scoring on Mistral Small 4 runs as one packed pass instead of one pass per row, alongside seven more changes, all keeping the BF16/FP32 model math. Why it matters: the same offline GRPO training step finishes faster without changing the model math. Eight optimizations preserving Mistral-Small-4-119B's exact BF16/FP32 model math (zero weight/activation quantization, zero tl.dot/TF32 truncation traps, zero changes to the optimizer's math, data or loss) on Halo's offline GRPO EP=8 stack (db5cca3f..3c4ac8e1), all defaulting ON with zero runtime env flags and zero changes to scripts/benchmarks/reference: (1) Single-pass packed varlen Offline GRPO scoring (halo/trainers/grpo/offline/trainer.py, logprob_scoring.py, halo/env.py; 58c2df06, 349677aa): enables _packed_logps on Mistral-4 by gating on spec.attention_reads_row_positions instead of rejecting llama_4_scaling_beta > 0 (build_packed_rows restarts per-document position_ids at 0 so llama-4 log scale is bit-exact), collapsing 8 serial 119B passes and 288 DeepEP dispatches into 1 packed FlashAttention-2 varlen pass (MLA qk=192 != v=128 resolves document-isolating flash_attention_2 on Blackwell) with 1-int all_reduce(MAX) rank-uniform GC token scoping. (2) VRAM-aware 3-tier adaptive GC / FSDP2-safe SAC (halo/models/families/mistral4_sac.py, mistral4.py; 349677aa): on 267.7 GiB B300 (param_gib=55.5 GiB, safety_gib=14.0), reserves 4 * param_gib + 10 GiB and runs FSDP2-safe Tier-2 SAC inside Mistral4DecoderLayer (checkpointing MLA self_attn only while keeping mlp/DeepEP uncheckpointed) across 21/36 layers at 6,144 packed tokens/rank (2 unckpt + 19 SAC + 15 full, 58% MoE/DeepEP recompute eliminated; 22/36 at 6,000 tokens, 31/36 at 4,500 tokens, 17/36 at 7,500 tokens). (3) Fused MLA YaRN RoPE + llama-4 log scale + KV expand and single-launch pure-FP32 group-limited softmax router (halo/kernels/mistral4_fused_ops.py, mistral4.py, ep/families/mistral4.py; 58c2df06): 41/41 full-stack sm_100a/sm_103a cubins at 0 register spills (21 mistral4_fused_ops across sm_90a/100a/103a + 20 across grad_norm, moe_permute, fused_glu, moe_route_sort), supporting moe_balancing: bias_update_transient. (4) Bidirectional shared-expert x DeepEP overlap and 128-bit v4.b32 grad_norm / moe_permute (layer.py, grad_norm.py, grad_clipping.py, moe_permute.py; 58c2df06). (5) Text-only fast compacted FLCE on Mistral3ForConditionalGeneration (mistral4.py; 58c2df06). (6) Fused multi-tensor fp32 AdamW step inside AdamWBF16: Mistral-Small-4's trainable parameters stay fp32 (fp32_experts, fp32_router, fp32_non_ep_params), and they now take one Triton kernel on the existing multi-tensor launch tables (28 B of HBM traffic a parameter instead of about 92 B over ten eager ops), rounding as the eager CUDA ops do (halo/optimizers/adamw_bf16.py; 32474fad, acbaf7d1). (7) Double-buffered side-stream fp32-to-bf16 expert weight prefetch (2 slots, about 1.50 GiB) with no saved bf16 copies (HALO_MISTRAL4_EXPERT_PREFETCH; halo/kernels/fp32_expert_prefetch.py, mistral4.py, mistral4_sac.py, moe_layer/compute.py; ec24eb1c). (8) Wave 4 polish: the router and replicated-parameter gradient all-reduces are issued asynchronously inside the backward and awaited, then divided, once it ends, with the same collectives in the same order so gradients match bit for bit; and the fused MLA q/k/v outputs are stored so the flash wrapper's transpose needs no copy, compiling the same kernels with bit-identical values (halo/distributed/grad_reduce.py, moe_layer/grad_sync.py, halo/kernels/mistral4_fused_ops.py; 3c4ac8e1).

## Result

`compare.py` on the reference row `mistral-small-4-offline-grpo-ep8`, 3 interleaved repeats per side, seed 42, NVIDIA B300 SXM6 AC (head `3c4ac8e17739`). Headline samples per second per GPU, geometric mean over the reference row's points: 1.53 without the change, 10.5 with it (samples/s/GPU).

| Point | Base samples/s/GPU | Head samples/s/GPU |
|---|---|---|
| seq 6k, batch 8 | 1.53 | 10.5 |

The `result:` block as `compare.py report` printed it, unchanged (`competition/artifacts/opt-mistral/compare-report.txt`):

```yaml
result:
  metric: samples per second per GPU, geometric mean over the reference row's points
  unit: samples/s/GPU
  repeats: 3
  seed: 42
  baseline: 1.53
  value: 10.5
  conditions: 'reference row mistral-small-4-offline-grpo-ep8 (scripts/benchmarks/reference/rows.yaml), 100 steps, one discarded
    warm-up launch per side per point, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain
    6.8603 (+586.03%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as
    1.0 (none). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. Peak
    allocated GiB, base/head: seq 6k, batch 8 240.9/234.7. Median seconds from launch to the end of step 1, base/head: seq
    6k, batch 8 180.0/155.5. Median seconds from launch to the start of the measured window, base/head: seq 6k, batch 8 201.0/158.8.
    Step-1 gradient norm, the base''s median and range and the head''s median, printed and not judged: seq 6k, batch 8 2.4
    (2.4 to 2.4)/2.7. The update record, printed and not judged: the fewest parameters an optimizer step ran over while they
    held a gradient, base/head, and whether every repeat''s optimizer steps matched the first base repeat''s: seq 6k, batch
    8 543/543, as the first base repeat.'
  points:
  - label: seq 6k, batch 8
    baseline: 1.53
    value: 10.5
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8
```

8 x B300, 4.0 minutes for one launch.

Base `db5cca3f` is on Halo 1.3.0: reproduce on `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`whitehalo==1.3.0`), the image the competition reruns a submission of this base on.

## What it builds on

Nothing beyond Halo at base_commit (db5cca3f2f529557a50dc9c76d116469dfbbdb32) and its existing dependencies (PyTorch, Triton, FlashAttention, Liger Kernel, DeepEP).

## Limits

Target lock hardware is 8x B300 (268 GiB HBM3e) on mistral-small-4-offline-grpo-ep8 (6144x8); H100/H200, multi-node EFA, and sft-ep8 are not separately locked under this submission. Packed Offline GRPO requires a document-isolating FlashAttention backend (FA2/FA3/FA4; Mistral-4 MLA resolves flash_attention_2 on Blackwell) without CP/PP; otherwise scoring runs dense per row. Adaptive GC/SAC activates only on training forwards with use_cache=False and cache=None, and large micro-batches use full 36/36 GC. The fused fp32 AdamW step covers contiguous fp32 CUDA parameters with fp32 gradients; others, use_triton=False and CPU take the eager step. HALO_MISTRAL4_EXPERT_PREFETCH=0 turns the expert prefetch off. The deferred gradient all-reduce applies inside a backward to contiguous gradients that need no fp32 upcast; others reduce synchronously as before. Numerical exactness: all optimizations preserve exact BF16/FP32 model math with zero quantization or tl.dot/TF32 truncation traps; grad_norm._sum_squares_kernel and dk_rot head reductions reorder FP32 sums within standard FP32 rounding.

## Platforms used

| Platform | What ran there and how much |
|---|---|
| Modal | The official 3-repeat compare.py lock on 8x B300; the lock run (3c4ac8e1, 2026-12-09, app ap-Q0lBpHjIXYYfPK0Q1n6egW) billed $108.48 |
| HuggingFace (not a best-use track) | The scrubbed agent trajectories archive linked in `trajectories` |
| Lovable | The public, sign-in-free results dashboard and writeup for every track (locks, per-phase breakdowns, the trajectories audit) |

## Acknowledgment

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
