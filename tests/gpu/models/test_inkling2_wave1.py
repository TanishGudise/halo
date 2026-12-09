#!/usr/bin/env python
"""1-GPU CUDA smoke test for Inkling-2-Mini Wave 1 (P1 fused frozen FLCE head + P0 adaptive GC & whole-layer graphs).

Verifies on CUDA that:
1. Fused frozen FLCE head with supervised-token compaction matches upstream materialized softcap + CE on loss,
   ``token_accuracy``, and LoRA gradients (under attention-only LoRA with ``lm_head.weight.requires_grad == False``).
2. 1-GPU adaptive GC bypass + per-call-ordinal whole-layer CUDA graphs capture and replay cleanly across looped
   passes 0/1/2 of ``Inkling2LoopForCausalLM`` with exact loss and gradient parity against full checkpointing.
"""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from halo.env import env_pinned
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

DEV = "cuda"


def _make_lora_model(*, composite: bool, flex: bool = False):
    """``flex`` runs the row's ``inkling2_relative_flex``, whose unpadded forward hands the layers no mask, so the
    whole-layer graphs capture as on the row; the default backend's dense mask makes every layer refuse them."""
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    base = tiny_family_model(family).to(device=DEV, dtype=torch.bfloat16)
    if flex:
        base.config._attn_implementation = register_inkling2_relative_flex()
    excite_messages(base)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    model = get_peft_model(base, lora_cfg).to(device=DEV, dtype=torch.bfloat16)
    return model.train()


def check_fused_head_parity() -> None:
    model_ref = _make_lora_model(composite=True)
    model_fused = _make_lora_model(composite=True)
    model_fused.load_state_dict(model_ref.state_dict())

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(11)
    input_ids = torch.randint(0, vocab, (1, 160), device=DEV, generator=gen)
    labels = input_ids.clone()
    labels[:, :96] = -100  # completion-only mask

    with env_pinned("HALO_INKLING2_FUSED_HEAD", "0"), env_pinned("HALO_INKLING2_ADAPTIVE_GC", "0"):
        out_ref = model_ref(input_ids=input_ids, labels=labels)
        out_ref.loss.backward()

    with env_pinned("HALO_INKLING2_FUSED_HEAD", "1"), env_pinned("HALO_INKLING2_ADAPTIVE_GC", "0"):
        out_fused = model_fused(input_ids=input_ids, labels=labels)
        out_fused.loss.backward()

    assert out_fused.logits is None, "fused head must not materialize [B, S, V] logits"
    assert out_fused.get("token_accuracy") is not None, "fused head must populate token_accuracy"
    torch.testing.assert_close(out_fused.loss.float(), out_ref.loss.float(), rtol=2e-2, atol=2e-2)
    matched = 0
    for (n1, p1), (n2, p2) in zip(model_ref.named_parameters(), model_fused.named_parameters(), strict=True):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            torch.testing.assert_close(p2.grad.float(), p1.grad.float(), rtol=5e-2, atol=5e-2)
            matched += 1
    assert matched > 0
    log(
        f"  fused_head_parity: loss_ref={out_ref.loss.item():.5f}, loss_fused={out_fused.loss.item():.5f}, params={matched}"
    )


def check_adaptive_gc_and_cuda_graph_parity() -> None:
    model_ref = _make_lora_model(composite=False, flex=True)
    model_opt = _make_lora_model(composite=False, flex=True)
    assert model_opt.config._attn_implementation == INKLING2_RELATIVE_FLEX
    model_opt.load_state_dict(model_ref.state_dict())

    model_ref.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model_opt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(17)
    input_ids = torch.randint(0, vocab, (1, 160), device=DEV, generator=gen)
    labels = input_ids.clone()
    labels[:, :64] = -100

    # Reference: checkpointed eager (no adaptive GC, no CUDA graphs).
    with (
        env_pinned("HALO_INKLING2_FUSED_HEAD", "1"),
        env_pinned("HALO_INKLING2_ADAPTIVE_GC", "0"),
        env_pinned("HALO_INKLING2_CUDA_GRAPHS", "0"),
    ):
        model_ref.zero_grad(set_to_none=True)
        loss = model_ref(input_ids=input_ids, labels=labels).loss
        loss.backward()
        loss_ref = loss.detach()
        del loss
        ref_grads = {n: p.grad.detach().clone() for n, p in model_ref.named_parameters() if p.grad is not None}

    # Wave 1: run 4 steps (2 warmup + 1 capture + 1 replay) without stepping weights so replay matches ref exactly.
    text_model = model_opt.base_model.model.model
    with (
        env_pinned("HALO_INKLING2_FUSED_HEAD", "1"),
        env_pinned("HALO_INKLING2_ADAPTIVE_GC", "1"),
        env_pinned("HALO_INKLING2_CUDA_GRAPHS", "1"),
        env_pinned("HALO_INKLING2_GC_SAFETY_GIB", "0.0"),
    ):
        for step in range(4):
            model_opt.zero_grad(set_to_none=True)
            loss = model_opt(input_ids=input_ids, labels=labels).loss
            loss.backward()
            # Keep no graph into the next step, as HF's Trainer does: a live one holds its parameters'
            # AccumulateGrad nodes, made on the default stream, and invalidates the next step's graph capture.
            loss_opt = loss.detach()
            del loss

    unified_state = wave1._get_unified_graph_state(text_model)
    graph_state = wave1._get_model_graph_state(text_model)
    expected_calls = len(wave1._build_call_schedule(text_model))
    if wave1.unified_graph_enabled():
        assert len(unified_state.entries) == 1 and not unified_state.failed, (
            f"expected 1 unified {expected_calls}-call CUDA graph, got {len(unified_state.entries)} "
            f"(failed={len(unified_state.failed)}, per_layer={len(graph_state.entries)})"
        )
        captured_label = f"unified=1({expected_calls} calls)"
    else:
        assert len(graph_state.entries) == expected_calls, (
            f"expected {expected_calls} captured per-call-ordinal CUDA graphs, got {len(graph_state.entries)} "
            f"(failed={len(graph_state.failed)})"
        )
        captured_label = f"graphs={len(graph_state.entries)}/{expected_calls}"
    torch.testing.assert_close(loss_opt.float(), loss_ref.float(), rtol=2e-2, atol=2e-2)
    for name, ref_g in ref_grads.items():
        opt_p = dict(model_opt.named_parameters())[name]
        assert opt_p.grad is not None
        torch.testing.assert_close(opt_p.grad.float(), ref_g.float(), rtol=5e-2, atol=5e-2)
    log(
        f"  adaptive_gc_and_cuda_graph_parity: {captured_label}, "
        f"loss_ref={loss_ref.item():.5f}, loss_replay={loss_opt.item():.5f}"
    )


def check_aligned_head_parity() -> None:
    """The aligned-row head against Liger's fused linear cross-entropy on CUDA at an unaligned vocabulary (Mini's
    200,058, a frozen bf16 head, softcap 30): the same loss and accuracy to fp32 rounding, the input gradient to bf16
    rounding (another GEMM kernel sums the vocabulary in another order), and the head is taken."""
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy  # noqa: PLC0415

    gen = torch.Generator(device="cuda").manual_seed(0)
    tokens, hidden_size, vocab, mem_const = 3000, 2304, 200058, 13
    hidden = (torch.randn(tokens, hidden_size, generator=gen, device="cuda") * 0.5).bfloat16()
    # A frozen parameter, as the model's head is: the aligned path moves it into a zero-padded storage.
    weight = nn.Parameter((torch.randn(vocab, hidden_size, generator=gen, device="cuda") * 0.02).bfloat16(), False)
    targets = torch.randint(0, vocab, (tokens,), generator=gen, device="cuda")
    assert wave1._takes_aligned_head(hidden, weight)

    def run(aligned: bool):
        leaf = hidden.clone().requires_grad_()
        if aligned:
            chunk = wave1._flce_chunk_size(tokens, hidden_size, vocab, mem_const)
            loss, accuracy = wave1._AlignedHeadCE.apply(leaf, weight, targets, -100, "mean", 30.0, tokens, chunk, True)
        else:
            result = liger_fused_linear_cross_entropy(
                leaf, weight, targets, None, reduction="mean", softcap=30.0, accum_dtype=torch.float32,
                return_token_accuracy=True, chunk_mem_const=mem_const,
            )  # fmt: skip
            loss, accuracy = result.loss, result.token_accuracy
        loss.backward()
        return loss.detach().float(), accuracy.detach().float(), leaf.grad.float()

    got, want = run(True), run(False)
    torch.testing.assert_close(got[0], want[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got[1], want[1], rtol=0, atol=2.0 / tokens)
    torch.testing.assert_close(got[2], want[2], rtol=2.0**-7, atol=2.0**-7 * want[2].abs().max().item())
    log(f"aligned head: loss {got[0].item():.6f} vs {want[0].item():.6f}")


def check_split_fa3_parity() -> None:
    """A Mini-shaped full-attention call (24 heads over 8, head dim 128, extent 1024, 4,096 tokens, bf16) split at the
    extent with FlashAttention-3 against the unsplit FlexAttention kernel: output and the gradients of query, key,
    value, relative states and sinks agree to bf16 rounding. Skipped where FlashAttention-3 is not installed."""
    from halo.models.attention import inkling2_relative_flex as kernel  # noqa: PLC0415

    if kernel._far_kernels(torch.device("cuda"), torch.bfloat16) is None:
        log("split FA3: flash_attn_interface not installed, skipped")
        return
    register_inkling2_relative_flex()
    gen = torch.Generator(device="cuda").manual_seed(0)
    batch, length, heads, kv_heads, dim, rank, extent = 2, 4096, 24, 8, 128, 16, 1024

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).bfloat16()

    q, k, v = (randn(batch, length, n, dim).transpose(1, 2) for n in (heads, kv_heads, kv_heads))
    states, proj, sinks = (
        randn(batch, length, heads, rank, scale=0.3),
        randn(rank, extent, scale=0.3),
        randn(batch, heads, length, 1),
    )
    grad = randn(batch, length, heads, dim)

    def run(split: bool):
        leaves = [t.detach().clone().requires_grad_() for t in (q, k, v, states, sinks)]
        with env_pinned(kernel.SPLIT_ENV, "1" if split else "0"):
            bias = kernel.relative_logits(leaves[3], proj)
            out, _ = kernel.inkling2_relative_flex_attention(
                None, *leaves[:3], None, dim**-0.5, sliding_window=None, position_bias=bias, sinks=leaves[4]
            )
        out.backward(grad)
        return [out.detach().float(), *(leaf.grad.float() for leaf in leaves)]

    for name, got, want in zip(("out", "dq", "dk", "dv", "dstates", "dsinks"), run(True), run(False), strict=True):
        gap = ((got - want).abs().max() / want.abs().max().clamp(min=1e-12)).item()
        log(f"split FA3 {name}: max diff {gap:.1e} of its peak")
        assert gap <= 3e-2, (name, gap)


@gpu_test_main(exact_world_size=1, prefix="inkling2_wave1", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "fused_head_parity", check_fused_head_parity)
    record_check(checks, "adaptive_gc_and_cuda_graph_parity", check_adaptive_gc_and_cuda_graph_parity)
    record_check(checks, "aligned_head_parity", check_aligned_head_parity)
    record_check(checks, "split_fa3_parity", check_split_fa3_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
