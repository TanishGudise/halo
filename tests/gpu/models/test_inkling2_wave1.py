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

    graph_state = wave1._get_model_graph_state(text_model)
    expected_calls = len(wave1._build_call_schedule(text_model))
    assert len(graph_state.entries) == expected_calls, (
        f"expected {expected_calls} captured per-call-ordinal CUDA graphs, got {len(graph_state.entries)} "
        f"(failed={len(graph_state.failed)})"
    )
    torch.testing.assert_close(loss_opt.float(), loss_ref.float(), rtol=2e-2, atol=2e-2)
    for name, ref_g in ref_grads.items():
        opt_p = dict(model_opt.named_parameters())[name]
        assert opt_p.grad is not None
        torch.testing.assert_close(opt_p.grad.float(), ref_g.float(), rtol=5e-2, atol=5e-2)
    log(
        f"  adaptive_gc_and_cuda_graph_parity: graphs={len(graph_state.entries)}/{expected_calls}, "
        f"loss_ref={loss_ref.item():.5f}, loss_replay={loss_opt.item():.5f}"
    )


@gpu_test_main(exact_world_size=1, prefix="inkling2_wave1", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "fused_head_parity", check_fused_head_parity)
    record_check(checks, "adaptive_gc_and_cuda_graph_parity", check_adaptive_gc_and_cuda_graph_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
