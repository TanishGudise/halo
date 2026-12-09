#!/usr/bin/env python
"""1-GPU CUDA smoke test for Inkling-2-Mini Wave 1 + Wave 2 (P0-P5) combined parity and CUDA-graph composability."""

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
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"


def _make_lora_model():
    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(device=DEV, dtype=torch.bfloat16)
    # The row's attention: its unpadded forward hands the layers no mask, so the whole-layer graphs capture.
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
    gen = torch.Generator(device=DEV).manual_seed(19)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, device=DEV, dtype=param.dtype, generator=gen) * 0.05)
    return model.train()


def check_wave2_parity_and_cuda_graph_replay() -> None:
    model_ref = _make_lora_model()
    model_opt = _make_lora_model()
    model_opt.load_state_dict(model_ref.state_dict())
    assert model_opt.config._attn_implementation == INKLING2_RELATIVE_FLEX

    model_ref.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model_opt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(23)
    input_ids = torch.randint(0, vocab, (1, 160), device=DEV, generator=gen)
    labels = input_ids.clone()
    labels[:, :64] = -100

    # Baseline: Wave 1 + Wave 2 disabled.
    with (
        env_pinned("HALO_INKLING2_FUSED_HEAD", "0"),
        env_pinned("HALO_INKLING2_ADAPTIVE_GC", "0"),
        env_pinned("HALO_INKLING2_CUDA_GRAPHS", "0"),
        env_pinned("HALO_INKLING2_FUSED_CONV", "0"),
        env_pinned("HALO_INKLING2_FUSED_MSG_GATE", "0"),
        env_pinned("HALO_INKLING2_FUSED_ATTN", "0"),
        env_pinned("HALO_INKLING2_FUSED_ROUTER", "0"),
    ):
        model_ref.zero_grad(set_to_none=True)
        loss = model_ref(input_ids=input_ids, labels=labels).loss
        loss.backward()
        loss_ref = loss.detach()
        del loss
        ref_grads = {n: p.grad.detach().clone() for n, p in model_ref.named_parameters() if p.grad is not None}

    # Full Wave 1 + Wave 2 stack: 4 steps (2 warmup + capture + replay).
    text_model = model_opt.base_model.model.model
    with (
        env_pinned("HALO_INKLING2_FUSED_HEAD", "1"),
        env_pinned("HALO_INKLING2_ADAPTIVE_GC", "1"),
        env_pinned("HALO_INKLING2_CUDA_GRAPHS", "1"),
        env_pinned("HALO_INKLING2_GC_SAFETY_GIB", "0.0"),
        env_pinned("HALO_INKLING2_FUSED_CONV", "1"),
        env_pinned("HALO_INKLING2_FUSED_MSG_GATE", "1"),
        env_pinned("HALO_INKLING2_FUSED_ATTN", "1"),
        env_pinned("HALO_INKLING2_FUSED_ROUTER", "1"),
    ):
        for _ in range(4):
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
            f"expected 1 unified {expected_calls}-call Wave 1+2 CUDA graph, got {len(unified_state.entries)} "
            f"(failed={len(unified_state.failed)}, per_layer={len(graph_state.entries)})"
        )
        captured_label = f"unified=1({expected_calls} calls)"
    else:
        assert len(graph_state.entries) == expected_calls, (
            f"expected {expected_calls} captured Wave 1+2 CUDA graphs, got {len(graph_state.entries)} "
            f"(failed={len(graph_state.failed)})"
        )
        captured_label = f"graphs={len(graph_state.entries)}/{expected_calls}"
    torch.testing.assert_close(loss_opt.float(), loss_ref.float(), rtol=3e-2, atol=3e-2)
    for name, ref_g in ref_grads.items():
        opt_p = dict(model_opt.named_parameters())[name]
        assert opt_p.grad is not None
        torch.testing.assert_close(opt_p.grad.float(), ref_g.float(), rtol=8e-2, atol=8e-2)
    log(
        f"  wave2_parity_and_cuda_graph_replay: {captured_label}, "
        f"loss_ref={loss_ref.item():.5f}, loss_opt={loss_opt.item():.5f}"
    )


def check_sac_parity() -> None:
    """Every call under selective checkpointing with its attention kept, with Wave 2's kernels and compiled
    FlexAttention, against the same model with no checkpointing. The plan holds both off the first forward, so the
    second is compared, and its recompute runs no FlexAttention forward. FlexAttention's backward accumulates the
    relative-bias gradient with atomics, so the two agree to rounding rather than bit for bit."""
    model_ref = _make_lora_model()
    model_opt = _make_lora_model()
    model_opt.load_state_dict(model_ref.state_dict())
    model_opt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(29)
    input_ids = torch.randint(0, vocab, (1, 160), device=DEV, generator=gen)
    labels = input_ids.clone()
    labels[:, :64] = -100

    with env_pinned("HALO_INKLING2_ADAPTIVE_GC", "0"):
        model_ref.zero_grad(set_to_none=True)
        loss = model_ref(input_ids=input_ids, labels=labels).loss
        loss.backward()
        loss_ref = loss.detach()
        del loss
        ref_grads = {n: p.grad.detach().clone() for n, p in model_ref.named_parameters() if p.grad is not None}

    sac_calls = {"n": 0, "kept": 0}
    select, runner = wave1._select_gc_plan, wave1.run_sac_checkpointed

    def every_call_selective_and_kept(flags, *args, **kwargs):
        return frozenset(), frozenset(range(len(flags))), frozenset(range(len(flags)))

    def counting_runner(*args, **kwargs):
        sac_calls["n"] += 1
        sac_calls["kept"] += bool(kwargs.get("keep_attention"))
        return runner(*args, **kwargs)

    wave1._select_gc_plan, wave1.run_sac_checkpointed = every_call_selective_and_kept, counting_runner
    try:
        with env_pinned("HALO_INKLING2_ADAPTIVE_GC", "1"), env_pinned("HALO_INKLING2_CUDA_GRAPHS", "0"):
            for _ in range(2):
                model_opt.zero_grad(set_to_none=True)
                loss = model_opt(input_ids=input_ids, labels=labels).loss
                loss.backward()
                # Keep no graph into the next step, as HF's Trainer does: a live one holds its parameters'
                # AccumulateGrad nodes, made on the default stream, and invalidates the next step's graph capture.
                loss_opt = loss.detach()
                del loss
    finally:
        wave1._select_gc_plan, wave1.run_sac_checkpointed = select, runner

    expected_calls = len(wave1._build_call_schedule(model_opt.base_model.model.model))
    assert sac_calls["n"] == expected_calls, f"expected {expected_calls} selective calls, got {sac_calls['n']}"
    assert sac_calls["kept"] == expected_calls, f"expected {expected_calls} kept attentions, got {sac_calls['kept']}"
    torch.testing.assert_close(loss_opt.float(), loss_ref.float(), rtol=1e-3, atol=1e-3)
    for name, ref_g in ref_grads.items():
        opt_p = dict(model_opt.named_parameters())[name]
        assert opt_p.grad is not None, name
        torch.testing.assert_close(opt_p.grad.float(), ref_g.float(), rtol=2e-2, atol=2e-2)
    log(
        f"  sac_parity: calls={sac_calls['n']}/{expected_calls}, loss_ref={loss_ref.item():.5f}, loss_sac={loss_opt.item():.5f}"
    )


@gpu_test_main(exact_world_size=1, prefix="inkling2_wave2", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "wave2_parity_and_cuda_graph_replay", check_wave2_parity_and_cuda_graph_replay)
    record_check(checks, "sac_parity", check_sac_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
