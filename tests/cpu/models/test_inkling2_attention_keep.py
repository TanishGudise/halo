#!/usr/bin/env python
"""Kept attention on Inkling 2 / Inkling-2-Mini checkpointed layer calls (``AttentionKeep`` in
``halo/models/attention/inkling2_relative_flex.py``): the recompute reads back the kernel's output instead of running
FlexAttention again, the relative logits are kept as their factors, and loss and gradients equal those of no
checkpointing bit for bit. FlexAttention runs on Dynamo's eager backend, which a CPU runs."""

from __future__ import annotations

import contextlib
from unittest import mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex, relative_logits
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_GIB = 1 << 30
_H200_TOTAL = int(139.8 * _GIB)
_H200_PLAN_ALLOC = int(49.3 * _GIB)
# Past FlexAttention's 129-token minimum row, so no row is padded and the relative logits are rebuilt from factors.
_LENGTH = 160


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


def test_relative_logits_are_the_transposed_product_laid_out_heads_first():
    gen = torch.Generator().manual_seed(0)
    states = torch.randn(2, 40, 3, 16, generator=gen, dtype=torch.bfloat16)
    proj = torch.randn(16, 24, generator=gen, dtype=torch.bfloat16)
    logits = relative_logits(states, proj)
    assert logits.is_contiguous() and logits.shape == (2, 3, 40, 24)
    assert torch.equal(logits, (states @ proj).transpose(1, 2))


@contextlib.contextmanager
def _flex_on_cpu(calls: list):
    compiled = torch.compile(flex_attention, dynamic=True, backend="aot_eager")

    def traced(query, key, value, **kwargs):
        calls.append(query.shape[2])
        return compiled(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
        mock.patch.object(kernel, "_compiled_block_mask", create_block_mask),
    ):
        yield


def _make_lora_model(dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(dtype=dtype)
    base.config._attn_implementation = register_inkling2_relative_flex()
    excite_messages(base)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    model = get_peft_model(base, lora_cfg).to(dtype=dtype)
    gen = torch.Generator().manual_seed(19)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.05)
    return model.train()


@contextlib.contextmanager
def _plan(model: torch.nn.Module, *, selective: bool, keep_attention: bool):
    """Publish a step plan for one forward, as ``_build_step_plan`` does on CUDA; it builds none on CPU."""
    text_model = model.base_model.model.model
    total = len(wave1._build_call_schedule(text_model))
    plan = wave1._StepPlan(
        model_id=id(text_model),
        total_calls=total,
        skip_gc_calls=frozenset(),
        graph_eligible=False,
        static_position_ids=None,
        graph_state=None,
        seq_len=0,
        sac_calls=frozenset(range(total)) if selective else frozenset(),
        keep_attention=keep_attention,
    )
    stack = wave1._plan_state.__dict__.setdefault("stack", [])
    stack.append(plan)
    try:
        yield
    finally:
        stack.pop()


def _run(model, input_ids, *, mode: str):
    """``(loss, grads, kernel calls in the forward, kernel calls in the backward)``."""
    model.zero_grad(set_to_none=True)
    calls: list = []
    with _flex_on_cpu(calls):
        if mode == "none":
            model.gradient_checkpointing_disable()
            loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
            with _plan(model, selective=mode.startswith("sac"), keep_attention=mode.endswith("keep")):
                loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        forward_calls = len(calls)
        loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, forward_calls, len(calls) - forward_calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kept_attention_equals_no_checkpointing_and_skips_the_recompute_kernel(monkeypatch, dtype):
    rebuilt = []
    rebuild = kernel._RebuiltLogits.rebuild

    def counting_rebuild(self):
        rebuilt.append(self.size)
        return rebuild(self)

    monkeypatch.setattr(kernel._RebuiltLogits, "rebuild", counting_rebuild)
    model = _make_lora_model(dtype)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocab, (2, _LENGTH), generator=torch.Generator().manual_seed(23))
    total = len(wave1._build_call_schedule(model.base_model.model.model))

    loss_none, grads_none, fwd_none, bwd_none = _run(model, input_ids, mode="none")
    assert (fwd_none, bwd_none) == (total, 0)
    # The checkpoint without kept attention runs the kernel again in each call's recompute.
    _, _, fwd_full, bwd_full = _run(model, input_ids, mode="full")
    assert (fwd_full, bwd_full) == (total, total)

    for mode in ("full_keep", "sac_keep"):
        rebuilt.clear()
        loss, grads, fwd, bwd = _run(model, input_ids, mode=mode)
        assert (fwd, bwd) == (total, 0), mode
        # Every call's kernel kept its relative logits as their factors and rebuilt them for its backward.
        assert len(rebuilt) >= total, (mode, len(rebuilt))
        assert torch.equal(loss, loss_none), mode
        assert grads.keys() == grads_none.keys() and grads
        for name, grad in grads_none.items():
            assert torch.equal(grads[name], grad), (mode, name)


def test_a_recompute_with_more_attention_calls_than_its_forward_fails_loudly():
    keep = kernel.AttentionKeep()
    keep.record(torch.zeros(1, requires_grad=True), torch.zeros(1))
    keep.recorded = True
    out, lse = keep.replay()
    assert out.requires_grad and not lse.requires_grad
    with pytest.raises(RuntimeError, match="recompute ran 2 attention calls"):
        keep.replay()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sink_scaled_transposed_output_is_the_four_ops_bit_for_bit(dtype):
    gen = torch.Generator().manual_seed(3)
    out0 = torch.randn(2, 3, 40, 16, generator=gen).to(dtype)
    share0 = torch.rand(2, 3, 40, generator=gen)
    grad = torch.randn(2, 40, 3, 16, generator=gen).to(dtype)

    def run(fused: bool):
        out, share = out0.clone().requires_grad_(), share0.clone().requires_grad_()
        if fused:
            result = kernel._SinkScaledTransposed.apply(out, share)
        else:
            result = (out.float() * share.unsqueeze(-1)).to(dtype).transpose(1, 2).contiguous()
        result.backward(grad)
        return result.detach(), out.grad, share.grad

    for got, want in zip(run(True), run(False), strict=True):
        assert got.dtype == want.dtype and got.is_contiguous() and torch.equal(got, want)


def test_flex_kernel_options_take_overrides_from_the_environment(monkeypatch):
    assert kernel.kernel_options(torch.float32) is None
    monkeypatch.delenv(kernel.KERNEL_OPTIONS_ENV, raising=False)
    assert kernel.kernel_options(torch.bfloat16) == kernel._KERNEL_OPTIONS
    monkeypatch.setenv(kernel.KERNEL_OPTIONS_ENV, "BLOCK_M1=64, num_warps=8")
    assert kernel.kernel_options(torch.bfloat16) == {**kernel._KERNEL_OPTIONS, "BLOCK_M1": 64, "num_warps": 8}
    monkeypatch.setenv(kernel.KERNEL_OPTIONS_ENV, "BLOCK_M1")
    with pytest.raises(ValueError, match="NAME=int"):
        kernel.kernel_options(torch.bfloat16)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def _mini_48_call_schedule() -> tuple[bool, ...]:
    per_layer_full = [((i + 1) % 6 == 0) for i in range(24)]
    schedule = list(per_layer_full[:6])
    for _ in range(3):
        schedule.extend(per_layer_full[6:18])
    schedule.extend(per_layer_full[18:])
    return tuple(schedule)


# (uncheckpointed, selective, attention kept) per token count of the row's nine points on the measured H200.
_H200_PLANS = {
    1024: (48, 0, False),  # 1024x1
    2048: (48, 0, False),  # 2048x1
    4096: (44, 4, True),  # 4096x1
    8192: (12, 36, True),  # 8192x1
    16384: (0, 27, True),  # 1024x16, 2048x8, 8192x2, 16384x1
    20480: (0, 10, True),  # 4096x5
}


def _predicted_peak_gib(n_tokens: int, skipped: int, selective: int, keep: bool) -> float:
    k = n_tokens / 1024
    kept = (48 - skipped) * wave1._KEEP_ATTENTION_GIB_PER_1K_TOK_PER_CALL if keep else 0.0
    return wave1._checkpointed_step_gib(n_tokens, _H200_PLAN_ALLOC) + k * (
        skipped * wave1._ACTIVATION_GIB_PER_1K_TOK_PER_CALL + selective * wave1._SAC_GIB_PER_1K_TOK_PER_CALL + kept
    )


@pytest.mark.parametrize("n_tokens", sorted(_H200_PLANS))
def test_gc_plan_h200_points(n_tokens):
    safety = wave1._DEFAULT_GC_SAFETY_GIB
    skip, selective, keep = wave1._select_gc_plan(
        _mini_48_call_schedule(), n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC, safety_gib=safety
    )
    assert (len(skip), len(selective), keep) == _H200_PLANS[n_tokens]
    assert not skip & selective
    assert _predicted_peak_gib(n_tokens, len(skip), len(selective), keep) <= _H200_TOTAL / _GIB - safety


def test_kept_attention_comes_before_selective_calls():
    """At 4096x5 the budget keeps every checkpointed call's attention before it makes a call selective."""
    schedule = _mini_48_call_schedule()
    _, selective_without, _ = wave1._select_gc_plan(
        schedule, 20480, _H200_TOTAL, _H200_PLAN_ALLOC, keep_attention=False
    )
    _, selective_with, keep = wave1._select_gc_plan(schedule, 20480, _H200_TOTAL, _H200_PLAN_ALLOC)
    assert keep and len(selective_with) < len(selective_without)


def test_a_card_without_room_for_kept_attention_keeps_none():
    skip, selective, keep = wave1._select_gc_plan(_mini_48_call_schedule(), 16384, 80 * _GIB, 50 * _GIB)
    assert skip == selective == frozenset() and not keep


def test_first_training_forward_holds_selective_and_kept_off():
    model = torch.nn.Linear(2, 2)
    assert wave1._is_first_training_forward(model)
    assert not wave1._is_first_training_forward(model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
