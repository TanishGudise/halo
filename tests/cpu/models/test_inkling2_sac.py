#!/usr/bin/env python
"""CPU and ``TRITON_INTERPRET=1`` tests for Inkling 2 / Inkling-2-Mini selective activation checkpointing
(``halo/models/families/inkling2_sac.py``) and the adaptive GC plan's three tiers."""

from __future__ import annotations

import contextlib
import os

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import CheckpointPolicy

from halo.models.families import inkling2 as ink_fam
from halo.models.families import inkling2_sac as sac
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families import inkling2_wave2 as wave2
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_GIB = 1 << 30
_H200_TOTAL = int(139.8 * _GIB)
_H200_PLAN_ALLOC = int(49.3 * _GIB)
_SAVE, _RECOMPUTE = CheckpointPolicy.MUST_SAVE, CheckpointPolicy.PREFER_RECOMPUTE
_aten = torch.ops.aten

_REQUIRES_INTERPRET = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1"
)


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def _t(*shape: int) -> torch.Tensor:
    return torch.empty(*shape)


@pytest.mark.parametrize(
    ("op", "args", "expected"),
    [
        (_aten.mm.default, (_t(4, 2304), _t(2304, 3072)), _SAVE),  # q/k/v projections
        (_aten.mm.default, (_t(4, 3072), _t(3072, 2304)), _SAVE),  # o_proj
        (_aten.addmm.default, (_t(8), _t(4, 4608), _t(4608, 8)), _SAVE),  # message gate
        (_aten._grouped_mm.default, (_t(16, 2304), _t(2, 2304, 2304)), _SAVE),  # expert gate/up
        (_aten._grouped_mm.default, (_t(16, 1152), _t(2, 1152, 2304)), _RECOMPUTE),  # expert down
        (_aten.addmm.default, (_t(4, 3072), _t(4, 16), _t(16, 3072)), _RECOMPUTE),  # LoRA-B epilogue
        (_aten.bmm.default, (_t(24, 4, 16), _t(24, 16, 1024)), _RECOMPUTE),  # relative-bias logits
        (_aten.mm.default, (_t(4, 16), _t(16, 3072)), _RECOMPUTE),
        (_aten.tanh.default, (_t(4, 2304),), _RECOMPUTE),
        (_aten.mul.Tensor, (_t(4, 2304), _t(4, 2304)), _RECOMPUTE),
    ],
)
def test_policy_keeps_long_contractions_only(op, args, expected):
    assert sac.sac_policy(None, op, *args) == expected


# ---------------------------------------------------------------------------
# Plan tiers
# ---------------------------------------------------------------------------


def _mini_48_call_schedule() -> tuple[bool, ...]:
    per_layer_full = [((i + 1) % 6 == 0) for i in range(24)]
    schedule = list(per_layer_full[:6])
    for _ in range(3):
        schedule.extend(per_layer_full[6:18])
    schedule.extend(per_layer_full[18:])
    return tuple(schedule)


def _predicted_peak_gib(n_tokens: int, skipped: int, selective: int) -> float:
    k = n_tokens / 1024
    return wave1._checkpointed_step_gib(n_tokens, _H200_PLAN_ALLOC) + k * (
        skipped * wave1._ACTIVATION_GIB_PER_1K_TOK_PER_CALL + selective * wave1._SAC_GIB_PER_1K_TOK_PER_CALL
    )


# (uncheckpointed, selective) per token count of the row's nine points on the measured H200.
_H200_TIERS = {
    1024: (48, 0),  # 1024x1
    2048: (48, 0),  # 2048x1
    4096: (34, 14),  # 4096x1
    8192: (7, 41),  # 8192x1
    16384: (0, 26),  # 1024x16, 2048x8, 8192x2, 16384x1
    20480: (0, 17),  # 4096x5
}


@pytest.mark.parametrize("n_tokens", sorted(_H200_TIERS))
def test_gc_tiers_h200_points(n_tokens):
    schedule = _mini_48_call_schedule()
    full = {i for i, is_full in enumerate(schedule) if is_full}
    safety = wave1._DEFAULT_GC_SAFETY_GIB
    skip, selective = wave1._select_gc_tiers(schedule, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC, safety_gib=safety)
    assert (len(skip), len(selective)) == _H200_TIERS[n_tokens]
    assert not skip & selective
    assert _predicted_peak_gib(n_tokens, len(skip), len(selective)) <= _H200_TOTAL / _GIB - safety
    tiered = skip | selective
    assert full <= tiered or tiered <= full, "full-attention calls take a tier before any sliding call"
    # Without selective checkpointing the plan is the uncheckpointed set alone, as before.
    plain_skip, plain_selective = wave1._select_gc_tiers(
        schedule, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC, safety_gib=safety, sac=False
    )
    assert plain_selective == frozenset()
    assert plain_skip == wave1._select_skip_gc_calls(schedule, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC)


def test_gc_tiers_hold_more_calls_out_of_full_recompute():
    """Every point keeps at least as many calls out of full checkpointing as the uncheckpointed tier alone did."""
    schedule = _mini_48_call_schedule()
    for n_tokens in (*_H200_TIERS, 32768):
        skip, selective = wave1._select_gc_tiers(schedule, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC)
        plain = wave1._select_skip_gc_calls(schedule, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC)
        assert len(skip) + len(selective) >= len(plain), n_tokens


def test_gc_tiers_small_card_stays_checkpointed():
    skip, selective = wave1._select_gc_tiers(_mini_48_call_schedule(), 16384, 80 * _GIB, 50 * _GIB)
    assert skip == selective == frozenset()


def test_sac_held_off_first_training_forward():
    model = torch.nn.Linear(2, 2)
    calls = frozenset({1, 2})
    assert wave1._hold_sac_off_first_forward(model, calls) == frozenset()
    assert wave1._hold_sac_off_first_forward(model, calls) == calls
    assert wave1._hold_sac_off_first_forward(model, calls) == calls


# ---------------------------------------------------------------------------
# Parity: selective vs full checkpointing vs none, on the tiny looped model
# ---------------------------------------------------------------------------


def _make_lora_model(dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(dtype=dtype)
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
def _plan(model: torch.nn.Module, *, sac_calls: str):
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
        sac_calls=frozenset(range(total)) if sac_calls == "all" else frozenset(),
    )
    stack = wave1._plan_state.__dict__.setdefault("stack", [])
    stack.append(plan)
    try:
        yield plan
    finally:
        stack.pop()


def _run(model, input_ids, *, mode: str):
    model.zero_grad(set_to_none=True)
    if mode == "none":
        model.gradient_checkpointing_disable()
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        with _plan(model, sac_calls="all" if mode == "sac" else "none"):
            loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads


def _count_policy(monkeypatch) -> dict[str, int]:
    counts = {"saved": 0, "replayed": 0, "sac_calls": 0}
    policy, runner = sac.sac_policy, wave1.run_sac_checkpointed

    def counting_policy(ctx, op, *args, **kwargs):
        decision = policy(ctx, op, *args, **kwargs)
        if decision == _SAVE:
            counts["replayed" if ctx.is_recompute else "saved"] += 1
        return decision

    def counting_runner(*args, **kwargs):
        counts["sac_calls"] += 1
        return runner(*args, **kwargs)

    monkeypatch.setattr(sac, "sac_policy", counting_policy)
    monkeypatch.setattr(wave1, "run_sac_checkpointed", counting_runner)
    # The tiny model's widest contraction is its hidden size: keep its projections and expert gate/up, recompute its
    # narrower expert down projection, as the policy splits Mini's.
    monkeypatch.setattr(sac, "SAC_MIN_CONTRACTION", TINY_INKLING2_LOOP_TEXT["hidden_size"])
    return counts


def _assert_parity(monkeypatch, *, dtype: torch.dtype) -> None:
    model = _make_lora_model(dtype)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocab, (2, 96), generator=torch.Generator().manual_seed(23))
    loss_none, grads_none = _run(model, input_ids, mode="none")
    loss_full, grads_full = _run(model, input_ids, mode="full")
    counts = _count_policy(monkeypatch)
    loss_sac, grads_sac = _run(model, input_ids, mode="sac")

    total = len(wave1._build_call_schedule(model.base_model.model.model))
    assert counts["sac_calls"] == total
    assert counts["saved"] > 0 and counts["replayed"] == counts["saved"], counts
    assert grads_sac.keys() == grads_full.keys() == grads_none.keys() and grads_sac
    # Against no checkpointing, bit for bit: the backward reads the kept outputs and recomputes the rest with the same
    # kernels, and the non-reentrant checkpoint leaves the autograd graph's shape, so every gradient sums its
    # contributions in the same order.
    assert torch.equal(loss_sac, loss_none)
    for name, grad in grads_none.items():
        assert torch.equal(grads_sac[name], grad), name
    # The reentrant full checkpoint the recipe sets runs each layer's backward on its own, so a layer's incoming
    # gradients sum in another order: it differs from no checkpointing by rounding, and from selective by as much.
    assert torch.equal(loss_sac, loss_full)
    tol = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 1e-3}
    for name, grad in grads_full.items():
        torch.testing.assert_close(grads_sac[name], grad, **tol, msg=name)
        torch.testing.assert_close(grads_none[name], grad, **tol, msg=name)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sac_matches_full_checkpointing_eager(monkeypatch, dtype):
    _assert_parity(monkeypatch, dtype=dtype)


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sac_matches_full_checkpointing_wave2_triton(monkeypatch, dtype):
    """The Wave 2 Triton autograd Functions (short convolutions, MessageGate, packed attention and L2Clip, router)
    run outside the dispatcher, so selective checkpointing recomputes them, and the matmuls inside them stay kept."""
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(wave2, "fused_conv_enabled", lambda: True)
    monkeypatch.setattr(wave2, "fused_msg_gate_enabled", lambda: True)
    monkeypatch.setattr(wave2, "fused_attn_enabled", lambda: True)
    monkeypatch.setattr(wave2, "fused_router_enabled", lambda: True)
    monkeypatch.setattr(wave1, "fused_head_enabled", lambda: False)
    monkeypatch.setattr(wave1, "adaptive_gc_enabled", lambda: False)
    monkeypatch.setattr(ink_fam, "uses_attention_residual_kernels", lambda _t: False)
    _assert_parity(monkeypatch, dtype=dtype)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
