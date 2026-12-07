#!/usr/bin/env python
"""CPU unit tests for Inkling 2 / Inkling-2-Mini Wave 1 (P1 fused frozen FLCE head + P0 adaptive GC & 1-GPU graphs)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.env import env_pinned
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_GIB = 1 << 30


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 0 else 1


def _fake_liger_flce(
    input_t: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias=None,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    softcap: float | None = None,
    accum_dtype=None,
    return_token_accuracy: bool = False,
    chunk_mem_const: int = 1,
    **kwargs,
):
    """Exact PyTorch reference mimicking Liger's ``liger_fused_linear_cross_entropy`` return namespace."""
    logits = F.linear(input_t.float(), weight.float(), bias.float() if bias is not None else None)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
    acc = None
    if return_token_accuracy:
        valid = target != ignore_index
        if valid.any():
            preds = logits.argmax(dim=-1)
            acc = (preds[valid] == target[valid]).float().mean()
        else:
            acc = logits.new_zeros(())
    return SimpleNamespace(loss=loss, token_accuracy=acc, chunk_mem_const=chunk_mem_const)


# ---------------------------------------------------------------------------
# P1: Fused Frozen FLCE Head Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_tokens", [512, 1024, 2048, 4096, 8192, 16384, 20480])
def test_flce_chunk_mem_const_matches_target_chunk(n_tokens: int):
    """Tuned ``chunk_mem_const`` yields Liger chunks near ``min(n_tokens, 2048)`` at V=200058, H=2304."""
    vocab, hidden, target = 200058, 2304, 2048
    c = wave1._inkling2_flce_chunk_mem_const(n_tokens, hidden, vocab, target_chunk=target)
    assert c >= 1
    inc_factor = math.ceil(vocab / (c * hidden))
    chunk_size = min(n_tokens, _next_pow2(math.ceil(n_tokens / inc_factor)))
    assert chunk_size == min(n_tokens, target)
    # Transient bf16 logits per chunk stay <= 0.80 GiB.
    transient_gib = (chunk_size * vocab * 2) / _GIB
    assert transient_gib <= 0.80


def test_fused_inkling2_lm_head_ce_compaction_frozen_head_and_scaling(monkeypatch):
    """Compaction skips ignored prompt tokens, matches unfused softcap CE, returns accuracy, and supports frozen head."""
    recorded: list[tuple[int, int]] = []

    def spy_flce(input_t, weight, target, *args, chunk_mem_const=1, **kwargs):
        recorded.append((input_t.shape[0], chunk_mem_const))
        return _fake_liger_flce(input_t, weight, target, *args, chunk_mem_const=chunk_mem_const, **kwargs)

    liger_func = pytest.importorskip("liger_kernel.transformers.functional")
    monkeypatch.setattr(liger_func, "liger_fused_linear_cross_entropy", spy_flce)

    gen = torch.Generator().manual_seed(7)
    bsz, seq, hidden, vocab, softcap = 2, 16, 32, 97, 30.0
    h_ref = torch.randn(bsz, seq, hidden, generator=gen, requires_grad=True)
    h_fused = h_ref.detach().clone().requires_grad_(True)
    # Attention-only LoRA keeps lm_head frozen (requires_grad=False).
    w_frozen = torch.randn(vocab, hidden, generator=gen, requires_grad=False)
    labels = torch.randint(0, vocab, (bsz, seq), generator=gen)
    labels[:, :10] = -100  # prompt tokens masked out

    # Reference upstream path
    logits_ref = torch.tanh(F.linear(h_ref, w_frozen).float() / softcap) * softcap
    shift_logits = logits_ref[..., :-1, :].reshape(-1, vocab)
    shift_labels = labels[..., 1:].reshape(-1)
    loss_ref = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="mean")
    valid = shift_labels != -100
    acc_ref = (shift_logits.argmax(dim=-1)[valid] == shift_labels[valid]).float().mean()
    loss_ref.backward()

    loss_fused, acc_fused = wave1.fused_inkling2_lm_head_ce(
        h_fused, w_frozen, labels=labels, softcap=softcap, return_token_accuracy=True
    )
    loss_fused.backward()

    assert recorded and recorded[-1][0] == int(valid.sum()), "prompt tokens must be compacted out before FLCE"
    torch.testing.assert_close(loss_fused, loss_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(acc_fused, acc_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(h_fused.grad, h_ref.grad, rtol=1e-5, atol=1e-6)
    # Prompt positions (except last prompt token predicting first completion token) get zero gradient.
    assert h_fused.grad[:, :9].abs().max().item() == 0.0

    # num_items_in_batch scaling + explicit shift_labels
    h_scaled = h_ref.detach().clone().requires_grad_(True)
    loss_scaled, _ = wave1.fused_inkling2_lm_head_ce(
        h_scaled[..., :-1, :],
        w_frozen,
        shift_labels=labels[..., 1:],
        softcap=softcap,
        num_items_in_batch=20,
    )
    loss_scaled_ref = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum") / 20.0
    torch.testing.assert_close(loss_scaled, loss_scaled_ref, rtol=1e-5, atol=1e-6)


def test_fused_inkling2_lm_head_ce_all_ignored_preserves_grad_graph(monkeypatch):
    """When every label is -100, loss is 0.0 with a live autograd graph (no backward crash, zero grad)."""
    liger_func = pytest.importorskip("liger_kernel.transformers.functional")
    monkeypatch.setattr(
        liger_func,
        "liger_fused_linear_cross_entropy",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("FLCE should not be called on 0 valid tokens")),
    )
    hidden = torch.randn(1, 8, 16, requires_grad=True)
    weight = torch.randn(32, 16, requires_grad=False)
    labels = torch.full((1, 8), -100, dtype=torch.long)

    loss, acc = wave1.fused_inkling2_lm_head_ce(hidden, weight, labels=labels, softcap=30.0)
    assert loss.item() == 0.0
    assert acc is not None and acc.item() == 0.0
    loss.backward()
    assert hidden.grad is not None and hidden.grad.abs().max().item() == 0.0


def test_can_use_fused_inkling2_head_gates(monkeypatch):
    """``skip_logits=None`` fires in train mode (matching Liger's cleared-flag wrapper path) and stays off in eval."""
    monkeypatch.setattr(wave1, "_has_liger_flce", lambda: True)

    class _FakeCudaTensor(torch.Tensor):
        pass

    class _StubModel(nn.Module):
        def __init__(self, *, bias: bool = False):
            super().__init__()
            self.lm_head = nn.Linear(8, 16, bias=bias)
            self.logit_softcap = loop_modeling.Inkling2LoopSoftcap(30.0)

    model = _StubModel().train()
    labels = torch.zeros(1, 4, dtype=torch.long)
    # Pretend lm_head.weight is on CUDA for gate unit testing on CPU.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Default skip_logits=None -> True in training, False in eval.
    assert wave1._can_use_fused_inkling2_head(
        model, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )
    model.eval()
    assert not wave1._can_use_fused_inkling2_head(
        model, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )
    # Explicit skip_logits=True still works in eval; explicit skip_logits=False disables in train.
    assert wave1._can_use_fused_inkling2_head(
        model, skip_logits=True, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )
    model.train()
    assert not wave1._can_use_fused_inkling2_head(
        model, skip_logits=False, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )
    # Env var off disables it cleanly.
    with env_pinned("HALO_INKLING2_FUSED_HEAD", "0"):
        assert not wave1._can_use_fused_inkling2_head(
            model, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
        )
    # Non-zero logits_to_keep, return_dict=False, use_token_scaling, or bias refuses.
    assert not wave1._can_use_fused_inkling2_head(
        model, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=1, kwargs={}
    )
    assert not wave1._can_use_fused_inkling2_head(
        model, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={"return_dict": False}
    )
    assert not wave1._can_use_fused_inkling2_head(
        model, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={"use_token_scaling": True}
    )
    biased = _StubModel(bias=True).train()
    assert not wave1._can_use_fused_inkling2_head(
        biased, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )


# ---------------------------------------------------------------------------
# P0: Adaptive GC Budget + Looped Call Ordinals + CUDA Graph Safety Tests
# ---------------------------------------------------------------------------


def _mini_48_call_schedule() -> tuple[bool, ...]:
    """Exact 48-call schedule of Inkling-2-Mini (24 layers, layers 6..18 looped 3x, every 6th layer full_attention)."""
    per_layer_full = [((i + 1) % 6 == 0) for i in range(24)]
    schedule = list(per_layer_full[:6])
    for _ in range(3):
        schedule.extend(per_layer_full[6:18])
    schedule.extend(per_layer_full[18:])
    assert len(schedule) == 48
    assert sum(schedule) == 8  # 1 pre-loop + 3*2 loop + 1 post-loop
    return tuple(schedule)


# One H200 at c014dd7a (HF job 6b165670): the card's total, what the plan saw allocated, and each launch's peak.
_H200_TOTAL = int(139.8 * _GIB)
_H200_PLAN_ALLOC = int(49.3 * _GIB)
_H200_PEAK_ALL_SKIPPED = {1024: 67.7, 2048: 85.3}  # skip_gc=48/48, graphed: passed
_H200_OOM_PLANS = {20480: 16, 16384: 21}  # 4096x5 and 1024x16: out of memory in step 1's forward
# The same points at 55976fef (HF job 6b1668a6), which ran: uncheckpointed calls on step 1, and the run's peak
# allocated GiB.
_H200_PARTIAL_PEAKS = {20480: (4, 115.2), 16384: (6, 113.6)}
# 569d909b (HF job 6b17185c), every call checkpointed or selective: (selective calls, peak allocated GiB).
_H200_SELECTIVE_PEAKS = {20480: (10, 97.9), 16384: (19, 95.6)}


def _predicted_peak_gib(n_tokens: int, skipped: int) -> float:
    return wave1._checkpointed_step_gib(n_tokens, _H200_PLAN_ALLOC) + (
        skipped * wave1._ACTIVATION_GIB_PER_1K_TOK_PER_CALL * n_tokens / 1024
    )


def test_gc_memory_model_matches_h200_gate():
    """The memory model covers both measured peaks by at most 5 GiB and puts both plans that ran out of memory past the
    card."""
    for n_tokens, measured in _H200_PEAK_ALL_SKIPPED.items():
        predicted = _predicted_peak_gib(n_tokens, 48)
        assert measured <= predicted <= measured + 5.0, (n_tokens, predicted, measured)
    for n_tokens, skipped in _H200_OOM_PLANS.items():
        assert _predicted_peak_gib(n_tokens, skipped) > _H200_TOTAL / _GIB, n_tokens


def test_gc_memory_model_covers_h200_partial_gc_peaks():
    """The model covers every partially checkpointed peak the H200 gates measured, by at most 5 GiB."""
    for n_tokens, (skipped, measured) in _H200_PARTIAL_PEAKS.items():
        predicted = _predicted_peak_gib(n_tokens, skipped)
        assert measured <= predicted <= measured + 5.0, (n_tokens, predicted)
    for n_tokens, (selective, measured) in _H200_SELECTIVE_PEAKS.items():
        predicted = _predicted_peak_gib(n_tokens, 0) + (
            selective * wave1._SAC_GIB_PER_1K_TOK_PER_CALL * n_tokens / 1024
        )
        assert measured <= predicted <= measured + 5.0, (n_tokens, predicted)


def test_plan_reads_allocated_memory_once_per_geometry(monkeypatch):
    """A later step's read counts the step's own leftovers (the graphs' buffers), so each geometry keeps its first."""
    reads = iter(range(1, 100))
    monkeypatch.setattr(wave1.torch.cuda, "memory_allocated", lambda device=None: next(reads))
    model = nn.Linear(1, 1)
    device = torch.device("cpu")
    assert wave1._plan_time_alloc_bytes(model, device, 1, 2048) == 1
    assert wave1._plan_time_alloc_bytes(model, device, 1, 2048) == 1
    assert wave1._plan_time_alloc_bytes(model, device, 5, 4096) == 2
    assert wave1._plan_time_alloc_bytes(model, device, 1, 2048) == 1
    assert wave1._plan_time_alloc_bytes(nn.Linear(1, 1), device, 1, 2048) == 3


def test_select_skip_gc_calls_h200_and_80gb_profiles():
    """Adaptive GC bypass on the measured H200 at the row's token counts, and no bypass on an 80 GiB card."""
    schedule = _mini_48_call_schedule()
    full_indices = {i for i, is_full in enumerate(schedule) if is_full}
    safety = wave1._DEFAULT_GC_SAFETY_GIB
    expected = {1024: 48, 2048: 48, 4096: 44, 8192: 19, 16384: 7, 20480: 4, 32768: 1}
    for n_tokens, count in expected.items():
        chosen = wave1._select_skip_gc_calls(schedule, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC, safety_gib=safety)
        assert len(chosen) == count, n_tokens
        if count:
            assert _predicted_peak_gib(n_tokens, count) <= _H200_TOTAL / _GIB - safety
        if count >= len(full_indices):
            assert full_indices <= chosen, n_tokens
        elif count:
            assert chosen <= full_indices, n_tokens
    for n_tokens, skipped in _H200_OOM_PLANS.items():
        assert expected[n_tokens] < skipped

    # 80 GiB card with 50 GiB allocated & the default safety margin -> 0 bypassed at 16k/20k (zero OOM risk).
    chosen_80g = wave1._select_skip_gc_calls(schedule, 16384, 80 * _GIB, 50 * _GIB)
    assert len(chosen_80g) == 0


def test_graph_vram_gate_h200():
    """Every call graphed at 1,024 and 2,048 tokens on the measured H200, as the gate ran, and not at 4,096."""
    safety = wave1._DEFAULT_GC_SAFETY_GIB
    for n_tokens, fits in ((1024, True), (2048, True), (4096, False)):
        avail, needed = wave1._graph_vram_gib(48, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC, safety)
        assert (avail >= needed) is fits, (n_tokens, avail, needed)


@pytest.mark.parametrize("flex", [False, True])
def test_layers_get_no_mask_only_under_relative_flex(flex):
    """The whole-layer graphs refuse a layer handed a mask. An unpadded forward hands none under the row's
    ``inkling2_relative_flex``, and a dense causal mask under the default backend, so the GPU graph tests run on flex."""
    from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex  # noqa: PLC0415

    class _Stop(Exception):
        pass

    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    if flex:
        model.config._attn_implementation = register_inkling2_relative_flex()
    seen: dict[str, object] = {}

    def _record(module, args, kwargs):
        seen.update(attention_mask=kwargs.get("attention_mask"), conv_mask=kwargs.get("conv_mask"))
        raise _Stop

    model.model.layers[0].register_forward_pre_hook(_record, with_kwargs=True)
    input_ids = torch.randint(0, model.config.vocab_size, (1, 160))
    with pytest.raises(_Stop):
        model(input_ids=input_ids, labels=input_ids)
    assert seen["conv_mask"] is None
    assert (seen["attention_mask"] is None) is flex


def test_build_call_schedule_matches_tiny_inkling2_loop():
    """``_build_call_schedule`` counts every pass of looped layers in exact execution order."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    schedule = wave1._build_call_schedule(model.model)
    depth = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
    start = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
    end = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
    passes = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
    expected_len = depth + (passes - 1) * (end - start)
    assert len(schedule) == expected_len


def test_selective_gc_bypass_bit_exact_with_full_checkpoint_on_tiny_loop():
    """Selective and full GC bypass on looped Inkling2Loop match full checkpointing bit-for-bit on loss and grads."""
    torch.manual_seed(0)
    base_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(base_model)
    base_state = {k: v.clone() for k, v in base_model.state_dict().items()}
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocab, (1, 16), generator=torch.Generator().manual_seed(3))

    def _run_with_skip_set(skip_set: frozenset[int]):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
        model.load_state_dict(base_state)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        schedule = wave1._build_call_schedule(model.model)
        calls = []
        for idx, layer in enumerate(model.model.layers):
            layer.mlp.register_forward_hook(lambda *_, idx=idx: calls.append(idx))

        plan = wave1._StepPlan(
            model_id=id(model.model),
            total_calls=len(schedule),
            skip_gc_calls=skip_set,
            graph_eligible=False,
            static_position_ids=None,
            graph_state=None,
            seq_len=input_ids.shape[1],
        )
        stack = getattr(wave1._plan_state, "stack", None)
        if stack is None:
            stack = wave1._plan_state.stack = []
        stack.append(plan)
        try:
            loss = model(input_ids=input_ids, labels=input_ids).loss
        finally:
            stack.pop()
        loss.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        return loss.detach(), grads, calls, plan.call_idx

    schedule_len = len(wave1._build_call_schedule(base_model.model))
    loss_ckpt, grads_ckpt, calls_ckpt, seen_ckpt = _run_with_skip_set(frozenset())
    loss_half, grads_half, calls_half, seen_half = _run_with_skip_set(frozenset(range(0, schedule_len, 2)))
    loss_none, grads_none, calls_none, seen_none = _run_with_skip_set(frozenset(range(schedule_len)))

    assert seen_ckpt == seen_half == seen_none == schedule_len
    # Full checkpoint recomputes every call (2x); full bypass never recomputes (1x); half bypass is strictly in between.
    assert len(calls_ckpt) == 2 * schedule_len
    assert len(calls_none) == schedule_len
    assert schedule_len < len(calls_half) < 2 * schedule_len

    torch.testing.assert_close(loss_half, loss_ckpt, rtol=0.0, atol=0.0)
    torch.testing.assert_close(loss_none, loss_ckpt, rtol=0.0, atol=0.0)
    assert set(grads_half) == set(grads_ckpt) == set(grads_none)
    for name in grads_ckpt:
        torch.testing.assert_close(grads_half[name], grads_ckpt[name], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(grads_none[name], grads_ckpt[name], rtol=1e-6, atol=1e-6)


def test_position_ids_canonical_rejects_packed_rows():
    """Packed rows (restarting positions) are rejected from canonical whole-layer CUDA graph capture."""
    canonical = torch.arange(16).unsqueeze(0)
    batched_canonical = torch.arange(16).unsqueeze(0).expand(2, -1).contiguous()
    packed = torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0)
    shifted = (torch.arange(16) + 4).unsqueeze(0)
    device = torch.device("cpu")

    assert wave1._position_ids_are_canonical(None, 16, device)
    assert wave1._position_ids_are_canonical(canonical, 16, device)
    assert wave1._position_ids_are_canonical(batched_canonical, 16, device)
    assert not wave1._position_ids_are_canonical(packed, 16, device)
    assert not wave1._position_ids_are_canonical(shifted, 16, device)


def test_model_graph_state_ordinal_isolation_and_fallback(monkeypatch):
    """Per-call-ordinal caching isolates looped passes 0/1/2, invalidates on param rebind, and falls back on error."""
    captures: list[tuple[int, tuple]] = []

    class _ToyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4))

    layer = _ToyLayer().train()

    def _inner(mod, x, b, **kwargs):
        return x @ mod.w

    def _fake_make_graphed(adapter, sample_args, **kwargs):
        captures.append((len(sample_args), tuple(t.shape for t in sample_args)))
        return lambda *args: args[0] @ adapter.layer.w + 1.0

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", _fake_make_graphed)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a, **kw: False)

    state = wave1._ModelGraphState()
    static_pos = torch.arange(8).unsqueeze(0)
    x = torch.randn(1, 8, 4, requires_grad=True)
    b = torch.zeros(1, 8, 1, 4, requires_grad=False)

    # First 2 calls per call_idx warm up eagerly (return None); 3rd call captures and runs graphed.
    for call_idx in (6, 18, 30):
        assert (
            state.run_or_capture(
                call_idx=call_idx,
                layer=layer,
                inner_forward=_inner,
                dynamic_tensors=(x, b),
                static_position_ids=static_pos,
                seq_len=8,
                cache_offset=None,
                model_id=1,
            )
            is None
        )
        assert (
            state.run_or_capture(
                call_idx=call_idx,
                layer=layer,
                inner_forward=_inner,
                dynamic_tensors=(x, b),
                static_position_ids=static_pos,
                seq_len=8,
                cache_offset=None,
                model_id=1,
            )
            is None
        )
        out = state.run_or_capture(
            call_idx=call_idx,
            layer=layer,
            inner_forward=_inner,
            dynamic_tensors=(x, b),
            static_position_ids=static_pos,
            seq_len=8,
            cache_offset=None,
            model_id=1,
        )
        assert out is not None

    # All 3 loop pass ordinals captured distinct entries.
    assert len(state.entries) == 3
    assert len(captures) == 3

    # Rebinding a parameter invalidates the cached entry cleanly (returns None to fall back / re-warm).
    layer.w = nn.Parameter(torch.ones(4, 4) * 2.0)
    out_rebound = state.run_or_capture(
        call_idx=6,
        layer=layer,
        inner_forward=_inner,
        dynamic_tensors=(x, b),
        static_position_ids=static_pos,
        seq_len=8,
        cache_offset=None,
        model_id=1,
    )
    assert out_rebound is not None  # warmups already satisfied, recaptures cleanly with new ptr
    assert len(captures) == 4

    # Capture failure marks the key failed and falls back cleanly to None (eager_no_gc).
    monkeypatch.setattr(
        torch.cuda,
        "make_graphed_callables",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("synthetic capture failure")),
    )
    for _ in range(wave1._GRAPH_WARMUP_CALLS + 1):
        res = state.run_or_capture(
            call_idx=99,
            layer=layer,
            inner_forward=_inner,
            dynamic_tensors=(x, b),
            static_position_ids=static_pos,
            seq_len=8,
            cache_offset=None,
            model_id=1,
        )
        assert res is None
    assert any(key[0] == 99 for key in state.failed)


def test_graph_refusal_logging_once_and_extra_kwargs_allow_num_items(caplog):
    """Refusal reasons log once at INFO; ``num_items_in_batch`` tensor is allowed while unexpected tensors name themselves."""
    assert wave1._extra_kwargs_graph_refusal({"num_items_in_batch": torch.tensor(1024)}) is None
    assert wave1._extra_kwargs_graph_refusal({"custom_mask": torch.zeros(1)}) == "tensor_kwarg:custom_mask"
    assert wave1._extra_kwargs_graph_refusal({"output_router_logits": True}) == "flag_kwarg:output_router_logits"

    class _HookedLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Linear(4, 4)
            self.mlp.register_forward_hook(lambda *_a: None)

    layer = _HookedLayer().train()
    state = wave1._ModelGraphState()
    static_pos = torch.arange(4).unsqueeze(0)
    x = torch.randn(1, 4, 4, requires_grad=True)
    b = torch.zeros(1, 4, 1, 4)

    wave1._graph_refusal_logged.clear()
    with caplog.at_level("INFO", logger=wave1.logger.name):
        for _ in range(2):
            assert (
                state.run_or_capture(
                    call_idx=0,
                    layer=layer,
                    inner_forward=lambda *_a, **_kw: x,
                    dynamic_tensors=(x, b),
                    static_position_ids=static_pos,
                    seq_len=4,
                    cache_offset=None,
                    model_id=777,
                )
                is None
            )
    matching = [r.message for r in caplog.records if "whole-layer CUDA graph skipped: reason=hooks:mlp" in r.message]
    assert len(matching) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
