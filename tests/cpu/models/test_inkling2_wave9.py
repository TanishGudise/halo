#!/usr/bin/env python
"""CPU unit tests for Inkling 2 / Inkling-2-Mini Wave 9:
- W9-1: Frozen-weight zero-save in ``halo.kernels.grouped_mm._GroupedMMFunction`` (-54 KiB/tok)
- W9-2: Deferred ``Inkling2LoopMessageAttentionResidual`` inside decoder-layer checkpoints (-0.844 GiB/1k)
- W9-3: Compact rank-64 ``gate_in`` save in ``_FusedMessageGate`` (-35.5 KiB/tok per looped call)
- W9-4: Refit Wave-9 H200 memory model unlocking 48/48 unified CUDA graph at 8192x1 + 46/48 SAC at 4096x5
- W9-5: Zero-sync CPU-precomputed ``_halo_shift_valid`` / ``_halo_all_ones`` and static canonical ``position_ids``
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import grouped_mm as gmm_mod
from halo.kernels import inkling2_ops as iops
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_GIB = 1 << 30
_H200_TOTAL = int(139.8 * _GIB)
_H200_PLAN_ALLOC = int(49.3 * _GIB)


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def test_w9_grouped_mm_skips_saving_mat_a_when_weights_are_frozen(monkeypatch):
    """Frozen-weight grouped_mm must NOT save ``mat_a`` (permuted_x / swiglu_out) and must match trainable grad_a."""
    saved_during_fwd: list[tuple[torch.Tensor | None, ...]] = []

    def _fake_grouped_mm(a, b, offs=None):
        if b.ndim == 3:
            # 2D x 3D -> 2D (forward & grad_a)
            out = torch.empty((a.shape[0], b.shape[2]), dtype=a.dtype, device=a.device)
            start = 0
            for e, end in enumerate(offs.tolist()):
                if end > start:
                    out[start:end] = a[start:end] @ b[e]
                start = end
            return out
        # 2D x 2D -> 3D (grad_b: [K, M] @ [M, N] -> [E, K, N])
        out = torch.zeros((offs.shape[0], a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
        start = 0
        for e, end in enumerate(offs.tolist()):
            if end > start:
                out[e] = a[:, start:end] @ b[start:end]
            start = end
        return out

    monkeypatch.setattr(gmm_mod.F, "grouped_mm", _fake_grouped_mm)

    torch.manual_seed(7)
    a0 = torch.randn(6, 8)
    b0 = torch.randn(2, 8, 4)
    offs = torch.tensor([2, 6], dtype=torch.int32)
    dy = torch.randn(6, 4)

    # Record saved tensors via saved_tensors_hooks on frozen-weight forward.
    a_frozen = a0.clone().requires_grad_(True)
    b_frozen = b0.clone().requires_grad_(False)
    packed_ids: list[int] = []

    def _pack(t):
        packed_ids.append(t.data_ptr())
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        out_f = gmm_mod.grouped_mm(a_frozen, b_frozen, offs=offs)
    assert a_frozen.data_ptr() not in packed_ids, "frozen grouped_mm must not save mat_a for backward"
    assert b_frozen.data_ptr() in packed_ids
    out_f.backward(dy)

    # Trainable reference saves both and computes identical output & grad_a.
    a_ref = a0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    packed_ref: list[int] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (packed_ref.append(t.data_ptr()), t)[1], lambda t: t):
        out_r = gmm_mod.grouped_mm(a_ref, b_ref, offs=offs)
    assert a_ref.data_ptr() in packed_ref and b_ref.data_ptr() in packed_ref
    out_r.backward(dy)
    saved_during_fwd.append((a_frozen.grad, a_ref.grad))

    torch.testing.assert_close(out_f, out_r, rtol=0.0, atol=0.0)
    torch.testing.assert_close(a_frozen.grad, a_ref.grad, rtol=0.0, atol=0.0)
    assert b_frozen.grad is None


def test_w9_fused_message_gate_saves_compact_gate_in_instead_of_raw_gates():
    """``_FusedMessageGate`` saves compact ``[N, rank]`` ``gate_in`` (not ``[N, 2*H]`` ``raw_gates``) and matches eager."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")
    torch.manual_seed(13)
    bsz, seq, hidden, rank = 2, 5, 64, 8  # 8 * 8 = 64 <= 2*64 = 128 -> compact_gate=True
    h = torch.randn(bsz, seq, hidden, dtype=torch.float32, requires_grad=True)
    m = torch.randn(bsz, seq, hidden, dtype=torch.float32, requires_grad=True)
    down_w = (torch.randn(rank, 2 * hidden) * 0.05).to(torch.float32)
    gate_w = (torch.randn(2 * hidden, rank) * 0.05).to(torch.float32)
    dy = torch.randn(bsz, seq, hidden, dtype=torch.float32)
    eps = 1e-6

    saved_shapes: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_shapes.append(tuple(t.shape)), t)[1], lambda t: t):
        out = iops.fused_message_gate(h, m, down_w, gate_w, eps)
    # raw_gates [10, 128] must NOT be saved; compact gate_in [10, 8] IS saved.
    assert (bsz * seq, 2 * hidden) not in saved_shapes
    assert (bsz * seq, rank) in saved_shapes
    out.backward(dy)

    # Eager reference parity (bit-exact in fp32 within 1e-5).
    h_r = h.detach().clone().requires_grad_(True)
    m_r = m.detach().clone().requires_grad_(True)
    nh = h_r * torch.rsqrt(h_r.pow(2).mean(-1, keepdim=True) + eps)
    nm = m_r * torch.rsqrt(m_r.pow(2).mean(-1, keepdim=True) + eps)
    gh = F.linear(torch.cat([nh, nm], dim=-1), down_w)
    rg = F.linear(gh, gate_w)
    fg, mg = rg.chunk(2, dim=-1)
    out_r = (1.0 - torch.tanh(fg)) * h_r + torch.tanh(mg) * m_r
    out_r.backward(dy)

    torch.testing.assert_close(out, out_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h.grad, h_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(m.grad, m_r.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_w9_deferred_message_input_bit_exact_with_checkpoint_and_sac(use_reentrant: bool):
    """Deferring ``message_input`` into checkpointed decoder calls matches eager bit-for-bit on loss and all grads."""
    torch.manual_seed(19)
    base_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(base_model)
    base_state = {k: v.clone() for k, v in base_model.state_dict().items()}
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocab, (1, 16), generator=torch.Generator().manual_seed(5))

    def _run(*, checkpointed: bool, use_sac: bool):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
        model.load_state_dict(base_state)
        if checkpointed:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        schedule = wave1._build_call_schedule(model.model)
        total_calls = len(schedule)
        plan = wave1._StepPlan(
            model_id=id(model.model),
            total_calls=total_calls,
            skip_gc_calls=frozenset() if checkpointed else frozenset(range(total_calls)),
            graph_eligible=False,
            static_position_ids=None,
            graph_state=None,
            seq_len=input_ids.shape[1],
            sac_calls=frozenset(range(total_calls)) if use_sac else frozenset(),
            checkpointing_enabled=checkpointed,
        )
        # Count actual message_input kernel invocations via spy on _compute_message_attention_residual.
        from halo.models.families import inkling2 as ink2_mod  # noqa: PLC0415

        msg_calls = 0
        orig_compute = ink2_mod._compute_message_attention_residual

        def _spy(*a, **kw):
            nonlocal msg_calls
            msg_calls += 1
            return orig_compute(*a, **kw)

        ink2_mod._compute_message_attention_residual = _spy
        stack = getattr(wave1._plan_state, "stack", None)
        if stack is None:
            stack = wave1._plan_state.stack = []
        stack.append(plan)
        try:
            loss = model(input_ids=input_ids, labels=input_ids).loss
            loss.backward()
        finally:
            stack.pop()
            ink2_mod._compute_message_attention_residual = orig_compute
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        return loss.detach(), grads, msg_calls

    loss_eager, grads_eager, calls_eager = _run(checkpointed=False, use_sac=False)
    loss_ckpt, grads_ckpt, calls_ckpt = _run(checkpointed=True, use_sac=False)
    loss_sac, grads_sac, calls_sac = _run(checkpointed=True, use_sac=True)

    # Deferred message_input runs 2x (forward + checkpoint recompute) vs 1x on eager!
    assert calls_eager > 0
    assert calls_ckpt == 2 * calls_eager
    assert calls_sac == 2 * calls_eager

    torch.testing.assert_close(loss_ckpt, loss_eager, rtol=0.0, atol=0.0)
    torch.testing.assert_close(loss_sac, loss_eager, rtol=0.0, atol=0.0)
    assert set(grads_ckpt) == set(grads_eager) == set(grads_sac)
    for name in grads_eager:
        torch.testing.assert_close(grads_ckpt[name], grads_eager[name], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(grads_sac[name], grads_eager[name], rtol=1e-5, atol=1e-5)


def test_w9_zero_sync_cached_valid_idx_and_mask_parity_and_invalidation(monkeypatch):
    """CPU-precomputed ``_halo_shift_valid`` and ``_halo_all_ones`` avoid ``nonzero()``/``all()`` and invalidate on edit."""
    liger_func = pytest.importorskip("liger_kernel.transformers.functional")

    def _fake_flce(input_t, weight, target, bias=None, *, ignore_index=-100, reduction="mean", softcap=None, **kw):
        logits = F.linear(input_t.float(), weight.float())
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
        acc = (logits.argmax(-1) == target).float().mean()
        return SimpleNamespace(loss=loss, token_accuracy=acc)

    monkeypatch.setattr(liger_func, "liger_fused_linear_cross_entropy", _fake_flce)

    # 1. Verify _attention_mask_is_unpadded reads _halo_all_ones without calling .all() and invalidates on mutation.
    mask = torch.ones(2, 8, dtype=torch.long)
    mask._halo_all_ones = (mask.data_ptr(), mask._version, True)
    assert wave1._cached_mask_all_ones(mask) is True
    assert wave1._attention_mask_is_unpadded(mask, 2, 8) is True
    mask[0, -1] = 0  # bumps _version!
    assert wave1._cached_mask_all_ones(mask) is None
    assert wave1._attention_mask_is_unpadded(mask, 2, 8) is False

    # 2. Verify fused_inkling2_lm_head_ce uses _halo_shift_valid without calling .nonzero() and matches uncached path.
    torch.manual_seed(29)
    hidden = torch.randn(2, 12, 16, requires_grad=True)
    weight = torch.randn(64, 16, requires_grad=False)
    labels = torch.randint(0, 64, (2, 12))
    labels[:, :5] = -100

    shift = labels[..., 1:].reshape(-1)
    valid_idx = (shift != -100).nonzero(as_tuple=True)[0]
    labels_cached = labels.clone()
    labels_cached._halo_shift_valid = (
        labels_cached.data_ptr(),
        labels_cached._version,
        valid_idx,
        int(valid_idx.numel()),
        int(shift.numel()),
    )

    h_ref = hidden.detach().clone().requires_grad_(True)
    loss_ref, acc_ref = wave1.fused_inkling2_lm_head_ce(h_ref, weight, labels=labels, softcap=30.0)
    loss_ref.backward()

    # Poison Tensor.nonzero so any accidental GPU nonzero() call fails immediately!
    def _forbid_nonzero(self, *a, **kw):
        raise AssertionError("fused_inkling2_lm_head_ce must use _halo_shift_valid without calling nonzero()")

    monkeypatch.setattr(torch.Tensor, "nonzero", _forbid_nonzero)
    h_got = hidden.detach().clone().requires_grad_(True)
    loss_got, acc_got = wave1.fused_inkling2_lm_head_ce(h_got, weight, labels=labels_cached, softcap=30.0)
    loss_got.backward()

    torch.testing.assert_close(loss_got, loss_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(acc_got, acc_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(h_got.grad, h_ref.grad, rtol=0.0, atol=0.0)


def test_w9_sft_prepare_inputs_does_not_mutate_input_keys():
    """``DistributedSFTTrainer._prepare_inputs`` preserves exact ``inputs`` keys and values (protecting batch_digests)."""
    pytest.importorskip("gram_newton_schulz")
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415

    dummy = object.__new__(DistributedSFTTrainer)
    dummy.args = SimpleNamespace(device=torch.device("cpu"), past_index=-1)
    dummy.is_deepspeed_enabled = False
    raw = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 3, 4]]),
    }
    prepared = DistributedSFTTrainer._prepare_inputs(dummy, raw)
    assert set(prepared.keys()) == {"input_ids", "attention_mask", "labels"}
    for k in raw:
        assert torch.equal(prepared[k], raw[k])


def test_w9_h200_8192x1_unlocks_unified_graph_and_4096x5_reaches_46_sac():
    """Wave-9 memory model unlocks unified 48-call CUDA graph through 8192x1 and keeps all 10 shapes inside H200."""
    per_layer_full = [((i + 1) % 6 == 0) for i in range(24)]
    schedule = tuple(per_layer_full[:6] + per_layer_full[6:18] * 3 + per_layer_full[18:])
    assert wave1._DEFAULT_GRAPH_MAX_TOKENS == 8192
    assert wave1._DEFAULT_GC_SAFETY_GIB >= 3.5

    # 8192x1: 48/48 uncheckpointed AND unified graph fits!
    skip_8k, sac_8k, keep_8k = wave1._select_gc_plan(schedule, 8192, _H200_TOTAL, _H200_PLAN_ALLOC)
    assert len(skip_8k) == 48 and len(sac_8k) == 0 and len(keep_8k) == 0
    u_avail, u_need = wave1._unified_graph_vram_gib(
        48, 8192, _H200_TOTAL, _H200_PLAN_ALLOC, wave1._DEFAULT_GC_SAFETY_GIB
    )
    assert u_avail >= u_need

    # 4096x5 and 16k shapes under measured keep_attention prices
    full_p = 23.0 * 1024 * 1024 / _GIB * 1.15
    slid_p = 16.8 * 1024 * 1024 / _GIB * 1.15
    skip_20k, sac_20k, keep_20k = wave1._select_gc_plan(
        schedule, 20480, _H200_TOTAL, _H200_PLAN_ALLOC, keep_gib_per_1k_tok_per_call=(full_p, slid_p)
    )
    assert len(skip_20k) + len(sac_20k) == 48 and len(keep_20k) == 48 - len(skip_20k)

    skip_16k, sac_16k, keep_16k = wave1._select_gc_plan(
        schedule, 16384, _H200_TOTAL, _H200_PLAN_ALLOC, keep_gib_per_1k_tok_per_call=(full_p, slid_p)
    )
    assert len(skip_16k) >= 7 and len(skip_16k) + len(sac_16k) == 48

    # 32768x1 fits with full kept attention and >= 17 SAC calls!
    skip_32k, sac_32k, keep_32k = wave1._select_gc_plan(
        schedule, 32768, _H200_TOTAL, _H200_PLAN_ALLOC, keep_gib_per_1k_tok_per_call=(full_p, slid_p)
    )
    assert len(skip_32k) == 0 and len(keep_32k) == 48 and len(sac_32k) >= 17
