#!/usr/bin/env python
"""CPU & ``TRITON_INTERPRET=1`` parity tests for Inkling 2 / Inkling-2-Mini Wave 2 (P2 + P3 + P4 + P5)."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model

from halo.kernels.inkling2_conv import fused_dynamic_short_conv, fused_short_conv
from halo.kernels.inkling2_ops import (
    _strided_rows,
    fused_dual_rms_norm_cat,
    fused_l2_clip,
    fused_lora_scaled_addmm,
    fused_message_gate_mix,
    fused_sigmoid_gate_mul,
    fused_sigmoid_topk_renorm,
)
from halo.kernels.moe_permute import (
    _gather_reduce,
    _select_block_h,
    _weighted_unpermute_bwd_kernel,
    build_inv_map,
    padded_gather_reduce,
)
from halo.kernels.moe_route_sort import _BLOCK_SLOTS, _LANE_BITS, _argsort_routing, _place_kernel
from halo.models.families import inkling2 as ink_fam
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families import inkling2_wave2 as wave2
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_REQUIRES_INTERPRET = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1",
    reason="requires TRITON_INTERPRET=1",
)


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


# ---------------------------------------------------------------------------
# P2: Fused [B, S, D]-Native ShortConvolution & DynamicShortConvolution
# ---------------------------------------------------------------------------


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("frozen_weight", [True, False])
def test_p2_fused_short_conv_parity(dtype: torch.dtype, frozen_weight: bool):
    gen = torch.Generator().manual_seed(101)
    bsz, seq, dim, k = 2, 41, 144, 4
    mod = loop_modeling.Inkling2LoopShortConvolution(dim, k, layer_idx=0, conv_idx=0)
    with torch.no_grad():
        mod.conv1d.weight.copy_(torch.randn(mod.conv1d.weight.shape, generator=gen) * 0.25)
    mod.conv1d.weight.requires_grad_(not frozen_weight)

    x_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    w_opt = mod.conv1d.weight.squeeze(1).detach().clone().requires_grad_(not frozen_weight)
    dout = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype)

    # Upstream reference (unmasked, uncached)
    x_f = x_ref.float()
    c_out = F.conv1d(x_f.transpose(1, 2), mod.conv1d.weight.float(), padding=k - 1, groups=dim)[..., :seq].transpose(
        1, 2
    )
    y_ref = ((c_out + x_f) / (k + 1) ** 0.5).to(dtype)
    y_ref.backward(dout)

    y_opt = fused_short_conv(x_opt, w_opt)
    y_opt.backward(dout)

    tol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_opt, y_ref, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=tol[0], atol=tol[1])
    if frozen_weight:
        assert w_opt.grad is None
    else:
        torch.testing.assert_close(w_opt.grad, mod.conv1d.weight.grad.squeeze(1), rtol=tol[0], atol=tol[1])


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("frozen_static", [True, False])
def test_p2_fused_dynamic_short_conv_parity(dtype: torch.dtype, frozen_static: bool):
    gen = torch.Generator().manual_seed(102)
    bsz, seq, heads, head_dim, k = 2, 37, 4, 32, 4
    dim = heads * head_dim
    mod = loop_modeling.Inkling2LoopDynamicShortConvolution(dim, dim, heads, k, layer_idx=0, conv_idx=0)
    with torch.no_grad():
        mod.static_weight.copy_(torch.randn(k, dim, generator=gen) * 0.2)
    mod.static_weight.requires_grad_(not frozen_static)

    x_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    dyn_ref = (torch.randn(bsz, seq, heads, k, generator=gen, dtype=torch.float32) * 0.2).requires_grad_(True)
    dyn_opt = dyn_ref.detach().clone().requires_grad_(True)
    static_opt = mod.static_weight.detach().clone().requires_grad_(not frozen_static)
    dout = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype)

    # Upstream reference formula
    weights = mod.static_weight.float().T.view(heads, head_dim, k) + dyn_ref.unsqueeze(3)
    x_f = x_ref.float()
    ctx = F.pad(x_f.transpose(1, 2), (k - 1, 0))
    windows = ctx.unfold(-1, k, 1).flip(-1).transpose(1, 2).reshape(bsz, seq, heads, head_dim, k)
    y_ref = (((windows * weights).sum(-1).reshape(bsz, seq, dim) + x_f) / (2 * k + 1) ** 0.5).to(dtype)
    y_ref.backward(dout)

    y_opt = fused_dynamic_short_conv(x_opt, dyn_opt, static_opt)
    y_opt.backward(dout)

    tol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_opt, y_ref, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(dyn_opt.grad, dyn_ref.grad, rtol=tol[0], atol=tol[1])
    if frozen_static:
        assert static_opt.grad is None
    else:
        torch.testing.assert_close(static_opt.grad, mod.static_weight.grad, rtol=tol[0], atol=tol[1])


# ---------------------------------------------------------------------------
# P3: Fused MessageGate (Dual RMSNorm Cat + Packed Gate GEMM + Tanh Mix)
# ---------------------------------------------------------------------------


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_p3_fused_message_gate_kernels_and_module_parity(dtype: torch.dtype):
    gen = torch.Generator().manual_seed(103)
    bsz, seq, dim, rank = 2, 19, 320, 32
    eps = 1e-6

    h_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    m_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    h_opt = h_ref.detach().clone().requires_grad_(True)
    m_opt = m_ref.detach().clone().requires_grad_(True)

    # 1. Dual RMSNorm + concat
    norm = loop_modeling.Inkling2LoopUnweightedRMSNorm(eps=eps)
    cat_ref = torch.cat([norm(h_ref.float()), norm(m_ref.float())], dim=-1).to(dtype)
    cat_opt = fused_dual_rms_norm_cat(h_opt, m_opt, eps, dtype)
    d_cat = torch.randn(cat_ref.shape, generator=gen, dtype=cat_ref.dtype)
    cat_ref.backward(d_cat)
    cat_opt.backward(d_cat)

    tol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(cat_opt, cat_ref, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(m_opt.grad, m_ref.grad, rtol=tol[0], atol=tol[1])

    # 2. Tanh + mix
    raw_ref = (torch.randn(bsz, seq, 2 * dim, generator=gen, dtype=torch.float32) * 1.5).requires_grad_(True)
    raw_opt = raw_ref.detach().clone().requires_grad_(True)
    h2_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    m2_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    h2_opt = h2_ref.detach().clone().requires_grad_(True)
    m2_opt = m2_ref.detach().clone().requires_grad_(True)
    dout = torch.randn(bsz, seq, dim, generator=gen, dtype=torch.float32)

    fg_r, mg_r = raw_ref.chunk(2, dim=-1)
    mix_ref = (1.0 - torch.tanh(fg_r)) * h2_ref.float() + torch.tanh(mg_r) * m2_ref.float()
    mix_ref.backward(dout)
    mix_opt = fused_message_gate_mix(raw_opt, h2_opt, m2_opt)
    mix_opt.backward(dout)

    torch.testing.assert_close(mix_opt, mix_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(raw_opt.grad, raw_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h2_opt.grad, h2_ref.grad, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(m2_opt.grad, m2_ref.grad, rtol=tol[0], atol=tol[1])

    # 3. End-to-end frozen MessageGate (matching attention-only LoRA)
    cfg = loop_modeling.Inkling2LoopTextConfig(
        **{**TINY_INKLING2_LOOP_TEXT, "hidden_size": dim, "loop_gate_rank": rank}
    )
    gate = loop_modeling.Inkling2LoopMessageGate(cfg).to(dtype=dtype)
    for p in gate.parameters():
        p.requires_grad_(False)
    gate.forget_gate_proj.float()
    gate.message_gate_proj.float()
    with torch.no_grad():
        gate.forget_gate_proj.weight.copy_(
            torch.randn(gate.forget_gate_proj.weight.shape, generator=gen, dtype=gate.forget_gate_proj.weight.dtype)
            * 0.2
        )
        gate.message_gate_proj.weight.copy_(
            torch.randn(gate.message_gate_proj.weight.shape, generator=gen, dtype=gate.message_gate_proj.weight.dtype)
            * 0.2
        )

    h3_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    m3_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    h3_opt = h3_ref.detach().clone().requires_grad_(True)
    m3_opt = m3_ref.detach().clone().requires_grad_(True)

    # Eager MessageGate reference
    hf, mf = h3_ref.float(), m3_ref.float()
    gh = gate.down_proj(torch.cat([gate.norm(hf), gate.norm(mf)], dim=-1).to(gate.down_proj.weight.dtype)).float()
    fg = torch.tanh(gate.forget_gate_proj(gh))
    mg = torch.tanh(gate.message_gate_proj(gh))
    out_ref = (1.0 - fg) * hf + mg * mf
    out_ref.backward(dout)

    # Fused MessageGate path
    normed = fused_dual_rms_norm_cat(h3_opt, m3_opt, float(gate.norm.eps), gate.down_proj.weight.dtype)
    gh_opt = gate.down_proj(normed)
    packed_w = wave2._cached_packed_weights(
        gate, "_wave2_packed_gate_w", (gate.forget_gate_proj.weight, gate.message_gate_proj.weight)
    )
    out_opt = fused_message_gate_mix(F.linear(gh_opt.to(packed_w.dtype), packed_w), h3_opt, m3_opt)
    out_opt.backward(dout)

    torch.testing.assert_close(out_opt, out_ref, rtol=tol[0], atol=tol[1])
    grad_tol = (1e-5, 1e-5) if dtype == torch.float32 else (3e-2, 3e-2)
    torch.testing.assert_close(h3_opt.grad, h3_ref.grad, rtol=grad_tol[0], atol=grad_tol[1])
    torch.testing.assert_close(m3_opt.grad, m3_ref.grad, rtol=grad_tol[0], atol=grad_tol[1])


# ---------------------------------------------------------------------------
# P4: Fused L2Clip / ScaledL2Clip / LogScaledL2Clip + Sigmoid Gate + LoRA Addmm + Packed Attn
# ---------------------------------------------------------------------------


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["plain", "scaled", "log_scaled"])
@pytest.mark.parametrize("frozen_scale", [True, False])
@pytest.mark.parametrize("head_dim", [48, 16])
def test_p4_fused_l2_clip_parity(dtype: torch.dtype, mode: str, frozen_scale: bool, head_dim: int):
    """Many heads a program (32 at width 48, 128 at the relative states' 16), the last program partly past the rows."""
    gen = torch.Generator().manual_seed(104)
    bsz, seq, heads = 2, 17, 6
    threshold = 1.5
    # Include both clipped (large norm) and unclipped (small norm) vectors!
    x_init = torch.randn(bsz, seq, heads, head_dim, generator=gen, dtype=dtype)
    x_init[:, :8] *= 0.05  # unclipped
    x_init[:, 8:] *= 2.0  # clipped
    x_ref = x_init.clone().requires_grad_(True)
    x_opt = x_init.clone().requires_grad_(True)
    dout = torch.randn(bsz, seq, heads, head_dim, generator=gen, dtype=dtype)
    pos = torch.arange(seq).unsqueeze(0)

    if mode == "plain":
        mod = loop_modeling.Inkling2LoopL2Clip(threshold)
        y_ref = mod.forward.__wrapped__(mod, x_ref)
        y_opt = fused_l2_clip(x_opt, threshold=threshold)
        scale_ref = scale_opt = None
    elif mode == "scaled":
        mod = loop_modeling.Inkling2LoopScaledL2Clip(heads, head_dim, threshold)
        with torch.no_grad():
            mod.scale.copy_(0.5 + torch.rand(heads, head_dim, generator=gen))
        mod.scale.requires_grad_(not frozen_scale)
        scale_ref = mod.scale
        scale_opt = mod.scale.detach().clone().requires_grad_(not frozen_scale)
        y_ref = mod.forward.__wrapped__(mod, x_ref, pos)
        y_opt = fused_l2_clip(x_opt, scale=scale_opt, threshold=threshold)
    else:
        cfg = loop_modeling.Inkling2LoopTextConfig(
            **{**TINY_INKLING2_LOOP_TEXT, "log_scaling_alpha": 0.25, "log_scaling_n_floor": 4}
        )
        mod = loop_modeling.Inkling2LoopLogScaledL2Clip(cfg, heads, head_dim, threshold)
        with torch.no_grad():
            mod.scale.copy_(0.5 + torch.rand(heads, head_dim, generator=gen))
        mod.scale.requires_grad_(not frozen_scale)
        scale_ref = mod.scale
        scale_opt = mod.scale.detach().clone().requires_grad_(not frozen_scale)
        y_ref = mod.forward.__wrapped__(mod, x_ref, pos)
        y_opt = fused_l2_clip(
            x_opt,
            scale=scale_opt,
            position_ids=pos,
            threshold=threshold,
            log_alpha=float(cfg.log_scaling_alpha),
            log_n_floor=float(cfg.log_scaling_n_floor),
        )

    y_ref.backward(dout)
    y_opt.backward(dout)

    tol = (1e-5, 1e-5) if dtype == torch.float32 else (3e-2, 3e-2)
    torch.testing.assert_close(y_opt, y_ref, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=tol[0], atol=tol[1])
    if scale_ref is not None and not frozen_scale:
        torch.testing.assert_close(scale_opt.grad, scale_ref.grad, rtol=tol[0], atol=tol[1])


def test_strided_rows_view_the_loop_messages_and_packed_gate_without_a_copy():
    messages = torch.randn(2, 5, 4, 8)
    message = messages[:, :, 2]
    rows = _strided_rows(message)
    assert rows.data_ptr() == message.data_ptr() and rows.stride() == (32, 1)
    assert torch.equal(rows, message.reshape(-1, 8))
    packed = torch.randn(2, 5, 24)
    assert _strided_rows(packed[..., 16:]).stride() == (24, 1)
    # Rows that are not evenly strided fall back to a copy.
    uneven = torch.randn(3, 5, 8)[:, :4].transpose(0, 1)
    assert _strided_rows(uneven).is_contiguous()


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_p3_p4_strided_inputs_match_their_contiguous_copies_bit_for_bit(dtype: torch.dtype):
    """The message slice of the loop's [batch, seq, 4, hidden] messages and the gate slice of the packed projection read
    in place give the outputs and gradients the contiguous copies gave."""
    gen = torch.Generator().manual_seed(7)
    bsz, seq, hidden = 2, 9, 40
    hidden_states = torch.randn(bsz, seq, hidden, generator=gen, dtype=dtype)
    messages = torch.randn(bsz, seq, 4, hidden, generator=gen, dtype=dtype)
    raw_gates = torch.randn(bsz, seq, 2 * hidden, generator=gen, dtype=dtype)
    packed = torch.randn(bsz, seq, 3 * hidden, generator=gen, dtype=dtype)
    attn = torch.randn(bsz, seq, hidden, generator=gen, dtype=dtype)

    def run(contiguous: bool):
        h = hidden_states.clone().requires_grad_()
        msgs = messages.clone().requires_grad_()
        g = raw_gates.clone().requires_grad_()
        pk = packed.clone().requires_grad_()
        a = attn.clone().requires_grad_()
        m, gate = msgs[:, :, 1], pk[..., hidden : 2 * hidden]
        if contiguous:
            m, gate = m.contiguous(), gate.contiguous()
        cat = fused_dual_rms_norm_cat(h, m, 1e-6, dtype)
        mix = fused_message_gate_mix(g, h, m)
        gated = fused_sigmoid_gate_mul(a, gate)
        (cat.float().sum() + (mix * 0.5).sum() + gated.float().square().sum()).backward()
        return [t.detach() for t in (cat, mix, gated)] + [t.grad for t in (h, msgs, g, pk, a)]

    for got, want in zip(run(False), run(True), strict=True):
        assert torch.equal(got, want)


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_p4_fused_sigmoid_gate_mul_and_lora_addmm_parity(dtype: torch.dtype):
    gen = torch.Generator().manual_seed(105)
    bsz, seq, dim, rank = 2, 13, 192, 16
    a_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    g_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    a_opt = a_ref.detach().clone().requires_grad_(True)
    g_opt = g_ref.detach().clone().requires_grad_(True)
    dout = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype)

    y_ref = (a_ref.float() * torch.sigmoid(g_ref.float())).to(dtype)
    y_ref.backward(dout)
    y_opt = fused_sigmoid_gate_mul(a_opt, g_opt)
    y_opt.backward(dout)

    tol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(y_opt, y_ref, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(a_opt.grad, a_ref.grad, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(g_opt.grad, g_ref.grad, rtol=tol[0], atol=tol[1])

    # LoRA scaled addmm parity
    base_ref = torch.randn(bsz, seq, dim, generator=gen, dtype=dtype).requires_grad_(True)
    ha_ref = torch.randn(bsz, seq, rank, generator=gen, dtype=dtype).requires_grad_(True)
    b_ref = (torch.randn(dim, rank, generator=gen, dtype=dtype) * 0.1).requires_grad_(True)
    base_opt = base_ref.detach().clone().requires_grad_(True)
    ha_opt = ha_ref.detach().clone().requires_grad_(True)
    b_opt = b_ref.detach().clone().requires_grad_(True)
    scaling = 2.0

    l_ref = base_ref + scaling * F.linear(ha_ref, b_ref)
    l_ref.backward(dout)
    l_opt = fused_lora_scaled_addmm(base_opt, ha_opt, b_opt, scaling)
    l_opt.backward(dout)

    torch.testing.assert_close(l_opt, l_ref, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(base_opt.grad, base_ref.grad, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(ha_opt.grad, ha_ref.grad, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(b_opt.grad, b_ref.grad, rtol=tol[0], atol=tol[1])


@_REQUIRES_INTERPRET
def test_p4_packed_lora_attention_end_to_end_parity(monkeypatch):
    """Packed frozen base GEMM + packed LoRA-A + addmm LoRA-B matches upstream LoRA attention on sliding & full layers."""
    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(base)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    model_ref = get_peft_model(base, lora_cfg).train()
    # Non-zero lora_B so LoRA deltas actually contribute!
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for name, param in model_ref.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen) * 0.1)

    base_opt = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    model_opt = get_peft_model(base_opt, lora_cfg).train()
    model_opt.load_state_dict(model_ref.state_dict())

    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocab, (1, 20), generator=torch.Generator().manual_seed(5))

    # Run reference with Wave 2 disabled (CPU eager)
    loss_ref = model_ref(input_ids=input_ids, labels=input_ids).loss
    loss_ref.backward()

    # Exercise ALL Wave 2 hooks (P2 conv + P3 MessageGate + P4 packed attn & L2Clip + P5 router) under TRITON_INTERPRET=1
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(wave2, "fused_conv_enabled", lambda: True)
    monkeypatch.setattr(wave2, "fused_msg_gate_enabled", lambda: True)
    monkeypatch.setattr(wave2, "fused_attn_enabled", lambda: True)
    monkeypatch.setattr(wave2, "fused_router_enabled", lambda: True)
    # Disable Wave 1 CUDA-only paths (fused head & adaptive GC) so we isolate Wave 2 parity on CPU interpret.
    monkeypatch.setattr(wave1, "fused_head_enabled", lambda: False)
    monkeypatch.setattr(wave1, "adaptive_gc_enabled", lambda: False)
    # Also disable attention_residual CUDA kernel (its Triton kernel runs CUDA-specific helpers).
    monkeypatch.setattr(ink_fam, "uses_attention_residual_kernels", lambda _t: False)

    loss_opt = model_opt(input_ids=input_ids, labels=input_ids).loss
    loss_opt.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-4, atol=1e-4)
    checked = 0
    for (n1, p1), (n2, p2) in zip(model_ref.named_parameters(), model_opt.named_parameters(), strict=True):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-3, atol=1e-4)
            checked += 1
    assert checked > 0


# ---------------------------------------------------------------------------
# P5: H=2304 (9x256) moe_permute + int32 radix sort + fused sigmoid router
# ---------------------------------------------------------------------------


def test_p5_select_block_h_tiles():
    assert _select_block_h(2304) == 256  # 9 * 256 exact tile for Inkling-2-Mini
    assert _select_block_h(2048) == 1024
    assert _select_block_h(1536) == 512
    assert _select_block_h(2816) == 256  # 11 * 256 exact tile for Gemma 4
    assert _select_block_h(300) == 1024  # non-multiple falls back to masked 1024


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("hidden", [2304, 272])
def test_p5_moe_permute_exact_tile_and_bwd_parity(hidden: int):
    gen = torch.Generator().manual_seed(106)
    n_tok, top_k = 12, 8
    n_sorted = n_tok * top_k
    sorted_token_idx = torch.arange(n_tok).repeat_interleave(top_k)[torch.randperm(n_sorted, generator=gen)]
    inv_map = build_inv_map(sorted_token_idx, n_tok, top_k)

    src = torch.randn(n_sorted, hidden, generator=gen, dtype=torch.bfloat16)
    weights = torch.rand(n_sorted, generator=gen, dtype=torch.float32)

    out_ref = padded_gather_reduce(src.float(), inv_map, weights).to(torch.bfloat16)
    out_opt = _gather_reduce(src, inv_map, weights)
    torch.testing.assert_close(out_opt, out_ref, rtol=2e-2, atol=2e-2)

    # Backward kernel parity
    grad_out = torch.randn(n_tok, hidden, generator=gen, dtype=torch.bfloat16)
    grad_expert_opt = torch.empty_like(src)
    grad_w_opt = torch.empty(n_sorted, dtype=torch.float32)
    block_h = _select_block_h(hidden)
    _weighted_unpermute_bwd_kernel[(n_sorted,)](
        grad_out,
        src,
        weights,
        sorted_token_idx,
        grad_expert_opt,
        grad_w_opt,
        hidden,
        grad_out.stride(0),
        1,
        BLOCK_H=block_h,
        EXACT_H=(hidden % block_h == 0),
    )
    gathered = grad_out.index_select(0, sorted_token_idx).float()
    grad_expert_ref = (gathered * weights.unsqueeze(-1)).to(torch.bfloat16)
    grad_w_ref = (gathered * src.float()).sum(dim=-1)
    torch.testing.assert_close(grad_expert_opt, grad_expert_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(grad_w_opt, grad_w_ref, rtol=1e-4, atol=1e-4)


@_REQUIRES_INTERPRET
@pytest.mark.parametrize("use_int32_sort", [True, False])
def test_p5_moe_route_sort_int32_bit_exact(use_int32_sort: bool):
    gen = torch.Generator().manual_seed(107)
    n_rows, top_k, num_experts = 64, 8, 128
    scores = torch.randn(n_rows, num_experts, generator=gen)
    experts = torch.topk(scores, k=top_k, dim=-1, sorted=False).indices
    weights_ref = torch.rand(n_rows, top_k, generator=gen, dtype=torch.float32).requires_grad_(True)
    weights_opt = weights_ref.detach().clone().requires_grad_(True)

    ref_tok, ref_w, ref_eid, ref_offs, ref_inv = _argsort_routing(experts, weights_ref, num_experts, None)

    # Compute block histograms + scan shifts on CPU (exact reference for _histogram_kernel/_scan_kernel),
    # then run _place_kernel directly under TRITON_INTERPRET=1 in both int32 and int64 sort modes.
    k_pad = 1 << (top_k - 1).bit_length()
    rows_per_block = _BLOCK_SLOTS // k_pad
    e_pad = 1 << (num_experts - 1).bit_length()
    n_blocks = (n_rows + rows_per_block - 1) // rows_per_block
    n_valid = n_rows * top_k

    hist = torch.zeros((n_blocks, e_pad), dtype=torch.int32)
    for b in range(n_blocks):
        r0, r1 = b * rows_per_block, min(n_rows, (b + 1) * rows_per_block)
        flat_e = experts[r0:r1].reshape(-1)
        hist[b, :num_experts] = torch.bincount(flat_e, minlength=num_experts).to(torch.int32)
    totals = hist.sum(dim=0)
    end = totals.cumsum(dim=0)
    running = end - totals
    shift = torch.zeros_like(hist)
    for b in range(n_blocks):
        block_start = running
        first_in_block = hist[b].cumsum(dim=0) - hist[b]
        shift[b] = block_start - first_in_block
        running = running + hist[b]

    dest = torch.empty(n_valid, dtype=torch.int32)
    opt_tok = torch.empty(n_valid, dtype=torch.long)
    opt_w = torch.empty(n_valid, dtype=torch.float32)
    opt_eid = torch.empty(n_valid, dtype=torch.long)
    opt_inv = torch.empty((n_rows, top_k), dtype=torch.long)
    _place_kernel[(n_blocks,)](
        experts.contiguous(),
        weights_opt.detach().contiguous(),
        shift.contiguous(),
        dest,
        opt_tok,
        opt_w,
        opt_eid,
        opt_inv,
        n_rows,
        num_experts,
        n_valid,
        TOP_K=top_k,
        K_PAD=k_pad,
        ROWS=rows_per_block,
        E_PAD=e_pad,
        LANE_BITS=_LANE_BITS,
        USE_INT32_SORT=use_int32_sort,
    )

    assert torch.equal(opt_tok, ref_tok)
    assert torch.equal(opt_eid, ref_eid)
    assert torch.equal(end[:num_experts].to(torch.int32), ref_offs)
    assert torch.equal(opt_inv, ref_inv)
    torch.testing.assert_close(opt_w, ref_w, rtol=0.0, atol=0.0)

    # Verify backward gather via dest matches ref_w backward bit-for-bit.
    grad_sw = torch.randn_like(ref_w)
    ref_w.backward(grad_sw)
    grad_w_opt = F.pad(grad_sw, (0, 1)).gather(0, dest.long()).view_as(weights_ref)
    torch.testing.assert_close(grad_w_opt, weights_ref.grad, rtol=0.0, atol=0.0)


@_REQUIRES_INTERPRET
def test_p5_fused_sigmoid_topk_renorm_parity():
    gen = torch.Generator().manual_seed(108)
    n_rows, num_experts, top_k = 33, 128, 8
    scale = 2.5
    logits_ref = (torch.randn(n_rows, num_experts, generator=gen, dtype=torch.float32) * 1.3).requires_grad_(True)
    logits_opt = logits_ref.detach().clone().requires_grad_(True)
    bias = torch.randn(num_experts, generator=gen, dtype=torch.float32) * 0.1
    dw = torch.randn(n_rows, top_k, generator=gen, dtype=torch.float32)

    # Stock Inkling2TopKRouter reference
    scores_ref = logits_ref.sigmoid()
    indices_ref = torch.topk(scores_ref + bias, top_k, dim=-1, sorted=False).indices
    w_ref = scores_ref.gather(1, indices_ref)
    w_ref = (w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20)) * scale
    w_ref.backward(dw)

    # Fused Triton path
    with torch.no_grad():
        indices_opt = torch.topk(logits_opt.sigmoid() + bias, top_k, dim=-1, sorted=False).indices
    assert torch.equal(indices_opt, indices_ref)  # 0% flipped experts!
    w_opt = fused_sigmoid_topk_renorm(logits_opt, indices_opt, scale)
    w_opt.backward(dw)

    torch.testing.assert_close(w_opt, w_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(logits_opt.grad, logits_ref.grad, rtol=1e-6, atol=1e-6)


def test_all_inkling2_and_moe_triton_kernels_compile_sm90_ptx():
    """Compile every standalone ``@triton.jit`` kernel in Inkling 2 and MoE permute/sort modules to ``sm_90`` PTX."""
    import os  # noqa: PLC0415
    import re  # noqa: PLC0415

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires real Triton JIT (not TRITON_INTERPRET=1)")
    triton = pytest.importorskip("triton")
    tc = pytest.importorskip("triton.compiler")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.runtime.jit import JITFunction  # noqa: PLC0415

    from halo.kernels import inkling2_conv, inkling2_ops, moe_permute, moe_route_sort  # noqa: PLC0415

    specs = [
        # inkling2_conv.py (4 kernels)
        (
            "short_conv_fwd",
            inkling2_conv._short_conv_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "w_ptr": "*bf16",
                "out_ptr": "*bf16",
                "seq_len": "i32",
                "hidden_units": "i32",
                "x_row_stride_units": "i32",
                "inv_scale": "fp32",
            },
            {"K": 4, "BLOCK_T": inkling2_conv._SHORT_BLOCK_T, "BLOCK_D": 128, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "short_conv_bwd_dx",
            inkling2_conv._short_conv_bwd_dx_kernel,
            {
                "dy_ptr": "*bf16",
                "w_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "seq_len": "i32",
                "hidden_units": "i32",
                "inv_scale": "fp32",
            },
            {"K": 4, "BLOCK_T": inkling2_conv._SHORT_BLOCK_T, "BLOCK_D": 128, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "dynamic_short_conv_fwd",
            inkling2_conv._dynamic_short_conv_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "dyn_w_ptr": "*bf16",
                "static_w_ptr": "*bf16",
                "out_ptr": "*bf16",
                "seq_len": "i32",
                "hidden_units": "i32",
                "x_row_stride_units": "i32",
                "num_heads": "i32",
                "head_dim_units": "i32",
                "inv_scale": "fp32",
            },
            {"K": 4, "BLOCK_T": inkling2_conv._DYN_BLOCK_T, "BLOCK_C": 128, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "dynamic_short_conv_bwd",
            inkling2_conv._dynamic_short_conv_bwd_kernel,
            {
                "dy_ptr": "*bf16",
                "x_ptr": "*bf16",
                "dyn_w_ptr": "*bf16",
                "static_w_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "d_dyn_w_ptr": "*bf16",
                "seq_len": "i32",
                "hidden_units": "i32",
                "x_row_stride_units": "i32",
                "num_heads": "i32",
                "head_dim_units": "i32",
                "inv_scale": "fp32",
            },
            {
                "K": 4,
                "BLOCK_T": inkling2_conv._DYN_BLOCK_T,
                "BLOCK_C": 128,
                "NEED_DX": True,
                "NEED_DYN_GRAD": True,
                "STRIDE_SCALE": 8,
            },
            4,
        ),
        # inkling2_ops.py (10 kernels, exercising key constexpr variants)
        (
            "dual_rms_norm_cat_fwd_single_pass",
            inkling2_ops._dual_rms_norm_cat_fwd_kernel,
            {
                "h_ptr": "*fp32",
                "m_ptr": "*fp32",
                "out_ptr": "*bf16",
                "rstd_h_ptr": "*fp32",
                "rstd_m_ptr": "*fp32",
                "eps": "fp32",
                "h_stride_units": "i32",
                "m_stride_units": "i32",
            },
            {"HIDDEN_SIZE": 2304, "BLOCK_H": 4096, "SINGLE_PASS": True, "STRIDE_SCALE": 8},
            8,
        ),
        (
            "dual_rms_norm_cat_bwd_single_pass",
            inkling2_ops._dual_rms_norm_cat_bwd_kernel,
            {
                "dout_ptr": "*bf16",
                "h_ptr": "*fp32",
                "m_ptr": "*fp32",
                "rstd_h_ptr": "*fp32",
                "rstd_m_ptr": "*fp32",
                "dh_ptr": "*fp32",
                "dm_ptr": "*fp32",
                "h_stride_units": "i32",
                "m_stride_units": "i32",
            },
            {"HIDDEN_SIZE": 2304, "BLOCK_H": 4096, "SINGLE_PASS": True, "ACCUMULATE": False, "STRIDE_SCALE": 8},
            8,
        ),
        (
            "dual_rms_norm_cat_fwd",
            inkling2_ops._dual_rms_norm_cat_fwd_kernel,
            {
                "h_ptr": "*bf16",
                "m_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rstd_h_ptr": "*fp32",
                "rstd_m_ptr": "*fp32",
                "eps": "fp32",
                "h_stride_units": "i32",
                "m_stride_units": "i32",
            },
            {"HIDDEN_SIZE": 2304, "BLOCK_H": 256, "SINGLE_PASS": False, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "dual_rms_norm_cat_bwd",
            inkling2_ops._dual_rms_norm_cat_bwd_kernel,
            {
                "dout_ptr": "*bf16",
                "h_ptr": "*bf16",
                "m_ptr": "*bf16",
                "rstd_h_ptr": "*fp32",
                "rstd_m_ptr": "*fp32",
                "dh_ptr": "*bf16",
                "dm_ptr": "*bf16",
                "h_stride_units": "i32",
                "m_stride_units": "i32",
            },
            {"HIDDEN_SIZE": 2304, "BLOCK_H": 256, "SINGLE_PASS": False, "ACCUMULATE": False, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "message_gate_mix_fwd",
            inkling2_ops._message_gate_mix_fwd_kernel,
            {
                "raw_gates_ptr": "*bf16",
                "h_ptr": "*bf16",
                "m_ptr": "*bf16",
                "out_ptr": "*fp32",
                "hidden_size": "i32",
                "h_stride": "i32",
                "m_stride": "i32",
            },
            {"BLOCK_H": 256},
            4,
        ),
        (
            "message_gate_mix_bwd",
            inkling2_ops._message_gate_mix_bwd_kernel,
            {
                "dout_ptr": "*fp32",
                "raw_gates_ptr": "*bf16",
                "h_ptr": "*bf16",
                "m_ptr": "*bf16",
                "d_raw_gates_ptr": "*bf16",
                "dh_ptr": "*bf16",
                "dm_ptr": "*bf16",
                "hidden_size": "i32",
                "h_stride": "i32",
                "m_stride": "i32",
            },
            {"BLOCK_H": 256},
            4,
        ),
        (
            "l2_clip_fwd_scaled_log",
            inkling2_ops._l2_clip_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*i64",
                "out_ptr": "*bf16",
                "norm_ptr": "*fp32",
                "n_rows": "i32",
                "seq_len": "i32",
                "num_heads": "i32",
                "head_dim_units": "i32",
                "x_tok_stride_units": "i32",
                "pos_rows": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
            },
            {
                "ROWS": 8,
                "BLOCK_D": 128,
                "HAS_SCALE": True,
                "HAS_LOG_SCALE": True,
                "STRIDE_SCALE": 8,
                "EXACT_D": True,
            },
            4,
        ),
        (
            "l2_clip_fwd_plain",
            inkling2_ops._l2_clip_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*bf16",
                "out_ptr": "*bf16",
                "norm_ptr": "*fp32",
                "n_rows": "i32",
                "seq_len": "i32",
                "num_heads": "i32",
                "head_dim_units": "i32",
                "x_tok_stride_units": "i32",
                "pos_rows": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
            },
            {
                "ROWS": 64,
                "BLOCK_D": 16,
                "HAS_SCALE": False,
                "HAS_LOG_SCALE": False,
                "STRIDE_SCALE": 8,
                "EXACT_D": True,
            },
            4,
        ),
        (
            "l2_clip_bwd_scaled_log",
            inkling2_ops._l2_clip_bwd_dx_kernel,
            {
                "dy_ptr": "*bf16",
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*i64",
                "norm_ptr": "*fp32",
                "dx_ptr": "*bf16",
                "n_rows": "i32",
                "seq_len": "i32",
                "num_heads": "i32",
                "head_dim_units": "i32",
                "x_tok_stride_units": "i32",
                "pos_rows": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
            },
            {
                "ROWS": 8,
                "BLOCK_D": 128,
                "HAS_SCALE": True,
                "HAS_LOG_SCALE": True,
                "STRIDE_SCALE": 8,
                "EXACT_D": True,
                "SAVE_OUT": False,
            },
            4,
        ),
        (
            "sigmoid_gate_mul_fwd",
            inkling2_ops._sigmoid_gate_mul_fwd_kernel,
            {
                "attn_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "out_ptr": "*bf16",
                "width_units": "i32",
                "gate_stride_units": "i32",
            },
            {"BLOCK": 1024, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "sigmoid_gate_mul_bwd",
            inkling2_ops._sigmoid_gate_mul_bwd_kernel,
            {
                "dout_ptr": "*bf16",
                "attn_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "d_attn_ptr": "*bf16",
                "d_gate_ptr": "*bf16",
                "width_units": "i32",
                "gate_stride_units": "i32",
            },
            {"BLOCK": 1024, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "sigmoid_topk_renorm_fwd",
            inkling2_ops._sigmoid_topk_renorm_fwd_kernel,
            {
                "logits_ptr": "*fp32",
                "indices_ptr": "*i64",
                "weights_ptr": "*fp32",
                "num_experts": "i32",
                "routed_scaling_factor": "fp32",
            },
            {"TOP_K": 8, "K_PAD": 8, "NORM_EPS": inkling2_ops._TOPK_WEIGHT_NORM_EPS},
            4,
        ),
        (
            "sigmoid_topk_renorm_bwd",
            inkling2_ops._sigmoid_topk_renorm_bwd_kernel,
            {
                "d_weights_ptr": "*fp32",
                "logits_ptr": "*fp32",
                "indices_ptr": "*i64",
                "d_logits_ptr": "*fp32",
                "num_experts": "i32",
                "routed_scaling_factor": "fp32",
            },
            {"TOP_K": 8, "K_PAD": 8, "NORM_EPS": inkling2_ops._TOPK_WEIGHT_NORM_EPS},
            4,
        ),
        # moe_permute.py (4 kernels)
        (
            "moe_gather_permute_exact",
            moe_permute._gather_permute_kernel,
            {
                "tokens_ptr": "*bf16",
                "sorted_idx_ptr": "*i64",
                "out_ptr": "*bf16",
                "hidden": "i32",
            },
            {"BLOCK_H": 256, "EXACT_H": True},
            1,
        ),
        (
            "moe_gather_reduce_exact",
            moe_permute._gather_reduce_kernel,
            {
                "src_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "inv_map_ptr": "*i64",
                "out_ptr": "*bf16",
                "n_src": "i64",
                "hidden": "i32",
            },
            {"TOP_K": 8, "HAS_WEIGHT": True, "BLOCK_H": 256, "EXACT_H": True},
            1,
        ),
        (
            "moe_weighted_unpermute_bwd_dx_exact",
            moe_permute._weighted_unpermute_bwd_dx_kernel,
            {
                "grad_out_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "token_idx_ptr": "*i64",
                "grad_expert_ptr": "*bf16",
                "grad_out_stride": "i64",
            },
            {"hidden": 2304, "BLOCK_H": 256, "EXACT_H": True},
            1,
        ),
        (
            "moe_weighted_unpermute_bwd_exact",
            moe_permute._weighted_unpermute_bwd_kernel,
            {
                "grad_out_ptr": "*bf16",
                "expert_out_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "token_idx_ptr": "*i64",
                "grad_expert_ptr": "*bf16",
                "grad_weight_ptr": "*fp32",
                "grad_out_stride": "i64",
                "weight_grad": "i32",
            },
            {"hidden": 2304, "BLOCK_H": 256, "EXACT_H": True, "CONTIGUOUS_GRAD": True},
            1,
        ),
        # moe_route_sort.py (3 standalone entry kernels; _block_slots is an inlined helper)
        (
            "moe_route_histogram",
            moe_route_sort._histogram_kernel,
            {"experts_ptr": "*i64", "hist_ptr": "*i32", "n_rows": "i32", "n_local": "i32"},
            {"TOP_K": 8, "K_PAD": 8, "ROWS": 128, "E_PAD": 128},
            4,
        ),
        (
            "moe_route_scan",
            moe_route_sort._scan_kernel,
            {
                "hist_ptr": "*i32",
                "offs_ptr": "*i32",
                "shift_ptr": "*i32",
                "ok_ptr": "*i32",
                "n_blocks": "i32",
                "n_local": "i32",
                "n_valid": "i32",
            },
            {"E_PAD": 128, "CHUNK": 64},
            4,
        ),
        (
            "moe_route_place_int32",
            moe_route_sort._place_kernel,
            {
                "experts_ptr": "*i64",
                "weights_ptr": "*fp32",
                "shift_ptr": "*i32",
                "dest_ptr": "*i32",
                "sorted_token_ptr": "*i64",
                "sorted_weight_ptr": "*fp32",
                "sorted_expert_ptr": "*i64",
                "inv_map_ptr": "*i64",
                "n_rows": "i32",
                "n_local": "i32",
                "n_valid": "i32",
            },
            {"TOP_K": 8, "K_PAD": 8, "ROWS": 128, "E_PAD": 128, "LANE_BITS": 10, "USE_INT32_SORT": True},
            4,
        ),
        (
            "moe_route_place_int64",
            moe_route_sort._place_kernel,
            {
                "experts_ptr": "*i64",
                "weights_ptr": "*fp32",
                "shift_ptr": "*i32",
                "dest_ptr": "*i32",
                "sorted_token_ptr": "*i64",
                "sorted_weight_ptr": "*fp32",
                "sorted_expert_ptr": "*i64",
                "inv_map_ptr": "*i64",
                "n_rows": "i32",
                "n_local": "i32",
                "n_valid": "i32",
            },
            {"TOP_K": 8, "K_PAD": 8, "ROWS": 128, "E_PAD": 128, "LANE_BITS": 10, "USE_INT32_SORT": False},
            4,
        ),
        # Wave 5 kernels (short_conv_add + rms_norm_cast)
        (
            "short_conv_add_fwd",
            inkling2_conv._short_conv_add_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "w_ptr": "*bf16",
                "res_ptr": "*bf16",
                "out_ptr": "*fp32",
                "seq_len": "i32",
                "hidden_units": "i32",
                "inv_scale": "fp32",
            },
            {
                "K": 4,
                "BLOCK_T": inkling2_conv._SHORT_BLOCK_T,
                "BLOCK_D": 128,
                "HAS_RESIDUAL": True,
                "X_DTYPE": triton.language.bfloat16,
                "STRIDE_SCALE": 8,
            },
            4,
        ),
        (
            "short_conv_add_bwd",
            inkling2_conv._short_conv_add_bwd_kernel,
            {
                "dy_ptr": "*fp32",
                "w_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "dres_ptr": "*bf16",
                "seq_len": "i32",
                "hidden_units": "i32",
                "inv_scale": "fp32",
            },
            {
                "K": 4,
                "BLOCK_T": inkling2_conv._SHORT_BLOCK_T,
                "BLOCK_D": 128,
                "NEED_DX": True,
                "WRITE_DRES": True,
                "X_DTYPE": triton.language.bfloat16,
                "STRIDE_SCALE": 8,
            },
            4,
        ),
        (
            "rms_norm_cast_fwd",
            inkling2_ops._rms_norm_cast_fwd_kernel,
            {
                "x_ptr": "*fp32",
                "x_row_stride": "i32",
                "w_ptr": "*bf16",
                "y_ptr": "*bf16",
                "y_row_stride": "i32",
                "rstd_ptr": "*fp32",
                "n_cols": "i32",
                "eps": "fp32",
            },
            {"BLOCK_SIZE": 4096},
            8,
        ),
        (
            "rms_norm_cast_bwd_dx",
            inkling2_ops._rms_norm_cast_bwd_dx_kernel,
            {
                "dy_ptr": "*bf16",
                "dy_row_stride": "i32",
                "x_ptr": "*fp32",
                "x_row_stride": "i32",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dx_ptr": "*fp32",
                "dx_row_stride": "i32",
                "n_cols": "i32",
            },
            {"BLOCK_SIZE": 4096},
            8,
        ),
        (
            "rms_norm_cast_bwd_dx_dw",
            inkling2_ops._rms_norm_cast_bwd_dx_dw_kernel,
            {
                "dy_ptr": "*bf16",
                "dy_row_stride": "i32",
                "x_ptr": "*fp32",
                "x_row_stride": "i32",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dx_ptr": "*fp32",
                "dx_row_stride": "i32",
                "dw_partials_ptr": "*fp32",
                "dw_row_stride": "i32",
                "n_rows": "i32",
                "n_cols": "i32",
                "rows_per_prog": "i32",
            },
            {"BLOCK_SIZE": 4096},
            8,
        ),
        (
            "sink_scaled_bwd",
            inkling2_ops._sink_scaled_bwd_kernel,
            {
                "grad_ptr": "*bf16",
                "out_ptr": "*bf16",
                "share_ptr": "*fp32",
                "d_out_ptr": "*bf16",
                "d_share_ptr": "*fp32",
                "heads": "i32",
                "length": "i32",
                "g_sb": "i32",
                "g_ss": "i32",
                "g_sh": "i32",
                "o_sb": "i32",
                "o_sh": "i32",
                "o_ss": "i32",
                "s_sb": "i32",
                "s_sh": "i32",
                "s_ss": "i32",
            },
            {"HEAD_DIM": 128, "ROWS": 16},
            4,
        ),
        # Wave 8 kernels (stack4, pack_last_dim, bf16 router fwd/topk/sparse bwd, accumulate dual_rms_norm_cat_bwd)
        (
            "dual_rms_norm_cat_bwd_accumulate",
            inkling2_ops._dual_rms_norm_cat_bwd_kernel,
            {
                "dout_ptr": "*bf16",
                "h_ptr": "*fp32",
                "m_ptr": "*fp32",
                "rstd_h_ptr": "*fp32",
                "rstd_m_ptr": "*fp32",
                "dh_ptr": "*fp32",
                "dm_ptr": "*fp32",
                "h_stride_units": "i32",
                "m_stride_units": "i32",
            },
            {"HIDDEN_SIZE": 2304, "BLOCK_H": 4096, "SINGLE_PASS": True, "ACCUMULATE": True, "STRIDE_SCALE": 8},
            8,
        ),
        (
            "stack4_last2",
            inkling2_ops._stack4_last2_kernel,
            {
                "g0_ptr": "*fp32",
                "g1_ptr": "*fp32",
                "g2_ptr": "*fp32",
                "g3_ptr": "*fp32",
                "out_ptr": "*fp32",
                "hidden_units": "i32",
            },
            {"BLOCK_H": 1024, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "pack_last_dim_6",
            inkling2_ops._pack_last_dim_kernel,
            {
                "p0": "*bf16",
                "p1": "*bf16",
                "p2": "*bf16",
                "p3": "*bf16",
                "p4": "*bf16",
                "p5": "*bf16",
                "out_ptr": "*bf16",
                "total_w_units": "i32",
                "w0_u": "i32",
                "w1_u": "i32",
                "w2_u": "i32",
                "w3_u": "i32",
                "w4_u": "i32",
                "w5_u": "i32",
                "o1_u": "i32",
                "o2_u": "i32",
                "o3_u": "i32",
                "o4_u": "i32",
                "o5_u": "i32",
                "b1": "i32",
                "b2": "i32",
                "b3": "i32",
                "b4": "i32",
                "b5": "i32",
            },
            {"BLOCK": 1024, "STRIDE_SCALE": 8, "NUM_SLICES": 6},
            4,
        ),
        (
            "bf16_router_logits_fwd",
            inkling2_ops._bf16_router_logits_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "w_ptr": "*fp32",
                "logits_ptr": "*fp32",
                "n_rows": "i32",
                "num_experts": "i32",
                "hidden_units": "i32",
            },
            {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "fused_sigmoid_bias_topk_renorm_fwd",
            inkling2_ops._fused_sigmoid_bias_topk_renorm_fwd_kernel,
            {
                "logits_ptr": "*fp32",
                "bias_ptr": "*fp32",
                "indices_ptr": "*i64",
                "weights_ptr": "*fp32",
                "picked_s_ptr": "*fp32",
                "num_experts": "i32",
                "routed_scaling_factor": "fp32",
            },
            {"TOP_K": 8, "K_PAD": 8, "E_PAD": 128, "NORM_EPS": inkling2_ops._TOPK_WEIGHT_NORM_EPS},
            4,
        ),
        (
            "sparse_router_bwd_dx",
            inkling2_ops._sparse_router_bwd_dx_kernel,
            {
                "d_weights_ptr": "*fp32",
                "picked_s_ptr": "*fp32",
                "indices_ptr": "*i64",
                "w_ptr": "*fp32",
                "dx_ptr": "*bf16",
                "hidden_units": "i32",
                "routed_scaling_factor": "fp32",
            },
            {
                "TOP_K": 8,
                "K_PAD": 8,
                "BLOCK_H": 1024,
                "NORM_EPS": inkling2_ops._TOPK_WEIGHT_NORM_EPS,
                "STRIDE_SCALE": 8,
            },
            4,
        ),
        (
            "sigmoid_topk_renorm_bwd_from_s",
            inkling2_ops._sigmoid_topk_renorm_bwd_from_s_kernel,
            {
                "d_weights_ptr": "*fp32",
                "picked_s_ptr": "*fp32",
                "indices_ptr": "*i64",
                "d_logits_ptr": "*fp32",
                "num_experts": "i32",
                "routed_scaling_factor": "fp32",
            },
            {"TOP_K": 8, "K_PAD": 8, "NORM_EPS": inkling2_ops._TOPK_WEIGHT_NORM_EPS},
            4,
        ),
        (
            "message_gate_mix_rms_norm_cast_fwd",
            inkling2_ops._message_gate_mix_rms_norm_cast_fwd_kernel,
            {
                "raw_gates_ptr": "*bf16",
                "h_ptr": "*fp32",
                "m_ptr": "*fp32",
                "norm_w_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "norm_eps": "fp32",
                "h_stride_units": "i32",
                "m_stride_units": "i32",
            },
            {"HIDDEN_SIZE": 2304, "BLOCK_H": 4096, "STRIDE_SCALE": 8},
            8,
        ),
        (
            "message_gate_mix_rms_norm_cast_bwd",
            inkling2_ops._message_gate_mix_rms_norm_cast_bwd_kernel,
            {
                "dy_ptr": "*bf16",
                "raw_gates_ptr": "*bf16",
                "h_ptr": "*fp32",
                "m_ptr": "*fp32",
                "norm_w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "d_raw_gates_ptr": "*bf16",
                "dh_ptr": "*fp32",
                "dm_ptr": "*fp32",
                "h_stride_units": "i32",
                "m_stride_units": "i32",
            },
            {"HIDDEN_SIZE": 2304, "BLOCK_H": 4096, "STRIDE_SCALE": 8},
            8,
        ),
        (
            "sigmoid_gate_mul_bwd_recompute",
            inkling2_ops._sigmoid_gate_mul_bwd_recompute_kernel,
            {
                "dout_ptr": "*bf16",
                "attn_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "d_attn_ptr": "*bf16",
                "d_gate_ptr": "*bf16",
                "gated_ptr": "*bf16",
                "width_units": "i32",
                "gate_stride_units": "i32",
            },
            {"BLOCK": 1024, "STRIDE_SCALE": 8, "STORE_GATED": True},
            4,
        ),
        # Wave 11 kernels (fused sink+sigmoid+o_proj + fused SplitMerge)
        (
            "sink_sigmoid_gate_mul_fwd",
            inkling2_ops._sink_sigmoid_gate_mul_fwd_kernel,
            {
                "raw_out_ptr": "*bf16",
                "share_ptr": "*fp32",
                "gate_ptr": "*bf16",
                "gated_ptr": "*bf16",
                "seq_len": "i32",
                "heads": "i32",
                "width_units": "i32",
                "gate_stride_units": "i32",
            },
            {"HEAD_DIM": 128, "BLOCK_D": 128, "TILE_S": 8, "EXACT_D": True, "STRIDE_SCALE": 8},
            4,
        ),
        (
            "sink_sigmoid_gate_mul_bwd_recompute",
            inkling2_ops._sink_sigmoid_gate_mul_bwd_recompute_kernel,
            {
                "d_gated_ptr": "*bf16",
                "raw_out_ptr": "*bf16",
                "share_ptr": "*fp32",
                "gate_ptr": "*bf16",
                "d_raw_ptr": "*bf16",
                "d_share_ptr": "*fp32",
                "d_gate_ptr": "*bf16",
                "gated_ptr": "*bf16",
                "seq_len": "i32",
                "heads": "i32",
                "width_units": "i32",
                "gate_stride_units": "i32",
            },
            {
                "HEAD_DIM": 128,
                "BLOCK_D": 128,
                "TILE_S": 8,
                "EXACT_D": True,
                "STRIDE_SCALE": 8,
                "STORE_GATED": True,
                "NEED_D_RAW": True,
                "NEED_D_SHARE": True,
            },
            4,
        ),
        (
            "split_merge_fwd",
            inkling2_ops._split_merge_fwd_kernel,
            {
                "near_out_ptr": "*bf16",
                "near_lse_ptr": "*fp32",
                "far_out_ptr": "*bf16",
                "far_lse_ptr": "*fp32",
                "sinks_ptr": "*bf16",
                "out_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "sink_share_ptr": "*fp32",
                "seq_len": "i32",
                "heads": "i32",
                "extent": "i32",
                "far_seq_len": "i32",
                "sinks_stride_b": "i32",
                "sinks_stride_h": "i32",
                "sinks_stride_s": "i32",
            },
            {"HEAD_DIM": 128, "BLOCK_D": 128, "TILE_S": 8, "EXACT_D": True},
            4,
        ),
        (
            "split_merge_bwd",
            inkling2_ops._split_merge_bwd_kernel,
            {
                "grad_ptr": "*bf16",
                "out_ptr": "*bf16",
                "near_out_ptr": "*bf16",
                "near_lse_ptr": "*fp32",
                "lse_ptr": "*fp32",
                "sink_share_ptr": "*fp32",
                "grad_near_out_ptr": "*bf16",
                "grad_near_lse_ptr": "*fp32",
                "grad_sinks_ptr": "*bf16",
                "seq_len": "i32",
                "heads": "i32",
            },
            {"HEAD_DIM": 128, "BLOCK_D": 128, "TILE_S": 8, "EXACT_D": True},
            4,
        ),
    ]

    # Assert every standalone @triton.jit kernel across all 4 modules is covered.
    tested_fns = {fn for _, fn, _, _, _ in specs}
    helper_only = {moe_route_sort._block_slots, inkling2_ops._round_to_bf16, inkling2_ops._logaddexp}
    for mod in (inkling2_conv, inkling2_ops, moe_permute, moe_route_sort):
        for attr_name, obj in vars(mod).items():
            if isinstance(obj, JITFunction) and obj not in helper_only:
                assert obj in tested_fns, f"{mod.__name__}.{attr_name} missing from sm_90 PTX compile audit"

    target = GPUTarget("cuda", 90, 32)
    for name, fn, sig, consts, num_warps in specs:
        attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig.values()) if ty.startswith("*")}
        ptx = triton.compile(
            tc.ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs),
            target=target,
            options={"num_warps": num_warps},
        ).asm["ptx"]
        assert ptx and ".visible .entry" in ptx, f"{name} produced empty sm_90 PTX"
        if name.startswith(("dual_rms", "message_gate", "l2_clip", "sigmoid_")):
            assert not re.search(r"rsqrt\.approx", ptx), f"{name} sm_90 emitted rsqrt.approx"
            assert not re.search(r"(?:ld|st)\.local", ptx), f"{name} sm_90 spilled to local memory"
        if name in (
            "short_conv_fwd",
            "short_conv_bwd_dx",
            "short_conv_add_fwd",
            "short_conv_add_bwd",
            "l2_clip_fwd_scaled_log",
            "l2_clip_bwd_scaled_log",
            "sigmoid_gate_mul_fwd",
            "sigmoid_gate_mul_bwd",
        ):
            assert re.search(r"ld\.global[^\n]*\.v4\.b32", ptx), f"{name} sm_90 did not emit 128-bit v4.b32 loads"
            assert re.search(r"st\.global[^\n]*\.v4\.b32", ptx), f"{name} sm_90 did not emit 128-bit v4.b32 stores"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
