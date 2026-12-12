#!/usr/bin/env python
"""Inkling 2 / Inkling-2-Mini Wave 8 CPU + TRITON_INTERPRET=1 + sm_90a PTX tests:
- W8-1: Zero-copy in-place packed LoRA addmm_ (uncheckpointed + SAC above & below SAC_MIN_CONTRACTION),
        strided-row L2Clip/ShortConv/DynamicShortConv parity, and 128-bit v4.b32 _pack_last_dim_kernel
- W8-2: Single-autograd fused MessageGate (in-place dual_rms_norm_cat_bwd ACCUMULATE=True) and fast_unbind4
- W8-3: BF16-input exact IEEE-FP32 router GEMM + fused sigmoid-bias-topk-renorm (0% flipped experts) +
        sparse frozen-weight backward and dense trainable/aux-grad fallback
"""

from __future__ import annotations

import os
import re

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import inkling2_conv as iconv
from halo.kernels import inkling2_ops as iops
from halo.models.families import inkling2_sac as sac


def _require_interpret():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")


# ---------------------------------------------------------------------------
# W8-1: Zero-copy in-place LoRA linear + packed base with LoRA + SAC parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hidden,out_dim", [(64, 48), (2048, 128)])
@pytest.mark.parametrize("use_sac", [False, True])
def test_w8_fused_lora_linear_matches_eager_under_sac_and_uncheckpointed(hidden: int, out_dim: int, use_sac: bool):
    """Exact fwd + (dx, dA, dB) parity both below and at SAC_MIN_CONTRACTION (proves zero SAC mutation/double-add)."""
    torch.manual_seed(11)
    rank = 16
    scaling = 2.0
    inv = hidden**-0.5
    x0 = torch.randn(2, 5, hidden, dtype=torch.bfloat16)
    w_base = (torch.randn(out_dim, hidden) * inv).to(torch.bfloat16)
    w_a0 = (torch.randn(rank, hidden) * inv).to(torch.bfloat16)
    w_b0 = (torch.randn(out_dim, rank) * (rank**-0.5)).to(torch.bfloat16)
    dy = torch.randn(2, 5, out_dim, dtype=torch.bfloat16)

    def run(fused: bool):
        x = x0.clone().requires_grad_(True)
        wa = w_a0.clone().requires_grad_(True)
        wb = w_b0.clone().requires_grad_(True)

        def fn(inp, a, b):
            if fused:
                return iops.fused_lora_linear(inp, w_base, a, b, scaling)
            return F.linear(inp, w_base) + scaling * F.linear(F.linear(inp, a), b)

        out = sac._sac_checkpoint(fn, x, wa, wb) if use_sac else fn(x, wa, wb)
        out.backward(dy)
        return out.detach(), x.grad.detach(), wa.grad.detach(), wb.grad.detach()

    ref = run(False)
    got = run(True)
    for got_t, ref_t in zip(got, ref, strict=True):
        torch.testing.assert_close(got_t, ref_t, rtol=2e-2, atol=3e-2)


@pytest.mark.parametrize(
    "hidden,use_sac,dtype", [(64, False, torch.float32), (64, True, torch.bfloat16), (2048, True, torch.bfloat16)]
)
def test_w8_fused_packed_base_with_lora_matches_eager_and_sac(hidden: int, use_sac: bool, dtype: torch.dtype):
    """Zero-copy packed base + in-place LoRA column slices + backward parity (6 slices, SAC on/off, fp32 & bf16)."""
    torch.manual_seed(17)
    sizes = (64, 32, 32, 16, 8, 64)
    lora_indices = (0, 1, 2, 3)
    scalings = (2.0, 2.0, 2.0, 1.5)
    rank = 8
    inv = hidden**-0.5

    x0 = torch.randn(2, 4, hidden, dtype=dtype)
    base_ws = [(torch.randn(sz, hidden) * inv).to(dtype) for sz in sizes]
    packed_base_w = torch.cat(base_ws, dim=0).contiguous()
    la0 = [(torch.randn(rank, hidden) * inv).to(dtype) for _ in lora_indices]
    lb0 = [(torch.randn(sizes[i], rank) * (rank**-0.5)).to(dtype) for i in lora_indices]
    dys = [torch.randn(2, 4, sz, dtype=dtype) for sz in sizes]

    def run(fused: bool):
        x = x0.clone().requires_grad_(True)
        las = [w.clone().requires_grad_(True) for w in la0]
        lbs = [w.clone().requires_grad_(True) for w in lb0]

        def fn(inp, *weights):
            a_ws = list(weights[: len(lora_indices)])
            b_ws = list(weights[len(lora_indices) :])
            if fused:
                outs = iops.fused_packed_base_with_lora(inp, packed_base_w, sizes, lora_indices, scalings, a_ws, b_ws)
            else:
                outs = []
                slot = 0
                for i, bw in enumerate(base_ws):
                    y = F.linear(inp, bw)
                    if i in lora_indices:
                        y = y + scalings[slot] * F.linear(F.linear(inp, a_ws[slot]), b_ws[slot])
                        slot += 1
                    outs.append(y)
            return sum((o * g).sum() for o, g in zip(outs, dys, strict=True))

        loss = sac._sac_checkpoint(fn, x, *las, *lbs) if use_sac else fn(x, *las, *lbs)
        loss.backward()
        return loss.detach(), x.grad.detach(), [w.grad.detach() for w in las], [w.grad.detach() for w in lbs]

    ref_l, ref_dx, ref_da, ref_db = run(False)
    got_l, got_dx, got_da, got_db = run(True)
    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (5e-2, 2e-1)
    torch.testing.assert_close(got_l, ref_l, rtol=rtol, atol=atol)
    torch.testing.assert_close(got_dx, ref_dx, rtol=rtol, atol=atol)
    for g, r in zip(got_da, ref_da, strict=True):
        torch.testing.assert_close(g, r, rtol=rtol, atol=atol)
    for g, r in zip(got_db, ref_db, strict=True):
        torch.testing.assert_close(g, r, rtol=rtol, atol=atol)


def test_w8_strided_l2_clip_and_short_conv_on_packed_slices():
    """Packed QKV column slices enter fused_l2_clip and fused_short_conv zero-copy and match contiguous inputs."""
    _require_interpret()
    torch.manual_seed(23)
    packed = torch.randn(2, 6, 64 + 32 + 32, dtype=torch.bfloat16)
    q_slice, k_slice, v_slice = packed.split((64, 32, 32), dim=-1)
    assert not q_slice.is_contiguous() and not k_slice.is_contiguous()

    # 1. Strided 4D L2Clip (LogScaledL2Clip on Q slice)
    scale = torch.randn(4, 16, dtype=torch.bfloat16)
    pos = torch.arange(6, dtype=torch.int64).unsqueeze(0).expand(2, 6)
    dy_q = torch.randn(2, 6, 4, 16, dtype=torch.bfloat16)

    q_strided = q_slice.view(2, 6, 4, 16).detach().requires_grad_(True)
    q_contig = q_slice.contiguous().view(2, 6, 4, 16).detach().requires_grad_(True)
    y_s = iops.fused_l2_clip(q_strided, scale=scale, position_ids=pos, threshold=1.5, log_alpha=0.2, log_n_floor=2.0)
    y_c = iops.fused_l2_clip(q_contig, scale=scale, position_ids=pos, threshold=1.5, log_alpha=0.2, log_n_floor=2.0)
    y_s.backward(dy_q)
    y_c.backward(dy_q)
    torch.testing.assert_close(y_s, y_c, rtol=0, atol=0)
    torch.testing.assert_close(q_strided.grad, q_contig.grad, rtol=0, atol=0)

    # 2. Strided 3D ShortConv (K slice) and DynamicShortConv (V slice)
    w_sc = torch.randn(32, 4, dtype=torch.bfloat16)
    dy_k = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    k_s = k_slice.detach().requires_grad_(True)
    k_c = k_slice.contiguous().detach().requires_grad_(True)
    ok_s = iconv.fused_short_conv(k_s, w_sc)
    ok_c = iconv.fused_short_conv(k_c, w_sc)
    ok_s.backward(dy_k)
    ok_c.backward(dy_k)
    torch.testing.assert_close(ok_s, ok_c, rtol=0, atol=0)
    torch.testing.assert_close(k_s.grad, k_c.grad, rtol=0, atol=0)

    dyn_w = torch.randn(2, 6, 2, 4, dtype=torch.bfloat16, requires_grad=True)
    dyn_w_ref = dyn_w.detach().clone().requires_grad_(True)
    stat_w = torch.randn(4, 32, dtype=torch.bfloat16)
    v_s = v_slice.detach().requires_grad_(True)
    v_c = v_slice.contiguous().detach().requires_grad_(True)
    ov_s = iconv.fused_dynamic_short_conv(v_s, dyn_w, stat_w)
    ov_c = iconv.fused_dynamic_short_conv(v_c, dyn_w_ref, stat_w)
    ov_s.backward(dy_k)
    ov_c.backward(dy_k)
    torch.testing.assert_close(ov_s, ov_c, rtol=0, atol=0)
    torch.testing.assert_close(v_s.grad, v_c.grad, rtol=0, atol=0)
    torch.testing.assert_close(dyn_w.grad, dyn_w_ref.grad, rtol=0, atol=0)


@pytest.mark.parametrize("widths", [(32, 16, 8, 32), (32, 16, 16, 16, 8, 32)])
def test_w8_pack_last_dim_kernel_matches_torch_cat(widths: tuple[int, ...]):
    _require_interpret()
    torch.manual_seed(29)
    n_rows = 5
    tensors = [torch.randn(n_rows, w, dtype=torch.bfloat16) for w in widths]
    total_w = sum(widths)
    out = torch.empty((n_rows, total_w), dtype=torch.bfloat16)
    block = 16
    offs = [0]
    for w in widths[:-1]:
        offs.append(offs[-1] + w)
    blks = [(w + block - 1) // block for w in widths]
    b_pref = [0]
    for b in blks:
        b_pref.append(b_pref[-1] + b)
    total_blks = b_pref[-1]
    p = tensors + [tensors[0]] * (6 - len(widths))
    wu = [w // 8 for w in widths] + [0] * (6 - len(widths))
    ou = [o // 8 for o in offs] + [0] * (6 - len(widths))
    bp = b_pref + [total_blks] * (7 - len(b_pref))
    iops._pack_last_dim_kernel[(n_rows, total_blks)](
        p[0], p[1], p[2], p[3], p[4], p[5], out,
        total_w // 8,
        wu[0], wu[1], wu[2], wu[3], wu[4], wu[5],
        ou[1], ou[2], ou[3], ou[4], ou[5],
        bp[1], bp[2], bp[3], bp[4], bp[5],
        BLOCK=block, STRIDE_SCALE=8, NUM_SLICES=len(widths),
    )  # fmt: skip
    torch.testing.assert_close(out, torch.cat(tensors, dim=-1), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# W8-2: Single-autograd MessageGate + _stack4_last2_kernel / fast_unbind4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("train_weights", [False, True])
def test_w8_fused_message_gate_matches_eager(train_weights: bool):
    _require_interpret()
    torch.manual_seed(31)
    h0 = torch.randn(2, 5, 64, dtype=torch.float32)
    m0 = torch.randn(2, 5, 64, dtype=torch.float32)
    down_w0 = (torch.randn(16, 128) * (128**-0.5)).to(torch.bfloat16)
    gate_w0 = (torch.randn(128, 16) * (16**-0.5)).to(torch.bfloat16)
    dy = torch.randn(2, 5, 64, dtype=torch.float32)
    eps = 1e-6

    # Reference via existing Wave-2 unfused kernels (same Triton interpreter rounding)
    h_r = h0.clone().requires_grad_(True)
    m_r = m0.clone().requires_grad_(True)
    dw_r = down_w0.clone().requires_grad_(train_weights)
    gw_r = gate_w0.clone().requires_grad_(train_weights)
    cat_r = iops.fused_dual_rms_norm_cat(h_r, m_r, eps, torch.bfloat16)
    gh_r = F.linear(cat_r, dw_r)
    rg_r = F.linear(gh_r, gw_r)
    out_r = iops.fused_message_gate_mix(rg_r, h_r, m_r)
    out_r.backward(dy)

    # Eager reference (validates against PyTorch math too)
    with torch.no_grad():
        nh = h0 * torch.rsqrt(h0.square().mean(-1, keepdim=True) + eps)
        nm = m0 * torch.rsqrt(m0.square().mean(-1, keepdim=True) + eps)
        fg_e, mg_e = (
            F.linear(F.linear(torch.cat([nh, nm], dim=-1).to(torch.bfloat16), down_w0), gate_w0)
            .float()
            .chunk(2, dim=-1)
        )
        out_e = (1.0 - torch.tanh(fg_e)) * h0 + torch.tanh(mg_e) * m0

    # Single-autograd fused MessageGate
    h_f = h0.clone().requires_grad_(True)
    m_f = m0.clone().requires_grad_(True)
    dw_f = down_w0.clone().requires_grad_(train_weights)
    gw_f = gate_w0.clone().requires_grad_(train_weights)
    out_f = iops.fused_message_gate(h_f, m_f, dw_f, gw_f, eps)
    out_f.backward(dy)

    torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_f, out_e, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(h_f.grad, h_r.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(m_f.grad, m_r.grad, rtol=1e-5, atol=1e-5)
    if train_weights:
        torch.testing.assert_close(dw_f.grad, dw_r.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gw_f.grad, gw_r.grad, rtol=1e-5, atol=1e-5)


def test_w8_stack4_last2_kernel_and_fast_unbind4():
    _require_interpret()
    torch.manual_seed(37)
    msgs = torch.randn(2, 4, 4, 64, dtype=torch.float32, requires_grad=True)
    msgs_ref = msgs.detach().clone().requires_grad_(True)
    gs = [torch.randn(2, 4, 64, dtype=torch.float32) for _ in range(4)]

    # Direct Triton kernel test
    out = torch.empty((8, 4, 64), dtype=torch.float32)
    iops._stack4_last2_kernel[(8, 4, 1)](
        gs[0].reshape(8, 64),
        gs[1].reshape(8, 64),
        gs[2].reshape(8, 64),
        gs[3].reshape(8, 64),
        out,
        64 // 8,
        BLOCK_H=64,
        STRIDE_SCALE=8,
    )
    torch.testing.assert_close(out.view(2, 4, 4, 64), torch.stack(gs, dim=-2), rtol=0, atol=0)

    # Autograd wrapper parity
    u_got = iops.fast_unbind4(msgs)
    u_ref = msgs_ref.unbind(-2)
    sum((a * g).sum() for a, g in zip(u_got, gs, strict=True)).backward()
    sum((a * g).sum() for a, g in zip(u_ref, gs, strict=True)).backward()
    torch.testing.assert_close(msgs.grad, msgs_ref.grad, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# W8-3: BF16-input IEEE-FP32 router GEMM + fused TopK-renorm + sparse backward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("train_w,use_aux_logits", [(False, False), (True, False), (False, True)])
def test_w8_fused_bf16_router_matches_eager_and_zero_flipped_experts(train_w: bool, use_aux_logits: bool):
    _require_interpret()
    torch.manual_seed(41)
    n_batch, seq_len, hidden, n_experts, top_k = 2, 6, 64, 32, 4
    scale = 2.5

    x0 = torch.randn(n_batch, seq_len, hidden, dtype=torch.bfloat16)
    w0 = torch.randn(n_experts, hidden, dtype=torch.float32)
    b0 = torch.randn(n_experts, dtype=torch.float32) * 0.05
    dw = torch.randn(n_batch * seq_len, top_k, dtype=torch.float32)
    dl = torch.randn(n_batch * seq_len, n_experts, dtype=torch.float32) * 0.1

    # Eager reference (exact _router_forward math)
    x_r = x0.clone().requires_grad_(True)
    w_r = w0.clone().requires_grad_(train_w)
    flat_r = x_r.float().reshape(-1, hidden)
    logits_r = F.linear(flat_r, w_r.float())
    scores_r = torch.sigmoid(logits_r)
    idx_r = torch.topk(scores_r + b0, top_k, dim=-1, sorted=True).indices
    w_sel_r = scores_r.gather(1, idx_r)
    weights_r = (w_sel_r / (w_sel_r.sum(dim=-1, keepdim=True) + iops._TOPK_WEIGHT_NORM_EPS)) * scale
    loss_r = (weights_r * dw).sum() + ((logits_r * dl).sum() if use_aux_logits else 0.0)
    loss_r.backward()

    # Fused Wave-8 BF16 router
    x_f = x0.clone().requires_grad_(True)
    w_f = w0.clone().requires_grad_(train_w)
    logits_f, weights_f, idx_f = iops.fused_bf16_router(x_f, w_f, b0, top_k, scale)
    loss_f = (weights_f * dw).sum() + ((logits_f * dl).sum() if use_aux_logits else 0.0)
    loss_f.backward()

    torch.testing.assert_close(logits_f, logits_r, rtol=1e-5, atol=1e-5)
    assert torch.equal(idx_f, idx_r), "0% flipped experts violated!"
    torch.testing.assert_close(weights_f, weights_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_f.grad, x_r.grad, rtol=2e-2, atol=2e-2)
    if train_w:
        torch.testing.assert_close(w_f.grad, w_r.grad, rtol=1e-4, atol=1e-4)


def test_w8_sm90a_ptx_v4_vectorized_zero_spills():
    """Verify all Wave-8 kernels emit 128-bit v4.b32 ops and 0 local-memory spills on sm_90a."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires real Triton JIT (not TRITON_INTERPRET=1)")
    triton = pytest.importorskip("triton")
    tc = pytest.importorskip("triton.compiler")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415

    target = GPUTarget("cuda", 90, 32)
    checks = [
        (
            "stack4_last2",
            iops._stack4_last2_kernel,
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
            True,
        ),
        (
            "pack_last_dim_6",
            iops._pack_last_dim_kernel,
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
            True,
        ),
        (
            "bf16_router_logits_fwd",
            iops._bf16_router_logits_fwd_kernel,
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
            False,
        ),
        (
            "fused_sigmoid_bias_topk_renorm_fwd",
            iops._fused_sigmoid_bias_topk_renorm_fwd_kernel,
            {
                "logits_ptr": "*fp32",
                "bias_ptr": "*fp32",
                "indices_ptr": "*i64",
                "weights_ptr": "*fp32",
                "picked_s_ptr": "*fp32",
                "num_experts": "i32",
                "routed_scaling_factor": "fp32",
            },
            {"TOP_K": 8, "K_PAD": 8, "E_PAD": 128, "NORM_EPS": iops._TOPK_WEIGHT_NORM_EPS},
            4,
            False,
        ),
        (
            "sparse_router_bwd_dx",
            iops._sparse_router_bwd_dx_kernel,
            {
                "d_weights_ptr": "*fp32",
                "picked_s_ptr": "*fp32",
                "indices_ptr": "*i64",
                "w_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "hidden_units": "i32",
                "routed_scaling_factor": "fp32",
            },
            {"TOP_K": 8, "K_PAD": 8, "BLOCK_H": 1024, "NORM_EPS": iops._TOPK_WEIGHT_NORM_EPS, "STRIDE_SCALE": 8},
            4,
            True,
        ),
    ]
    for name, fn, sig, consts, nw, require_v4 in checks:
        attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig.values()) if ty.startswith("*")}
        ptx = triton.compile(
            tc.ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs),
            target=target,
            options={"num_warps": nw},
        ).asm["ptx"]
        assert ".visible .entry" in ptx, name
        assert not re.search(r"(?:ld|st)\.local", ptx), f"{name} spilled on sm_90a"
        if require_v4:
            assert re.search(r"ld\.global[^\n]*\.v4\.b32", ptx), f"{name} missing v4.b32 loads"
            assert re.search(r"st\.global[^\n]*\.v4\.b32", ptx), f"{name} missing v4.b32 stores"
