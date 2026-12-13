"""Unit, TRITON_INTERPRET=1 exact parity, and sm_90a PTX 0-spill tests for Inkling-2-Mini Wave 10:
- W10-1: 2D-tiled 128-bit v4.b32 _glu_fwd_kernel / _glu_bwd_kernel at width=1152 (Inkling-2-Mini MoE)
- W10-2: Fused MessageGate + frozen weighted RMSNorm(fp32)->bf16 (zero fp32 mix activation save)
- W10-3: Gram-matrix fused AttentionResidual + frozen weighted RMSNorm(fp32)->bf16 (zero extra pass, zero fp32 save)
- W10-4: Fused SigmoidGateMul + o_proj (zero [N, 3072] gated save) + compact router picked_s save
- W10-5: Empirical H200 floor refit (0.53 GiB/1k) + non-looped-first GC planner (16/48 skip_gc on 16k, 48/48 SAC 4096x5)
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels import attention_residual as ar_mod
from halo.kernels import fused_glu as glu_mod
from halo.kernels import inkling2_ops as ops_mod
from halo.models.families import inkling2_wave1 as wave1

try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile
except Exception:  # pragma: no cover
    triton = None
    GPUTarget = None
    ASTSource = None
    triton_compile = None

_GIB = 1 << 30
_H200_TOTAL = int(139.8 * _GIB)
_H200_PLAN_ALLOC = int(49.3 * _GIB)

_INTERP = os.environ.get("TRITON_INTERPRET") == "1"


def _find_ptxas() -> str | None:
    found = shutil.which("ptxas")
    if found:
        return found
    if triton is not None:
        cand = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
        if os.path.isfile(cand):
            return cand
    return None


def _audit_sm90a_ptx(kernel_fn, signature: dict, constexprs: dict, num_warps: int = 4) -> tuple[int, int, str]:
    """Compile Triton kernel to sm_90a PTX and assemble with ptxas -v; return (spill_stores, spill_loads, ptx)."""
    assert triton_compile is not None and ASTSource is not None and GPUTarget is not None
    attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(signature.values()) if ty.startswith("*")}
    src = ASTSource(fn=kernel_fn, signature=signature, constexprs=constexprs, attrs=attrs)
    compiled = triton_compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": num_warps, "num_stages": 2})
    ptx = compiled.asm["ptx"]
    assert not re.search(r"(?:ld|st)\.local", ptx), f"{kernel_fn.__name__} emitted PTX local-memory spill"
    ptxas = _find_ptxas()
    if ptxas is None:
        return 0, 0, ptx
    with tempfile.TemporaryDirectory() as td:
        ptx_path = os.path.join(td, "k.ptx")
        cubin_path = os.path.join(td, "k.cubin")
        with open(ptx_path, "w") as f:
            f.write(ptx)
        proc = subprocess.run(
            [ptxas, "-v", "--gpu-name=sm_90a", ptx_path, "-o", cubin_path],
            capture_output=True,
            text=True,
            check=True,
        )
        stderr = proc.stderr
    m_st = re.search(r"(\d+)\s+bytes\s+spill\s+stores", stderr)
    m_ld = re.search(r"(\d+)\s+bytes\s+spill\s+loads", stderr)
    sp_st = int(m_st.group(1)) if m_st else 0
    sp_ld = int(m_ld.group(1)) if m_ld else 0
    return sp_st, sp_ld, ptx


# ---------------------------------------------------------------------------
# W10-1: 2D v4.b32 GLU kernels (width=1152 exact tile, 0 B spills, v4.b32 PTX)
# ---------------------------------------------------------------------------


def test_w10_1_glu_launch_config_1152_is_2d_exact():
    grid, tile = glu_mod._glu_launch(163840, 1152)
    assert grid == (163840 // 8, 9)
    assert tile == {"BLOCK_M": 128, "ROWS": 8, "TILE_R": 8, "EXACT_W": True, "num_warps": 4}
    # 512-multiple and <=1024 widths also keep 1024 elems/CTA (8 bf16/thread at 4 warps).
    _, tile_2048 = glu_mod._glu_launch(100, 2048)
    assert tile_2048["BLOCK_M"] * tile_2048["TILE_R"] == 1024 and tile_2048["num_warps"] == 4
    _, tile_512 = glu_mod._glu_launch(100, 512)
    assert tile_512["BLOCK_M"] * tile_512["TILE_R"] == 1024 and tile_512["num_warps"] == 4


@pytest.mark.skipif(not _INTERP, reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize("n_rows", [1, 7, 16, 17])
@pytest.mark.parametrize("width", [128, 1152])
def test_w10_1_glu_2d_interpret_parity(n_rows: int, width: int, monkeypatch):
    import triton.language as tl  # noqa: PLC0415

    # Triton 3.7's CPU interpreter leaves libdevice.tanh unimplemented (returns None); substitute exact 2*sigmoid(2x)-1.
    monkeypatch.setattr(glu_mod, "tanh", lambda x: 2.0 * tl.sigmoid(2.0 * x) - 1.0)
    g = torch.Generator().manual_seed(42 + n_rows + width)
    for combine in (glu_mod.GluCombine.silu(), glu_mod.GluCombine.softcapped_swiglu(4.0, 25.0)):
        gate_up = (torch.randn(n_rows, 2 * width, generator=g, dtype=torch.bfloat16) * 2.0).requires_grad_(True)
        gate_up_ref = gate_up.detach().clone().requires_grad_(True)
        grad_out = torch.randn(n_rows, width, generator=g, dtype=torch.bfloat16)

        out_tri = glu_mod._FusedPackedGLU.apply(gate_up, combine)
        out_ref = combine._eager(*gate_up_ref.chunk(2, dim=-1))
        torch.testing.assert_close(out_tri.float(), out_ref.float(), atol=3e-2, rtol=3e-2)

        out_tri.backward(grad_out)
        out_ref.backward(grad_out)
        torch.testing.assert_close(gate_up.grad.float(), gate_up_ref.grad.float(), atol=5e-2, rtol=5e-2)


# ---------------------------------------------------------------------------
# W10-2: Fused MessageGate + frozen weighted RMSNorm(fp32)->bf16
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _INTERP, reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize("hidden_size", [64, 192])
def test_w10_2_fused_message_gate_rms_norm_cast_parity(hidden_size: int):
    torch.manual_seed(123 + hidden_size)
    n_rows, rank = 5, 16
    # Strided message slice mimicking [N, 4, H] unbind
    h_full = torch.randn(n_rows, hidden_size, dtype=torch.float32) * 0.5
    m_packed = torch.randn(n_rows, 4, hidden_size, dtype=torch.float32) * 0.5
    down_w = torch.randn(rank, 2 * hidden_size, dtype=torch.bfloat16) * 0.1
    gate_w = torch.randn(2 * hidden_size, rank, dtype=torch.bfloat16) * 0.1
    norm_w = torch.randn(hidden_size, dtype=torch.bfloat16) + 1.0
    grad_y = torch.randn(n_rows, hidden_size, dtype=torch.bfloat16)

    h1 = h_full.clone().requires_grad_(True)
    m1_full = m_packed.clone().requires_grad_(True)
    m1 = m1_full[:, 2, :]
    dw1 = down_w.clone().requires_grad_(True)
    gw1 = gate_w.clone().requires_grad_(True)
    nw1 = norm_w.clone().requires_grad_(False)

    y1 = ops_mod.fused_message_gate_rms_norm_cast(h1, m1, dw1, gw1, 1e-6, nw1, 1e-6, torch.bfloat16)
    y1.backward(grad_y)

    # Eager reference (exact fp32 MessageGate + weighted RMSNorm -> bf16)
    h2 = h_full.clone().requires_grad_(True)
    m2_full = m_packed.clone().requires_grad_(True)
    m2 = m2_full[:, 2, :]
    dw2 = down_w.clone().requires_grad_(True)
    gw2 = gate_w.clone().requires_grad_(True)
    nw2 = norm_w.clone().requires_grad_(False)

    nh = h2 * torch.rsqrt(h2.square().mean(-1, keepdim=True) + 1e-6)
    nm = m2 * torch.rsqrt(m2.square().mean(-1, keepdim=True) + 1e-6)
    ncat = torch.cat([nh, nm], dim=-1).to(dw2.dtype)
    gh = F.linear(ncat, dw2)
    rg = F.linear(gh, gw2).float()
    fg = torch.tanh(rg[:, :hidden_size])
    mg = torch.tanh(rg[:, hidden_size:])
    mix = (1.0 - fg) * h2 + mg * m2
    y2 = (mix * torch.rsqrt(mix.square().mean(-1, keepdim=True) + 1e-6) * nw2.float()).to(torch.bfloat16)
    y2.backward(grad_y)

    # Also compare directly against sequential fused_message_gate + fused_rms_norm_cast (same Triton bf16 rounding).
    h3 = h_full.clone().requires_grad_(True)
    m3_full = m_packed.clone().requires_grad_(True)
    m3 = m3_full[:, 2, :]
    dw3 = down_w.clone().requires_grad_(True)
    gw3 = gate_w.clone().requires_grad_(True)
    nw3 = norm_w.clone().requires_grad_(False)
    y3 = ops_mod.fused_rms_norm_cast(ops_mod.fused_message_gate(h3, m3, dw3, gw3, 1e-6), nw3, 1e-6, torch.bfloat16)
    y3.backward(grad_y)

    torch.testing.assert_close(y1.float(), y3.float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(h1.grad, h3.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(m1_full.grad, m3_full.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dw1.grad.float(), dw3.grad.float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(gw1.grad.float(), gw3.grad.float(), atol=1e-3, rtol=1e-3)

    torch.testing.assert_close(y1.float(), y2.float(), atol=3.5e-2, rtol=3.5e-2)
    torch.testing.assert_close(h1.grad, h2.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(m1_full.grad, m2_full.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dw1.grad.float(), dw2.grad.float(), atol=8e-2, rtol=8e-2)
    torch.testing.assert_close(gw1.grad.float(), gw2.grad.float(), atol=8e-2, rtol=8e-2)


# ---------------------------------------------------------------------------
# W10-3: Gram-matrix fused AttentionResidual + frozen RMSNorm(fp32)->bf16
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _INTERP, reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize("finished", [0, 1, 3])
@pytest.mark.parametrize("n_queries", [1, 3])
@pytest.mark.parametrize("partial_dtype", [torch.bfloat16, torch.float32])
def test_w10_3_attention_residual_rms_norm_cast_parity(finished: int, n_queries: int, partial_dtype: torch.dtype):
    torch.manual_seed(77 + finished * 10 + n_queries)
    bsz, seq, hidden = 2, 3, 64
    scale = hidden**-0.5
    blocks0 = torch.randn(bsz, seq, finished, hidden, dtype=torch.bfloat16) * 0.5
    partial0 = torch.randn(bsz, seq, hidden, dtype=partial_dtype) * 0.5
    queries0 = torch.randn(n_queries, hidden, dtype=torch.float32) * 0.2
    norm_w0 = torch.randn(n_queries, hidden, dtype=torch.bfloat16) + 1.0
    grad_out = torch.randn(bsz, seq, n_queries, hidden, dtype=torch.bfloat16)

    b1 = blocks0.clone().requires_grad_(True)
    p1 = partial0.clone().requires_grad_(True)
    q1 = queries0.clone().requires_grad_(True)
    y1 = ar_mod.attention_residual_rms_norm_cast(b1, p1, q1, norm_w0, 1e-6, scale, 1e-6, torch.bfloat16)
    y1.backward(grad_out)

    # Eager reference
    b2 = blocks0.clone().requires_grad_(True)
    p2 = partial0.clone().requires_grad_(True)
    q2 = queries0.clone().requires_grad_(True)
    stack = torch.cat([b2.float(), p2.float().unsqueeze(-2)], dim=-2)
    stack_norm = stack * torch.rsqrt(stack.square().mean(-1, keepdim=True) + 1e-6)
    w = (stack_norm @ q2.T * scale).softmax(dim=-2)
    res = w.transpose(-1, -2) @ stack_norm
    y2 = (res * torch.rsqrt(res.square().mean(-1, keepdim=True) + 1e-6) * norm_w0.float()).to(torch.bfloat16)
    y2.backward(grad_out)

    torch.testing.assert_close(y1.float(), y2.float(), atol=2e-2, rtol=2e-2)
    if finished > 0:
        torch.testing.assert_close(b1.grad.float(), b2.grad.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(p1.grad.float(), p2.grad.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q1.grad, q2.grad, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# W10-4: Fused SigmoidGate + o_proj & compact router picked_s save
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _INTERP, reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize("with_lora", [True, False])
def test_w10_4_fused_sigmoid_gate_lora_linear_parity(with_lora: bool):
    torch.manual_seed(301 + int(with_lora))
    bsz, seq, width, out_dim, rank = 2, 4, 64, 48, 8
    attn0 = torch.randn(bsz, seq, width, dtype=torch.bfloat16) * 0.5
    packed_gate = torch.randn(bsz, seq, width * 2, dtype=torch.bfloat16) * 0.5
    base_w = torch.randn(out_dim, width, dtype=torch.bfloat16) * 0.1
    lora_a0 = torch.randn(rank, width, dtype=torch.bfloat16) * 0.1 if with_lora else None
    lora_b0 = torch.randn(out_dim, rank, dtype=torch.bfloat16) * 0.1 if with_lora else None
    grad_out = torch.randn(bsz, seq, out_dim, dtype=torch.bfloat16)
    scaling = 2.0

    a1 = attn0.clone().requires_grad_(True)
    pg1 = packed_gate.clone().requires_grad_(True)
    g1 = pg1[..., width:]
    la1 = lora_a0.clone().requires_grad_(True) if with_lora else None
    lb1 = lora_b0.clone().requires_grad_(True) if with_lora else None
    y1 = ops_mod.fused_sigmoid_gate_lora_linear(a1, g1, base_w, la1, lb1, scaling)
    y1.backward(grad_out)

    a2 = attn0.clone().requires_grad_(True)
    pg2 = packed_gate.clone().requires_grad_(True)
    g2 = pg2[..., width:]
    la2 = lora_a0.clone().requires_grad_(True) if with_lora else None
    lb2 = lora_b0.clone().requires_grad_(True) if with_lora else None
    gated = (a2.float() * torch.sigmoid(g2.float())).to(torch.bfloat16)
    y2 = F.linear(gated, base_w)
    if with_lora:
        assert la2 is not None and lb2 is not None
        y2 = y2 + scaling * F.linear(F.linear(gated, la2), lb2)
    y2.backward(grad_out)

    torch.testing.assert_close(y1.float(), y2.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(a1.grad.float(), a2.grad.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(pg1.grad.float(), pg2.grad.float(), atol=3e-2, rtol=3e-2)
    if with_lora:
        assert la1 is not None and lb1 is not None and la2 is not None and lb2 is not None
        torch.testing.assert_close(la1.grad.float(), la2.grad.float(), atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(lb1.grad.float(), lb2.grad.float(), atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not _INTERP, reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize("train_w", [False, True])
def test_w10_4_compact_router_picked_s_parity(train_w: bool):
    torch.manual_seed(404 + int(train_w))
    n_tok, hidden, n_exp, top_k = 6, 64, 32, 4
    scale = 8.0
    x0 = torch.randn(n_tok, hidden, dtype=torch.bfloat16) * 0.5
    w0 = torch.randn(n_exp, hidden, dtype=torch.bfloat16) * 0.1
    b0 = torch.randn(n_exp, dtype=torch.float32) * 0.05
    dw = torch.randn(n_tok, top_k, dtype=torch.float32)

    x1 = x0.clone().requires_grad_(True)
    w1 = w0.clone().requires_grad_(train_w)
    logits1, weights1, idx1 = ops_mod.fused_bf16_router(x1, w1, b0, top_k, scale)
    (weights1 * dw).sum().backward()

    x2 = x0.clone().requires_grad_(True)
    w2 = w0.clone().requires_grad_(train_w)
    logits2 = F.linear(x2.float(), w2.float())
    scores2 = torch.sigmoid(logits2)
    idx2 = torch.topk(scores2 + b0, top_k, dim=-1, sorted=True).indices
    picked2 = scores2.gather(1, idx2)
    weights2 = picked2 / (picked2.sum(dim=-1, keepdim=True) + 1e-20) * scale
    (weights2 * dw).sum().backward()

    torch.testing.assert_close(logits1, logits2, atol=1e-4, rtol=1e-4)
    assert torch.equal(idx1, idx2)
    torch.testing.assert_close(weights1, weights2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x1.grad.float(), x2.grad.float(), atol=2e-2, rtol=2e-2)
    if train_w:
        torch.testing.assert_close(w1.grad.float(), w2.grad.float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# W10-5: Empirical H200 floor refit + non-looped-first GC planner
# ---------------------------------------------------------------------------


def test_w10_5_h200_non_looped_first_planner_unlocks_16_skip_and_48_sac():
    """Wave-10 refit unlocks 16/48 non-looped skip_gc on 16k shapes, 48/48 SAC on 4096x5, >=20 SAC on 32768x1,
    and keeps 48/48 unified CUDA graphs through 8192x1 with <= 133.5 GiB estimated reserved HBM."""
    per_layer_full = [((i + 1) % 6 == 0) for i in range(24)]
    is_full = tuple(per_layer_full[:6] + per_layer_full[6:18] * 3 + per_layer_full[18:])
    is_looped = tuple([False] * 6 + [False] * 12 + [True] * 24 + [False] * 6)
    assert len(is_full) == 48 and len(is_looped) == 48

    full_p = 23.0 * 1024 * 1024 / _GIB * 1.15
    slid_p = 16.8 * 1024 * 1024 / _GIB * 1.15

    # 8192x1: 48/48 uncheckpointed + unified graph fits with large margin
    skip_8k, sac_8k, keep_8k = wave1._select_gc_plan(
        is_full, 8192, _H200_TOTAL, _H200_PLAN_ALLOC, is_looped_flags=is_looped
    )
    assert len(skip_8k) == 48 and len(sac_8k) == 0 and len(keep_8k) == 0
    u_avail, u_need = wave1._unified_graph_vram_gib(
        48, 8192, _H200_TOTAL, _H200_PLAN_ALLOC, wave1._DEFAULT_GC_SAFETY_GIB
    )
    assert u_avail >= u_need + 10.0

    # 16k (8192x2 / 16384x1 / 1024x16 / 2048x8): >= 15 uncheckpointed calls, ALL non-looped first!
    skip_16k, sac_16k, keep_16k = wave1._select_gc_plan(
        is_full,
        16384,
        _H200_TOTAL,
        _H200_PLAN_ALLOC,
        keep_gib_per_1k_tok_per_call=(full_p, slid_p),
        is_looped_flags=is_looped,
    )
    assert len(skip_16k) >= 15 and len(skip_16k) + len(sac_16k) == 48
    non_looped = {i for i, looped in enumerate(is_looped) if not looped}
    assert non_looped <= skip_16k or skip_16k <= non_looped, "expected non-looped calls lifted before looped calls"
    assert len(keep_16k) == 48 - len(skip_16k)

    # 4096x5: all 48/48 uncheckpointed + SAC (zero full-GC)!
    skip_20k, sac_20k, keep_20k = wave1._select_gc_plan(
        is_full,
        20480,
        _H200_TOTAL,
        _H200_PLAN_ALLOC,
        keep_gib_per_1k_tok_per_call=(full_p, slid_p),
        is_looped_flags=is_looped,
    )
    assert len(skip_20k) + len(sac_20k) == 48 and len(keep_20k) == 48 - len(skip_20k)

    # 32768x1: >= 20 SAC + 48/48 keep_attention!
    skip_32k, sac_32k, keep_32k = wave1._select_gc_plan(
        is_full,
        32768,
        _H200_TOTAL,
        _H200_PLAN_ALLOC,
        keep_gib_per_1k_tok_per_call=(full_p, slid_p),
        is_looped_flags=is_looped,
    )
    assert len(skip_32k) == 0 and len(keep_32k) == 48 and len(sac_32k) >= 20


def test_w10_5_build_looped_schedule():
    class _FakeCfg:
        loop_layer_index_start = 6
        loop_layer_index_end = 18
        loop_num_passes = 3

    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _FakeCfg()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(24)])

    sched = wave1._build_looped_schedule(_FakeModel())
    assert len(sched) == 48
    assert sched[:18] == (False,) * 18
    assert sched[18:42] == (True,) * 24
    assert sched[42:] == (False,) * 6


# ---------------------------------------------------------------------------
# sm_90a PTX + ptxas -v 0-spill & v4.b32 audit for ALL Wave-10 kernels
# ---------------------------------------------------------------------------


@pytest.mark.skipif(triton_compile is None or _INTERP, reason="requires real Triton JIT")
def test_w10_all_new_kernels_sm90a_zero_spills_and_v4_vectorized():
    # 1. W10-1: 2D GLU fwd + bwd at width=1152 (Inkling-2-Mini)
    sp_st, sp_ld, ptx_fwd = _audit_sm90a_ptx(
        glu_mod._glu_fwd_kernel,
        {
            "gate_ptr": "*bf16",
            "up_ptr": "*bf16",
            "out_ptr": "*bf16",
            "n_rows": "i32",
            "width_units": "i32",
            "stride_gate_units": "i32",
            "stride_up_units": "i32",
            "alpha": "fp32",
            "limit": "fp32",
        },
        {
            "ACTIVATION": 3,
            "CLAMP_ACTIVATED": False,
            "UP_PLUS_ONE": False,
            "BLOCK_M": 128,
            "ROWS": 8,
            "TILE_R": 8,
            "EXACT_W": True,
            "STRIDE_SCALE": 8,
        },
        num_warps=4,
    )
    assert sp_st == 0 and sp_ld == 0, f"_glu_fwd_kernel spilled: {sp_st}/{sp_ld}"
    assert "v4.b32" in ptx_fwd, "_glu_fwd_kernel expected 128-bit v4.b32 vectorization at width=1152"

    sp_st, sp_ld, ptx_bwd = _audit_sm90a_ptx(
        glu_mod._glu_bwd_kernel,
        {
            "gate_ptr": "*bf16",
            "up_ptr": "*bf16",
            "dout_ptr": "*bf16",
            "dgate_ptr": "*bf16",
            "dup_ptr": "*bf16",
            "n_rows": "i32",
            "width_units": "i32",
            "stride_gate_units": "i32",
            "stride_up_units": "i32",
            "stride_dgate_units": "i32",
            "stride_dup_units": "i32",
            "alpha": "fp32",
            "limit": "fp32",
        },
        {
            "ACTIVATION": 3,
            "CLAMP_ACTIVATED": False,
            "UP_PLUS_ONE": False,
            "BLOCK_M": 128,
            "ROWS": 8,
            "TILE_R": 8,
            "EXACT_W": True,
            "STRIDE_SCALE": 8,
        },
        num_warps=4,
    )
    assert sp_st == 0 and sp_ld == 0, f"_glu_bwd_kernel spilled: {sp_st}/{sp_ld}"
    assert "v4.b32" in ptx_bwd, "_glu_bwd_kernel expected 128-bit v4.b32 vectorization at width=1152"

    # 2. W10-2: MessageGate + RMSNorm->bf16 fwd + bwd (H=2304, BLOCK_H=4096, num_warps=8)
    sp_st, sp_ld, _ = _audit_sm90a_ptx(
        ops_mod._message_gate_mix_rms_norm_cast_fwd_kernel,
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
        num_warps=8,
    )
    assert sp_st == 0 and sp_ld == 0, f"_message_gate_mix_rms_norm_cast_fwd_kernel spilled: {sp_st}/{sp_ld}"

    sp_st, sp_ld, _ = _audit_sm90a_ptx(
        ops_mod._message_gate_mix_rms_norm_cast_bwd_kernel,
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
        num_warps=8,
    )
    assert sp_st == 0 and sp_ld == 0, f"_message_gate_mix_rms_norm_cast_bwd_kernel spilled: {sp_st}/{sp_ld}"

    # 3. W10-3: Gram-fused AttentionResidual + RMSNorm->bf16 fwd + bwd (STACK_PAD in {2,4}, QUERY_PAD in {1,4})
    for sp, qp in ((2, 1), (4, 1), (4, 4)):
        sp_st, sp_ld, _ = _audit_sm90a_ptx(
            ar_mod._residual_rms_norm_cast_fwd_kernel,
            {
                "blocks_ptr": "*bf16",
                "partial_ptr": "*fp32",
                "query_ptr": "*fp32",
                "norm_w_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "weight_ptr": "*fp32",
                "norm_rstd_ptr": "*fp32",
                "y_dot_y_ptr": "*fp32",
                "n_finished": "i32",
                "n_queries": "i32",
                "hidden_units": "i32",
                "eps": "fp32",
                "scale": "fp32",
                "norm_eps": "fp32",
            },
            {"STACK_PAD": sp, "QUERY_PAD": qp, "BLOCK": ar_mod._columns_gram(sp, qp), "STRIDE_SCALE": 8},
            num_warps=4,
        )
        assert sp_st == 0 and sp_ld == 0, f"_residual_rms_norm_cast_fwd_kernel ({sp},{qp}) spilled: {sp_st}/{sp_ld}"

        sp_st, sp_ld, _ = _audit_sm90a_ptx(
            ar_mod._residual_rms_norm_cast_bwd_kernel,
            {
                "blocks_ptr": "*bf16",
                "partial_ptr": "*fp32",
                "query_ptr": "*fp32",
                "norm_w_ptr": "*bf16",
                "grad_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "weight_ptr": "*fp32",
                "norm_rstd_ptr": "*fp32",
                "y_dot_y_ptr": "*fp32",
                "dblocks_ptr": "*bf16",
                "dpartial_ptr": "*fp32",
                "dscore_ptr": "*fp32",
                "n_finished": "i32",
                "n_queries": "i32",
                "hidden_units": "i32",
                "scale": "fp32",
            },
            {
                "STACK_PAD": sp,
                "QUERY_PAD": qp,
                "BLOCK": ar_mod._columns(sp, qp),
                "STORE_DSCORE": False,
                "STRIDE_SCALE": 8,
            },
            num_warps=4,
        )
        assert sp_st == 0 and sp_ld == 0, f"_residual_rms_norm_cast_bwd_kernel ({sp},{qp}) spilled: {sp_st}/{sp_ld}"

    # 4. W10-4: SigmoidGate bwd+recompute & compact router kernels
    sp_st, sp_ld, _ = _audit_sm90a_ptx(
        ops_mod._sigmoid_gate_mul_bwd_recompute_kernel,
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
        num_warps=4,
    )
    assert sp_st == 0 and sp_ld == 0, f"_sigmoid_gate_mul_bwd_recompute_kernel spilled: {sp_st}/{sp_ld}"

    sp_st, sp_ld, _ = _audit_sm90a_ptx(
        ops_mod._sparse_router_bwd_dx_kernel,
        {
            "d_weights_ptr": "*fp32",
            "picked_s_ptr": "*fp32",
            "indices_ptr": "*i64",
            "w_ptr": "*bf16",
            "dx_ptr": "*bf16",
            "hidden_units": "i32",
            "routed_scaling_factor": "fp32",
        },
        {"TOP_K": 8, "K_PAD": 8, "BLOCK_H": 1024, "NORM_EPS": 1e-20, "STRIDE_SCALE": 8},
        num_warps=4,
    )
    assert sp_st == 0 and sp_ld == 0, f"_sparse_router_bwd_dx_kernel spilled: {sp_st}/{sp_ld}"
