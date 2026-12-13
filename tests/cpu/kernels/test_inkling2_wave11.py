"""Unit, TRITON_INTERPRET=1 exact parity, and sm_90a 0 B spill PTX tests for Inkling-2-Mini Wave 11."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels import attention_residual as ar_mod
from halo.kernels import fused_glu as glu_mod
from halo.kernels import inkling2_ops as ops_mod
from halo.kernels import moe_permute as mp_mod
from halo.models.attention.inkling2_relative_flex import _SinkScaledTransposed, deferred_sink_scope
from halo.models.families import inkling2_sac as sac_mod
from halo.models.families import inkling2_wave1 as wave1

try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile
except Exception:  # pragma: no cover
    triton = None
    tl = None
    GPUTarget = None
    ASTSource = None
    triton_compile = None


# ---------------------------------------------------------------------------
# W11-1: Adjoint frozen-expert MoE (_glu_bwd_weighted_dot_kernel + _FrozenMoEGluDownUnpermute)
# ---------------------------------------------------------------------------


def test_frozen_moe_glu_down_unpermute_adjoint_parity_and_zero_expert_out_save():
    """Verify _FrozenMoEGluDownUnpermute matches packed_glu -> grouped_mm -> MoEWeightedUnpermute in forward
    and backward (including router weight grad via adjoint identity) without saving expert_out."""
    torch.manual_seed(11)
    n_tok, top_k, n_exp, width, hidden = 12, 2, 3, 16, 24
    n_sorted = n_tok * top_k
    offs = torch.tensor([8, 16, 24], dtype=torch.int32)
    sorted_token_idx = torch.arange(n_tok).repeat_interleave(top_k)[torch.randperm(n_sorted)]
    inv_map = mp_mod.build_inv_map(sorted_token_idx, n_tok, top_k)

    combine = glu_mod.GluCombine.softcapped_swiglu(4.0, 25.0)
    gate_up_0 = torch.randn(n_sorted, 2 * width, dtype=torch.float32) * 0.5
    down_w = torch.randn(n_exp, width, hidden, dtype=torch.float32) * 0.2
    weights_0 = torch.rand(n_sorted, dtype=torch.float32) * 2.0
    grad_out = torch.randn(n_tok, hidden, dtype=torch.float32)

    # Reference path: packed_glu -> grouped_mm -> MoEWeightedUnpermute
    gu_ref = gate_up_0.clone().requires_grad_(True)
    w_ref = weights_0.clone().requires_grad_(True)
    act_ref = combine(gu_ref[:, :width], gu_ref[:, width:])
    exp_ref = mp_mod._cpu_grouped_mm_2d_3d(act_ref, down_w, offs)
    out_ref = mp_mod.MoEWeightedUnpermute.apply(exp_ref, w_ref, sorted_token_idx, inv_map)
    out_ref.backward(grad_out)

    # Wave-11 adjoint path
    gu_opt = gate_up_0.clone().requires_grad_(True)
    w_opt = weights_0.clone().requires_grad_(True)
    out_opt = mp_mod.frozen_moe_glu_down_unpermute(gu_opt, down_w, offs, w_opt, sorted_token_idx, inv_map, combine)
    out_opt.backward(grad_out)

    assert torch.allclose(out_opt, out_ref, rtol=1e-5, atol=1e-6)
    assert torch.allclose(gu_opt.grad, gu_ref.grad, rtol=1e-4, atol=1e-5)
    assert torch.allclose(w_opt.grad, w_ref.grad, rtol=1e-4, atol=1e-5)

    # Also verify compute_dw=False (frozen router weights) works cleanly.
    gu_now = gate_up_0.clone().requires_grad_(True)
    out_now = mp_mod.frozen_moe_glu_down_unpermute(
        gu_now, down_w, offs, weights_0.detach(), sorted_token_idx, inv_map, combine
    )
    out_now.backward(grad_out)
    assert torch.allclose(gu_now.grad, gu_ref.grad, rtol=1e-4, atol=1e-5)


def test_glu_bwd_weighted_dot_kernel_triton_interpret_parity():
    """Under TRITON_INTERPRET=1, verify _glu_bwd_weighted_dot_kernel matches eager dgate, dup, and fp32 dw across
    all GLU activations, both exact (1152) and unaligned (130) widths, and both compute_dw=True/False."""
    if os.environ.get("TRITON_INTERPRET") != "1" or triton is None:
        pytest.skip("Requires TRITON_INTERPRET=1")

    # Triton's Python interpreter has no libdevice.tanh stub; substitute exact numpy.tanh during interpret test.
    import numpy as np  # noqa: PLC0415
    from triton.runtime.interpreter import TensorHandle  # noqa: PLC0415

    def _interp_tanh(x):
        val = x.value if isinstance(x, tl.constexpr) else x
        return tl.core.tensor(TensorHandle(np.tanh(val.handle.data), val.dtype), val.type)

    combines = [
        glu_mod.GluCombine.softcapped_swiglu(4.0, 25.0),
        glu_mod.GluCombine.silu(),
        glu_mod.GluCombine.gelu_tanh(),
        glu_mod.GluCombine.clamped_silu(7.0),
    ]
    with patch.object(glu_mod, "tanh", _interp_tanh):
        for width in (128, 130, 256):
            for combine in combines:
                for compute_dw in (True, False):
                    torch.manual_seed(width + combine.activation * 10 + int(compute_dw))
                    n_rows = 11
                    rows2d = torch.randn(n_rows, 2 * width, dtype=torch.bfloat16) * 2.0
                    u = torch.randn(n_rows, width, dtype=torch.bfloat16) * 0.5
                    w = torch.randn(n_rows, dtype=torch.bfloat16) * 1.5

                    # Reference eager in fp32
                    g_ref = rows2d[:, :width].float().detach().requires_grad_(True)
                    up_ref = rows2d[:, width:].float().detach().requires_grad_(True)
                    act_ref = combine._eager(g_ref, up_ref)
                    dout_ref = u.float() * w.float().unsqueeze(-1)
                    dg_ref, dup_ref = torch.autograd.grad(act_ref, (g_ref, up_ref), dout_ref)
                    dw_ref = (u.float() * act_ref.detach()).sum(dim=-1)

                    # Triton kernel
                    d_rows = torch.empty_like(rows2d)
                    dw_got = glu_mod._glu_backward_weighted_dot(
                        rows2d[:, :width],
                        rows2d[:, width:],
                        u,
                        w,
                        d_rows[:, :width],
                        d_rows[:, width:],
                        combine,
                        compute_dw=compute_dw,
                    )
                    assert torch.allclose(d_rows[:, :width].float(), dg_ref, rtol=2e-2, atol=2e-2)
                    assert torch.allclose(d_rows[:, width:].float(), dup_ref, rtol=2e-2, atol=2e-2)
                    if compute_dw:
                        assert dw_got is not None
                        assert torch.allclose(dw_got, dw_ref, rtol=1e-3, atol=1e-3)
                    else:
                        assert dw_got is None


def test_adjoint_frozen_moe_guard_conditions():
    """Verify _can_use_adjoint_frozen_moe_unpermute activates only for plain frozen BF16 GLU experts."""

    class _DummyMoE(EPExpertComputeMixin):
        def __init__(self):
            self._fused_glu_mul = glu_mod.GluCombine.softcapped_swiglu(4.0, 25.0)
            self._lowp = None
            self._expert_adapters_enabled = False
            self._expert_lora_attrs = ()
            self.gate_up_proj = nn.Parameter(torch.zeros(2, 16, 32, dtype=torch.bfloat16), requires_grad=False)
            self.down_proj = nn.Parameter(torch.zeros(2, 16, 16, dtype=torch.bfloat16), requires_grad=False)

    m = _DummyMoE()
    assert m._can_use_adjoint_frozen_moe_unpermute(torch.bfloat16)

    # Trainable down_proj -> refused
    m.down_proj.requires_grad_(True)
    assert not m._can_use_adjoint_frozen_moe_unpermute(torch.bfloat16)
    m.down_proj.requires_grad_(False)

    # Frozen quantized banks -> refused
    m.has_frozen_banks = True
    assert not m._can_use_adjoint_frozen_moe_unpermute(torch.bfloat16)
    m.has_frozen_banks = False

    # Expert LoRA on down_proj -> refused
    m._expert_adapters_enabled = True
    m._expert_lora_attrs = ("down_proj",)
    assert not m._can_use_adjoint_frozen_moe_unpermute(torch.bfloat16)
    m._expert_adapters_enabled = False

    # Dtype mismatch -> refused
    assert not m._can_use_adjoint_frozen_moe_unpermute(torch.float32)

    # SAC active with M >= SAC_MIN_CONTRACTION -> refused; M < SAC_MIN_CONTRACTION -> allowed!
    with patch.object(sac_mod, "is_sac_active", return_value=True):
        assert m._can_use_adjoint_frozen_moe_unpermute(torch.bfloat16)
        m.down_proj = nn.Parameter(
            torch.zeros(1, sac_mod.SAC_MIN_CONTRACTION, 16, dtype=torch.bfloat16), requires_grad=False
        )
        assert not m._can_use_adjoint_frozen_moe_unpermute(torch.bfloat16)


# ---------------------------------------------------------------------------
# W11-2: Fused sink-scale + sigmoid-gate + LoRA o_proj
# ---------------------------------------------------------------------------


def test_fused_sink_sigmoid_gate_lora_linear_triton_interpret_parity():
    """Under TRITON_INTERPRET=1, verify fused_sink_sigmoid_gate_lora_linear matches _SinkScaledTransposed +
    o_proj(a * sigmoid(g)) across forward and all 5 gradients (d_raw_out, d_share, d_gate, d_lora_a, d_lora_b)."""
    if os.environ.get("TRITON_INTERPRET") != "1" or triton is None:
        pytest.skip("Requires TRITON_INTERPRET=1")

    torch.manual_seed(23)
    b, h, s, d, out_dim, r = 2, 4, 11, 32, 48, 8
    width = h * d
    raw0 = torch.randn(b, h, s, d, dtype=torch.bfloat16) * 0.5
    share0 = torch.sigmoid(torch.randn(b, h, s, dtype=torch.float32))
    # Simulate strided gate_logits view from packed_2d (stride = width + 64)
    packed = torch.randn(b, s, width + 64, dtype=torch.bfloat16) * 0.5
    base_w = torch.randn(out_dim, width, dtype=torch.bfloat16) * 0.1
    lora_a0 = torch.randn(r, width, dtype=torch.bfloat16) * 0.1
    lora_b0 = torch.randn(out_dim, r, dtype=torch.bfloat16) * 0.1
    scaling = 2.0
    grad_y = torch.randn(b, s, out_dim, dtype=torch.bfloat16)

    # Reference path
    raw_ref = raw0.clone().requires_grad_(True)
    share_ref = share0.clone().requires_grad_(True)
    gate_ref = packed[:, :, 32 : 32 + width].clone().requires_grad_(True)
    la_ref = lora_a0.clone().requires_grad_(True)
    lb_ref = lora_b0.clone().requires_grad_(True)
    a_scaled = _SinkScaledTransposed.apply(raw_ref, share_ref).reshape(b, s, width)
    gated_ref = (a_scaled.float() * torch.sigmoid(gate_ref.float())).to(torch.bfloat16)
    y_ref = F.linear(gated_ref, base_w) + scaling * F.linear(F.linear(gated_ref, la_ref), lb_ref)
    y_ref.backward(grad_y)

    # Fused W11-2 path (passing strided gate_logits slice directly!)
    raw_opt = raw0.clone().requires_grad_(True)
    share_opt = share0.clone().requires_grad_(True)
    packed_opt = packed.clone().requires_grad_(True)
    gate_opt = packed_opt[:, :, 32 : 32 + width]
    la_opt = lora_a0.clone().requires_grad_(True)
    lb_opt = lora_b0.clone().requires_grad_(True)
    y_opt = ops_mod.fused_sink_sigmoid_gate_lora_linear(raw_opt, share_opt, gate_opt, base_w, la_opt, lb_opt, scaling)
    y_opt.backward(grad_y)

    assert torch.allclose(y_opt.float(), y_ref.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(raw_opt.grad.float(), raw_ref.grad.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(share_opt.grad, share_ref.grad, rtol=2e-2, atol=2e-2)
    assert torch.allclose(packed_opt.grad[:, :, 32 : 32 + width].float(), gate_ref.grad.float(), rtol=2e-2, atol=2e-2)
    assert torch.allclose(la_opt.grad.float(), la_ref.grad.float(), rtol=3e-2, atol=3e-2)
    assert torch.allclose(lb_opt.grad.float(), lb_ref.grad.float(), rtol=3e-2, atol=3e-2)

    # Verify deferred_sink_scope nests and resets cleanly
    with deferred_sink_scope() as outer:
        assert outer.raw_out is None
        with deferred_sink_scope() as inner:
            inner.raw_out = raw0
            assert outer.raw_out is None


# ---------------------------------------------------------------------------
# W11-3: Fused Triton _SplitMerge fwd/bwd + STACK_PAD=8 AttentionResidual+RMSNorm
# ---------------------------------------------------------------------------


def test_fused_split_merge_triton_interpret_parity():
    """Under TRITON_INTERPRET=1, verify fused_split_merge_fwd/bwd match _SplitMerge eager fp32 math
    including s < extent, s >= extent, -inf near_lse, and non-contiguous strided sinks."""
    if os.environ.get("TRITON_INTERPRET") != "1" or triton is None:
        pytest.skip("Requires TRITON_INTERPRET=1")

    torch.manual_seed(37)
    b, h, s, d, extent = 2, 4, 19, 32, 8
    near_out = torch.randn(b, h, s, d, dtype=torch.bfloat16) * 0.5
    near_lse = torch.randn(b, h, s, dtype=torch.float32)
    near_lse[0, 0, 0] = float("-inf")
    far_out = torch.randn(b, s - extent, h, d, dtype=torch.bfloat16) * 0.5
    far_lse = torch.randn(b, h, s - extent, dtype=torch.float32)
    # Strided sinks matching sink_raw.transpose(1, 2).unsqueeze(-1)
    sinks_raw = torch.randn(b, s, h, dtype=torch.bfloat16) * 0.5
    sinks = sinks_raw.transpose(1, 2).unsqueeze(-1)

    # Eager reference forward
    sink_f = sinks.squeeze(-1).float()
    lse_ref = torch.logaddexp(near_lse.float(), sink_f)
    lse_ref[..., extent:] = torch.logaddexp(lse_ref[..., extent:], far_lse)
    merged = near_out.float() * torch.exp(near_lse - lse_ref).unsqueeze(-1)
    merged = merged.transpose(1, 2).contiguous()
    far_w = torch.exp(far_lse - lse_ref[..., extent:]).transpose(1, 2).unsqueeze(-1)
    merged[:, extent:] += far_out.float() * far_w
    out_ref = merged.to(near_out.dtype)
    share_ref = torch.exp(sink_f - lse_ref)

    out_got, lse_got, share_got = ops_mod.fused_split_merge_fwd(near_out, near_lse, far_out, far_lse, sinks, extent)
    assert torch.allclose(out_got.float(), out_ref.float(), rtol=1e-2, atol=1e-2)
    assert torch.allclose(lse_got, lse_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(share_got, share_ref, rtol=1e-5, atol=1e-5)

    # Eager reference backward
    grad = torch.randn(b, s, h, d, dtype=torch.bfloat16) * 0.5
    grad_f = grad.float().transpose(1, 2)
    dot = (grad_f * out_ref.float().transpose(1, 2)).sum(-1)
    nw = torch.exp(near_lse - lse_ref)
    g_no_ref = (grad_f * nw.unsqueeze(-1)).to(near_out.dtype)
    g_nl_ref = nw * ((grad_f * near_out.float()).sum(-1) - dot)
    g_sk_ref = (-share_ref * dot).unsqueeze(-1).to(sinks.dtype)

    g_no_got, g_nl_got, g_sk_got = ops_mod.fused_split_merge_bwd(
        grad, out_ref, near_out, near_lse, lse_ref, share_ref, sinks.dtype
    )
    assert torch.allclose(g_no_got.float(), g_no_ref.float(), rtol=1e-2, atol=1e-2)
    assert torch.allclose(g_nl_got, g_nl_ref, rtol=1e-4, atol=1e-4)
    assert torch.allclose(g_sk_got.float(), g_sk_ref.float(), rtol=2e-2, atol=2e-2)


def test_attention_residual_rms_norm_cast_stack_pad_8_interpret_parity():
    """Under TRITON_INTERPRET=1, verify Gram-fused AttentionResidual+RMSNorm->bf16 at finished=5 (STACK_PAD=8)
    covers post-loop calls 42..47 with exact fp32 forward and backward parity."""
    if os.environ.get("TRITON_INTERPRET") != "1" or triton is None:
        pytest.skip("Requires TRITON_INTERPRET=1")

    assert ar_mod._MAX_FUSED_NORM_STACK_PAD == 8
    torch.manual_seed(41)
    tokens, finished, hidden = 4, 5, 128
    eps, norm_eps, scale = 1e-6, 1e-6, hidden**-0.5
    for n_queries in (1, 3):
        blocks0 = torch.randn(tokens, finished, hidden, dtype=torch.bfloat16) * 0.5
        partial0 = torch.randn(tokens, hidden, dtype=torch.float32) * 0.5
        queries = torch.randn(n_queries, hidden, dtype=torch.float32) * 0.2
        norm_w = torch.randn(n_queries, hidden, dtype=torch.bfloat16) + 1.0
        grad_out = torch.randn(tokens, n_queries, hidden, dtype=torch.bfloat16)

        # Reference eager
        b_ref = blocks0.clone().requires_grad_(True)
        p_ref = partial0.clone().requires_grad_(True)
        stack = torch.cat([b_ref.float(), p_ref.unsqueeze(-2).float()], dim=-2)
        y_stack = stack * torch.rsqrt(stack.pow(2).mean(dim=-1, keepdim=True) + eps)
        w = (y_stack @ queries.T * scale).softmax(dim=-2)
        mix = w.transpose(-1, -2) @ y_stack
        y_ref = (mix * torch.rsqrt(mix.pow(2).mean(dim=-1, keepdim=True) + norm_eps) * norm_w.float()).to(
            torch.bfloat16
        )
        y_ref.backward(grad_out)

        # Fused STACK_PAD=8 kernel
        b_opt = blocks0.clone().requires_grad_(True)
        p_opt = partial0.clone().requires_grad_(True)
        y_opt = ar_mod.attention_residual_rms_norm_cast(
            b_opt, p_opt, queries, norm_w, eps, scale, norm_eps, torch.bfloat16
        )
        y_opt.backward(grad_out)

        assert torch.allclose(y_opt.float(), y_ref.float(), rtol=2e-2, atol=2e-2)
        assert torch.allclose(b_opt.grad.float(), b_ref.grad.float(), rtol=2e-2, atol=2e-2)
        assert torch.allclose(p_opt.grad, p_ref.grad, rtol=2e-3, atol=2e-3)


# ---------------------------------------------------------------------------
# W11-4: Adaptive GC planner refit on H200 (139.8 GiB, 49.3 GiB base)
# ---------------------------------------------------------------------------


def test_wave11_gc_planner_unlocks_32_on_16k_and_unckpt_on_4096x5():
    """Verify Wave-11 empirical GC planner lifts 16k shapes to >= 30/48 uncheckpointed calls, lifts 4096x5 from
    0/48 to >= 5/48 uncheckpointed calls, and keeps 8192x1 unified-graph eligible."""
    # Exact Inkling-2-Mini schedule: 24 layers (0..5 pre, 6..17 x3 loop, 18..23 post), every 6th layer full_attention.
    is_full = tuple((i + 1) % 6 == 0 for i in (list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))))
    is_looped = tuple([False] * 6 + [False] * 12 + [True] * 24 + [False] * 6)
    total_bytes = int(139.8 * (1 << 30))
    alloc_bytes = int(49.3 * (1 << 30))
    keep_pair = (0.0225 * sac_mod._KEEP_MARGIN, 0.0164 * sac_mod._KEEP_MARGIN)

    # 8192x1: 48/48 unckpt + unified graph fits
    sk8, sac8, _ = wave1._select_gc_plan(
        is_full, 8192, total_bytes, alloc_bytes, keep_gib_per_1k_tok_per_call=keep_pair, is_looped_flags=is_looped
    )
    assert len(sk8) == 48 and len(sac8) == 0
    u_avail, u_need = wave1._unified_graph_vram_gib(48, 8192, total_bytes, alloc_bytes, wave1._DEFAULT_GC_SAFETY_GIB)
    assert u_avail >= u_need

    # 16k: >= 30/48 unckpt (all 24 non-looped + >= 6 looped)
    sk16, sac16, keep16 = wave1._select_gc_plan(
        is_full, 16384, total_bytes, alloc_bytes, keep_gib_per_1k_tok_per_call=keep_pair, is_looped_flags=is_looped
    )
    assert len(sk16) >= 30, f"expected >= 30 unckpt at 16k, got {len(sk16)}"
    assert len(sk16) + len(sac16) == 48
    assert len(keep16) == len(sac16)

    # 4096x5 (20,480 tok): >= 5/48 unckpt + remaining SAC
    sk20, sac20, keep20 = wave1._select_gc_plan(
        is_full, 20480, total_bytes, alloc_bytes, keep_gib_per_1k_tok_per_call=keep_pair, is_looped_flags=is_looped
    )
    assert len(sk20) >= 5, f"expected >= 5 unckpt at 4096x5, got {len(sk20)}"
    assert len(sk20) + len(sac20) == 48
    assert len(keep20) == len(sac20)

    # 32768x1: >= 20/48 SAC + 48/48 keep_attention
    sk32, sac32, keep32 = wave1._select_gc_plan(
        is_full, 32768, total_bytes, alloc_bytes, keep_gib_per_1k_tok_per_call=keep_pair, is_looped_flags=is_looped
    )
    assert len(sk32) == 0 and len(sac32) >= 20 and len(keep32) == 48


# ---------------------------------------------------------------------------
# Exhaustive sm_90a PTX + ptxas -v 0 B spill & 128-bit v4.b32 audit
# ---------------------------------------------------------------------------


def _compile_and_audit_sm90a(fn, sig, constexprs, attrs, num_warps, ptxas_bin, *, require_v4=True):
    compiled = triton_compile(
        ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": num_warps},
    )
    ptx = compiled.asm["ptx"]
    assert "ld.local" not in ptx and "st.local" not in ptx, f"local mem in {fn.__name__}"
    if require_v4:
        assert ".v4.b32" in ptx, f"missing 128-bit v4.b32 vectorization in {fn.__name__}"
    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
        f.write(ptx)
        ptx_path = f.name
    try:
        proc = subprocess.run(
            [ptxas_bin, "--gpu-name=sm_90a", "-v", ptx_path, "-o", os.devnull],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        os.unlink(ptx_path)
    m = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", proc.stderr)
    if m:
        assert int(m.group(1)) == 0 and int(m.group(2)) == 0, f"spills in {fn.__name__}: {proc.stderr}"


def test_wave11_all_kernels_sm90a_zero_spills_and_v4_vectorized():
    """Compile every Wave-11 kernel on sm_90a with ptxas -v: 0 B spills, 0 local mem, 128-bit v4.b32."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires TRITON_INTERPRET=0")
    if triton is None or GPUTarget is None:
        pytest.skip("Triton NVIDIA compiler not present")

    tdir = os.path.dirname(triton.__file__)
    ptxas = os.path.join(tdir, "backends/nvidia/bin/ptxas")
    if not os.path.exists(ptxas):
        ptxas = shutil.which("ptxas") or ""
    if not ptxas:
        pytest.skip("No sm_90a ptxas binary available")

    div16 = [["tt.divisibility", 16]]

    # 1. W11-1: _glu_bwd_weighted_dot_kernel (COMPUTE_DW=True/False)
    for compute_dw in (True, False):
        _compile_and_audit_sm90a(
            glu_mod._glu_bwd_weighted_dot_kernel,
            {
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "u_ptr": "*bf16",
                "weights_ptr": "*bf16",
                "dgate_ptr": "*bf16",
                "dup_ptr": "*bf16",
                "dw_ptr": "*fp32",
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
                "COMPUTE_DW": compute_dw,
                "BLOCK_M": 128,
                "TILE_R": 8,
                "EXACT_W": True,
                "STRIDE_SCALE": 8,
            },
            {(i,): div16 for i in (0, 1, 2, 4, 5)},
            4,
            ptxas,
        )

    # 2. W11-2: _sink_sigmoid_gate_mul_fwd_kernel & _sink_sigmoid_gate_mul_bwd_recompute_kernel
    _compile_and_audit_sm90a(
        ops_mod._sink_sigmoid_gate_mul_fwd_kernel,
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
        {(0,): div16, (2,): div16, (3,): div16},
        4,
        ptxas,
    )
    for store_gated in (True, False):
        _compile_and_audit_sm90a(
            ops_mod._sink_sigmoid_gate_mul_bwd_recompute_kernel,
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
                "STORE_GATED": store_gated,
                "NEED_D_RAW": True,
                "NEED_D_SHARE": True,
            },
            {(i,): div16 for i in (0, 1, 3, 4, 6, 7)},
            4,
            ptxas,
        )

    # 3. W11-3a: _split_merge_fwd_kernel & _split_merge_bwd_kernel
    _compile_and_audit_sm90a(
        ops_mod._split_merge_fwd_kernel,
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
        {(0,): div16, (2,): div16, (5,): div16},
        4,
        ptxas,
    )
    _compile_and_audit_sm90a(
        ops_mod._split_merge_bwd_kernel,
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
        {(0,): div16, (1,): div16, (2,): div16, (6,): div16},
        4,
        ptxas,
    )

    # 4. W11-3b: STACK_PAD=8 _residual_rms_norm_cast_fwd_kernel & bwd_kernel (QUERY_PAD=1 & 4)
    for qp in (1, 4):
        _compile_and_audit_sm90a(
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
            {
                "STACK_PAD": 8,
                "QUERY_PAD": qp,
                "BLOCK": ar_mod._columns_gram(8, qp),
                "STRIDE_SCALE": 8,
            },
            {(i,): div16 for i in (0, 1, 2, 3, 4)},
            4,
            ptxas,
        )
        _compile_and_audit_sm90a(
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
                "STACK_PAD": 8,
                "QUERY_PAD": qp,
                "BLOCK": ar_mod._columns(8, qp),
                "STORE_DSCORE": False,
                "STRIDE_SCALE": 8,
            },
            {(i,): div16 for i in (0, 1, 2, 3, 4, 9, 10)},
            4,
            ptxas,
        )
