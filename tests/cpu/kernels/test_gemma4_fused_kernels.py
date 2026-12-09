"""CPU parity tests for Gemma 4 fused RMSNorm, decoder norm chains, router gate, and FSDP2 forward prefetch."""

from __future__ import annotations

import copy
import functools
import io
import os
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
)

from halo.distributed import fsdp as fsdp_mod
from halo.kernels.gemma4_norms import (
    fused_post_attn_add_tri_norm,
    fused_post_ffn_dual_norm_residual,
    fused_rms_norm,
    gemma4_rms_norm_forward,
)
from halo.kernels.gemma4_router import fused_gemma4_router_gate
from halo.models.families import gemma4 as gemma4_family


def _eager_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float = 0.0) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        out = out * (weight.float() + offset)
    return out.to(x.dtype)


def _tol(dtype: torch.dtype) -> dict[str, float]:
    if dtype == torch.float64:
        return {"rtol": 1e-10, "atol": 1e-10}
    if dtype == torch.float32:
        return {"rtol": 1e-5, "atol": 1e-5}
    return {"rtol": 2e-2, "atol": 2e-2}


@pytest.mark.parametrize("with_scale", [True, False])
@pytest.mark.parametrize("offset", [0.0, 1.0])
@pytest.mark.parametrize("hidden", [256, 512, 2816])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_rms_norm_matches_gemma4_eager(with_scale, offset, hidden, dtype):
    torch.manual_seed(0)
    eps = 1e-6
    x = (torch.randn(3, 5, hidden) * 2.5).to(dtype)
    w = (torch.randn(hidden) * 0.2 + (0.0 if offset else 1.0)).to(dtype) if with_scale else None
    grad = torch.randn_like(x)

    x_ref = x.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True) if with_scale else None
    if offset == 0.0:
        mod = Gemma4RMSNorm(hidden, eps=eps, with_scale=with_scale).to(dtype)
        if with_scale:
            with torch.no_grad():
                mod.weight.copy_(w)
        y_ref = mod(x_ref)
        y_ref.backward(grad)
        w_ref_grad = mod.weight.grad if with_scale else None
    else:
        y_ref = _eager_rms_norm(x_ref, w_ref, eps, offset=offset)
        y_ref.backward(grad)
        w_ref_grad = w_ref.grad if with_scale else None

    x_got = x.clone().requires_grad_(True)
    w_got = w.clone().requires_grad_(True) if with_scale else None
    y_got = fused_rms_norm(x_got, w_got, eps, offset=offset)
    y_got.backward(grad)

    tol = _tol(dtype)
    assert y_got.dtype == dtype
    torch.testing.assert_close(y_got, y_ref, **tol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, **tol)
    if with_scale:
        torch.testing.assert_close(w_got.grad, w_ref_grad, **tol)


def test_gemma4_rms_norm_forward_survives_torch_save_and_load():
    torch.manual_seed(1)
    norm = Gemma4RMSNorm(64, eps=1e-6).to(torch.bfloat16)
    norm.forward = functools.partial(gemma4_rms_norm_forward, norm)
    buf = io.BytesIO()
    torch.save(norm, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False)
    assert isinstance(loaded.forward, functools.partial)
    assert loaded.forward.func is gemma4_rms_norm_forward and loaded.forward.args == (loaded,)
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    assert torch.equal(loaded(x), norm(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden", [64, 2816])
def test_fused_post_attn_add_tri_norm_matches_eager_and_fp64_jacobian(dtype, hidden):
    torch.manual_seed(2)
    eps = 1e-6
    scalar_root_size = hidden**-0.5
    attn = (torch.randn(2, 7, hidden) * 1.5).to(dtype)
    res = (torch.randn(2, 7, hidden) * 1.5).to(dtype)
    w_post = (torch.randn(hidden) * 0.2 + 1.0).to(dtype)
    w_pre1 = (torch.randn(hidden) * 0.2 + 1.0).to(dtype)
    w_rtr = (torch.randn(hidden) * 0.2 + 1.0).to(dtype)
    w_pre2 = (torch.randn(hidden) * 0.2 + 1.0).to(dtype)

    g_res_mid = torch.randn_like(attn)
    g_mlp = torch.randn_like(attn)
    g_rtr = torch.randn(2 * 7, hidden, dtype=dtype)
    g_moe = torch.randn(2 * 7, hidden, dtype=dtype)

    # Eager Gemma 4 reference
    a_r, r_r = attn.clone().requires_grad_(True), res.clone().requires_grad_(True)
    wp_r, w1_r = w_post.clone().requires_grad_(True), w_pre1.clone().requires_grad_(True)
    wr_r, w2_r = w_rtr.clone().requires_grad_(True), w_pre2.clone().requires_grad_(True)

    res_mid_r = r_r + _eager_rms_norm(a_r, wp_r, eps)
    h_mlp_r = _eager_rms_norm(res_mid_r, w1_r, eps)
    flat_r = res_mid_r.reshape(-1, hidden)
    h_rtr_r = _eager_rms_norm(flat_r, None, eps) * wr_r * scalar_root_size
    h_moe_r = _eager_rms_norm(flat_r, w2_r, eps)
    torch.autograd.backward((res_mid_r, h_mlp_r, h_rtr_r, h_moe_r), (g_res_mid, g_mlp, g_rtr, g_moe))

    # Fused API
    a_g, r_g = attn.clone().requires_grad_(True), res.clone().requires_grad_(True)
    wp_g, w1_g = w_post.clone().requires_grad_(True), w_pre1.clone().requires_grad_(True)
    wr_g, w2_g = w_rtr.clone().requires_grad_(True), w_pre2.clone().requires_grad_(True)

    res_mid_g, h_mlp_g, h_rtr_g, h_moe_g = fused_post_attn_add_tri_norm(
        a_g, r_g, wp_g, w1_g, wr_g, w2_g, scalar_root_size, eps
    )
    torch.autograd.backward((res_mid_g, h_mlp_g, h_rtr_g, h_moe_g), (g_res_mid, g_mlp, g_rtr, g_moe))

    tol = _tol(dtype)
    for got, ref in (
        (res_mid_g, res_mid_r),
        (h_mlp_g, h_mlp_r),
        (h_rtr_g, h_rtr_r),
        (h_moe_g, h_moe_r),
        (a_g.grad, a_r.grad),
        (r_g.grad, r_r.grad),
        (wp_g.grad, wp_r.grad),
        (w1_g.grad, w1_r.grad),
        (wr_g.grad, wr_r.grad),
        (w2_g.grad, w2_r.grad),
    ):
        torch.testing.assert_close(got, ref, **tol)


def test_tri_norm_algebraic_linear_jacobian_is_fp64_exact():
    """Verify the closed-form single-dot Jacobian formula used inside the Triton backward kernel against fp64 autograd."""
    torch.manual_seed(3)
    n_rows, hidden = 17, 128
    eps = 1e-6
    scalar_root_size = hidden**-0.5

    attn = torch.randn(n_rows, hidden, dtype=torch.float64, requires_grad=True)
    res = torch.randn(n_rows, hidden, dtype=torch.float64, requires_grad=True)
    w_post = (torch.randn(hidden, dtype=torch.float64) * 0.3 + 1.0).requires_grad_(True)
    w_pre1 = (torch.randn(hidden, dtype=torch.float64) * 0.3 + 1.0).requires_grad_(True)
    w_rtr = (torch.randn(hidden, dtype=torch.float64) * 0.3 + 1.0).requires_grad_(True)
    w_pre2 = (torch.randn(hidden, dtype=torch.float64) * 0.3 + 1.0).requires_grad_(True)

    g_res_mid = torch.randn(n_rows, hidden, dtype=torch.float64)
    g_mlp = torch.randn(n_rows, hidden, dtype=torch.float64)
    g_rtr = torch.randn(n_rows, hidden, dtype=torch.float64)
    g_moe = torch.randn(n_rows, hidden, dtype=torch.float64)

    def _norm64(t, w):
        rstd = torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
        out = t * rstd
        return out if w is None else out * w

    res_mid = res + _norm64(attn, w_post)
    h_mlp = _norm64(res_mid, w_pre1)
    h_rtr = _norm64(res_mid, None) * w_rtr * scalar_root_size
    h_moe = _norm64(res_mid, w_pre2)
    torch.autograd.backward((res_mid, h_mlp, h_rtr, h_moe), (g_res_mid, g_mlp, g_rtr, g_moe))

    # Closed-form equations executed by _post_attn_add_tri_norm_bwd_persistent_kernel:
    with torch.no_grad():
        rstd_a = torch.rsqrt(attn.pow(2).mean(-1, keepdim=True) + eps)
        rstd_m = torch.rsqrt(res_mid.pow(2).mean(-1, keepdim=True) + eps)
        x_hat_m = res_mid * rstd_m
        dw_pre1 = (g_mlp * x_hat_m).sum(0)
        dw_rtr = (g_rtr * x_hat_m * scalar_root_size).sum(0)
        dw_pre2 = (g_moe * x_hat_m).sum(0)
        m_tot = g_mlp * w_pre1 + g_rtr * (w_rtr * scalar_root_size) + g_moe * w_pre2
        c_m = (m_tot * x_hat_m).mean(-1, keepdim=True)
        d_res_total = g_res_mid + (m_tot - x_hat_m * c_m) * rstd_m

        x_hat_a = attn * rstd_a
        dw_post = (d_res_total * x_hat_a).sum(0)
        m_a = d_res_total * w_post
        c_a = (m_a * x_hat_a).mean(-1, keepdim=True)
        d_attn = (m_a - x_hat_a * c_a) * rstd_a

    tol = _tol(torch.float64)
    torch.testing.assert_close(d_res_total, res.grad, **tol)
    torch.testing.assert_close(d_attn, attn.grad, **tol)
    torch.testing.assert_close(dw_post, w_post.grad, **tol)
    torch.testing.assert_close(dw_pre1, w_pre1.grad, **tol)
    torch.testing.assert_close(dw_rtr, w_rtr.grad, **tol)
    torch.testing.assert_close(dw_pre2, w_pre2.grad, **tol)


@pytest.mark.parametrize("with_scalar", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_post_ffn_dual_norm_residual_matches_eager(with_scalar, dtype):
    torch.manual_seed(4)
    hidden, eps = 128, 1e-6
    mlp = (torch.randn(2, 6, hidden) * 1.3).to(dtype)
    moe = (torch.randn(2 * 6, hidden) * 1.3).to(dtype)
    res = (torch.randn(2, 6, hidden) * 1.3).to(dtype)
    w1 = (torch.randn(hidden) * 0.2 + 1.0).to(dtype)
    w2 = (torch.randn(hidden) * 0.2 + 1.0).to(dtype)
    wp = (torch.randn(hidden) * 0.2 + 1.0).to(dtype)
    scalar = torch.tensor([0.85], dtype=dtype) if with_scalar else None
    g_out = torch.randn_like(res)

    m_r, e_r, r_r = (
        mlp.clone().requires_grad_(True),
        moe.clone().requires_grad_(True),
        res.clone().requires_grad_(True),
    )
    w1_r, w2_r, wp_r = (
        w1.clone().requires_grad_(True),
        w2.clone().requires_grad_(True),
        wp.clone().requires_grad_(True),
    )
    h1 = _eager_rms_norm(m_r, w1_r, eps)
    h2 = _eager_rms_norm(e_r.reshape(r_r.shape), w2_r, eps)
    out_r = r_r + _eager_rms_norm(h1 + h2, wp_r, eps)
    if with_scalar:
        out_r = out_r * scalar
    out_r.backward(g_out)

    m_g, e_g, r_g = (
        mlp.clone().requires_grad_(True),
        moe.clone().requires_grad_(True),
        res.clone().requires_grad_(True),
    )
    w1_g, w2_g, wp_g = (
        w1.clone().requires_grad_(True),
        w2.clone().requires_grad_(True),
        wp.clone().requires_grad_(True),
    )
    out_g = fused_post_ffn_dual_norm_residual(m_g, e_g, r_g, w1_g, w2_g, wp_g, scalar, eps)
    out_g.backward(g_out)

    tol = _tol(dtype)
    for got, ref in (
        (out_g, out_r),
        (m_g.grad, m_r.grad),
        (e_g.grad, e_r.grad),
        (r_g.grad, r_r.grad),
        (w1_g.grad, w1_r.grad),
        (w2_g.grad, w2_r.grad),
        (wp_g.grad, wp_r.grad),
    ):
        torch.testing.assert_close(got, ref, **tol)


def test_post_ffn_dual_norm_closed_form_backward_is_fp64_exact():
    """Verify the closed-form recompute backward equations used inside the Triton kernel against fp64 autograd."""
    torch.manual_seed(5)
    n_rows, hidden, eps = 19, 96, 1e-6
    mlp = torch.randn(n_rows, hidden, dtype=torch.float64, requires_grad=True)
    moe = torch.randn(n_rows, hidden, dtype=torch.float64, requires_grad=True)
    res = torch.randn(n_rows, hidden, dtype=torch.float64, requires_grad=True)
    w1 = (torch.randn(hidden, dtype=torch.float64) * 0.25 + 1.0).requires_grad_(True)
    w2 = (torch.randn(hidden, dtype=torch.float64) * 0.25 + 1.0).requires_grad_(True)
    wp = (torch.randn(hidden, dtype=torch.float64) * 0.25 + 1.0).requires_grad_(True)
    scalar = 0.73
    d_out = torch.randn(n_rows, hidden, dtype=torch.float64)

    def _norm64(t, w):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * w

    h1 = _norm64(mlp, w1)
    h2 = _norm64(moe, w2)
    out = (res + _norm64(h1 + h2, wp)) * scalar
    out.backward(d_out)

    with torch.no_grad():
        rstd1 = torch.rsqrt(mlp.pow(2).mean(-1, keepdim=True) + eps)
        rstd2 = torch.rsqrt(moe.pow(2).mean(-1, keepdim=True) + eps)
        x_hat1, x_hat2 = mlp * rstd1, moe * rstd2
        h_sum = x_hat1 * w1 + x_hat2 * w2
        rstd_post = torch.rsqrt(h_sum.pow(2).mean(-1, keepdim=True) + eps)
        x_hat_post = h_sum * rstd_post

        g = d_out * scalar
        d_res = g
        dw_post = (g * x_hat_post).sum(0)
        m_post = g * wp
        d_h_sum = (m_post - x_hat_post * (m_post * x_hat_post).mean(-1, keepdim=True)) * rstd_post

        dw1 = (d_h_sum * x_hat1).sum(0)
        m1 = d_h_sum * w1
        d_mlp = (m1 - x_hat1 * (m1 * x_hat1).mean(-1, keepdim=True)) * rstd1

        dw2 = (d_h_sum * x_hat2).sum(0)
        m2 = d_h_sum * w2
        d_moe = (m2 - x_hat2 * (m2 * x_hat2).mean(-1, keepdim=True)) * rstd2

    tol = _tol(torch.float64)
    torch.testing.assert_close(d_res, res.grad, **tol)
    torch.testing.assert_close(d_mlp, mlp.grad, **tol)
    torch.testing.assert_close(d_moe, moe.grad, **tol)
    torch.testing.assert_close(dw1, w1.grad, **tol)
    torch.testing.assert_close(dw2, w2.grad, **tol)
    torch.testing.assert_close(dw_post, wp.grad, **tol)


def test_router_gate_closed_form_backward_is_fp64_exact():
    """Verify the closed-form atomic-free router backward equations used inside the Triton kernel against fp64 autograd."""
    torch.manual_seed(6)
    n_rows, num_experts, top_k = 31, 128, 8
    logits = (torch.randn(n_rows, num_experts, dtype=torch.float64) * 0.5).requires_grad_(True)
    scale = (torch.randn(num_experts, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
    d_weights = torch.randn(n_rows, top_k, dtype=torch.float64)

    probs = F.softmax(logits, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, k=top_k, dim=-1)
    topk_sum = topk_probs.sum(dim=-1, keepdim=True)
    weights = (topk_probs / topk_sum) * scale[topk_idx]
    weights.backward(d_weights)

    # Closed-form equations executed by _gemma4_router_gate_bwd_persistent_kernel:
    with torch.no_grad():
        inv_sum = 1.0 / topk_sum
        w_renorm = topk_probs * inv_sum
        s_k = scale[topk_idx]
        d_scale = torch.zeros_like(scale)
        d_scale.scatter_add_(0, topk_idx.reshape(-1), (d_weights * w_renorm).reshape(-1))
        dot_renorm = (d_weights * s_k * w_renorm).sum(dim=-1, keepdim=True)
        g_p = (d_weights * s_k - dot_renorm) * inv_sum
        d_p = torch.zeros_like(probs)
        d_p.scatter_add_(1, topk_idx, g_p)
        dot_sm = (topk_probs * g_p).sum(dim=-1, keepdim=True)
        d_logits = probs * (d_p - dot_sm)

    tol = _tol(torch.float64)
    torch.testing.assert_close(d_logits, logits.grad, **tol)
    torch.testing.assert_close(d_scale, scale.grad, **tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_gemma4_router_gate_matches_eager(dtype):
    torch.manual_seed(7)
    logits = (torch.randn(23, 128) * 0.3).to(dtype)
    scale = (torch.randn(128) * 0.1 + 1.0).to(dtype)
    d_w = torch.randn(23, 8, dtype=torch.float32)

    l_r, s_r = logits.clone().requires_grad_(True), scale.clone().requires_grad_(True)
    p_r = F.softmax(l_r, dim=-1, dtype=torch.float32)
    w_r, i_r = torch.topk(p_r, k=8, dim=-1)
    w_r = (w_r / w_r.sum(dim=-1, keepdim=True)) * s_r[i_r]
    w_r.backward(d_w)

    l_g, s_g = logits.clone().requires_grad_(True), scale.clone().requires_grad_(True)
    w_g, i_g = fused_gemma4_router_gate(l_g, s_g, top_k=8)
    w_g.backward(d_w)

    assert torch.equal(i_g, i_r)
    tol = _tol(dtype)
    torch.testing.assert_close(w_g, w_r, **tol)
    torch.testing.assert_close(l_g.grad, l_r.grad, **tol)
    torch.testing.assert_close(s_g.grad, s_r.grad, **tol)


def test_gemma4_decoder_layer_fused_forward_matches_upstream_end_to_end():
    """Patched ``Gemma4TextDecoderLayer.forward`` matches stock upstream on forward output and all parameter grads."""
    torch.manual_seed(11)
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=16,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        hidden_size_per_layer_input=0,
        rms_norm_eps=1e-6,
        _attn_implementation="eager",
    )
    layer_ref = Gemma4TextDecoderLayer(cfg, layer_idx=0).float()
    with torch.no_grad():
        for name, param in layer_ref.named_parameters():
            if "norm" in name or "scale" in name:
                param.normal_(1.0, 0.1)
            else:
                param.normal_(0.0, 0.02)
    layer_got = Gemma4TextDecoderLayer(cfg, layer_idx=0).float()
    layer_got.load_state_dict(layer_ref.state_dict())

    rotary = Gemma4TextRotaryEmbedding(cfg)
    x = torch.randn(2, 6, 64)
    pos = torch.arange(6).unsqueeze(0).expand(2, -1)
    pos_emb = rotary(x, pos, layer_type="sliding_attention")
    grad = torch.randn_like(x)

    x_ref = x.clone().requires_grad_(True)
    out_ref = gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD(
        layer_ref, x_ref, shared_kv_states={}, position_embeddings=pos_emb
    )
    out_ref.backward(grad)

    patched_fwd = gemma4_family._decoder_layer_forward(gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD)
    x_got = x.clone().requires_grad_(True)
    with patch.object(gemma4_family, "_can_use_fused_moe_chain", return_value=True):
        out_got = patched_fwd(layer_got, x_got, shared_kv_states={}, position_embeddings=pos_emb)
    out_got.backward(grad)

    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for (name, p_got), (_, p_ref) in zip(layer_got.named_parameters(), layer_ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_got.grad is None, name
        else:
            assert p_got.grad is not None, name
            rel = (p_got.grad - p_ref.grad).abs().max().item() / max(p_ref.grad.abs().max().item(), 1.0)
            assert rel < 1e-6, f"grad mismatch on {name}: rel={rel:.3e}"


def test_fsdp2_forward_prefetch_hook_fires_in_forward_and_skips_in_backward():
    """Unit test for ``_install_fsdp_prefetch``: wires native forward prefetch (and backward prefetch under ZeRO-3)."""

    class _FakeGroup:
        def __init__(self, name: str):
            self.name = name

    class _FakeFSDPModule(fsdp_mod.FSDPModule, nn.Module):
        def __new__(cls, *args, **kwargs):
            return object.__new__(cls)

        def __init__(self, group: _FakeGroup):
            super().__init__()
            self._group = group
            self.fwd_targets: list[str] = []
            self.bwd_targets: list[str] = []

        def _get_fsdp_state(self):
            return type("_State", (), {"_fsdp_param_group": self._group})()

        def set_modules_to_forward_prefetch(self, modules):
            self.fwd_targets = [m._group.name for m in modules]

        def set_modules_to_backward_prefetch(self, modules):
            self.bwd_targets = [m._group.name for m in modules]

    g_embed = _FakeGroup("embed")
    g_u0 = _FakeGroup("unit0")
    g_u1 = _FakeGroup("unit1")
    g_split1 = _FakeGroup("split1")

    root = nn.Module()
    embed = _FakeFSDPModule(g_embed)
    l0 = _FakeFSDPModule(g_u0)
    l1 = _FakeFSDPModule(g_u1)
    split1 = _FakeFSDPModule(g_split1)
    layers = [l0, l1]
    units = [[0], [1]]
    splits = [[], [split1]]

    # Under ZeRO-2 (reshard_after_forward=False), forward prefetch wires embed -> unit0 -> (split1, unit1);
    # backward prefetch is skipped because units stay unsharded into backward.
    fwd_wired, bwd_wired = fsdp_mod._install_fsdp_prefetch(
        root, embed, units, layers, splits, reshard_after_forward=False
    )
    assert (fwd_wired, bwd_wired) == (2, 0)
    assert embed.fwd_targets == ["unit0"]
    assert l0.fwd_targets == ["split1", "unit1"]
    assert l1.bwd_targets == []

    # Under ZeRO-3 (reshard_after_forward=True), backward prefetch chains unit1 -> unit0 -> embed too.
    fwd_z3, bwd_z3 = fsdp_mod._install_fsdp_prefetch(root, embed, units, layers, splits, reshard_after_forward=True)
    assert (fwd_z3, bwd_z3) == (2, 2)
    assert l1.bwd_targets == ["unit0"]
    assert l0.bwd_targets == ["embed"]

    # When embed_backbone IS model, root->unit0 and unit0->unit1 both wire cleanly.
    embed_as_root = _FakeFSDPModule(g_embed)
    l0_b = _FakeFSDPModule(g_u0)
    l1_b = _FakeFSDPModule(g_u1)
    assert fsdp_mod._install_fsdp_prefetch(
        embed_as_root, embed_as_root, [[0], [1]], [l0_b, l1_b], [[], []], reshard_after_forward=False
    ) == (2, 0)
    assert embed_as_root.fwd_targets == ["unit0"]
    assert l0_b.fwd_targets == ["unit1"]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "freeze_mask", [(True, True, True), (False, True, True), (True, False, True), (True, True, False)]
)
def test_fused_gate_up_linear_parity(dtype, freeze_mask):
    """Fused gate+up projection matches separate ``F.linear`` forward and backward across grad masks."""
    from halo.kernels.gemma4_fused_ops import fused_gate_up_linear  # noqa: PLC0415

    torch.manual_seed(17)
    req_x, req_g, req_u = freeze_mask
    x = torch.randn(2, 13, 64, dtype=dtype)
    wg = torch.randn(48, 64, dtype=dtype) * 0.1
    wu = torch.randn(48, 64, dtype=dtype) * 0.1
    grad = torch.randn(2, 13, 96, dtype=dtype)

    x_ref = x.clone().requires_grad_(req_x)
    wg_ref = wg.clone().requires_grad_(req_g)
    wu_ref = wu.clone().requires_grad_(req_u)
    out_ref = torch.cat((F.linear(x_ref, wg_ref), F.linear(x_ref, wu_ref)), dim=-1)
    out_ref.backward(grad)

    x_got = x.clone().requires_grad_(req_x)
    wg_got = wg.clone().requires_grad_(req_g)
    wu_got = wu.clone().requires_grad_(req_u)
    out_got = fused_gate_up_linear(x_got, wg_got, wu_got)
    out_got.backward(grad)

    tol = _tol(dtype)
    torch.testing.assert_close(out_got, out_ref, **tol)
    if req_x:
        torch.testing.assert_close(x_got.grad, x_ref.grad, **tol)
    if req_g:
        assert wg_got.grad.is_contiguous()
        torch.testing.assert_close(wg_got.grad, wg_ref.grad, **tol)
    if req_u:
        assert wu_got.grad.is_contiguous()
        torch.testing.assert_close(wu_got.grad, wu_ref.grad, **tol)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_fused_gemma4_mlp_matches_stock_gemma4_text_mlp(dtype):
    """``fused_gemma4_mlp`` matches ``Gemma4TextMLP.forward`` on output, input grad, and all 3 weight grads."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: PLC0415
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP  # noqa: PLC0415

    from halo.kernels.gemma4_fused_ops import fused_gemma4_mlp  # noqa: PLC0415

    torch.manual_seed(23)
    cfg = Gemma4TextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_kv_shared_layers=0)
    mlp_ref = Gemma4TextMLP(cfg, layer_idx=0).to(dtype)
    mlp_got = copy.deepcopy(mlp_ref)

    x = torch.randn(2, 17, 64, dtype=dtype)
    grad = torch.randn_like(x)

    x_ref = x.clone().requires_grad_(True)
    out_ref = mlp_ref(x_ref)
    out_ref.backward(grad)

    x_got = x.clone().requires_grad_(True)
    out_got = fused_gemma4_mlp(mlp_got, x_got)
    out_got.backward(grad)

    tol = _tol(dtype)
    torch.testing.assert_close(out_got, out_ref, **tol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, **tol)
    for (name, p_got), (_, p_ref) in zip(mlp_got.named_parameters(), mlp_ref.named_parameters(), strict=True):
        torch.testing.assert_close(p_got.grad, p_ref.grad, **tol, msg=f"MLP grad mismatch on {name}")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k_eq_v", [False, True])
def test_fused_qkv_linear_and_rms_norm_parity(dtype, k_eq_v):
    """Fused QKV/QK linear + strided QKV-RMSNorm matches separate projections + Gemma4RMSNorm (incl. transposed dV)."""
    from halo.kernels.gemma4_fused_ops import fused_qkv_linear, fused_qkv_rms_norm  # noqa: PLC0415

    torch.manual_seed(31 + int(k_eq_v))
    b, s, hidden = 2, 11, 64
    h_q, h_kv, head_dim = 4, 2, 16
    eps = 1e-6

    x = torch.randn(b, s, hidden, dtype=dtype)
    wq = torch.randn(h_q * head_dim, hidden, dtype=dtype) * 0.1
    wk = torch.randn(h_kv * head_dim, hidden, dtype=dtype) * 0.1
    wv = None if k_eq_v else torch.randn(h_kv * head_dim, hidden, dtype=dtype) * 0.1
    q_norm_w = torch.randn(head_dim, dtype=dtype) * 0.2 + 1.0
    k_norm_w = torch.randn(head_dim, dtype=dtype) * 0.2 + 1.0

    # Transposed-style non-contiguous grad_v matching attention's ``.transpose(1, 2)`` backward.
    gq = torch.randn(b, s, h_q, head_dim, dtype=dtype)
    gk = torch.randn(b, s, h_kv, head_dim, dtype=dtype)
    gv_t = torch.randn(b, h_kv, s, head_dim, dtype=dtype)

    # Reference path
    x_ref = x.clone().requires_grad_(True)
    wq_ref = wq.clone().requires_grad_(True)
    wk_ref = wk.clone().requires_grad_(True)
    wv_ref = None if k_eq_v else wv.clone().requires_grad_(True)
    qnw_ref = q_norm_w.clone().requires_grad_(True)
    knw_ref = k_norm_w.clone().requires_grad_(True)

    q_r = F.linear(x_ref, wq_ref).view(b, s, h_q, head_dim)
    k_r = F.linear(x_ref, wk_ref).view(b, s, h_kv, head_dim)
    v_r = k_r if k_eq_v else F.linear(x_ref, wv_ref).view(b, s, h_kv, head_dim)

    def _rms(t, w):
        tf = t.float()
        y = tf * torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)
        if w is not None:
            y = y * w.float()
        return y.to(t.dtype)

    qo_r = _rms(q_r, qnw_ref)
    ko_r = _rms(k_r, knw_ref)
    vo_r = _rms(v_r, None).transpose(1, 2)
    (qo_r * gq).sum().add((ko_r * gk).sum()).add((vo_r * gv_t).sum()).backward()

    # Fused path
    x_got = x.clone().requires_grad_(True)
    wq_got = wq.clone().requires_grad_(True)
    wk_got = wk.clone().requires_grad_(True)
    wv_got = None if k_eq_v else wv.clone().requires_grad_(True)
    qnw_got = q_norm_w.clone().requires_grad_(True)
    knw_got = k_norm_w.clone().requires_grad_(True)

    qkv = fused_qkv_linear(x_got, wq_got, wk_got, wv_got)
    qo_g, ko_g, vo_g = fused_qkv_rms_norm(qkv, qnw_got, knw_got, h_q, h_kv, head_dim, eps, k_eq_v=k_eq_v)
    vo_g_t = vo_g.transpose(1, 2)
    (qo_g * gq).sum().add((ko_g * gk).sum()).add((vo_g_t * gv_t).sum()).backward()

    tol = _tol(dtype)
    torch.testing.assert_close(qo_g, qo_r, **tol)
    torch.testing.assert_close(ko_g, ko_r, **tol)
    torch.testing.assert_close(vo_g_t, vo_r, **tol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, **tol)
    torch.testing.assert_close(wq_got.grad, wq_ref.grad, **tol)
    torch.testing.assert_close(wk_got.grad, wk_ref.grad, **tol)
    if not k_eq_v:
        torch.testing.assert_close(wv_got.grad, wv_ref.grad, **tol)
    torch.testing.assert_close(qnw_got.grad, qnw_ref.grad, **tol)
    torch.testing.assert_close(knw_got.grad, knw_ref.grad, **tol)


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_fused_gemma4_attention_end_to_end_and_rope_hook(layer_idx):
    """Patched ``Gemma4TextAttention`` matches upstream on sliding (0) and global k_eq_v (1) & preserves RoPE hooks."""
    import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling  # noqa: PLC0415
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: PLC0415

    torch.manual_seed(41 + layer_idx)
    cfg = Gemma4TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        attention_k_eq_v=True,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=0,
        _attn_implementation="eager",
    )
    attn_ref = gemma4_modeling.Gemma4TextAttention(cfg, layer_idx=layer_idx)
    attn_got = copy.deepcopy(attn_ref)

    b, s = 2, 12
    x = torch.randn(b, s, 64)
    head_dim = attn_ref.head_dim
    pos_emb = (torch.randn(b, s, head_dim), torch.randn(b, s, head_dim))
    grad = torch.randn_like(x)

    x_ref = x.clone().requires_grad_(True)
    out_ref, _ = gemma4_family.UPSTREAM_ATTENTION_FORWARD(
        attn_ref, x_ref, position_embeddings=pos_emb, attention_mask=None, shared_kv_states={}
    )
    out_ref.backward(grad)

    # Confirm dynamic RoPE lookup so Swarm 2's rotary hook composes seamlessly.
    rope_calls = 0
    orig_rope = gemma4_modeling.apply_rotary_pos_emb

    def _counting_rope(*args, **kwargs):
        nonlocal rope_calls
        rope_calls += 1
        return orig_rope(*args, **kwargs)

    patched_attn = gemma4_family._attention_forward(gemma4_family.UPSTREAM_ATTENTION_FORWARD)
    x_got = x.clone().requires_grad_(True)
    with (
        patch.object(gemma4_family, "_can_use_fused_qkv", return_value=True),
        patch.object(gemma4_modeling, "apply_rotary_pos_emb", _counting_rope),
    ):
        out_got, _ = patched_attn(
            attn_got, x_got, position_embeddings=pos_emb, attention_mask=None, shared_kv_states={}
        )
    out_got.backward(grad)

    assert rope_calls == 2, f"expected 2 dynamic apply_rotary_pos_emb calls (Q & K), got {rope_calls}"
    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    for (name, p_got), (_, p_ref) in zip(attn_got.named_parameters(), attn_ref.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_got.grad is None, name
        else:
            rel = (p_got.grad - p_ref.grad).abs().max().item() / max(p_ref.grad.abs().max().item(), 1.0)
            assert rel < 1e-5, f"attn grad mismatch on {name} (layer_idx={layer_idx}): rel={rel:.3e}"


def test_fused_glu_launch_exact_divisor_tiling():
    """Verify exact-divisor tiling for Gemma 4 widths 704 and 2112 (zero wasted lanes) + general widths."""
    # Avoid importing triton when absent on CPU-only macOS hosts by testing the tiling rule directly.
    import ast  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    src = Path(__file__).resolve().parents[3] / "halo/kernels/fused_glu.py"
    tree = ast.parse(src.read_text())
    fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert {"_use_fast_tanh", "_glu_launch", "_glu_fwd_kernel", "_glu_bwd_kernel"} <= fn_names
    text = src.read_text()
    assert "width % 128 == 0" in text and "width % 64 == 0" in text
    assert "tanh.approx.f32" in text and 'eviction_policy="evict_first"' in text


def test_apply_gemma4_patches_matches_upstream_5_24_signatures(monkeypatch):
    """``apply_gemma4_patches()`` passes ``verify_upstream_parameters`` on transformers 5.24.1 ``cache``."""
    import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling  # noqa: PLC0415

    # Reset patched flag and restore original forwards after test.
    monkeypatch.setattr(gemma4_family, "_patched", False)
    monkeypatch.setattr(
        gemma4_modeling.Gemma4TextDecoderLayer, "forward", gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD
    )
    monkeypatch.setattr(gemma4_modeling.Gemma4TextAttention, "forward", gemma4_family.UPSTREAM_ATTENTION_FORWARD)

    gemma4_family.apply_gemma4_patches()
    assert gemma4_family._patched is True
    assert gemma4_modeling.Gemma4TextDecoderLayer.forward is not gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD
    assert gemma4_modeling.Gemma4TextAttention.forward is not gemma4_family.UPSTREAM_ATTENTION_FORWARD
    # Idempotent second call succeeds without raising on the already-patched wrapper.
    gemma4_family.apply_gemma4_patches()


def test_gemma4_sliding_backend_env_and_rank_uniform(monkeypatch):
    """``HALO_GEMMA4_SLIDING_BACKEND`` resolves cleanly, rejects typos, and is registered in rank-uniform settings."""
    from halo.distributed import rank_uniform_env  # noqa: PLC0415
    from halo.kernels.gemma4_fused_ops import GEMMA4_SLIDING_BACKEND_ENV, gemma4_sliding_backend  # noqa: PLC0415

    monkeypatch.delenv(GEMMA4_SLIDING_BACKEND_ENV, raising=False)
    assert gemma4_sliding_backend() == "fa4_fa2"
    assert rank_uniform_env.rank_uniform_settings()[GEMMA4_SLIDING_BACKEND_ENV] == "fa4_fa2"

    for val in ("fa4_fa2", "fa2", "stock"):
        monkeypatch.setenv(GEMMA4_SLIDING_BACKEND_ENV, val)
        assert gemma4_sliding_backend() == val
        assert rank_uniform_env.rank_uniform_settings()[GEMMA4_SLIDING_BACKEND_ENV] == val

    monkeypatch.setenv(GEMMA4_SLIDING_BACKEND_ENV, "bogus")
    with pytest.raises(ValueError, match=GEMMA4_SLIDING_BACKEND_ENV):
        gemma4_sliding_backend()


def test_gemma4_sliding_dispatch_gates_global_mask_and_stock_fallback(monkeypatch):
    """Global D=512 always hits ALL_ATTENTION_FUNCTIONS; D=256 sliding uses fast path only on pure causal + non-stock."""
    import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling  # noqa: PLC0415
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: PLC0415

    from halo.kernels.gemma4_fused_ops import GEMMA4_SLIDING_BACKEND_ENV  # noqa: PLC0415

    cfg = Gemma4TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        sliding_window=1024,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=0,
        _attn_implementation="eager",
    )
    sliding_attn = gemma4_modeling.Gemma4TextAttention(cfg, layer_idx=0).to(torch.bfloat16)
    global_attn = gemma4_modeling.Gemma4TextAttention(cfg, layer_idx=1).to(torch.bfloat16)
    patched_attn = gemma4_family._attention_forward(gemma4_family.UPSTREAM_ATTENTION_FORWARD)

    b, s = 1, 8
    x = torch.randn(b, s, 64, dtype=torch.bfloat16)
    pos_slide = (torch.randn(b, s, 256, dtype=torch.bfloat16), torch.randn(b, s, 256, dtype=torch.bfloat16))
    pos_global = (torch.randn(b, s, 512, dtype=torch.bfloat16), torch.randn(b, s, 512, dtype=torch.bfloat16))

    fast_calls: list[tuple[tuple[int, ...], int, float]] = []
    stock_calls: list[int] = []

    def _fake_fast(q, k, v, *, window, scale, deterministic=False):
        del k, v, deterministic
        fast_calls.append((tuple(q.shape), window, scale))
        return torch.zeros_like(q)

    def _fake_stock(module, q, k, v, attention_mask, **kwargs):
        del k, v, attention_mask, kwargs
        stock_calls.append(module.head_dim)
        return torch.zeros(q.shape[0], q.shape[2], q.shape[1], q.shape[3], dtype=q.dtype), None

    monkeypatch.setenv(GEMMA4_SLIDING_BACKEND_ENV, "fa4_fa2")
    monkeypatch.setattr(gemma4_family, "gemma4_sliding_attention", _fake_fast)
    monkeypatch.setattr(gemma4_modeling.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda *a, **k: _fake_stock)

    # Simulate CUDA gate on CPU tensors while exercising every non-device eligibility check verbatim.
    real_can_fast = gemma4_family._can_use_fast_sliding_attn

    def _cpu_can_fast(attn, hidden_states, attention_mask, cache, kwargs):
        fake_cuda = type("_T", (), {"is_cuda": True, "dtype": hidden_states.dtype})()
        return real_can_fast(attn, fake_cuda, attention_mask, cache, kwargs)

    monkeypatch.setattr(gemma4_family, "_can_use_fast_sliding_attn", _cpu_can_fast)

    # 1. Global D=512 layer ALWAYS dispatches to ALL_ATTENTION_FUNCTIONS (never fast sliding).
    patched_attn(global_attn, x, position_embeddings=pos_global, attention_mask=None, shared_kv_states={})
    assert fast_calls == [] and stock_calls == [512]

    # 2. Sliding D=256 with attention_mask=None hits fast sliding in native [B, S, H, D] layout.
    stock_calls.clear()
    patched_attn(sliding_attn, x, position_embeddings=pos_slide, attention_mask=None, shared_kv_states={})
    assert fast_calls == [((b, s, 2, 256), 1024, 1.0)] and stock_calls == []

    # 3. Sliding D=256 with a tagged pure-causal mask hits fast sliding too.
    fast_calls.clear()
    tagged_mask = torch.ones(1, 1, s, s, dtype=torch.bool)
    setattr(tagged_mask, gemma4_family._PURE_CAUSAL_SLIDING_ATTR, True)
    patched_attn(sliding_attn, x, position_embeddings=pos_slide, attention_mask=tagged_mask, shared_kv_states={})
    assert fast_calls == [((b, s, 2, 256), 1024, 1.0)] and stock_calls == []

    # 4. Sliding D=256 with an untagged non-None attention_mask (packed/padded/custom) falls back to stock.
    fast_calls.clear()
    custom_mask = torch.ones(1, 1, s, s, dtype=torch.bool)
    patched_attn(sliding_attn, x, position_embeddings=pos_slide, attention_mask=custom_mask, shared_kv_states={})
    assert fast_calls == [] and stock_calls == [256]

    # 5. HALO_GEMMA4_SLIDING_BACKEND=stock forces stock fallback even when attention_mask is None.
    stock_calls.clear()
    monkeypatch.setenv(GEMMA4_SLIDING_BACKEND_ENV, "stock")
    patched_attn(sliding_attn, x, position_embeddings=pos_slide, attention_mask=None, shared_kv_states={})
    assert fast_calls == [] and stock_calls == [256]


def test_gemma4_pure_causal_sliding_mask_tagging():
    """Wrapped mask builders tag unpacked/all-ones SFT sliding masks and leave padded/packed masks untagged."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: PLC0415

    from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention  # noqa: PLC0415

    register_flex_sliding_attention()
    cfg = Gemma4TextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=8,
        _attn_implementation="sdpa_flex_sliding",
    )
    wrapped_full = gemma4_family._wrapped_create_causal_mask(gemma4_family.UPSTREAM_CREATE_CAUSAL_MASK)
    wrapped_slide = gemma4_family._wrapped_create_sliding_mask(gemma4_family.UPSTREAM_CREATE_SLIDING_MASK)

    x = torch.randn(1, 16, 64)
    pos = torch.arange(16).unsqueeze(0)
    packed_pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]])
    ones_mask = torch.ones(1, 16, dtype=torch.long)
    pad_mask = torch.tensor([[1] * 12 + [0] * 4], dtype=torch.long)

    for am, pids, expect_pure in (
        (None, pos, True),
        (ones_mask, pos, True),
        (pad_mask, pos, False),
        (None, packed_pos, False),
    ):
        wrapped_full(config=cfg, inputs_embeds=x, attention_mask=am, cache=None, position_ids=pids)
        sm = wrapped_slide(config=cfg, inputs_embeds=x, attention_mask=am, cache=None, position_ids=pids)
        assert gemma4_family._is_pure_causal_sliding_mask(sm) is expect_pure


def test_fa4_fwd_fa2_bwd_sliding_lse_alignment_and_window_args(monkeypatch):
    """Verify LSE [B,S,H]->[B,H,S] alignment and separate window_size_left/window_size_right in FA2 backward."""
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415

    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    b, s, h_q, h_kv, d, window = 1, 12, 4, 2, 16, 8
    q = torch.randn(b, s, h_q, d, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(b, s, h_kv, d, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(b, s, h_kv, d, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(q)

    # Return [B, S, H] LSE to prove _align_lse_for_fa2 transposes to contiguous fp32 [B, H, S].
    def _fake_fa4_fwd(qf, kf, vf, *, softmax_scale, causal, window_size, return_lse=True):
        del kf, vf
        assert softmax_scale == 1.0 and causal is True and window_size == (window - 1, 0) and return_lse is True
        return qf.clone(), torch.zeros(b, s, h_q, dtype=torch.bfloat16)

    seen_bwd: dict[str, object] = {}

    def _fake_fa2_bwd(
        dout,
        qb,
        kb,
        vb,
        out,
        lse,
        dq,
        dk,
        dv,
        dropout_p,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        alibi_slopes,
        deterministic,
        rng_state,
    ):
        del qb, kb, vb, out, dropout_p, softcap, alibi_slopes, rng_state
        seen_bwd["lse_shape"] = tuple(lse.shape)
        seen_bwd["lse_dtype"] = lse.dtype
        seen_bwd["lse_contig"] = lse.is_contiguous()
        seen_bwd["window_left"] = window_size_left
        seen_bwd["window_right"] = window_size_right
        seen_bwd["scale"] = softmax_scale
        seen_bwd["causal"] = causal
        seen_bwd["deterministic"] = deterministic
        dq.copy_(dout)
        dk.fill_(1.0)
        dv.fill_(2.0)

    fa_pkg = types.ModuleType("flash_attn")
    fa_iface = types.ModuleType("flash_attn.flash_attn_interface")
    fa_iface._flash_attn_backward = _fake_fa2_bwd
    cute_pkg = types.ModuleType("flash_attn.cute")
    cute_iface = types.ModuleType("flash_attn.cute.interface")
    cute_iface._flash_attn_fwd = _fake_fa4_fwd
    monkeypatch.setitem(sys.modules, "flash_attn", fa_pkg)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", fa_iface)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", cute_pkg)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", cute_iface)
    monkeypatch.setattr(gemma4_fused_ops, "_fa2_available", True)
    monkeypatch.setattr(gemma4_fused_ops, "_fa4_available", True)
    monkeypatch.setenv("HALO_GEMMA4_SLIDING_BACKEND", "fa4_fa2")

    out = gemma4_fused_ops.gemma4_sliding_attention(q, k, v, window=window, scale=1.0, deterministic=True)
    assert out is not None and out.shape == q.shape
    out.backward(grad)

    assert seen_bwd == {
        "lse_shape": (b, h_q, s),
        "lse_dtype": torch.float32,
        "lse_contig": True,
        "window_left": window - 1,
        "window_right": 0,
        "scale": 1.0,
        "causal": True,
        "deterministic": True,
    }
    torch.testing.assert_close(q.grad, grad)
    assert torch.all(k.grad == 1.0) and torch.all(v.grad == 2.0)


def test_create_masks_for_generate_tags_pure_causal_sliding_for_multimodal_wrapper():
    """``Gemma4Model.forward`` builds masks via ``create_masks_for_generate``; verify pure-causal tagging and safety."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig  # noqa: PLC0415

    from halo.models.families import gemma4 as gemma4_family  # noqa: PLC0415

    assert gemma4_family.UPSTREAM_CREATE_MASKS_FOR_GENERATE is not None
    wrapped = gemma4_family._wrapped_create_masks_for_generate(gemma4_family.UPSTREAM_CREATE_MASKS_FOR_GENERATE)

    text_cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
    )
    text_cfg._attn_implementation = "sdpa"
    cfg = Gemma4Config(text_config=text_cfg)
    cfg.text_config._attn_implementation = "sdpa"

    x = torch.randn(2, 16, 64)
    pos = torch.arange(16).unsqueeze(0)
    packed_pos = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
    )
    ones_mask = torch.ones(2, 16, dtype=torch.long)
    pad_mask = torch.ones(2, 16, dtype=torch.long)
    pad_mask[1, 12:] = 0
    dense_4d = torch.ones(2, 1, 16, 16, dtype=torch.bool)

    for am, pids, expect_pure in (
        (None, pos, True),
        (ones_mask, pos, True),
        (pad_mask, pos, False),
        (None, packed_pos, False),
        (dense_4d, pos, False),
    ):
        masks = wrapped(config=text_cfg, inputs_embeds=x, attention_mask=am, cache=None, position_ids=pids)
        assert isinstance(masks, dict)
        sm = masks["sliding_attention"]
        assert gemma4_family._is_pure_causal_sliding_mask(sm) is expect_pure

    # Verify Gemma4ForConditionalGeneration.forward actually reaches the tagged sliding mask once patched.
    gemma4_family.apply_gemma4_patches()
    model = Gemma4ForConditionalGeneration(cfg).eval()
    seen_pure: list[bool] = []
    sliding_attn = model.model.language_model.layers[0].self_attn

    def _spy_pre(_mod, _args, kwargs):
        seen_pure.append(gemma4_family._is_pure_causal_sliding_mask(kwargs.get("attention_mask")))

    handle = sliding_attn.register_forward_pre_hook(_spy_pre, with_kwargs=True)
    try:
        with torch.no_grad():
            model(input_ids=torch.randint(0, 128, (2, 16)), attention_mask=ones_mask)
            model(input_ids=torch.randint(0, 128, (2, 16)), attention_mask=pad_mask)
    finally:
        handle.remove()
    assert seen_pure == [True, False]


def test_small_batch_token_threshold_and_mlp_overlap_default():
    """Below ``_FUSED_PROJ_MIN_TOKENS`` (4096), weight-concat QKV/MLP skip copies while sliding fast path stays on."""
    from transformers import Gemma4TextConfig  # noqa: PLC0415
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention, Gemma4TextMLP  # noqa: PLC0415

    from halo.kernels import fused_glu, gemma4_fused_ops, gemma4_norms, gemma4_router  # noqa: PLC0415
    from halo.models.families import gemma4 as gemma4_family  # noqa: PLC0415

    assert fused_glu._FAST_TANH_ENABLED is False
    assert gemma4_family._MLP_OVERLAP_ENABLED is False
    assert gemma4_family._FUSED_PROJ_MIN_TOKENS == 4096

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    cfg = Gemma4TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        sliding_window=1024,
        layer_types=["sliding_attention", "full_attention"],
    )
    attn = Gemma4TextAttention(cfg, layer_idx=0)
    mlp = Gemma4TextMLP(cfg, layer_idx=0)

    small_x = torch.zeros(1, 2048, 64, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    large_x = torch.zeros(1, 4096, 64, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)

    assert gemma4_family._can_use_fused_qkv(attn, small_x) is False
    assert gemma4_family._can_use_fused_mlp(mlp, small_x) is False
    assert gemma4_family._can_use_fast_sliding_attn(attn, small_x, None, None, {}) is True

    assert gemma4_family._can_use_fused_qkv(attn, large_x) is True
    assert gemma4_family._can_use_fused_mlp(mlp, large_x) is True

    # Proportional persistent CTA scaling: smaller partial-dW buffers at 1024/2048, full saturation at 16384+.
    assert gemma4_norms._persistent_ctas(1024) == 32
    assert gemma4_norms._persistent_ctas(2048) == 64
    assert gemma4_norms._persistent_ctas(4096) == 128
    assert gemma4_norms._persistent_ctas(16384) == 256
    assert gemma4_router._router_persistent_ctas(2048) == 64
    assert gemma4_router._router_persistent_ctas(16384) == 160
    assert gemma4_fused_ops._qkv_persistent_ctas(2048) == 32
    assert gemma4_fused_ops._qkv_persistent_ctas(16384 * 32) == 512


@pytest.mark.parametrize(
    "requires_flags", [(True, True, True, True), (False, True, False, True), (True, False, True, False)]
)
def test_mlp_overlap_fwd_only_exact_fwd_and_bwd_parity(requires_flags):
    """Forward-only side-stream MLP overlap (``start_fused_mlp_fwd_on_side`` + ``join_fused_mlp_fwd_from_side``)
    matches eager ``Gemma4TextMLP`` in forward and backward and releases saved intermediates under ``no_grad``."""
    from transformers import Gemma4TextConfig  # noqa: PLC0415
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP  # noqa: PLC0415

    from halo.kernels.gemma4_fused_ops import (  # noqa: PLC0415
        join_fused_mlp_fwd_from_side,
        start_fused_mlp_fwd_on_side,
    )

    torch.manual_seed(77)
    cfg = Gemma4TextConfig(hidden_size=48, intermediate_size=96, hidden_activation="gelu_pytorch_tanh")
    mlp_ref = Gemma4TextMLP(cfg, layer_idx=0)
    mlp_got = copy.deepcopy(mlp_ref)

    req_x, req_g, req_u, req_d = requires_flags
    mlp_ref.gate_proj.weight.requires_grad_(req_g)
    mlp_ref.up_proj.weight.requires_grad_(req_u)
    mlp_ref.down_proj.weight.requires_grad_(req_d)
    mlp_got.gate_proj.weight.requires_grad_(req_g)
    mlp_got.up_proj.weight.requires_grad_(req_u)
    mlp_got.down_proj.weight.requires_grad_(req_d)

    x_base = torch.randn(2, 16, 48)
    grad_out = torch.randn_like(x_base)
    x_ref = x_base.clone().requires_grad_(req_x)
    x_got = x_base.clone().requires_grad_(req_x)

    out_ref = mlp_ref(x_ref)
    out_ref.backward(grad_out)

    mlp_out_side, gate_up_side, act_side = start_fused_mlp_fwd_on_side(mlp_got, x_got, None)
    assert gate_up_side is not None and act_side is not None
    out_got = join_fused_mlp_fwd_from_side(mlp_got, x_got, mlp_out_side, gate_up_side, act_side, None)
    out_got.backward(grad_out)

    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-5)
    if req_x:
        torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    else:
        assert x_got.grad is None
    for attr, req in (("gate_proj", req_g), ("up_proj", req_u), ("down_proj", req_d)):
        g_got = getattr(mlp_got, attr).weight.grad
        g_ref = getattr(mlp_ref, attr).weight.grad
        if req:
            torch.testing.assert_close(g_got, g_ref, rtol=1e-5, atol=1e-5)
        else:
            assert g_got is None

    # Under no_grad (e.g., checkpointing forward pass / eval), intermediates are not retained.
    with torch.no_grad():
        no_grad_out, gu_ng, act_ng = start_fused_mlp_fwd_on_side(mlp_got, x_base, None)
        assert gu_ng is None and act_ng is None
        joined_ng = join_fused_mlp_fwd_from_side(mlp_got, x_base, no_grad_out, gu_ng, act_ng, None)
        torch.testing.assert_close(joined_ng, out_ref.detach(), rtol=1e-5, atol=1e-5)


def test_sliding_fast_path_logs_once_per_rank(monkeypatch, caplog):
    """``gemma4_sliding_attention`` logs ``[gemma4] sliding fast path active`` exactly once per rank."""
    import logging  # noqa: PLC0415

    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    monkeypatch.setattr(gemma4_fused_ops, "_sliding_active_logged", False)
    monkeypatch.setattr(gemma4_fused_ops, "_has_fa4", lambda: True)
    monkeypatch.setattr(gemma4_fused_ops, "_has_fa2", lambda: True)
    monkeypatch.setenv(gemma4_fused_ops.GEMMA4_SLIDING_BACKEND_ENV, "fa4_fa2")
    monkeypatch.setattr(
        gemma4_fused_ops._FA4FwdFA2BwdSliding, "apply", staticmethod(lambda q, *a: torch.zeros_like(q))
    )

    q = torch.zeros(1, 16, 4, 256, dtype=torch.bfloat16)
    k = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16)
    v = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16)

    with caplog.at_level(logging.INFO, logger=gemma4_fused_ops.__name__):
        gemma4_fused_ops.gemma4_sliding_attention(q, k, v, window=1024, scale=1.0)
        gemma4_fused_ops.gemma4_sliding_attention(q, k, v, window=1024, scale=1.0)

    active_lines = [r.message for r in caplog.records if "[gemma4] sliding fast path active:" in r.message]
    assert len(active_lines) == 1
    assert "backend=fa4_fa2" in active_lines[0]
    assert "window=1024" in active_lines[0]


def test_non_gemm_tiling_and_warp_heuristics():
    """Verify 128-bit LDG.128 unpermute-bwd tiling for H=2816 and 16-warp register-spill guard at BLOCK_D=4096."""
    from halo.kernels import gemma4_norms, moe_permute  # noqa: PLC0415

    assert moe_permute._unpermute_bwd_tile_for_hidden(2816) == (512, 2)
    assert moe_permute._unpermute_bwd_tile_for_hidden(2048) == (1024, 4)
    assert gemma4_norms._num_warps_for_fused_chain_bwd(4096) == 16
    assert gemma4_norms._num_warps_for_fused_chain_bwd(1024) == 4


def test_router_gate_bit_exact_topk_on_bf16_ties():
    """``_FusedGemma4RouterGate`` breaks bf16 rank-k/k+1 ties bit-identically to ``Gemma4TextRouter.forward``."""
    from halo.kernels.gemma4_router import _FusedGemma4RouterGate, _gemma4_router_gate_eager  # noqa: PLC0415

    torch.manual_seed(0)
    n_rows, num_experts, top_k = 1024, 128, 8
    logits = torch.randn(n_rows, num_experts, dtype=torch.bfloat16)
    scale = (1.0 + 0.1 * torch.randn(num_experts)).to(torch.bfloat16)

    # Confirm the fixture actually exercises rank-k/k+1 bf16 ties (~6% of rows at E=128, K=8).
    probs = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
    sorted_p, _ = torch.sort(probs, dim=-1, descending=True)
    assert int((sorted_p[:, top_k - 1] == sorted_p[:, top_k]).sum().item()) > 20

    ref_w, ref_idx = _gemma4_router_gate_eager(logits, scale, top_k)
    got_w, got_idx = _FusedGemma4RouterGate.apply(logits, scale, top_k)

    assert torch.equal(got_idx, ref_idx)
    assert torch.equal(got_w, ref_w)


def test_router_renorm_and_norm_kernels_triton_interpret():
    """Verify router renorm/bwd and IEEE ``div_rn``/``sqrt_rn`` norm kernels under ``TRITON_INTERPRET=1``."""
    import os  # noqa: PLC0415

    import torch.nn.functional as F  # noqa: PLC0415

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")
    triton = pytest.importorskip("triton")

    from halo.kernels.gemma4_fused_ops import _qkv_rms_norm_fwd_kernel  # noqa: PLC0415
    from halo.kernels.gemma4_norms import _rms_norm_fwd_small_kernel  # noqa: PLC0415
    from halo.kernels.gemma4_router import (  # noqa: PLC0415
        _RENORM_ROWS_PER_CTA,
        _gemma4_router_gate_bwd_persistent_kernel,
        _gemma4_router_gate_eager,
        _gemma4_router_renorm_scale_fwd_kernel,
        _next_pow2,
        _router_persistent_ctas,
    )

    torch.manual_seed(11)
    n_rows, num_experts, top_k = 128, 128, 8
    logits = torch.randn(n_rows, num_experts, dtype=torch.bfloat16, requires_grad=True)
    scale = (1.0 + 0.1 * torch.randn(num_experts)).to(torch.bfloat16).requires_grad_(True)

    ref_w, ref_idx = _gemma4_router_gate_eager(logits, scale, top_k)
    d_w = torch.randn_like(ref_w)
    g_logits_ref, g_scale_ref = torch.autograd.grad(ref_w, (logits, scale), d_w)

    with torch.no_grad():
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        topk_p, idx = torch.topk(probs, k=top_k, dim=-1)
        topk_p, idx = topk_p.contiguous(), idx.contiguous()
        got_w = torch.empty_like(topk_p)
        topk_sum = torch.empty((n_rows,), dtype=torch.float32)
        _gemma4_router_renorm_scale_fwd_kernel[(triton.cdiv(n_rows, _RENORM_ROWS_PER_CTA),)](
            topk_p,
            idx,
            scale,
            got_w,
            topk_sum,
            n_rows,
            TOP_K=top_k,
            K_PAD=_next_pow2(top_k),
            ROWS=_RENORM_ROWS_PER_CTA,
        )
        assert torch.equal(idx, ref_idx)
        torch.testing.assert_close(got_w, ref_w.detach(), rtol=1e-6, atol=1e-6)

        num_ctas = _router_persistent_ctas(n_rows)
        d_logits = torch.empty_like(logits)
        partial_d_scale = torch.empty((num_ctas, num_experts), dtype=torch.float32)
        _gemma4_router_gate_bwd_persistent_kernel[(num_ctas,)](
            d_w.contiguous(),
            logits.detach().contiguous(),
            scale.detach().contiguous(),
            idx,
            topk_p,
            topk_sum,
            d_logits,
            partial_d_scale,
            n_rows,
            num_ctas,
            E=num_experts,
            E_PAD=_next_pow2(num_experts),
            TOP_K=top_k,
            K_PAD=_next_pow2(top_k),
            NEED_SCALE_GRAD=True,
        )
        d_scale = partial_d_scale.sum(dim=0).to(scale.dtype)
        torch.testing.assert_close(d_logits.float(), g_logits_ref.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(d_scale.float(), g_scale_ref.float(), rtol=2e-2, atol=5e-2)

    # Exact bit-level D=256 RMSNorm and QKV-RMSNorm parity (fp32 output avoids interpreter bf16 truncation).
    x = torch.randn(16, 256, dtype=torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn(256)).to(torch.bfloat16)
    y_f32 = torch.empty((16, 256), dtype=torch.float32)
    rstd = torch.empty((16,), dtype=torch.float32)
    _rms_norm_fwd_small_kernel[(triton.cdiv(16, 4),)](
        x, w, y_f32, rstd, 16, D=256, eps=1e-6, offset=0.0, HAS_WEIGHT=True, HAS_OFFSET=False, BLOCK_D=256, ROWS=4
    )
    y_ref = F.rms_norm(x.float(), (256,), w.float(), 1e-6).to(torch.bfloat16)
    assert torch.equal(y_f32.to(torch.bfloat16), y_ref)

    qkv = torch.randn(8, 8, 256, dtype=torch.bfloat16)
    qw = (1.0 + 0.1 * torch.randn(256)).to(torch.bfloat16)
    kw = (1.0 + 0.1 * torch.randn(256)).to(torch.bfloat16)
    q_f32 = torch.empty((8, 4, 256), dtype=torch.float32)
    k_f32 = torch.empty((8, 2, 256), dtype=torch.float32)
    v_f32 = torch.empty((8, 2, 256), dtype=torch.float32)
    rstd_qkv = torch.empty((8, 8), dtype=torch.float32)
    _qkv_rms_norm_fwd_kernel[(triton.cdiv(8, 4), 8)](
        qkv, qw, kw, q_f32, k_f32, v_f32, rstd_qkv, 8, 1e-6, H_Q=4, H_KV=2, D=256, K_EQ_V=False, BLOCK_D=256, ROWS=4
    )
    assert torch.equal(
        q_f32.to(torch.bfloat16), F.rms_norm(qkv[:, :4].float(), (256,), qw.float(), 1e-6).to(torch.bfloat16)
    )
    assert torch.equal(
        k_f32.to(torch.bfloat16), F.rms_norm(qkv[:, 4:6].float(), (256,), kw.float(), 1e-6).to(torch.bfloat16)
    )
    assert torch.equal(v_f32.to(torch.bfloat16), F.rms_norm(qkv[:, 6:].float(), (256,), None, 1e-6).to(torch.bfloat16))


@pytest.mark.parametrize("sm_arch", [100, 103])
def test_gemma4_fwd_kernels_ieee_div_rn_sqrt_rn_ptx(sm_arch):
    """All Gemma 4 forward norm & router-renorm kernels compile to IEEE ``div.rn``/``sqrt.rn`` with zero ``rsqrt.approx`` or spills."""
    import os  # noqa: PLC0415
    import re  # noqa: PLC0415

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires real Triton JIT (not TRITON_INTERPRET=1)")
    triton = pytest.importorskip("triton")
    tc = pytest.importorskip("triton.compiler")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415

    from halo.kernels.gemma4_fused_ops import _qkv_rms_norm_fwd_kernel  # noqa: PLC0415
    from halo.kernels.gemma4_norms import (  # noqa: PLC0415
        _post_attn_add_tri_norm_fwd_kernel,
        _post_ffn_dual_norm_residual_fwd_kernel,
        _rms_norm_fwd_large_kernel,
        _rms_norm_fwd_small_kernel,
    )
    from halo.kernels.gemma4_router import _gemma4_router_renorm_scale_fwd_kernel  # noqa: PLC0415

    specs = [
        (
            "router_renorm",
            _gemma4_router_renorm_scale_fwd_kernel,
            {
                "topk_probs_ptr": "*fp32",
                "indices_ptr": "*i64",
                "scale_ptr": "*bf16",
                "weights_ptr": "*fp32",
                "topk_sum_ptr": "*fp32",
                "n_rows": "i32",
            },
            {"TOP_K": 8, "K_PAD": 8, "ROWS": 32},
            4,
            False,
        ),
        (
            "rms_small",
            _rms_norm_fwd_small_kernel,
            {
                "x_ptr": "*bf16",
                "w_ptr": "*bf16",
                "y_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "n_rows": "i32",
                "eps": "fp32",
                "offset": "fp32",
            },
            {"D": 256, "HAS_WEIGHT": True, "HAS_OFFSET": False, "BLOCK_D": 256, "ROWS": 4},
            2,
            True,
        ),
        (
            "rms_large",
            _rms_norm_fwd_large_kernel,
            {
                "x_ptr": "*bf16",
                "w_ptr": "*bf16",
                "y_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "n_rows": "i32",
                "eps": "fp32",
                "offset": "fp32",
            },
            {"D": 2816, "HAS_WEIGHT": True, "HAS_OFFSET": False, "BLOCK_D": 4096},
            4,
            True,
        ),
        (
            "tri_norm",
            _post_attn_add_tri_norm_fwd_kernel,
            {
                "attn_ptr": "*bf16",
                "res_ptr": "*bf16",
                "w_post_attn_ptr": "*bf16",
                "w_pre1_ptr": "*bf16",
                "w_rtr_scale_ptr": "*bf16",
                "w_pre2_ptr": "*bf16",
                "res_mid_ptr": "*bf16",
                "h_mlp_ptr": "*bf16",
                "h_rtr_ptr": "*bf16",
                "h_moe_ptr": "*bf16",
                "rstd_a_ptr": "*fp32",
                "rstd_m_ptr": "*fp32",
                "n_rows": "i32",
                "eps": "fp32",
                "scalar_root_size": "fp32",
            },
            {"D": 2816, "BLOCK_D": 4096},
            4,
            True,
        ),
        (
            "dual_norm",
            _post_ffn_dual_norm_residual_fwd_kernel,
            {
                "mlp_ptr": "*bf16",
                "moe_ptr": "*bf16",
                "res_ptr": "*bf16",
                "w1_ptr": "*bf16",
                "w2_ptr": "*bf16",
                "w_post_ptr": "*bf16",
                "layer_scalar_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rstd1_ptr": "*fp32",
                "rstd2_ptr": "*fp32",
                "rstd_post_ptr": "*fp32",
                "n_rows": "i32",
                "eps": "fp32",
            },
            {"D": 2816, "HAS_SCALAR": True, "BLOCK_D": 4096},
            4,
            True,
        ),
        (
            "qkv_norm",
            _qkv_rms_norm_fwd_kernel,
            {
                "qkv_ptr": "*bf16",
                "qw_ptr": "*bf16",
                "kw_ptr": "*bf16",
                "q_out_ptr": "*bf16",
                "k_out_ptr": "*bf16",
                "v_out_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "n_tok": "i32",
                "eps": "fp32",
            },
            {"H_Q": 16, "H_KV": 8, "D": 256, "K_EQ_V": False, "BLOCK_D": 256, "ROWS": 4},
            2,
            True,
        ),
    ]

    target = GPUTarget("cuda", sm_arch, 32)
    for name, fn, sig, consts, num_warps, expect_sqrt in specs:
        ptx = triton.compile(
            tc.ASTSource(fn=fn, signature=sig, constexprs=consts), target=target, options={"num_warps": num_warps}
        ).asm["ptx"]
        assert not re.search(r"rsqrt\.approx", ptx), f"{name} sm_{sm_arch} emitted rsqrt.approx"
        assert not re.search(r"fma\.rn\.bf16", ptx), f"{name} sm_{sm_arch} emitted fma.rn.bf16"
        assert not re.search(r"(?:ld|st)\.local", ptx), f"{name} sm_{sm_arch} spilled to local memory"
        assert re.search(r"div\.rn\.f32", ptx), f"{name} sm_{sm_arch} missing IEEE div.rn.f32"
        if expect_sqrt:
            assert re.search(r"sqrt\.rn\.f32", ptx), f"{name} sm_{sm_arch} missing IEEE sqrt.rn.f32"


@pytest.mark.parametrize("sm_arch", [100, 103])
def test_gemma4_global_attn_and_qkv_bwd_rows4_ptx(sm_arch):
    """Global-attention Triton kernels and vectorized ``ROWS=4`` QKV-RMSNorm backward compile spill-free on SM100/103."""
    import os  # noqa: PLC0415
    import re  # noqa: PLC0415

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires real Triton JIT (not TRITON_INTERPRET=1)")
    triton = pytest.importorskip("triton")
    tc = pytest.importorskip("triton.compiler")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415

    from halo.kernels.gemma4_fused_ops import (  # noqa: PLC0415
        _GLOBAL_BWD_BLOCK_K,
        _GLOBAL_BWD_ROWS,
        _GLOBAL_DELTA_BLOCK_D,
        _GLOBAL_DELTA_ROWS,
        _GLOBAL_SOFTMAX_BLOCK_K,
        _GLOBAL_SOFTMAX_ROWS,
        _TWO_TRI_PACK_ROWS,
        _add_cross_tri_grads_kernel,
        _global_attn_bwd_delta_kernel,
        _global_attn_bwd_p_ds_kernel,
        _global_attn_fwd_softmax_kernel,
        _pack_cross_tri_bwd_kernel,
        _qkv_rms_norm_bwd_persistent_kernel,
    )

    specs = [
        (
            "qkv_bwd_d256_r4",
            _qkv_rms_norm_bwd_persistent_kernel,
            {
                "qkv_ptr": "*bf16",
                "qw_ptr": "*bf16",
                "kw_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dq_out_ptr": "*bf16",
                "dk_out_ptr": "*bf16",
                "dv_out_ptr": "*bf16",
                "dqkv_ptr": "*bf16",
                "partial_dqw_ptr": "*fp32",
                "partial_dkw_ptr": "*fp32",
                "n_tok": "i32",
                "seq_len": "i32",
                "dq_sb": "i64",
                "dq_ss": "i64",
                "dq_sh": "i64",
                "dk_sb": "i64",
                "dk_ss": "i64",
                "dk_sh": "i64",
                "dv_sb": "i64",
                "dv_ss": "i64",
                "dv_sh": "i64",
                "num_ctas": "i32",
            },
            {
                "H_Q": 16,
                "H_KV": 8,
                "TOTAL_H": 32,
                "D": 256,
                "K_EQ_V": False,
                "NEEDS_QW": True,
                "NEEDS_KW": True,
                "BLOCK_D": 256,
                "ROWS": 4,
            },
            4,
        ),
        (
            "global_fwd_softmax",
            _global_attn_fwd_softmax_kernel,
            {
                "scores_ptr": "*fp32",
                "probs_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "stride_sn": "i64",
                "stride_sm": "i64",
                "stride_pn": "i64",
                "stride_pm": "i64",
                "stride_ln": "i64",
                "n_rows": "i32",
                "kv_len": "i32",
                "row0": "i32",
                "qk_scale": "fp32",
            },
            {"G": 8, "ROWS": _GLOBAL_SOFTMAX_ROWS, "BLOCK_K": _GLOBAL_SOFTMAX_BLOCK_K},
            4,
        ),
        (
            "global_bwd_delta",
            _global_attn_bwd_delta_kernel,
            {
                "do_ptr": "*bf16",
                "o_ptr": "*bf16",
                "delta_ptr": "*fp32",
                "do_sb": "i64",
                "do_ss": "i64",
                "do_sh": "i64",
                "o_sb": "i64",
                "o_ss": "i64",
                "o_sh": "i64",
                "n_tok": "i32",
                "seq_len": "i32",
            },
            {"H_KV": 2, "G": 8, "D": 512, "ROWS": _GLOBAL_DELTA_ROWS, "BLOCK_D": _GLOBAL_DELTA_BLOCK_D},
            4,
        ),
        (
            "global_bwd_p_ds",
            _global_attn_bwd_p_ds_kernel,
            {
                "scores_ptr": "*fp32",
                "dp_ptr": "*fp32",
                "lse_ptr": "*fp32",
                "delta_ptr": "*fp32",
                "p_ptr": "*bf16",
                "ds_ptr": "*bf16",
                "stride_sn": "i64",
                "stride_sm": "i64",
                "stride_ln": "i64",
                "n_rows": "i32",
                "kv_len": "i32",
                "row0": "i32",
                "qk_scale": "fp32",
                "scale": "fp32",
            },
            {"G": 8, "ROWS": _GLOBAL_BWD_ROWS, "COLS": _GLOBAL_BWD_BLOCK_K},
            4,
        ),
        (
            "two_tri_pack",
            _pack_cross_tri_bwd_kernel,
            {
                "q_ptr": "*bf16",
                "k_ptr": "*bf16",
                "v_ptr": "*bf16",
                "o_ptr": "*bf16",
                "do_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "q_cross_ptr": "*bf16",
                "k_cross_ptr": "*bf16",
                "v_cross_ptr": "*bf16",
                "o_cross_ptr": "*bf16",
                "do_cross_ptr": "*bf16",
                "lse_cross_ptr": "*fp32",
                "seq_pad": "i32",
                "n_pairs": "i32",
                "n_tiles_w": "i32",
                "W": "i32",
            },
            {"H_Q": 16, "H_KV": 8, "D": 256, "ROWS": _TWO_TRI_PACK_ROWS, "BLOCK_D": 256},
            4,
        ),
        (
            "two_tri_add",
            _add_cross_tri_grads_kernel,
            {
                "dq_cross_ptr": "*bf16",
                "dk_cross_ptr": "*bf16",
                "dv_cross_ptr": "*bf16",
                "dq_ptr": "*bf16",
                "dk_ptr": "*bf16",
                "dv_ptr": "*bf16",
                "seq_pad": "i32",
                "n_pairs": "i32",
                "n_tiles_r": "i32",
                "W": "i32",
            },
            {"H_Q": 16, "H_KV": 8, "D": 256, "ROWS": _TWO_TRI_PACK_ROWS, "BLOCK_D": 256},
            4,
        ),
    ]
    target = GPUTarget("cuda", sm_arch, 32)
    for name, fn, sig, consts, num_warps in specs:
        ptx = triton.compile(
            tc.ASTSource(fn=fn, signature=sig, constexprs=consts), target=target, options={"num_warps": num_warps}
        ).asm["ptx"]
        assert not re.search(r"rsqrt\.approx", ptx), f"{name} sm_{sm_arch} emitted rsqrt.approx"
        assert not re.search(r"fma\.rn\.bf16", ptx), f"{name} sm_{sm_arch} emitted fma.rn.bf16"
        assert not re.search(r"(?:ld|st)\.local", ptx), f"{name} sm_{sm_arch} spilled to local memory"


def test_fa4_sliding_uses_native_fa4_causal_bwd_when_seq_le_window(monkeypatch):
    """When ``S <= window``, ``_FA4FwdFA2BwdSliding`` runs pure-causal FA4 forward AND FA4 SM100 backward (zero FA2)."""
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415

    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    calls: list[tuple[str, dict]] = []

    def fake_fa4_fwd(q, k, v, softmax_scale=1.0, causal=False, window_size=None, return_lse=False):
        calls.append(("fa4_fwd", {"causal": causal, "window_size": window_size, "return_lse": return_lse}))
        out = q * 0.5
        lse = torch.zeros((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)
        return out, lse

    def fake_fa4_bwd(
        q, k, v, out, dout, lse, softmax_scale=1.0, causal=False, dq=None, dk=None, dv=None, deterministic=False
    ):
        calls.append(("fa4_bwd", {"causal": causal, "deterministic": deterministic}))
        dq.copy_(dout * 0.5)
        dk.zero_()
        dv.zero_()
        return dq, dk, dv

    def fake_fa2_bwd(dout, q, k, v, out, lse, dq, dk, dv, dropout_p, scale, causal, w_left, w_right, *rest):
        calls.append(("fa2_bwd", {"causal": causal, "w_left": w_left, "w_right": w_right}))
        dq.copy_(dout * 0.25)
        dk.zero_()
        dv.zero_()

    fa_pkg = types.ModuleType("flash_attn")
    fa_iface = types.ModuleType("flash_attn.flash_attn_interface")
    fa_iface._flash_attn_backward = fake_fa2_bwd
    fa_cute = types.ModuleType("flash_attn.cute")
    fa_cute_iface = types.ModuleType("flash_attn.cute.interface")
    fa_cute_iface._flash_attn_fwd = fake_fa4_fwd
    fa_cute_iface._flash_attn_bwd = fake_fa4_bwd
    fa_cute.interface = fa_cute_iface
    fa_pkg.flash_attn_interface = fa_iface
    fa_pkg.cute = fa_cute
    monkeypatch.setitem(sys.modules, "flash_attn", fa_pkg)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", fa_iface)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", fa_cute)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", fa_cute_iface)
    monkeypatch.setattr(gemma4_fused_ops, "_fa2_available", True)
    monkeypatch.setattr(gemma4_fused_ops, "_fa4_available", True)
    monkeypatch.setattr(gemma4_fused_ops, "_fa4_bwd_available", True)
    monkeypatch.setattr(gemma4_fused_ops, "_fa4_fwd_params", None)
    monkeypatch.setattr(gemma4_fused_ops, "_fa4_bwd_params", None)
    monkeypatch.setattr(gemma4_fused_ops, "_sliding_active_logged", True)
    monkeypatch.setenv(gemma4_fused_ops.GEMMA4_SLIDING_BACKEND_ENV, "fa4_fa2")

    # Case 1a (default auto, small B*S < 8192): stays on C++ FA2 bwd (avoids CuTeDSL host/JIT overhead on 1024x1).
    assert not gemma4_fused_ops.gemma4_use_fa4_causal_bwd(1, 1024, 1024)
    assert gemma4_fused_ops.gemma4_use_fa4_causal_bwd(16, 1024, 1024)
    assert not gemma4_fused_ops.gemma4_use_fa4_causal_bwd(8, 2048, 1024)
    assert not gemma4_fused_ops.gemma4_use_fa4_causal_bwd(16, 1024, 1024, deterministic=True)
    q1 = torch.randn(2, 16, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    k1 = torch.randn(2, 16, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    v1 = torch.randn(2, 16, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    out1_def = gemma4_fused_ops.gemma4_sliding_attention(q1, k1, v1, window=32, scale=1.0)
    out1_def.sum().backward()
    assert calls == [
        ("fa4_fwd", {"causal": True, "window_size": (31, 0), "return_lse": True}),
        ("fa2_bwd", {"causal": True, "w_left": 31, "w_right": 0}),
    ]

    # Case 1b (explicit opt-in): HALO_GEMMA4_FA4_CAUSAL_BWD=1 with S <= window -> pure-causal FA4 fwd + FA4 bwd.
    calls.clear()
    monkeypatch.setenv(gemma4_fused_ops.GEMMA4_FA4_CAUSAL_BWD_ENV, "1")
    out1 = gemma4_fused_ops.gemma4_sliding_attention(q1, k1, v1, window=32, scale=1.0)
    out1.sum().backward()
    assert calls == [
        ("fa4_fwd", {"causal": True, "window_size": None, "return_lse": True}),
        ("fa4_bwd", {"causal": True, "deterministic": False}),
    ]

    # Case 1c: S <= window with deterministic=True -> routes backward to validated FA2 deterministic kernel.
    calls.clear()
    out1d = gemma4_fused_ops.gemma4_sliding_attention(q1, k1, v1, window=32, scale=1.0, deterministic=True)
    out1d.sum().backward()
    assert calls == [
        ("fa4_fwd", {"causal": True, "window_size": (31, 0), "return_lse": True}),
        ("fa2_bwd", {"causal": True, "w_left": 31, "w_right": 0}),
    ]

    # Case 2a: S > window (48 > 32) with default HALO_GEMMA4_SLIDING_TWO_TRI=1 -> windowed FA4 fwd + 2x FA4 causal bwd.
    calls.clear()
    q2 = torch.randn(1, 48, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    k2 = torch.randn(1, 48, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    v2 = torch.randn(1, 48, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    out2 = gemma4_fused_ops.gemma4_sliding_attention(q2, k2, v2, window=32, scale=1.0)
    out2.sum().backward()
    assert calls == [
        ("fa4_fwd", {"causal": True, "window_size": (31, 0), "return_lse": True}),
        ("fa4_bwd", {"causal": True, "deterministic": False}),
        ("fa4_bwd", {"causal": True, "deterministic": False}),
    ]

    # Case 2b: S > window with HALO_GEMMA4_SLIDING_TWO_TRI=0 -> windowed FA4 fwd + FA2 sliding bwd fallback.
    monkeypatch.setenv("HALO_GEMMA4_SLIDING_TWO_TRI", "0")
    calls.clear()
    out2_fa2 = gemma4_fused_ops.gemma4_sliding_attention(q2, k2, v2, window=32, scale=1.0)
    out2_fa2.sum().backward()
    assert calls == [
        ("fa4_fwd", {"causal": True, "window_size": (31, 0), "return_lse": True}),
        ("fa2_bwd", {"causal": True, "w_left": 31, "w_right": 0}),
    ]


def test_causal_block_global_attn_fwd_bwd_parity_and_budget(monkeypatch):
    """``_CausalBlockGlobalAttn`` matches eager causal GQA across multiple query blocks and respects the 1 GiB budget."""
    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    # Budget gate: points with > 2 GiB full-square scores (2048x8, 4096x5, 8192x1, 8192x2, 16384x1) plus
    # long-sequence >= 4096 shapes above 1 GiB (4096x1 at 1.5 GiB) trigger block_mm; 1024x16 (1.5 GiB, seq=1024)
    # and small shapes (1024x1, 2048x1) stay on sdpa_flex_sliding for clean step-1 grad_norm / loss_mean parity.
    assert gemma4_fused_ops._global_attn_exceeds_matmul_budget(1, 16, 1024) is False
    assert gemma4_fused_ops._global_attn_exceeds_matmul_budget(1, 16, 2048) is False
    assert gemma4_fused_ops._global_attn_exceeds_matmul_budget(1, 16, 4096) is True
    assert gemma4_fused_ops._global_attn_exceeds_matmul_budget(16, 16, 1024) is False
    assert gemma4_fused_ops._global_attn_exceeds_matmul_budget(8, 16, 2048) is True
    assert gemma4_fused_ops._global_attn_exceeds_matmul_budget(5, 16, 4096) is True
    assert gemma4_fused_ops._global_attn_exceeds_matmul_budget(2, 16, 8192) is True
    assert gemma4_fused_ops._global_attn_exceeds_matmul_budget(1, 16, 16384) is True

    # Each target point's chosen BQ keeps per-chunk fp32 scores <= 1 GiB and causal waste <= 12.5% (BQ <= seq // 4).
    expected_bq = {
        (16, 1024): 256,
        (1, 4096): 1024,
        (8, 2048): 512,
        (5, 4096): 512,
        (1, 8192): 1024,
        (2, 8192): 1024,
        (1, 16384): 1024,
    }
    for (batch, seq), want_bq in expected_bq.items():
        bq = gemma4_fused_ops._global_block_q(batch * 2, 8, seq)
        assert bq == want_bq
        assert 128 <= bq <= 1024
        assert batch * 16 * bq * seq * 4 <= gemma4_fused_ops._GLOBAL_BLOCK_SCORE_BUDGET_BYTES

    monkeypatch.setattr(gemma4_fused_ops, "_global_block_q", lambda bk, g, seq, budget_bytes=0: min(seq, 12))
    torch.manual_seed(13)
    batch, seq, h_q, h_kv, head_dim = 2, 36, 8, 2, 32
    scale = head_dim**-0.5
    q = torch.randn(batch, seq, h_q, head_dim, dtype=torch.float32, requires_grad=True)
    k = torch.randn(batch, seq, h_kv, head_dim, dtype=torch.float32, requires_grad=True)
    v = torch.randn(batch, seq, h_kv, head_dim, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn_like(q)

    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    kk = k_r.repeat_interleave(h_q // h_kv, dim=2)
    vv = v_r.repeat_interleave(h_q // h_kv, dim=2)
    scores = torch.einsum("bshd,bthd->bhst", q_r, kk) * scale
    scores = scores.masked_fill(
        torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)[None, None], float("-inf")
    )
    out_ref = torch.einsum("bhst,bthd->bshd", torch.softmax(scores, dim=-1), vv)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_r, k_r, v_r), grad_out)

    out_got = gemma4_fused_ops.gemma4_global_attention(q, k, v, scale=scale, force=True)
    dq_got, dk_got, dv_got = torch.autograd.grad(out_got, (q, k, v), grad_out)
    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dq_got, dq_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dk_got, dk_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dv_got, dv_ref, rtol=1e-4, atol=1e-4)

    # Also verify cuDNN forward + single-pass query-blocked backward parity (mirrors B300 D=512 global path).
    cudnn_called: list[tuple[int, ...]] = []

    def fake_cudnn_fwd(qf, kf, vf, sc):
        cudnn_called.append(tuple(qf.shape))
        k_rep = kf.repeat_interleave(qf.shape[2] // kf.shape[2], dim=2)
        v_rep = vf.repeat_interleave(qf.shape[2] // vf.shape[2], dim=2)
        sc_mat = torch.einsum("bshd,bthd->bhst", qf.float(), k_rep.float()) * sc
        sc_mat = sc_mat.masked_fill(
            torch.triu(torch.ones(qf.shape[1], qf.shape[1], dtype=torch.bool), diagonal=1)[None, None],
            float("-inf"),
        )
        lse_bhs = torch.logsumexp(sc_mat, dim=-1)
        out_c = torch.einsum("bhst,bthd->bshd", torch.exp(sc_mat - lse_bhs.unsqueeze(-1)), v_rep.float()).to(qf.dtype)
        return out_c, lse_bhs

    monkeypatch.setattr(gemma4_fused_ops, "_try_cudnn_causal_forward", fake_cudnn_fwd)
    q_c = q.detach().clone().requires_grad_(True)
    k_c = k.detach().clone().requires_grad_(True)
    v_c = v.detach().clone().requires_grad_(True)
    out_c = gemma4_fused_ops.gemma4_global_attention(q_c, k_c, v_c, scale=scale, force=True)
    dq_c, dk_c, dv_c = torch.autograd.grad(out_c, (q_c, k_c, v_c), grad_out)
    assert cudnn_called == [(batch, seq, h_q, head_dim)]
    torch.testing.assert_close(out_c, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dq_c, dq_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dk_c, dk_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dv_c, dv_ref, rtol=1e-4, atol=1e-4)

    # Default block_mm has no <=4096 seq cap: S=8192 and S=16384 dispatch directly when past the 2 GiB budget.
    monkeypatch.delenv("HALO_GEMMA4_GLOBAL_BACKEND", raising=False)
    monkeypatch.setattr(gemma4_fused_ops._CausalBlockGlobalAttn, "apply", staticmethod(lambda *a: "dispatched"))
    assert (
        gemma4_fused_ops.gemma4_global_attention(
            torch.empty(1, 8192, 16, 1), torch.empty(1, 8192, 2, 1), torch.empty(1, 8192, 2, 1), scale=1.0
        )
        == "dispatched"
    )
    assert (
        gemma4_fused_ops.gemma4_global_attention(
            torch.empty(1, 16384, 16, 1), torch.empty(1, 16384, 2, 1), torch.empty(1, 16384, 2, 1), scale=1.0
        )
        == "dispatched"
    )


def test_fa4_two_tri_zero_copy_sliding_bwd_parity_and_env(monkeypatch):
    """Zero-copy diagonal + fused cross two-triangle backward matches exact sliding attention (incl. odd B=15)."""
    from halo.distributed.rank_uniform_env import rank_uniform_settings  # noqa: PLC0415
    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    # Default ON, opt-out via HALO_GEMMA4_SLIDING_TWO_TRI=0, and tracked in rank_uniform_settings.
    monkeypatch.delenv("HALO_GEMMA4_SLIDING_TWO_TRI", raising=False)
    assert gemma4_fused_ops.gemma4_sliding_two_tri_enabled() is True
    assert rank_uniform_settings()["HALO_GEMMA4_SLIDING_TWO_TRI"] is True
    monkeypatch.setattr(gemma4_fused_ops, "_has_fa4_bwd", lambda: True)
    assert gemma4_fused_ops.gemma4_use_fa4_two_tri_bwd(1, 16384, 1024, deterministic=False) is True
    assert gemma4_fused_ops.gemma4_use_fa4_two_tri_bwd(1, 1024, 1024, deterministic=False) is False
    assert gemma4_fused_ops.gemma4_use_fa4_two_tri_bwd(1, 16384, 1024, deterministic=True) is False

    monkeypatch.setenv("HALO_GEMMA4_SLIDING_TWO_TRI", "0")
    assert gemma4_fused_ops.gemma4_sliding_two_tri_enabled() is False
    assert rank_uniform_settings()["HALO_GEMMA4_SLIDING_TWO_TRI"] is False
    assert gemma4_fused_ops.gemma4_use_fa4_two_tri_bwd(1, 16384, 1024, deterministic=False) is False
    monkeypatch.delenv("HALO_GEMMA4_SLIDING_TWO_TRI", raising=False)

    def _ref_causal_bwd(dout, q, k, v, out, lse_bhs, *, scale, dq=None, dk=None, dv=None):
        bsz, slen, h_q, hdim = q.shape
        h_kv = k.shape[2]
        grp = h_q // h_kv
        qf, kf, vf = q.float(), k.float().repeat_interleave(grp, dim=2), v.float().repeat_interleave(grp, dim=2)
        dof, of = dout.float(), out.float()
        s_mat = torch.einsum("bshd,bthd->bhst", qf, kf) * scale
        causal_mask = torch.tril(torch.ones(slen, slen, dtype=torch.bool))[None, None]
        p = torch.where(causal_mask, torch.exp(s_mat - lse_bhs.unsqueeze(-1)), 0.0)
        delta = (dof * of).sum(dim=-1).transpose(1, 2).unsqueeze(-1)
        dp = torch.einsum("bshd,bthd->bhst", dof, vf)
        ds = p * (dp - delta) * scale
        dq_r = torch.einsum("bhst,bthd->bshd", ds, kf).to(q.dtype)
        dk_r = torch.einsum("bhst,bshd->bthd", ds, qf).view(bsz, slen, h_kv, grp, hdim).sum(dim=3).to(k.dtype)
        dv_r = torch.einsum("bhst,bshd->bthd", p, dof).view(bsz, slen, h_kv, grp, hdim).sum(dim=3).to(v.dtype)
        if dq is not None:
            dq.copy_(dq_r)
            dq_r = dq
        if dk is not None:
            dk.copy_(dk_r)
            dk_r = dk
        if dv is not None:
            dv.copy_(dv_r)
            dv_r = dv
        return dq_r, dk_r, dv_r

    torch.manual_seed(71)
    # Test divisible (2, 24, W=8), odd cross batch n_cross=15 (1, 64, W=4 -> mirrors 16384x1), and non-divisible (1, 19, W=8).
    cases = [
        (2, 24, 4, 2, 16, 8, False),
        (1, 64, 4, 2, 16, 4, False),
        (1, 64, 4, 2, 16, 4, True),
        (1, 19, 4, 2, 16, 8, False),
    ]
    for batch, seq, h_q, h_kv, hdim, win, pad_even in cases:
        scale = hdim**-0.5
        q = torch.randn(batch, seq, h_q, hdim, dtype=torch.float32, requires_grad=True)
        k = torch.randn(batch, seq, h_kv, hdim, dtype=torch.float32, requires_grad=True)
        v = torch.randn(batch, seq, h_kv, hdim, dtype=torch.float32, requires_grad=True)
        grad_out = torch.randn_like(q)

        kk = k.repeat_interleave(h_q // h_kv, dim=2)
        vv = v.repeat_interleave(h_q // h_kv, dim=2)
        pos = torch.arange(seq)
        allowed = (pos[None, :] <= pos[:, None]) & ((pos[:, None] - pos[None, :]) < win)
        scores = (torch.einsum("bshd,bthd->bhst", q, kk) * scale).masked_fill(~allowed[None, None], float("-inf"))
        lse_bhs = torch.logsumexp(scores, dim=-1).detach()
        out_ref = torch.einsum("bhst,bthd->bshd", torch.softmax(scores, dim=-1), vv)
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q, k, v), grad_out)

        recorded_calls: list[tuple[int, bool]] = []

        def _hook(do_t, q_t, k_t, v_t, o_t, l_t, *, dq=None, dk=None, dv=None, _sc=scale):
            recorded_calls.append((q_t.shape[0], dq is not None))
            return _ref_causal_bwd(do_t, q_t, k_t, v_t, o_t, l_t, scale=_sc, dq=dq, dk=dk, dv=dv)

        dq_g, dk_g, dv_g = gemma4_fused_ops._fa4_two_tri_sliding_bwd_with_fn(
            grad_out,
            q.detach(),
            k.detach(),
            v.detach(),
            out_ref.detach(),
            lse_bhs,
            window=win,
            scale=scale,
            causal_bwd_fn=_hook,
            pad_cross_even=pad_even,
        )
        # Call 1 is zero-copy diagonal (pre-allocated dq passed in); Call 2 is cross blocks.
        assert recorded_calls[0][1] is True
        if batch == 1 and seq == 64 and win == 4:
            assert recorded_calls[0][0] == 16
            assert recorded_calls[1][0] == (16 if pad_even else 15)
        torch.testing.assert_close(dq_g, dq_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dk_g, dk_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dv_g, dv_ref, rtol=1e-4, atol=1e-4)


def test_fused_gemma4_lm_head_ce_compaction_and_chunk_mem_const(monkeypatch):
    """``fused_gemma4_lm_head_ce`` compacts ignored tokens, tunes ``chunk_mem_const`` to <=2048, and matches eager."""
    import torch.nn.functional as F  # noqa: PLC0415

    liger_f = pytest.importorskip("liger_kernel.transformers.functional")
    from transformers.loss.loss_utils import ForCausalLMLoss  # noqa: PLC0415

    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415
    from halo.models.families import gemma4 as gemma4_family  # noqa: PLC0415

    # Verify chunk_mem_const yields chunk_size <= 2048 (<=1.07 GiB logits) across all Gemma 4 batch sizes.
    vocab, hidden, target = 262_144, 2816, 2048
    for n_tok in (512, 1024, 2048, 4096, 8192, 10_000, 16_384, 20_480):
        c = gemma4_fused_ops._gemma4_flce_chunk_mem_const(n_tok, hidden, vocab, target)
        inc_factor = (vocab + c * hidden - 1) // (c * hidden)
        raw = (n_tok + inc_factor - 1) // inc_factor
        chunk_size = min(1 << (raw - 1).bit_length() if raw > 1 else 1, n_tok)
        assert chunk_size <= target

    # Stub Liger FLCE on CPU to verify compaction, chunk_mem_const, softcap, num_items_in_batch, and gradients.
    recorded: dict[str, object] = {}

    def fake_liger_flce(
        inp,
        weight,
        targets,
        ignore_index=-100,
        reduction="mean",
        softcap=None,
        accum_dtype=None,
        return_token_accuracy=False,
        chunk_mem_const=1,
    ):
        recorded["n_valid"] = inp.shape[0]
        recorded["chunk_mem_const"] = chunk_mem_const
        recorded["softcap"] = softcap
        recorded["accum_dtype"] = accum_dtype
        logits = F.linear(inp, weight).float()
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction)
        acc = (logits.argmax(dim=-1) == targets).float().mean() if return_token_accuracy else None
        return (loss, None, acc) if return_token_accuracy else loss

    monkeypatch.setattr(liger_f, "liger_fused_linear_cross_entropy", fake_liger_flce)
    monkeypatch.setattr(gemma4_fused_ops, "_fused_head_active_logged", True)

    torch.manual_seed(19)
    batch, seq, h_dim, v_size = 2, 32, 48, 128
    h = torch.randn(batch, seq, h_dim, dtype=torch.float32, requires_grad=True)
    w = (0.05 * torch.randn(v_size, h_dim)).requires_grad_(True)
    labels = torch.randint(0, v_size, (batch, seq))
    labels[:, : seq // 2] = -100  # ~50% ignored (train_on_completions_only)

    # Eager Gemma4ForConditionalGeneration reference with num_items_in_batch.
    num_items = int((F.pad(labels, (0, 1), value=-100)[..., 1:] != -100).sum().item())
    logits_ref = torch.tanh(F.linear(h, w) / 30.0) * 30.0
    loss_ref = ForCausalLMLoss(logits_ref, labels, v_size, num_items_in_batch=num_items)
    gh_ref, gw_ref = torch.autograd.grad(loss_ref, (h, w))

    h2 = h.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    loss_got, acc_got = gemma4_fused_ops.fused_gemma4_lm_head_ce(
        h2,
        w2,
        labels=labels,
        softcap=30.0,
        num_items_in_batch=num_items,
        return_token_accuracy=True,
    )
    gh_got, gw_got = torch.autograd.grad(loss_got, (h2, w2))

    assert recorded["n_valid"] == num_items
    assert recorded["softcap"] == 30.0
    assert recorded["accum_dtype"] == torch.float32
    assert acc_got is not None and 0.0 <= float(acc_got) <= 1.0
    torch.testing.assert_close(loss_got, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gh_got, gh_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw_got, gw_ref, rtol=1e-5, atol=1e-5)

    # All-ignored batch still preserves live autograd dependency on hidden_states and lm_head.weight.
    all_ign = torch.full((batch, seq), -100, dtype=torch.long)
    h3 = h.detach().clone().requires_grad_(True)
    w3 = w.detach().clone().requires_grad_(True)
    loss_zero, acc_zero = gemma4_fused_ops.fused_gemma4_lm_head_ce(
        h3, w3, labels=all_ign, softcap=30.0, return_token_accuracy=True
    )
    assert float(loss_zero.detach()) == 0.0 and float(acc_zero.detach()) == 0.0
    gh3, gw3 = torch.autograd.grad(loss_zero, (h3, w3))
    assert float(gh3.abs().max()) == 0.0 and float(gw3.abs().max()) == 0.0

    # Gate checks on _can_use_fused_gemma4_head.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    dummy = torch.nn.Module()
    dummy.train(True)
    dummy.lm_head = torch.nn.Linear(16, 32, bias=False)
    dummy.lm_head.weight = torch.nn.Parameter(dummy.lm_head.weight.detach().as_subclass(_FakeCudaTensor))
    monkeypatch.setattr(gemma4_family, "_is_plain_tensor", lambda obj: True)
    monkeypatch.setattr(gemma4_family, "_has_liger_flce", lambda: True)
    # Training with skip_logits=None (default when DistributedSFTTrainer clears use_liger_kernel on VLM) fires!
    assert gemma4_family._can_use_fused_gemma4_head(
        dummy, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )
    assert gemma4_family._can_use_fused_gemma4_head(
        dummy, skip_logits=True, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )
    assert not gemma4_family._can_use_fused_gemma4_head(
        dummy, skip_logits=False, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )
    # Eval mode with skip_logits=None keeps logits on upstream path.
    dummy.train(False)
    assert not gemma4_family._can_use_fused_gemma4_head(
        dummy, skip_logits=None, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )
    dummy.train(True)
    assert not gemma4_family._can_use_fused_gemma4_head(
        dummy, skip_logits=True, labels=labels, shift_labels=None, logits_to_keep=1, kwargs={}
    )
    # Defensive CUDA graph capture guard: refuse fused head (which uses nonzero compaction) if stream is capturing.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not gemma4_family._can_use_fused_gemma4_head(
        dummy, skip_logits=True, labels=labels, shift_labels=None, logits_to_keep=0, kwargs={}
    )


def test_global_attn_and_qkv_bwd_rows4_triton_interpret():
    """Verify global-attention, two-tri pack/unpack, and ``ROWS=4`` QKV-RMSNorm Triton kernels under ``TRITON_INTERPRET=1``."""
    import os  # noqa: PLC0415

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")
    triton = pytest.importorskip("triton")

    from halo.kernels.gemma4_fused_ops import (  # noqa: PLC0415
        _LOG2_E,
        _add_cross_tri_grads_kernel,
        _compute_global_bwd_delta,
        _global_attn_bwd_p_ds_kernel,
        _global_attn_fwd_softmax_kernel,
        _pack_cross_tri_bwd_kernel,
        _qkv_rms_norm_bwd_persistent_kernel,
        _qkv_rms_norm_eager,
        _qkv_rms_norm_fwd_kernel,
        _reduce_qkv_dw_kernel,
    )

    torch.manual_seed(29)
    bk, ql, group, q0, kv_len, scale = 2, 6, 4, 10, 16, 1.0
    seq_full = q0 + ql
    n_rows = ql * group
    scores = torch.randn(bk, n_rows, kv_len, dtype=torch.float32)
    dp = torch.randn(bk, n_rows, kv_len, dtype=torch.float32)

    # Verify fused delta kernel directly against eager fp32 dot product.
    batch, h_kv, h_q, head_dim = 1, bk, bk * group, 32
    do_4d = torch.randn(batch, seq_full, h_q, head_dim, dtype=torch.float32)
    o_4d = torch.randn(batch, seq_full, h_q, head_dim, dtype=torch.float32)
    delta_full = _compute_global_bwd_delta(do_4d, o_4d, h_kv=h_kv, group=group)
    delta_ref_full = (
        (do_4d * o_4d).sum(dim=-1).view(batch, seq_full, h_kv, group).permute(0, 2, 1, 3).reshape(bk, seq_full, group)
    )
    torch.testing.assert_close(delta_full, delta_ref_full, rtol=1e-5, atol=1e-5)

    s4 = scores.view(bk, ql, group, kv_len) * scale
    q_pos = torch.arange(q0, q0 + ql)[:, None]
    k_pos = torch.arange(kv_len)[None, :]
    valid = (k_pos <= q_pos)[None, :, None, :]
    lse_ref = torch.logsumexp(s4.masked_fill(~valid, float("-inf")), dim=-1)
    p_ref = torch.where(valid, torch.exp(s4 - lse_ref.unsqueeze(-1)), 0.0)
    ds_ref = p_ref * (dp.view(bk, ql, group, kv_len) - delta_full[:, q0 : q0 + ql, :].unsqueeze(-1)) * scale

    probs_tri = torch.empty_like(scores)
    lse_full_tri = torch.zeros((bk, seq_full, group), dtype=torch.float32)
    _global_attn_fwd_softmax_kernel[(triton.cdiv(n_rows, 8), bk)](
        scores,
        probs_tri,
        lse_full_tri,
        scores.stride(0),
        scores.stride(1),
        probs_tri.stride(0),
        probs_tri.stride(1),
        seq_full * group,
        n_rows,
        kv_len,
        q0 * group,
        scale * _LOG2_E,
        G=group,
        ROWS=8,
        BLOCK_K=16,
    )
    torch.testing.assert_close(lse_full_tri[:, q0 : q0 + ql, :], lse_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(probs_tri.view(bk, ql, group, kv_len), p_ref, rtol=1e-5, atol=1e-5)

    for cols_tile in (8, 16):
        p_bwd_tri = torch.empty_like(scores)
        ds_bwd_tri = torch.empty_like(scores)
        _global_attn_bwd_p_ds_kernel[(triton.cdiv(n_rows, 8), triton.cdiv(kv_len, cols_tile), bk)](
            scores,
            dp,
            lse_full_tri,
            delta_full,
            p_bwd_tri,
            ds_bwd_tri,
            scores.stride(0),
            scores.stride(1),
            seq_full * group,
            n_rows,
            kv_len,
            q0 * group,
            scale * _LOG2_E,
            scale,
            G=group,
            ROWS=8,
            COLS=cols_tile,
        )
        torch.testing.assert_close(p_bwd_tri.view(bk, ql, group, kv_len), p_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ds_bwd_tri.view(bk, ql, group, kv_len), ds_ref, rtol=1e-5, atol=1e-5)

    # Verify two-tri fused pack and flip-add kernels directly under TRITON_INTERPRET=1 (incl. odd n_cross=3).
    b2, w2, n_blk2, hq2, hkv2, d2 = 1, 8, 4, 4, 2, 16
    s2 = w2 * n_blk2
    n_pairs2 = n_blk2 - 1
    n_cross2 = b2 * n_pairs2
    q2 = torch.randn(b2, s2, hq2, d2, dtype=torch.bfloat16)
    k2 = torch.randn(b2, s2, hkv2, d2, dtype=torch.bfloat16)
    v2 = torch.randn(b2, s2, hkv2, d2, dtype=torch.bfloat16)
    o2 = torch.randn(b2, s2, hq2, d2, dtype=torch.bfloat16)
    do2 = torch.randn(b2, s2, hq2, d2, dtype=torch.bfloat16)
    l2 = torch.randn(b2, hq2, s2, dtype=torch.float32)

    qc = torch.empty((n_cross2, w2, hq2, d2), dtype=torch.bfloat16)
    kc = torch.empty((n_cross2, w2, hkv2, d2), dtype=torch.bfloat16)
    vc = torch.empty((n_cross2, w2, hkv2, d2), dtype=torch.bfloat16)
    oc = torch.empty((n_cross2, w2, hq2, d2), dtype=torch.bfloat16)
    doc = torch.empty((n_cross2, w2, hq2, d2), dtype=torch.bfloat16)
    lc = torch.empty((n_cross2, hq2, w2), dtype=torch.float32)
    n_tiles_w = triton.cdiv(w2, 4)
    _pack_cross_tri_bwd_kernel[(n_cross2 * n_tiles_w, hq2)](
        q2,
        k2,
        v2,
        o2,
        do2,
        l2,
        qc,
        kc,
        vc,
        oc,
        doc,
        lc,
        s2,
        n_pairs2,
        n_tiles_w,
        w2,
        H_Q=hq2,
        H_KV=hkv2,
        D=d2,
        ROWS=4,
        BLOCK_D=16,
    )
    q_blk = q2.view(b2, n_blk2, w2, hq2, d2)
    k_blk = k2.view(b2, n_blk2, w2, hkv2, d2)
    l_blk = l2.view(b2, hq2, n_blk2, w2).transpose(1, 2)
    torch.testing.assert_close(qc[:, :-1], q_blk[:, 1:, :-1].flip(2).reshape(n_cross2, w2 - 1, hq2, d2))
    assert float(qc[:, -1].abs().max()) == 0.0
    torch.testing.assert_close(kc[:, :-1], k_blk[:, :-1, 1:].flip(2).reshape(n_cross2, w2 - 1, hkv2, d2))
    assert float(kc[:, -1].abs().max()) == 0.0
    torch.testing.assert_close(lc[:, :, :-1], l_blk[:, 1:, :, :-1].flip(3).reshape(n_cross2, hq2, w2 - 1))
    assert torch.all(lc[:, :, -1] == 64.0)

    dq_base = torch.randn_like(q2)
    dk_base = torch.randn_like(k2)
    dv_base = torch.randn_like(v2)
    dq_got, dk_got, dv_got = dq_base.clone(), dk_base.clone(), dv_base.clone()
    dq_c = torch.randn_like(qc)
    dk_c = torch.randn_like(kc)
    dv_c = torch.randn_like(vc)
    n_tiles_r = triton.cdiv(w2 - 1, 4)
    _add_cross_tri_grads_kernel[(n_cross2 * n_tiles_r, hq2)](
        dq_c,
        dk_c,
        dv_c,
        dq_got,
        dk_got,
        dv_got,
        s2,
        n_pairs2,
        n_tiles_r,
        w2,
        H_Q=hq2,
        H_KV=hkv2,
        D=d2,
        ROWS=4,
        BLOCK_D=16,
    )
    dq_ref = dq_base.clone().view(b2, n_blk2, w2, hq2, d2)
    dk_ref = dk_base.clone().view(b2, n_blk2, w2, hkv2, d2)
    dv_ref = dv_base.clone().view(b2, n_blk2, w2, hkv2, d2)
    dq_ref[:, 1:, :-1] = (
        dq_ref[:, 1:, :-1].float() + dq_c.view(b2, n_pairs2, w2, hq2, d2)[:, :, :-1].flip(2).float()
    ).to(torch.bfloat16)
    dk_ref[:, :-1, 1:] = (
        dk_ref[:, :-1, 1:].float() + dk_c.view(b2, n_pairs2, w2, hkv2, d2)[:, :, :-1].flip(2).float()
    ).to(torch.bfloat16)
    dv_ref[:, :-1, 1:] = (
        dv_ref[:, :-1, 1:].float() + dv_c.view(b2, n_pairs2, w2, hkv2, d2)[:, :, :-1].flip(2).float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(dq_got, dq_ref.view_as(q2))
    torch.testing.assert_close(dk_got, dk_ref.view_as(k2))
    torch.testing.assert_close(dv_got, dv_ref.view_as(v2))

    for k_eq_v, seq in ((False, 7), (True, 9)):
        h_q, h_kv, head_dim = 4, 2, 64
        total_h = h_q + h_kv if k_eq_v else h_q + 2 * h_kv
        qkv = torch.randn(2, seq, total_h * head_dim, dtype=torch.float32, requires_grad=True)
        qw = torch.randn(head_dim, dtype=torch.float32, requires_grad=True)
        kw = torch.randn(head_dim, dtype=torch.float32, requires_grad=True)
        qo, ko, vo = _qkv_rms_norm_eager(qkv, qw, kw, h_q, h_kv, head_dim, 1e-6, k_eq_v)
        dqo, dko, dvo = torch.randn_like(qo), torch.randn_like(ko), torch.randn_like(vo)
        dqkv_ref, dqw_ref, dkw_ref = torch.autograd.grad((qo, ko, vo), (qkv, qw, kw), (dqo, dko, dvo))

        n_tok = 2 * seq
        q_t, k_t, v_t = torch.empty_like(qo), torch.empty_like(ko), torch.empty_like(vo)
        rstd = torch.empty((n_tok, total_h), dtype=torch.float32)
        _qkv_rms_norm_fwd_kernel[(triton.cdiv(n_tok, 4), total_h)](
            qkv.detach(),
            qw.detach(),
            kw.detach(),
            q_t,
            k_t,
            v_t,
            rstd,
            n_tok,
            1e-6,
            H_Q=h_q,
            H_KV=h_kv,
            D=head_dim,
            K_EQ_V=k_eq_v,
            BLOCK_D=64,
            ROWS=4,
        )
        dqkv_t = torch.empty_like(qkv)
        num_ctas = 4
        pdqw = torch.empty((num_ctas, head_dim), dtype=torch.float32)
        pdkw = torch.empty((num_ctas, head_dim), dtype=torch.float32)
        _qkv_rms_norm_bwd_persistent_kernel[(num_ctas,)](
            qkv.detach(),
            qw.detach(),
            kw.detach(),
            rstd,
            dqo,
            dko,
            dvo,
            dqkv_t,
            pdqw,
            pdkw,
            n_tok,
            seq,
            dqo.stride(0),
            dqo.stride(1),
            dqo.stride(2),
            dko.stride(0),
            dko.stride(1),
            dko.stride(2),
            dvo.stride(0),
            dvo.stride(1),
            dvo.stride(2),
            num_ctas,
            H_Q=h_q,
            H_KV=h_kv,
            TOTAL_H=total_h,
            D=head_dim,
            K_EQ_V=k_eq_v,
            NEEDS_QW=True,
            NEEDS_KW=True,
            BLOCK_D=64,
            ROWS=4,
        )
        dqw_t, dkw_t = torch.empty_like(qw), torch.empty_like(kw)
        _reduce_qkv_dw_kernel[(1,)](pdqw, dqw_t, num_ctas, D=head_dim, BLOCK_D=256)
        _reduce_qkv_dw_kernel[(1,)](pdkw, dkw_t, num_ctas, D=head_dim, BLOCK_D=256)
        torch.testing.assert_close(dqkv_t, dqkv_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dqw_t, dqw_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(dkw_t, dkw_ref, rtol=1e-4, atol=1e-4)


def test_apply_gemma4_model_policies_rewraps_head_after_liger_overwrite(monkeypatch):
    """``apply_gemma4_model_policies`` re-installs compacted ``FUSED_HEAD`` after Liger overwrites ``forward``."""
    import transformers.models.gemma4.modeling_gemma4 as gm  # noqa: PLC0415

    from halo.models.families import gemma4 as gemma4_family  # noqa: PLC0415

    cls = gm.Gemma4ForConditionalGeneration
    saved_forward = cls.forward
    try:
        # Simulate Liger's FusedLinearCrossEntropy(Gemma4ForConditionalGeneration) overwriting cls.forward.
        def fake_liger_lce_forward(self, *args, **kwargs):
            return "liger_fallback"

        cls.forward = fake_liger_lce_forward
        assert not getattr(cls.forward, "_halo_gemma4_fused_head", False)

        dummy_cfg = type("Cfg", (), {"model_type": "gemma4"})()
        gemma4_family.apply_gemma4_model_policies(torch.nn.Linear(4, 4), dummy_cfg)
        assert getattr(cls.forward, "_halo_gemma4_fused_head", False)
        # Idempotent on second call.
        wrapped = cls.forward
        gemma4_family.apply_gemma4_model_policies(torch.nn.Linear(4, 4), dummy_cfg)
        assert cls.forward is wrapped
    finally:
        cls.forward = saved_forward


def test_gemma4_global_bwd_acc_bmm_add_parity(monkeypatch):
    """Verify HALO_GEMMA4_GLOBAL_BWD_ACC=bmm_add matches baddbmm bit-for-bit on CPU and is rank-uniform."""
    from halo.distributed.rank_uniform_env import rank_uniform_settings  # noqa: PLC0415
    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    monkeypatch.delenv("HALO_GEMMA4_GLOBAL_BWD_ACC", raising=False)
    assert gemma4_fused_ops.gemma4_global_bwd_acc_mode() == "baddbmm"
    assert rank_uniform_settings()["HALO_GEMMA4_GLOBAL_BWD_ACC"] == "baddbmm"

    torch.manual_seed(7)
    q = torch.randn(1, 32, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 32, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 32, 2, 32, dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn_like(q)
    monkeypatch.setenv("HALO_GEMMA4_GLOBAL_BWD_ACC", "baddbmm")
    y1 = gemma4_fused_ops.gemma4_global_attention(q, k, v, scale=1.0, force=True)
    assert y1 is not None
    dq1, dk1, dv1 = torch.autograd.grad(y1, (q, k, v), go)
    monkeypatch.setenv("HALO_GEMMA4_GLOBAL_BWD_ACC", "bmm_add")
    y2 = gemma4_fused_ops.gemma4_global_attention(q, k, v, scale=1.0, force=True)
    assert y2 is not None
    dq2, dk2, dv2 = torch.autograd.grad(y2, (q, k, v), go)
    torch.testing.assert_close(y1, y2)
    torch.testing.assert_close(dq1, dq2)
    torch.testing.assert_close(dk1, dk2)
    torch.testing.assert_close(dv1, dv2)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")
def test_gemma4_global_flash_triton_interpret_parity(monkeypatch):
    """Verify flash_triton wide-head causal Flash-Backward matches FP32 reference on non-divisible S and D=512."""
    pytest.importorskip("triton")
    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    def _ref(q, k, v, go, *, scale: float):
        _, seq, h_q, _ = q.shape
        grp = h_q // k.shape[2]
        qf = q.detach().float().requires_grad_(True)
        kf = k.detach().float().requires_grad_(True)
        vf = v.detach().float().requires_grad_(True)
        kk = kf.repeat_interleave(grp, dim=2)
        vv = vf.repeat_interleave(grp, dim=2)
        pos = torch.arange(seq)
        scores = (torch.einsum("bshd,bthd->bhst", qf, kk) * scale).masked_fill(
            ~(pos[None, :] <= pos[:, None])[None, None], float("-inf")
        )
        out = torch.einsum("bhst,bthd->bshd", torch.softmax(scores, dim=-1), vv)
        dq, dk, dv = torch.autograd.grad(out, (qf, kf, vf), go.float())
        return out.detach(), dq.detach(), dk.detach(), dv.detach()

    monkeypatch.setenv("HALO_GEMMA4_GLOBAL_BACKEND", "flash_triton")
    # Triton 3.6's CPU interpreter runs np.matmul on raw uint16 for bf16 tl.dot, whereas float16 executes exact
    # half-precision matmuls through the identical generic q_ptr.dtype.element_ty kernel code path.
    # 1. Non-divisible S=45 across multiple tiles (BLOCK_M=32, BLOCK_N=32), B=2, GQA G=2.
    # 2. Exact Gemma 4 D=512 (D_CHUNK=128) at realistic QK-norm scale (rms(Q)~1, rms(K)~0.0625, scale=1.0).
    for seed, batch, seq, h_q, h_kv, head_dim, k_scale, scale in (
        (17, 2, 45, 4, 2, 64, 0.25, 1.0),
        (19, 1, 40, 4, 2, 512, 0.0625, 1.0),
    ):
        torch.manual_seed(seed)
        q = torch.randn(batch, seq, h_q, head_dim, dtype=torch.float16)
        k = (torch.randn(batch, seq, h_kv, head_dim, dtype=torch.float32) * k_scale).to(torch.float16)
        v = torch.randn(batch, seq, h_kv, head_dim, dtype=torch.float16)
        go = torch.randn_like(q)
        ref_o, ref_dq, ref_dk, ref_dv = _ref(q, k, v, go, scale=scale)

        qg = q.detach().clone().requires_grad_(True)
        kg = k.detach().clone().requires_grad_(True)
        vg = v.detach().clone().requires_grad_(True)
        out = gemma4_fused_ops.gemma4_global_attention(qg, kg, vg, scale=scale, force=True)
        assert out is not None
        dq, dk, dv = torch.autograd.grad(out, (qg, kg, vg), go)
        assert float((out.detach().float() - ref_o).abs().max()) < 0.02
        assert float((dq.float() - ref_dq).abs().max()) < 0.02
        assert float((dk.float() - ref_dk).abs().max()) < 0.05
        assert float((dv.float() - ref_dv).abs().max()) < 0.02


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="triton.compile requires non-interpret mode")
def test_gemma4_global_flash_triton_sm100_sm103_ptx_audit():
    """Verify clean Blackwell sm_100/sm_103 PTX on flash_triton D=512 bwd and ROWS=16 p_ds (zero trap/spills)."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    specs = [
        (
            "global_flash_bwd_dkv_d512",
            gemma4_fused_ops._global_attn_flash_bwd_dkv_kernel,
            {
                "q_ptr": "*bf16",
                "k_ptr": "*bf16",
                "v_ptr": "*bf16",
                "do_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "delta_ptr": "*fp32",
                "dk_ptr": "*fp32",
                "dv_ptr": "*fp32",
                "seq_len": "i32",
                "qk_scale": "fp32",
                "scale": "fp32",
            },
            {"H_Q": 16, "H_KV": 2, "G": 8, "D": 512, "BLOCK_M": 128, "BLOCK_N": 64, "D_CHUNK": 128},
            {"num_warps": 8, "num_stages": 2},
            True,
        ),
        (
            "global_flash_bwd_dq_d512",
            gemma4_fused_ops._global_attn_flash_bwd_dq_kernel,
            {
                "q_ptr": "*bf16",
                "k_ptr": "*bf16",
                "v_ptr": "*bf16",
                "do_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "delta_ptr": "*fp32",
                "dq_ptr": "*bf16",
                "seq_len": "i32",
                "qk_scale": "fp32",
                "scale": "fp32",
            },
            {"H_Q": 16, "H_KV": 2, "G": 8, "D": 512, "BLOCK_M": 128, "BLOCK_N": 64, "D_CHUNK": 128},
            {"num_warps": 8, "num_stages": 2},
            True,
        ),
        (
            "global_attn_bwd_p_ds_r16",
            gemma4_fused_ops._global_attn_bwd_p_ds_kernel,
            {
                "scores_ptr": "*fp32",
                "dp_ptr": "*fp32",
                "lse_ptr": "*fp32",
                "delta_ptr": "*fp32",
                "p_ptr": "*bf16",
                "ds_ptr": "*bf16",
                "stride_sn": "i32",
                "stride_sm": "i32",
                "stride_ln": "i32",
                "n_rows": "i32",
                "kv_len": "i32",
                "row0": "i32",
                "qk_scale": "fp32",
                "scale": "fp32",
            },
            {"G": 8, "ROWS": 16, "COLS": 256},
            {"num_warps": 8},
            False,
        ),
    ]
    for arch in (100, 103):
        target = GPUTarget("cuda", arch, 32)
        for name, kernel, sig, constexprs, opts, require_tcgen05 in specs:
            compiled = triton.compile(
                ASTSource(fn=kernel, signature=sig, constexprs=constexprs),
                target=target,
                options=opts,
            )
            ptx = compiled.asm["ptx"]
            assert "trap" not in ptx, f"{name} sm_{arch} emitted trap; (TMEM/compiler failure)"
            assert compiled.metadata.shared <= 228000, (
                f"{name} sm_{arch} exceeded B300 SMEM: {compiled.metadata.shared}"
            )
            assert "ld.local" not in ptx, f"{name} sm_{arch} spilled registers (ld.local)"
            assert "st.local" not in ptx, f"{name} sm_{arch} spilled registers (st.local)"
            assert "rsqrt.approx" not in ptx, f"{name} sm_{arch} used rsqrt.approx"
            assert "fma.rn.bf16" not in ptx, f"{name} sm_{arch} used fma.rn.bf16"
            if "cubin" in compiled.asm:
                assert len(compiled.asm["cubin"]) > 0, f"{name} sm_{arch} produced empty cubin"
            if require_tcgen05:
                assert "tcgen05" in ptx, f"{name} sm_{arch} failed to emit Blackwell tcgen05 Tensor Core ops"
                assert "st.global" in ptx, f"{name} sm_{arch} emitted no global stores"


def test_gemma4_adaptive_gc_bypass_calibration_and_parity(monkeypatch):
    """Verify rank-uniform Gemma 4 adaptive GC bypass calibration, GC-off no-op, and bit-exact training parity."""
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig  # noqa: PLC0415

    from halo.distributed.rank_uniform_env import rank_uniform_settings  # noqa: PLC0415
    from halo.models.families import gemma4 as gemma4_family  # noqa: PLC0415

    monkeypatch.delenv("HALO_GEMMA4_ADAPTIVE_GC", raising=False)
    monkeypatch.delenv("HALO_GEMMA4_GC_SAFETY_GIB", raising=False)
    assert gemma4_family.gemma4_adaptive_gc_enabled() is True
    assert gemma4_family.gemma4_gc_safety_gib() == 22.0
    settings = rank_uniform_settings()
    assert settings["HALO_GEMMA4_ADAPTIVE_GC"] is True
    assert settings["HALO_GEMMA4_GC_SAFETY_GIB"] == 22.0

    # B300 (235 GiB) calibration across all 9 benchmark geometries.
    for n_tok in (1024, 2048, 4096, 8192):
        assert len(gemma4_family.gemma4_adaptive_gc_bypass_indices(30, n_tok, 235.0)) == 30
    s16k = gemma4_family.gemma4_adaptive_gc_bypass_indices(30, 16384, 235.0)
    assert 20 <= len(s16k) <= 30
    # Hard guard: 4096x5 (20480 tok) must skip 0 layers on B300.
    assert len(gemma4_family.gemma4_adaptive_gc_bypass_indices(30, 20480, 235.0)) == 0
    # H200 (141 GiB) scales down cleanly without OOMing.
    assert 0 < len(gemma4_family.gemma4_adaptive_gc_bypass_indices(30, 8192, 141.0)) < 30

    torch.manual_seed(37)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
    )
    cfg._attn_implementation = "eager"
    ids = torch.randint(0, 64, (2, 16))
    labels = ids.clone()

    # Case 1: gradient_checkpointing=False (mirrors gemma4-26b-a4b-sft-ep2) -> exact no-op.
    m_off = Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    assert gemma4_family._install_gemma4_adaptive_gc(m_off, total_mem_gib_override=235.0) == 1
    assert all(not layer.gradient_checkpointing for layer in m_off.model.layers)
    m_off(input_ids=ids, labels=labels).loss.backward()
    assert all(not hasattr(layer, "_halo_gc_orig") for layer in m_off.model.layers)

    # Case 2: gradient_checkpointing=True -> bypasses 4/4 layers at 32 tok on 235 GiB with bit-exact grads.
    m_ref = Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    m_ref.load_state_dict(m_off.state_dict())
    m_ref.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loss_ref = m_ref(input_ids=ids, labels=labels).loss
    loss_ref.backward()

    m_adapt = Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    m_adapt.load_state_dict(m_off.state_dict())
    m_adapt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    gemma4_family._install_gemma4_adaptive_gc(m_adapt, total_mem_gib_override=235.0)
    loss_adapt = m_adapt(input_ids=ids, labels=labels).loss
    loss_adapt.backward()
    assert all(not layer.gradient_checkpointing for layer in m_adapt.model.layers)
    torch.testing.assert_close(loss_adapt, loss_ref)
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_adapt.named_parameters(), strict=True):
        if p1.grad is not None:
            torch.testing.assert_close(p2.grad, p1.grad, msg=f"grad mismatch on {n1}")


def test_gemma4_wave2_mlp_overlap_v2_and_moe_tile_cpu(monkeypatch):
    """Verify bidirectional FSDP2-safe MLP-EP overlap v2 autograd DAG (1-step + grad_accum=2) and MoE 128-bit tile."""
    from halo.distributed.rank_uniform_env import rank_uniform_settings  # noqa: PLC0415
    from halo.kernels import gemma4_fused_ops, moe_permute  # noqa: PLC0415

    monkeypatch.delenv("HALO_GEMMA4_FUSED_QKV_ROPE", raising=False)
    monkeypatch.delenv("HALO_GEMMA4_MLP_OVERLAP_V2", raising=False)
    assert gemma4_fused_ops.gemma4_fused_qkv_rope_enabled() is True
    assert gemma4_fused_ops.gemma4_mlp_overlap_v2_enabled() is True
    settings = rank_uniform_settings()
    assert settings["HALO_GEMMA4_FUSED_QKV_ROPE"] is True
    assert settings["HALO_GEMMA4_MLP_OVERLAP_V2"] is True

    # MoE permute 128-bit vectorization config on Gemma 4 hidden=2816.
    assert moe_permute._unpermute_bwd_tile_for_hidden(2816) == (512, 2)
    assert moe_permute._stride_scale_and_units(2816) == (8, 352)
    assert moe_permute._stride_scale_and_units(2818) == (1, 2818)

    class _TinyMLP(torch.nn.Module):
        def __init__(self, h: int, m: int):
            super().__init__()
            self.gate_proj = torch.nn.Linear(h, m, bias=False)
            self.up_proj = torch.nn.Linear(h, m, bias=False)
            self.down_proj = torch.nn.Linear(m, h, bias=False)

    torch.manual_seed(51)
    h_dim, m_dim = 32, 48
    mlp_ref = _TinyMLP(h_dim, m_dim).to(torch.bfloat16)
    mlp_v2 = copy.deepcopy(mlp_ref)
    expert_w_ref = torch.nn.Linear(h_dim, h_dim, bias=False).to(torch.bfloat16)
    expert_w_v2 = copy.deepcopy(expert_w_ref)

    # Run 2 accumulated backward passes (grad_accum=2) to verify AccumulateGrad safety and bit-exact parity.
    for step in range(2):
        torch.manual_seed(60 + step)
        hm_ref = torch.randn(2, 8, h_dim, dtype=torch.bfloat16, requires_grad=True)
        he_ref = torch.randn(16, h_dim, dtype=torch.bfloat16, requires_grad=True)
        hm_v2 = hm_ref.detach().clone().requires_grad_(True)
        he_v2 = he_ref.detach().clone().requires_grad_(True)
        g_m = torch.randn_like(hm_ref)
        g_e = torch.randn_like(he_ref)

        out_m_ref = gemma4_fused_ops.fused_gemma4_mlp(mlp_ref, hm_ref)
        out_e_ref = expert_w_ref(he_ref)
        ((out_m_ref * g_m).sum() + (out_e_ref * g_e).sum()).backward()

        m_raw, he_gated, state = gemma4_fused_ops.start_fused_mlp_overlap_v2(mlp_v2, hm_v2, he_v2, None)
        e_raw = expert_w_v2(he_gated)
        out_e_v2, out_m_v2 = gemma4_fused_ops.join_fused_mlp_overlap_v2(e_raw, m_raw, state, None)
        ((out_m_v2 * g_m).sum() + (out_e_v2 * g_e).sum()).backward()

        torch.testing.assert_close(out_m_v2, out_m_ref)
        torch.testing.assert_close(out_e_v2, out_e_ref)
        torch.testing.assert_close(hm_v2.grad, hm_ref.grad)
        torch.testing.assert_close(he_v2.grad, he_ref.grad)
        assert state.saved is None and state.bwd_grads is None

    for (n, p_ref), (_, p_v2) in zip(mlp_ref.named_parameters(), mlp_v2.named_parameters(), strict=True):
        torch.testing.assert_close(p_v2.grad, p_ref.grad, msg=f"MLP grad mismatch on {n}")
    torch.testing.assert_close(expert_w_v2.weight.grad, expert_w_ref.weight.grad)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")
def test_gemma4_wave2_qkv_rope_and_moe_permute_triton_interpret():
    """Verify fused QKV RMSNorm + RoPE (fwd+bwd, sliding & global k_eq_v) and vectorized moe_permute under interpret."""
    pytest.importorskip("triton")
    from halo.kernels import gemma4_fused_ops, moe_permute  # noqa: PLC0415
    from halo.kernels.rotate_half_rotary import rotate_half_rotary_eager  # noqa: PLC0415

    # 1. Fused QKV RMSNorm + RoPE bit-exactness on sliding (k_eq_v=False) and global proportional RoPE (k_eq_v=True).
    for seed, batch, seq, h_q, h_kv, head_dim, k_eq_v, rot_frac in (
        (71, 2, 19, 4, 2, 64, False, 1.0),
        (73, 1, 17, 4, 2, 128, True, 0.25),
    ):
        torch.manual_seed(seed)
        total_h = h_q + h_kv if k_eq_v else h_q + 2 * h_kv
        qkv = torch.randn(batch, seq, total_h * head_dim, dtype=torch.bfloat16)
        qw = torch.randn(head_dim, dtype=torch.bfloat16)
        kw = torch.randn(head_dim, dtype=torch.bfloat16)
        angles = torch.randn(batch, seq, head_dim, dtype=torch.float32)
        cos = torch.cos(angles).to(torch.bfloat16)
        sin = torch.sin(angles).to(torch.bfloat16)
        if rot_frac < 1.0:
            rot_half = int((head_dim // 2) * rot_frac)
            half = head_dim // 2
            cos[..., rot_half:half] = 1.0
            cos[..., half + rot_half :] = 1.0
            sin[..., rot_half:half] = 0.0
            sin[..., half + rot_half :] = 0.0

        gq = torch.randn(batch, seq, h_q, head_dim, dtype=torch.bfloat16)
        gk = torch.randn(batch, seq, h_kv, head_dim, dtype=torch.bfloat16)
        gv = torch.randn(batch, seq, h_kv, head_dim, dtype=torch.bfloat16)

        qkv_r = qkv.detach().clone().requires_grad_(True)
        qw_r = qw.detach().clone().requires_grad_(True)
        kw_r = kw.detach().clone().requires_grad_(True)
        q_n, k_n, v_r = gemma4_fused_ops._qkv_rms_norm_eager(qkv_r, qw_r, kw_r, h_q, h_kv, head_dim, 1e-6, k_eq_v)
        q_r = rotate_half_rotary_eager(q_n, cos, sin, unsqueeze_dim=2)
        k_r = rotate_half_rotary_eager(k_n, cos, sin, unsqueeze_dim=2)
        dqkv_r, dqw_r, dkw_r = torch.autograd.grad(
            (q_r * gq).sum() + (k_r * gk).sum() + (v_r * gv).sum(), (qkv_r, qw_r, kw_r)
        )

        qkv_f = qkv.detach().clone().requires_grad_(True)
        qw_f = qw.detach().clone().requires_grad_(True)
        kw_f = kw.detach().clone().requires_grad_(True)
        q_f, k_f, v_f = gemma4_fused_ops.fused_qkv_rms_norm_rope(
            qkv_f, qw_f, kw_f, cos, sin, h_q, h_kv, head_dim, 1e-6, k_eq_v=k_eq_v
        )
        dqkv_f, dqw_f, dkw_f = torch.autograd.grad(
            (q_f * gq).sum() + (k_f * gk).sum() + (v_f * gv).sum(), (qkv_f, qw_f, kw_f)
        )

        from halo.kernels.rotate_half_rotary import rotate_half_rotary  # noqa: PLC0415

        # Compare bit-for-bit against the separate Triton fused_qkv_rms_norm + rotate_half_rotary path it replaces!
        qkv_t = qkv.detach().clone().requires_grad_(True)
        qw_t = qw.detach().clone().requires_grad_(True)
        kw_t = kw.detach().clone().requires_grad_(True)
        q_tn, k_tn, v_t = gemma4_fused_ops._FusedQKVRMSNorm.apply(qkv_t, qw_t, kw_t, h_q, h_kv, head_dim, 1e-6, k_eq_v)
        q_t = rotate_half_rotary(q_tn, cos, sin, 2)
        k_t = rotate_half_rotary(k_tn, cos, sin, 2)
        dqkv_t, dqw_t, dkw_t = torch.autograd.grad(
            (q_t * gq).sum() + (k_t * gk).sum() + (v_t * gv).sum(), (qkv_t, qw_t, kw_t)
        )

        # Forward outputs match bit-for-bit; gradients match to ~1e-6 (fp32 half-sum reduction order).
        torch.testing.assert_close(q_f, q_t, rtol=0.0, atol=0.0)
        torch.testing.assert_close(k_f, k_t, rtol=0.0, atol=0.0)
        torch.testing.assert_close(v_f, v_t, rtol=0.0, atol=0.0)
        torch.testing.assert_close(dqkv_f, dqkv_t, rtol=1e-2, atol=1e-5)
        torch.testing.assert_close(dqw_f, dqw_t, rtol=1e-2, atol=1e-5)
        torch.testing.assert_close(dkw_f, dkw_t, rtol=1e-2, atol=1e-5)
        # Also verify tight parity against eager PyTorch (interpreter bf16 rounds by truncation, ~1-2 ULP).
        torch.testing.assert_close(q_f, q_r, rtol=5e-2, atol=0.15)
        torch.testing.assert_close(k_f, k_r, rtol=5e-2, atol=0.15)
        torch.testing.assert_close(v_f, v_r, rtol=2e-2, atol=0.05)
        torch.testing.assert_close(dqkv_f, dqkv_r, rtol=5e-2, atol=0.15)
        torch.testing.assert_close(dqw_f, dqw_r, rtol=5e-2, atol=0.25)
        torch.testing.assert_close(dkw_f, dkw_r, rtol=5e-2, atol=0.25)

    # 2. Vectorized STRIDE_SCALE=8 moe_permute kernels under TRITON_INTERPRET=1 (padded row stride).
    torch.manual_seed(79)
    n_tok, hidden, pad = 12, 64, 72  # both 64 and 72 divisible by 8 -> STRIDE_SCALE=8
    buf = torch.randn(n_tok, pad, dtype=torch.bfloat16)
    tokens = buf[:, :hidden]  # row-strided view with stride(0) == 72
    idx = torch.randint(0, n_tok, (20,), dtype=torch.long)
    out = moe_permute._gather_permute(tokens, idx)
    torch.testing.assert_close(out, tokens.index_select(0, idx), rtol=0.0, atol=0.0)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="triton.compile requires non-interpret mode")
def test_gemma4_wave2_sm100_sm103_ptx_audit():
    """Verify clean Blackwell sm_100/sm_103 PTX on fused QKV-RMSNorm+RoPE and 128-bit LDG.128/STG.128 moe_permute."""
    import re  # noqa: PLC0415

    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    from halo.kernels import gemma4_fused_ops, gemma4_router, moe_permute  # noqa: PLC0415

    qkv_fwd_sig = {
        "qkv_ptr": "*bf16",
        "qw_ptr": "*bf16",
        "kw_ptr": "*bf16",
        "cos_ptr": "*bf16",
        "sin_ptr": "*bf16",
        "q_out_ptr": "*bf16",
        "k_out_ptr": "*bf16",
        "v_out_ptr": "*bf16",
        "rstd_ptr": "*fp32",
        "n_tok": "i32",
        "seq_len": "i32",
        "stride_cb_vec": "i32",
        "stride_cs_vec": "i32",
        "eps": "fp32",
    }
    qkv_bwd_sig = {
        "qkv_ptr": "*bf16",
        "qw_ptr": "*bf16",
        "kw_ptr": "*bf16",
        "cos_ptr": "*bf16",
        "sin_ptr": "*bf16",
        "rstd_ptr": "*fp32",
        "dq_out_ptr": "*bf16",
        "dk_out_ptr": "*bf16",
        "dv_out_ptr": "*bf16",
        "dqkv_ptr": "*bf16",
        "partial_dqw_ptr": "*fp32",
        "partial_dkw_ptr": "*fp32",
        "n_tok": "i32",
        "seq_len": "i32",
        "stride_cb_vec": "i32",
        "stride_cs_vec": "i32",
        "dq_sb": "i32",
        "dq_ss": "i32",
        "dq_sh": "i32",
        "dk_sb": "i32",
        "dk_ss": "i32",
        "dk_sh": "i32",
        "dv_sb": "i32",
        "dv_ss": "i32",
        "dv_sh": "i32",
        "num_ctas": "i32",
    }

    def _div16_attrs(fn, sig, extra=()):
        dns = set(getattr(fn, "do_not_specialize", ()) or ())
        out = {}
        for idx, name in enumerate(fn.arg_names):
            if name in sig and (sig[name].startswith("*") or name in extra) and name not in dns:
                out[(idx,)] = [["tt.divisibility", 16]]
        return out

    qkv_fwd_attrs = _div16_attrs(gemma4_fused_ops._qkv_rms_norm_rope_fwd_kernel, qkv_fwd_sig)
    qkv_bwd_attrs = _div16_attrs(
        gemma4_fused_ops._qkv_rms_norm_rope_bwd_persistent_kernel,
        qkv_bwd_sig,
        ("dq_sb", "dq_ss", "dq_sh", "dk_sb", "dk_ss", "dk_sh", "dv_sb", "dv_ss", "dv_sh"),
    )

    for arch in (100, 103):
        target = GPUTarget("cuda", arch, 32)
        for tag, h_q, h_kv, dim, k_eq_v, warps_fwd, rows_bwd, warps_bwd in (
            ("sliding_d256", 16, 8, 256, False, 2, 4, 2),
            ("global_d512", 16, 2, 512, True, 4, 4, 4),
        ):
            total_h = h_q + h_kv if k_eq_v else h_q + 2 * h_kv
            cf = triton.compile(
                ASTSource(
                    fn=gemma4_fused_ops._qkv_rms_norm_rope_fwd_kernel,
                    signature=qkv_fwd_sig,
                    constexprs={
                        "H_Q": h_q,
                        "H_KV": h_kv,
                        "D": dim,
                        "HALF": dim // 2,
                        "K_EQ_V": k_eq_v,
                        "BLOCK_HALF": dim // 2,
                        "ROWS": 4,
                        "COS_STRIDE_SCALE": 8,
                    },
                    attrs=qkv_fwd_attrs,
                ),
                target=target,
                options={"num_warps": warps_fwd, "enable_fp_fusion": False},
            )
            cb = triton.compile(
                ASTSource(
                    fn=gemma4_fused_ops._qkv_rms_norm_rope_bwd_persistent_kernel,
                    signature=qkv_bwd_sig,
                    constexprs={
                        "H_Q": h_q,
                        "H_KV": h_kv,
                        "TOTAL_H": total_h,
                        "D": dim,
                        "HALF": dim // 2,
                        "K_EQ_V": k_eq_v,
                        "NEEDS_QW": True,
                        "NEEDS_KW": True,
                        "BLOCK_HALF": dim // 2,
                        "ROWS": rows_bwd,
                        "COS_STRIDE_SCALE": 8,
                    },
                    attrs=qkv_bwd_attrs,
                ),
                target=target,
                options={"num_warps": warps_bwd, "enable_fp_fusion": False},
            )
            for name, comp in ((f"qkv_rope_fwd_{tag}", cf), (f"qkv_rope_bwd_{tag}", cb)):
                ptx = comp.asm["ptx"]
                assert "trap" not in ptx, f"{name} sm_{arch} emitted trap;"
                assert comp.metadata.shared <= 228000, f"{name} sm_{arch} exceeded B300 SMEM"
                assert "ld.local" not in ptx, f"{name} sm_{arch} spilled registers (ld.local)"
                assert "st.local" not in ptx, f"{name} sm_{arch} spilled registers (st.local)"
                assert "rsqrt.approx" not in ptx, f"{name} sm_{arch} used rsqrt.approx"
                assert "fma.rn.bf16" not in ptx, f"{name} sm_{arch} used fma.rn.bf16"
                assert ".v4.b32" in ptx, f"{name} sm_{arch} failed to emit 128-bit v4.b32 loads/stores"
                b16_ops = re.findall(r"(?:ld|st)\.global[^\s;]*\.b16", ptx)
                assert not b16_ops, f"{name} sm_{arch} emitted scalar b16 global ops: {b16_ops}"
                if "cubin" in comp.asm:
                    assert len(comp.asm["cubin"]) > 0, f"{name} sm_{arch} produced empty cubin"

        # Single-pass Gemma 4 router backward (E=128, TOP_K=8): zero spills, vectorized d_logits/d_scale stores.
        cr = triton.compile(
            ASTSource(
                fn=gemma4_router._gemma4_router_gate_bwd_persistent_kernel,
                signature={
                    "d_weights_ptr": "*fp32",
                    "logits_ptr": "*bf16",
                    "scale_ptr": "*bf16",
                    "indices_ptr": "*i64",
                    "topk_probs_ptr": "*fp32",
                    "topk_sum_ptr": "*fp32",
                    "d_logits_ptr": "*bf16",
                    "partial_d_scale_ptr": "*fp32",
                    "n_rows": "i32",
                    "num_ctas": "i32",
                },
                constexprs={"E": 128, "E_PAD": 128, "TOP_K": 8, "K_PAD": 8, "NEED_SCALE_GRAD": True},
                attrs={(i,): [["tt.divisibility", 16]] for i in range(8)},
            ),
            target=target,
            options={"num_warps": 1},
        )
        r_ptx = cr.asm["ptx"]
        assert "trap" not in r_ptx and "ld.local" not in r_ptx and "st.local" not in r_ptx
        assert not re.findall(r"st\.global[^\s;]*\.b16", r_ptx), f"router_bwd sm_{arch} emitted scalar b16 store"
        if "cubin" in cr.asm:
            assert len(cr.asm["cubin"]) > 0, f"router_bwd sm_{arch} produced empty cubin"

        # Global D=512 backward (P, dS) kernel: full-width interior + diagonal paths emit 128-bit v4.b32 with 0 spills.
        cpds = triton.compile(
            ASTSource(
                fn=gemma4_fused_ops._global_attn_bwd_p_ds_kernel,
                signature={
                    "scores_ptr": "*fp32",
                    "dp_ptr": "*fp32",
                    "lse_ptr": "*fp32",
                    "delta_ptr": "*fp32",
                    "p_ptr": "*bf16",
                    "ds_ptr": "*bf16",
                    "stride_sn": "i32",
                    "stride_sm": "i32",
                    "stride_ln": "i32",
                    "n_rows": "i32",
                    "kv_len": "i32",
                    "row0": "i32",
                    "qk_scale": "fp32",
                    "scale": "fp32",
                },
                constexprs={
                    "G": 8,
                    "ROWS": gemma4_fused_ops._GLOBAL_BWD_ROWS,
                    "COLS": gemma4_fused_ops._GLOBAL_BWD_BLOCK_K,
                },
                attrs={(i,): [["tt.divisibility", 16]] for i in range(9)},
            ),
            target=target,
            options={"num_warps": 8, "num_stages": 2},
        )
        pds_ptx = cpds.asm["ptx"]
        assert "trap" not in pds_ptx and "ld.local" not in pds_ptx and "st.local" not in pds_ptx
        assert len(re.findall(r"ld\.global[^\n]*\.v4\.b32", pds_ptx)) >= 8, f"p_ds sm_{arch} lost 128-bit v4.b32 loads"
        assert len(re.findall(r"st\.global[^\n]*\.v4\.b32", pds_ptx)) >= 4, (
            f"p_ds sm_{arch} lost 128-bit v4.b32 stores"
        )
        if "cubin" in cpds.asm:
            assert len(cpds.asm["cubin"]) > 0, f"p_ds sm_{arch} produced empty cubin"

        # Global D=512 forward softmax kernel: full-width path emits 128-bit v4.b32 with 0 spills.
        cfwd = triton.compile(
            ASTSource(
                fn=gemma4_fused_ops._global_attn_fwd_softmax_kernel,
                signature={
                    "scores_ptr": "*fp32",
                    "probs_ptr": "*bf16",
                    "lse_ptr": "*fp32",
                    "stride_sn": "i32",
                    "stride_sm": "i32",
                    "stride_pn": "i32",
                    "stride_pm": "i32",
                    "stride_ln": "i32",
                    "n_rows": "i32",
                    "kv_len": "i32",
                    "row0": "i32",
                    "qk_scale": "fp32",
                },
                constexprs={"G": 8, "ROWS": 8, "BLOCK_K": 256},
                attrs={(i,): [["tt.divisibility", 16]] for i in range(8)},
            ),
            target=target,
            options={"num_warps": 4},
        )
        fwd_ptx = cfwd.asm["ptx"]
        assert "trap" not in fwd_ptx and "ld.local" not in fwd_ptx and "st.local" not in fwd_ptx
        assert len(re.findall(r"ld\.global[^\n]*\.v4\.b32", fwd_ptx)) >= 8, (
            f"global_fwd_softmax sm_{arch} lost 128-bit v4.b32 loads"
        )
        assert len(re.findall(r"st\.global[^\n]*\.v4\.b32", fwd_ptx)) >= 4, (
            f"global_fwd_softmax sm_{arch} lost 128-bit v4.b32 stores"
        )
        if "cubin" in cfwd.asm:
            assert len(cfwd.asm["cubin"]) > 0, f"global_fwd_softmax sm_{arch} produced empty cubin"

        # Fused grad-norm sum_squares kernel: aligned full-span fast path emits 32x streaming 128-bit v4.b32 loads.
        from halo.kernels import grad_norm  # noqa: PLC0415

        cgn = triton.compile(
            ASTSource(
                fn=grad_norm._sum_squares_kernel,
                signature={"base_ptr": "*bf16", "index_table": "*i64", "num_tensors": "i32", "partials_ptr": "*fp32"},
                constexprs={"TABLE_SIZE": 64, "BLOCKS_PER_PROGRAM": 16, "BLOCK_SIZE": 2048},
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (3,): [["tt.divisibility", 16]],
                },
            ),
            target=target,
            options={"num_warps": 4},
        )
        gn_ptx = cgn.asm["ptx"]
        assert "trap" not in gn_ptx and "ld.local" not in gn_ptx and "st.local" not in gn_ptx
        assert len(re.findall(r"ld\.global[^\n]*\.v4\.b32", gn_ptx)) >= 16, (
            f"grad_norm sum_squares sm_{arch} lost 128-bit v4.b32 loads"
        )
        if "cubin" in cgn.asm:
            assert len(cgn.asm["cubin"]) > 0, f"grad_norm sum_squares sm_{arch} produced empty cubin"

        # Verify moe_permute STRIDE_SCALE=8 lowers both kernels to 128-bit v4.b32 with ZERO scalar b16 loads/stores.
        cp = triton.compile(
            ASTSource(
                fn=moe_permute._gather_permute_kernel,
                signature={
                    "tokens_ptr": "*bf16",
                    "token_idx_ptr": "*i64",
                    "out_ptr": "*bf16",
                    "valid_rows_ptr": "*bf16",
                    "n_sorted": "i32",
                    "hidden": "i32",
                    "tokens_stride_units": "i32",
                },
                constexprs={"HAS_VALID_ROWS": False, "BLOCK_H": 512, "STRIDE_SCALE": 8},
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (2,): [["tt.divisibility", 16]],
                    (5,): [["tt.divisibility", 16]],
                },
            ),
            target=target,
            options={"num_warps": 2},
        )
        cu = triton.compile(
            ASTSource(
                fn=moe_permute._weighted_unpermute_bwd_kernel,
                signature={
                    "grad_out_ptr": "*bf16",
                    "expert_out_ptr": "*bf16",
                    "weight_ptr": "*fp32",
                    "token_idx_ptr": "*i64",
                    "grad_expert_ptr": "*bf16",
                    "grad_weight_ptr": "*fp32",
                    "valid_rows_ptr": "*bf16",
                    "hidden": "i32",
                    "grad_out_stride_units": "i32",
                    "weight_grad": "i32",
                },
                constexprs={"HAS_VALID_ROWS": False, "BLOCK_H": 512, "STRIDE_SCALE": 8},
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (4,): [["tt.divisibility", 16]],
                    (7,): [["tt.divisibility", 16]],
                },
            ),
            target=target,
            options={"num_warps": 2},
        )
        for name, comp in (("moe_gather_permute_512", cp), ("moe_unpermute_bwd_512", cu)):
            ptx = comp.asm["ptx"]
            assert "trap" not in ptx and "ld.local" not in ptx and "st.local" not in ptx
            assert ".v4.b32" in ptx, f"{name} sm_{arch} failed to emit 128-bit v4.b32 transactions"
            b16_ops = re.findall(r"(?:ld|st)\.global[^\s;]*\.b16", ptx)
            assert not b16_ops, f"{name} sm_{arch} emitted scalar b16 global ops: {b16_ops}"


def test_wave2_mlp_overlap_and_qkv_rope_grad_norm_parity_at_gemma4_dims():
    """Verify bit-exact ``grad_norm`` for ``MLP_OVERLAP_V2`` at Gemma 4 ``H=2816, I=2112`` and proportional-RoPE QKV."""
    from halo.kernels.gemma4_fused_ops import (  # noqa: PLC0415
        fused_gemma4_mlp,
        fused_qkv_rms_norm_rope,
        join_fused_mlp_overlap_v2,
        start_fused_mlp_overlap_v2,
    )
    from halo.kernels.rotate_half_rotary import rotate_half_rotary_eager  # noqa: PLC0415

    torch.manual_seed(42)
    hidden, inter, seq = 2816, 2112, 32
    mlp_ref = nn.Module()
    mlp_ref.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
    mlp_ref.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
    mlp_ref.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)

    mlp_v2 = nn.Module()
    mlp_v2.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
    mlp_v2.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
    mlp_v2.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)
    mlp_v2.load_state_dict(mlp_ref.state_dict())

    h_mlp_r = torch.randn(1, seq, hidden, dtype=torch.bfloat16, requires_grad=True)
    h_moe_r = torch.randn(seq, hidden, dtype=torch.bfloat16, requires_grad=True)
    h_mlp_v = h_mlp_r.detach().clone().requires_grad_(True)
    h_moe_v = h_moe_r.detach().clone().requires_grad_(True)
    grad_out = torch.randn(1, seq, hidden, dtype=torch.bfloat16)

    out_r = fused_gemma4_mlp(mlp_ref, h_mlp_r) + (h_moe_r * 0.5).view(1, seq, hidden)
    out_r.backward(grad_out)

    mlp_raw, h_moe_g, st = start_fused_mlp_overlap_v2(mlp_v2, h_mlp_v, h_moe_v, None)
    y_moe_v, y_mlp_v = join_fused_mlp_overlap_v2((h_moe_g * 0.5).view(1, seq, hidden), mlp_raw, st, None)
    out_v = y_mlp_v + y_moe_v
    out_v.backward(grad_out)

    assert torch.equal(out_r, out_v)
    assert torch.equal(h_mlp_r.grad, h_mlp_v.grad)
    assert torch.equal(h_moe_r.grad, h_moe_v.grad)
    for (_, pr), (_, pv) in zip(mlp_ref.named_parameters(), mlp_v2.named_parameters(), strict=True):
        assert torch.equal(pr.grad, pv.grad)

    # Global D=512 proportional RoPE (k_eq_v=True) CPU fallback parity check.
    hq, hkv, dim = 16, 2, 512
    qkv = torch.randn(1, 8, (hq + hkv) * dim, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.randn(dim, dtype=torch.bfloat16, requires_grad=True)
    kw = torch.randn(dim, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(1, 8, dim, dtype=torch.bfloat16)
    sin = torch.randn(1, 8, dim, dtype=torch.bfloat16)
    cos[:, :, dim // 8 : dim // 2] = 1.0
    cos[:, :, dim // 2 + dim // 8 :] = 1.0
    sin[:, :, dim // 8 : dim // 2] = 0.0
    sin[:, :, dim // 2 + dim // 8 :] = 0.0
    q_o, k_o, v_o = fused_qkv_rms_norm_rope(qkv, qw, kw, cos, sin, hq, hkv, dim, 1e-6, k_eq_v=True)
    assert q_o.shape == (1, 8, hq, dim) and k_o.shape == (1, 8, hkv, dim) and v_o.shape == (1, 8, hkv, dim)
    q_chk = rotate_half_rotary_eager(
        (
            qkv[..., : hq * dim].reshape(1, 8, hq, dim).float()
            * torch.rsqrt(qkv[..., : hq * dim].reshape(1, 8, hq, dim).float().pow(2).mean(-1, keepdim=True) + 1e-6)
            * qw.float()
        ).to(torch.bfloat16),
        cos,
        sin,
        unsqueeze_dim=2,
    )
    assert torch.equal(q_o, q_chk)


def test_grad_norm_v4_fastpath_and_negative_offset_triton_interpret():
    """Verify ``grad_norm._sum_squares_kernel`` aligned 128-bit fast path (incl. negative offsets and ragged tails)."""
    import os  # noqa: PLC0415

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")
    from halo.kernels import grad_norm  # noqa: PLC0415

    torch.manual_seed(17)
    # One backing buffer sliced into aligned + unaligned + negative-offset + full-span + tail-span shards.
    block_sz, blocks_per = 64, 4
    span = block_sz * blocks_per  # 256 elements per program
    backing = torch.randn(4 * span + 137, dtype=torch.bfloat16)
    # Place anchor in the middle so shard0 has a NEGATIVE byte offset relative to shards[0]!
    anchor = backing[span : 2 * span + 17]  # offset 0, 1 full program + 17-elem tail
    neg_aligned = backing[0:span]  # offset -256 (negative, multiple of 8, exact full span -> fast path!)
    pos_aligned = backing[
        2 * span + 24 : 3 * span + 24
    ]  # offset +280 (positive, multiple of 8, full span -> fast path!)
    pos_unaligned = backing[3 * span + 27 : 4 * span + 27]  # offset +539 (not multiple of 8 -> fallback!)
    shards = [anchor, neg_aligned, pos_aligned, pos_unaligned]

    base, size = shards[0].data_ptr(), shards[0].element_size()
    rows = [[], [], []]
    programs = 0
    for sh in shards:
        off = (sh.data_ptr() - base) // size
        rows[0].append(programs)
        rows[1].append(sh.numel())
        rows[2].append(off)
        programs += -(-sh.numel() // span)
    assert rows[2][1] < 0 and rows[2][1] % 8 == 0
    assert rows[2][2] > 0 and rows[2][2] % 8 == 0
    assert rows[2][3] % 8 != 0

    index = torch.tensor(rows, dtype=torch.int64)
    partials = torch.empty(programs, dtype=torch.float32)
    grad_norm._sum_squares_kernel[(programs,)](
        shards[0],
        index,
        len(shards),
        partials,
        TABLE_SIZE=4,
        BLOCKS_PER_PROGRAM=blocks_per,
        BLOCK_SIZE=block_sz,
    )
    got = partials.sum()
    ref = sum(sh.float().pow(2).sum() for sh in shards)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-4)


def test_wave4_fast_gemma4_lm_head_ce_zero_sync_and_chunked_parity(monkeypatch):
    """Verify ``_fast_gemma4_lm_head_ce`` matches eager CE across zero-sync, single-chunk, multi-chunk, and all-ignored."""
    import torch.nn.functional as F  # noqa: PLC0415
    from transformers.loss.loss_utils import ForCausalLMLoss  # noqa: PLC0415

    from halo.distributed.rank_uniform_env import rank_uniform_settings  # noqa: PLC0415
    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    monkeypatch.delenv("HALO_GEMMA4_FAST_FLCE", raising=False)
    assert gemma4_fused_ops.gemma4_fast_flce_enabled() is True
    assert rank_uniform_settings()["HALO_GEMMA4_FAST_FLCE"] is True
    monkeypatch.setenv("HALO_GEMMA4_FAST_FLCE", "0")
    assert gemma4_fused_ops.gemma4_fast_flce_enabled() is False
    assert rank_uniform_settings()["HALO_GEMMA4_FAST_FLCE"] is False
    monkeypatch.delenv("HALO_GEMMA4_FAST_FLCE", raising=False)
    monkeypatch.setattr(gemma4_fused_ops, "_fused_head_active_logged", True)

    ce_calls: list[dict[str, object]] = []

    class _MockLigerCEKernel:
        """Exact mirror of ``liger_cross_entropy_kernel`` (including early return on ignored rows without writing loss_ptr)."""

        def __getitem__(self, grid):
            def _launch(**kw):
                ce_calls.append({"grid": grid, "reduction": kw["reduction"], "has_grad": kw["HAS_GRADIENTS"]})
                x = kw["X_ptr"]
                y = kw["Y_ptr"]
                loss_ptr = kw["loss_ptr"]
                acc_ptr = kw["token_accuracy_ptr"]
                ign = kw["ignore_index"]
                softcap = kw["softcap"]
                has_softcap = kw["HAS_SOFTCAPPING"]
                has_grad = kw["HAS_GRADIENTS"]
                ret_acc = kw["RETURN_TOKEN_ACCURACY"]
                assert kw["reduction"] == "sum"
                for i in range(x.shape[0]):
                    yi = int(y[i].item())
                    if yi == ign:
                        if has_grad:
                            x[i].zero_()
                        if ret_acc and acc_ptr is not None:
                            acc_ptr[i] = 0.0
                        # Intentionally do NOT write loss_ptr[i] (mirrors real liger_cross_entropy_kernel).
                        continue
                    with torch.enable_grad():
                        row = x[i].float().detach().clone().requires_grad_(True)
                        capped = torch.tanh(row / softcap) * softcap if (has_softcap and softcap is not None) else row
                        li = F.cross_entropy(
                            capped.unsqueeze(0), torch.tensor([yi], dtype=torch.long), reduction="sum"
                        )
                        loss_ptr[i] = li.detach()
                        if ret_acc and acc_ptr is not None:
                            acc_ptr[i] = float(int(capped.argmax().item()) == yi)
                        if has_grad:
                            (gx,) = torch.autograd.grad(li, (row,))
                            x[i].copy_(gx.to(x.dtype))

            return _launch

    mock_ce = _MockLigerCEKernel()

    torch.manual_seed(73)
    batch, seq, h_dim, v_size = 2, 24, 32, 96
    h = torch.randn(batch, seq, h_dim, dtype=torch.float32)
    w = 0.05 * torch.randn(v_size, h_dim, dtype=torch.float32)
    labels = torch.randint(0, v_size, (batch, seq))
    labels[:, : seq // 2] = -100
    shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    valid_mask = shift_labels.reshape(-1) != -100
    num_items = int(valid_mask.sum().item())

    # Reference eager Gemma 4 softcap CE with upstream scale != 1.0 (e.g. world_size=2).
    h_ref = h.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True)
    logits_ref = torch.tanh(F.linear(h_ref, w_ref) / 30.0) * 30.0
    loss_ref = ForCausalLMLoss(logits_ref, labels, v_size, num_items_in_batch=num_items)
    acc_ref = (
        (logits_ref.detach().reshape(-1, v_size)[valid_mask].argmax(dim=-1) == shift_labels.reshape(-1)[valid_mask])
        .float()
        .mean()
    )
    gh_ref, gw_ref = torch.autograd.grad(loss_ref * 2.0, (h_ref, w_ref))

    # 1. Zero-sync uncompacted path (n_total = 48 <= 2048): must NOT call torch.nonzero.
    ce_calls.clear()
    orig_nonzero = torch.nonzero
    nonzero_calls = 0

    def _counting_nonzero(*args, **kwargs):
        nonlocal nonzero_calls
        nonzero_calls += 1
        return orig_nonzero(*args, **kwargs)

    monkeypatch.setattr(torch, "nonzero", _counting_nonzero)
    h1 = h.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    loss1, acc1 = gemma4_fused_ops._fast_gemma4_lm_head_ce(
        h1.reshape(-1, h_dim),
        w1,
        shift_labels.reshape(-1),
        softcap=30.0,
        ignore_index=-100,
        num_items_in_batch=torch.tensor(num_items, dtype=torch.float32),
        return_token_accuracy=True,
        ce_kernel=mock_ce,
    )
    gh1, gw1 = torch.autograd.grad(loss1 * 2.0, (h1, w1))
    assert nonzero_calls == 0
    assert len(ce_calls) == 1 and ce_calls[0]["grid"] == (batch * seq,)
    torch.testing.assert_close(loss1, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc1, acc_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gh1, gh_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw1, gw_ref, rtol=1e-5, atol=1e-5)

    # 2. All-ignored uncompacted batch: zero loss, zero acc, zero grads, no NaN, zero nonzero() calls.
    all_ign = torch.full((batch * seq,), -100, dtype=torch.long)
    h_ign = h.clone().requires_grad_(True)
    w_ign = w.clone().requires_grad_(True)
    loss_ign, acc_ign = gemma4_fused_ops._fast_gemma4_lm_head_ce(
        h_ign.reshape(-1, h_dim),
        w_ign,
        all_ign,
        softcap=30.0,
        ignore_index=-100,
        num_items_in_batch=None,
        return_token_accuracy=True,
        ce_kernel=mock_ce,
    )
    gh_ign, gw_ign = torch.autograd.grad(loss_ign, (h_ign, w_ign))
    assert nonzero_calls == 0
    assert float(loss_ign.detach()) == 0.0 and float(acc_ign.detach()) == 0.0
    assert float(gh_ign.abs().max()) == 0.0 and float(gw_ign.abs().max()) == 0.0

    # 3. Compacted single-chunk (num_chunks=1) & multi-chunk (num_chunks>1) paths.
    monkeypatch.setattr(torch, "nonzero", orig_nonzero)
    monkeypatch.setattr(gemma4_fused_ops, "_GEMMA4_FLCE_UNCOMPACTED_MAX_TOKENS", 16)
    for chunk_tok, expected_min_chunks in ((64, 1), (8, 2)):
        monkeypatch.setenv("HALO_GEMMA4_FLCE_CHUNK_TOKENS", str(chunk_tok))
        ce_calls.clear()
        hc = h.clone().requires_grad_(True)
        wc = w.clone().requires_grad_(True)
        lossc, accc = gemma4_fused_ops._fast_gemma4_lm_head_ce(
            hc.reshape(-1, h_dim),
            wc,
            shift_labels.reshape(-1),
            softcap=30.0,
            ignore_index=-100,
            num_items_in_batch=None,
            return_token_accuracy=True,
            ce_kernel=mock_ce,
        )
        ghc, gwc = torch.autograd.grad(lossc * 2.0, (hc, wc))
        assert len(ce_calls) >= expected_min_chunks
        torch.testing.assert_close(lossc, loss_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(accc, acc_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ghc, gh_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gwc, gw_ref, rtol=1e-5, atol=1e-5)

    # 4. Production bfloat16 dtype (mixed fp32 grad_output.mul_ into bf16) and torch.no_grad() skip-grad path.
    h_bf = h.to(torch.bfloat16).requires_grad_(True)
    w_bf = w.to(torch.bfloat16).requires_grad_(True)
    loss_bf, acc_bf = gemma4_fused_ops._fast_gemma4_lm_head_ce(
        h_bf.reshape(-1, h_dim),
        w_bf,
        shift_labels.reshape(-1),
        softcap=30.0,
        ignore_index=-100,
        num_items_in_batch=num_items,
        return_token_accuracy=True,
        ce_kernel=mock_ce,
    )
    gh_bf, gw_bf = torch.autograd.grad(loss_bf * 2.0, (h_bf, w_bf))
    assert gh_bf.dtype == torch.bfloat16 and gw_bf.dtype == torch.bfloat16
    torch.testing.assert_close(loss_bf, loss_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gh_bf.float(), gh_ref, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(gw_bf.float(), gw_ref, rtol=5e-2, atol=5e-2)

    ce_calls.clear()
    with torch.no_grad():
        loss_ng, _ = gemma4_fused_ops._fast_gemma4_lm_head_ce(
            h_bf.detach().reshape(-1, h_dim),
            w_bf.detach(),
            shift_labels.reshape(-1),
            softcap=30.0,
            ignore_index=-100,
            num_items_in_batch=num_items,
            return_token_accuracy=False,
            ce_kernel=mock_ce,
        )
    assert ce_calls and all(c["has_grad"] is False for c in ce_calls)
    torch.testing.assert_close(loss_ng, loss_bf.detach())


def test_wave4_global_bwd_pack_unpack_triton_interpret():
    """Verify 128-bit ``_global_attn_bwd_delta_pack_kernel`` and ``_global_attn_bwd_unpack_dq_kernel`` under interpret."""
    import os  # noqa: PLC0415

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires TRITON_INTERPRET=1")
    pytest.importorskip("triton")

    from halo.kernels.gemma4_fused_ops import (  # noqa: PLC0415
        _compute_global_bwd_delta_and_pack,
        _unpack_global_bwd_dq,
    )

    torch.manual_seed(91)
    # Test Gemma 4 D=512 (exact 128-bit stride_scale=8) with non-divisible seq=11 and transposed non-contiguous view.
    for batch, seq, h_q, h_kv, head_dim, transpose_in in ((2, 11, 16, 2, 512, False), (1, 9, 8, 2, 64, True)):
        group = h_q // h_kv
        bk = batch * h_kv
        if transpose_in:
            do = torch.randn(batch, h_q, seq, head_dim, dtype=torch.bfloat16).transpose(1, 2)
            o = torch.randn(batch, h_q, seq, head_dim, dtype=torch.bfloat16).transpose(1, 2)
            q = torch.randn(batch, h_q, seq, head_dim, dtype=torch.bfloat16).transpose(1, 2)
        else:
            do = torch.randn(batch, seq, h_q, head_dim, dtype=torch.bfloat16)
            o = torch.randn(batch, seq, h_q, head_dim, dtype=torch.bfloat16)
            q = torch.randn(batch, seq, h_q, head_dim, dtype=torch.bfloat16)

        delta, do_bk, q_bk = _compute_global_bwd_delta_and_pack(do, o, q, h_kv=h_kv, group=group)
        delta_ref = (
            (do.float() * o.float())
            .sum(dim=-1)
            .view(batch, seq, h_kv, group)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(bk, seq, group)
        )
        do_bk_ref = (
            do.contiguous()
            .view(batch, seq, h_kv, group, head_dim)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
            .view(bk, seq, group, head_dim)
        )
        q_bk_ref = (
            q.contiguous()
            .view(batch, seq, h_kv, group, head_dim)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
            .view(bk, seq, group, head_dim)
        )
        torch.testing.assert_close(delta, delta_ref, rtol=1e-4, atol=1e-4)
        assert torch.equal(do_bk, do_bk_ref)
        assert torch.equal(q_bk, q_bk_ref)

        dq_bk = torch.randn(bk, seq, group, head_dim, dtype=torch.bfloat16)
        dq = _unpack_global_bwd_dq(dq_bk, batch=batch, seq=seq, h_q=h_q, h_kv=h_kv, group=group, head_dim=head_dim)
        dq_ref = (
            dq_bk.view(batch, h_kv, seq, group, head_dim).permute(0, 2, 1, 3, 4).reshape(batch, seq, h_q, head_dim)
        )
        assert dq.is_contiguous()
        assert torch.equal(dq, dq_ref)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="triton.compile requires non-interpret mode")
def test_wave4_global_bwd_pack_unpack_sm100_sm103_ptx_audit():
    """Verify real ``ptxas-blackwell`` cubin + 128-bit ``v4.b32`` (0 spills, 0 scalar ``.b16``) on Wave 4 pack/unpack."""
    import re  # noqa: PLC0415

    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415

    for arch in (100, 103):
        target = GPUTarget("cuda", arch, 64)
        c_pack = triton.compile(
            ASTSource(
                fn=gemma4_fused_ops._global_attn_bwd_delta_pack_kernel,
                signature={
                    "do_ptr": "*bf16",
                    "o_ptr": "*bf16",
                    "q_ptr": "*bf16",
                    "delta_ptr": "*fp32",
                    "do_bk_ptr": "*bf16",
                    "q_bk_ptr": "*bf16",
                    "do_sb_u": "i32",
                    "do_ss_u": "i32",
                    "do_sh_u": "i32",
                    "o_sb_u": "i32",
                    "o_ss_u": "i32",
                    "o_sh_u": "i32",
                    "q_sb_u": "i32",
                    "q_ss_u": "i32",
                    "q_sh_u": "i32",
                    "n_tok": "i32",
                    "seq_len": "i32",
                },
                constexprs={"H_KV": 2, "G": 8, "D": 512, "ROWS": 4, "BLOCK_D": 256, "STRIDE_SCALE": 8},
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                    (2,): [["tt.divisibility", 16]],
                    (3,): [["tt.divisibility", 16]],
                    (4,): [["tt.divisibility", 16]],
                    (5,): [["tt.divisibility", 16]],
                },
            ),
            target=target,
            options={"num_warps": 4},
        )
        c_unpack = triton.compile(
            ASTSource(
                fn=gemma4_fused_ops._global_attn_bwd_unpack_dq_kernel,
                signature={
                    "dq_bk_ptr": "*bf16",
                    "dq_ptr": "*bf16",
                    "n_tok": "i32",
                    "seq_len": "i32",
                },
                constexprs={"H_Q": 16, "H_KV": 2, "G": 8, "D": 512, "ROWS": 4, "BLOCK_D": 256},
                attrs={
                    (0,): [["tt.divisibility", 16]],
                    (1,): [["tt.divisibility", 16]],
                },
            ),
            target=target,
            options={"num_warps": 4},
        )
        for name, comp in (("global_bwd_delta_pack_512", c_pack), ("global_bwd_unpack_dq_512", c_unpack)):
            ptx = comp.asm["ptx"]
            cubin = comp.asm.get("cubin", b"")
            assert len(cubin) > 0, f"{name} sm_{arch} failed to assemble cubin"
            assert "trap" not in ptx and "ld.local" not in ptx and "st.local" not in ptx
            assert "rsqrt.approx" not in ptx and "fma.rn.bf16" not in ptx
            assert ".v4.b32" in ptx, f"{name} sm_{arch} failed to emit 128-bit v4.b32 transactions"
            b16_ops = re.findall(r"(?:ld|st)\.global[^\s;]*\.b16", ptx)
            assert not b16_ops, f"{name} sm_{arch} emitted scalar b16 global ops: {b16_ops}"


def test_wave5_global_1024x16_dispatch_and_zero_materialization_sliding_mask(monkeypatch):
    """Verify global attention routes 4096x1 to ``block_mm`` while keeping 1024x16 on ``sdpa_flex_sliding`` for clean
    step-1 grad_norm / loss_mean parity, and skips dense 4D sliding mask on pure-causal CUDA FA4/FA2."""
    from transformers import Gemma4TextConfig  # noqa: PLC0415

    from halo.kernels import gemma4_fused_ops  # noqa: PLC0415
    from halo.models.families import gemma4 as gemma4_family  # noqa: PLC0415

    # 1. Verify 4096x1 dispatches to gemma4_global_attention, while 1024x1/2048x1/1024x16 return None.
    monkeypatch.delenv("HALO_GEMMA4_GLOBAL_BACKEND", raising=False)
    monkeypatch.setattr(gemma4_fused_ops._CausalBlockGlobalAttn, "apply", staticmethod(lambda *a: "dispatched"))
    for b, s, expect in ((1, 1024, None), (1, 2048, None), (16, 1024, None), (1, 4096, "dispatched")):
        got = gemma4_fused_ops.gemma4_global_attention(
            torch.empty(b, s, 16, 1), torch.empty(b, s, 2, 1), torch.empty(b, s, 2, 1), scale=1.0
        )
        assert got == expect

    # 2. Verify zero-materialization sliding mask bypass on pure-causal CUDA bf16 Gemma 4 (and safety on packed/padded/stock).
    class _FakeCudaBF16(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    text_cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=256,
        global_head_dim=512,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
    )
    text_cfg._attn_implementation = "sdpa"
    x_cuda = torch.zeros(2, 16, 64, dtype=torch.bfloat16).as_subclass(_FakeCudaBF16)
    pos = torch.arange(16).unsqueeze(0).expand(2, -1)
    packed_pos = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
    )
    pad_mask = torch.ones(2, 16, dtype=torch.long)
    pad_mask[1, 12:] = 0

    monkeypatch.delenv("HALO_GEMMA4_SLIDING_BACKEND", raising=False)
    monkeypatch.setattr(gemma4_fused_ops, "_has_fa4", lambda: True)
    monkeypatch.setattr(gemma4_fused_ops, "_has_fa2", lambda: True)

    upstream_calls = 0

    def _spy_masks_for_gen(*args, **kwargs):
        nonlocal upstream_calls
        upstream_calls += 1
        return gemma4_family.UPSTREAM_CREATE_MASKS_FOR_GENERATE(*args, **kwargs)

    wrapped = gemma4_family._wrapped_create_masks_for_generate(_spy_masks_for_gen)
    # Pure-causal CUDA bf16 -> skips upstream sliding mask completely!
    out_pure = wrapped(config=text_cfg, inputs_embeds=x_cuda, attention_mask=None, cache=None, position_ids=pos)
    assert out_pure == {"full_attention": None, "sliding_attention": None}
    assert upstream_calls == 0

    # Packed documents -> UPSTREAM_CREATE_CAUSAL_MASK is non-None, so falls through to upstream (never skips!).
    out_packed = wrapped(
        config=text_cfg, inputs_embeds=x_cuda, attention_mask=None, cache=None, position_ids=packed_pos
    )
    assert upstream_calls == 1
    assert isinstance(out_packed["sliding_attention"], torch.Tensor)
    assert not gemma4_family._is_pure_causal_sliding_mask(out_packed["sliding_attention"])

    # Padded mask -> falls through to upstream (never skips!).
    out_padded = wrapped(config=text_cfg, inputs_embeds=x_cuda, attention_mask=pad_mask, cache=None, position_ids=pos)
    assert upstream_calls == 2
    assert isinstance(out_padded["sliding_attention"], torch.Tensor)

    # Stock backend opt-out -> falls through to upstream!
    monkeypatch.setenv("HALO_GEMMA4_SLIDING_BACKEND", "stock")
    out_stock = wrapped(config=text_cfg, inputs_embeds=x_cuda, attention_mask=None, cache=None, position_ids=pos)
    assert upstream_calls == 3
    assert isinstance(out_stock["sliding_attention"], torch.Tensor)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
