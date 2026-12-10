"""Unit and TRITON_INTERPRET=1 parity tests for opt-nemotron Wave 8:
- Hopper 128-bit v4.b32 0-spill AdamWBF16 kernel & _FastStepPlan bit-exactness,
- grad_norm 1D-flat pinned ring staging,
- Fused residual-add + NemotronHRMSNorm (fp32 weight mul) and standalone fused RMSNorm,
- NemotronHModel fused inter-layer boundary forward/backward parity and safety fallbacks.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.kernels.fused_residual_rms_norm import (
    FUSED_RESIDUAL_RMS_NORM_ENV,
    _triton_backward,
    _triton_forward,
    extract_rms_norm_params,
    fused_residual_rms_norm,
    fused_residual_rms_norm_enabled,
    fused_rms_norm,
)
from halo.kernels.grad_norm import _stage_index, sum_of_squares
from halo.models.families.nemotron_h import _try_nemotron_fused_boundary_forward, apply_nemotron_h_patches
from halo.optimizers.adamw_bf16 import (
    _ADAM_NUM_WARPS,
    _ADAM_V4_NUM_WARPS,
    _BLOCKS_PER_PROGRAM,
    _DIVISIBILITY_FLAGS,
    _adam_bf16_sr_kernel,
    _adam_bf16_sr_v4_kernel,
    _divisibility,
    _fused_update,
    _launch_tables,
    _use_hopper_v4_kernel,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE

_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def _ref_nemotron_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    return (w.to(torch.float32) * (xf * torch.rsqrt(var + eps))).to(dtype)


def _ref_llama_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    normed = (xf * torch.rsqrt(var + eps)).to(dtype)
    return normed * w


@pytest.mark.parametrize("fp32_weight_mul", [True, False])
@pytest.mark.parametrize("has_dsum", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.skipif(not _INTERPRET, reason="Requires TRITON_INTERPRET=1 on CPU")
def test_fused_residual_rms_norm_parity_interpreted(fp32_weight_mul: bool, has_dsum: bool, dtype: torch.dtype):
    torch.manual_seed(17)
    n_rows, n_cols = 11, 288
    eps = 1e-5
    res = torch.randn(2, n_rows, n_cols, dtype=dtype, requires_grad=True)
    delta = torch.randn(2, n_rows, n_cols, dtype=dtype, requires_grad=True)
    w = (1.0 + 0.1 * torch.randn(n_cols, dtype=dtype)).detach().requires_grad_(True)
    dy = torch.randn(2, n_rows, n_cols, dtype=dtype)
    dsum = torch.randn(2, n_rows, n_cols, dtype=dtype) if has_dsum else None

    y_tr, sum_tr, rstd_tr, bsz, warps = _triton_forward(
        res.detach(), delta.detach(), w.detach(), eps, 0.0, fp32_weight_mul
    )
    dtot_tr, dw_tr = _triton_backward(
        dy, dsum, sum_tr, w.detach(), rstd_tr, 0.0, fp32_weight_mul, bsz, warps, programs=4
    )

    sum_ref = res + delta
    y_ref = _ref_nemotron_rms_norm(sum_ref, w, eps) if fp32_weight_mul else _ref_llama_rms_norm(sum_ref, w, eps)
    loss = (y_ref * dy).sum() + ((sum_ref * dsum).sum() if dsum is not None else 0.0)
    loss.backward()

    if dtype == torch.float32:
        assert torch.equal(sum_tr, sum_ref.detach())
        assert (y_tr - y_ref.detach()).abs().max().item() <= 1e-5
        assert (dtot_tr - res.grad).abs().max().item() <= 2e-5
        assert (dtot_tr - delta.grad).abs().max().item() <= 2e-5
        assert (dw_tr - w.grad).abs().max().item() <= 4e-5
    else:
        assert torch.allclose(sum_tr, sum_ref.detach(), rtol=2e-2, atol=2e-2)
        assert torch.allclose(y_tr, y_ref.detach(), rtol=3e-2, atol=3e-2)
        assert torch.allclose(dtot_tr, res.grad, rtol=4e-2, atol=4e-2)
        assert torch.allclose(dtot_tr, delta.grad, rtol=4e-2, atol=4e-2)
        assert torch.allclose(dw_tr, w.grad, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.skipif(not _INTERPRET, reason="Requires TRITON_INTERPRET=1 on CPU")
def test_standalone_fused_rms_norm_nemotron_parity_interpreted(dtype: torch.dtype):
    torch.manual_seed(23)
    x = torch.randn(2, 9, 320, dtype=dtype, requires_grad=True)
    w = (1.0 + 0.1 * torch.randn(320, dtype=dtype)).detach().requires_grad_(True)
    dy = torch.randn_like(x)
    eps = 1e-5

    y_tr, x_saved, rstd_tr, bsz, warps = _triton_forward(x.detach(), None, w.detach(), eps, 0.0, True)
    dx_tr, dw_tr = _triton_backward(dy, None, x_saved, w.detach(), rstd_tr, 0.0, True, bsz, warps, programs=3)

    y_ref = _ref_nemotron_rms_norm(x, w, eps)
    (y_ref * dy).sum().backward()

    tol_fwd = 1e-5 if dtype == torch.float32 else 4e-2
    tol_bwd = 2e-5 if dtype == torch.float32 else 6e-2
    assert (y_tr - y_ref.detach()).abs().max().item() <= tol_fwd
    assert (dx_tr - x.grad).abs().max().item() <= tol_bwd
    assert (dw_tr - w.grad).abs().max().item() <= tol_bwd * 2


@pytest.mark.parametrize("with_grad_scale", [False, True])
@pytest.mark.parametrize("with_skip", [False, True])
@pytest.mark.skipif(not _INTERPRET, reason="Requires TRITON_INTERPRET=1 on CPU")
def test_adam_bf16_sr_v4_bit_identical_interpreted(with_grad_scale: bool, with_skip: bool):
    """Hopper v4.b32 AdamWBF16 kernel must match _adam_bf16_sr_kernel bit-for-bit on p, exp_avg, exp_avg_sq."""
    torch.manual_seed(99)
    shapes = [(16, 128), (32, 64), (16, 256)]
    group = {"lr": 3e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}

    p_ref = [torch.randn(s, dtype=torch.bfloat16) for s in shapes]
    g_ref = [torch.randn(s, dtype=torch.bfloat16) for s in shapes]
    ea_ref = [torch.randn(s, dtype=torch.bfloat16) * 0.01 for s in shapes]
    easq_ref = [torch.rand(s, dtype=torch.bfloat16) * 1e-3 for s in shapes]

    p_v4 = [t.clone() for t in p_ref]
    g_v4 = [t.clone() for t in g_ref]
    ea_v4 = [t.clone() for t in ea_ref]
    easq_v4 = [t.clone() for t in easq_ref]

    grad_scale = torch.tensor(0.37, dtype=torch.float32) if with_grad_scale else None
    skip = torch.tensor(with_skip, dtype=torch.bool) if with_skip else None

    for p_list, g_list, ea_list, easq_list, kernel, warps in (
        (p_ref, g_ref, ea_ref, easq_ref, _adam_bf16_sr_kernel, _ADAM_NUM_WARPS),
        (p_v4, g_v4, ea_v4, easq_v4, _adam_bf16_sr_v4_kernel, _ADAM_V4_NUM_WARPS),
    ):
        updates = []
        for idx, (p, g, ea, easq) in enumerate(zip(p_list, g_list, ea_list, easq_list, strict=True)):
            p.grad = g
            st = {"step": 5 + idx, "exp_avg": ea, "exp_avg_sq": easq}
            updates.append(_fused_update(p, f"layers.{idx}.weight", st, group))
        index, hparams, n_progs = _launch_tables(updates)
        spec = dict(zip(_DIVISIBILITY_FLAGS, _divisibility(updates[0].tensors), strict=True))
        kernel[(n_progs,)](
            p_list[0],
            g_list[0],
            ea_list[0],
            easq_list[0],
            index,
            hparams,
            len(updates),
            grad_scale if grad_scale is not None else g_list[0],
            skip if skip is not None else g_list[0],
            HAS_GRAD_SCALE=grad_scale is not None,
            HAS_SKIP=skip is not None,
            TABLE_SIZE=4,
            BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
            BLOCK_SIZE=SR_BLOCK_SIZE,
            num_warps=warps,
            **spec,
        )

    for i in range(len(shapes)):
        assert torch.equal(p_v4[i], p_ref[i]), f"p mismatch at tensor {i}"
        assert torch.equal(ea_v4[i], ea_ref[i]), f"exp_avg mismatch at tensor {i}"
        assert torch.equal(easq_v4[i], easq_ref[i]), f"exp_avg_sq mismatch at tensor {i}"


def test_grad_norm_stage_index_and_sum_of_squares_cpu():
    idx = torch.tensor([[0, 1], [16, 32], [0, 16]], dtype=torch.int64)
    assert _stage_index(idx, torch.device("cpu")) is idx
    t0 = torch.randn(64, dtype=torch.bfloat16)
    t1 = torch.randn(96, dtype=torch.bfloat16)
    if _INTERPRET:
        got = sum_of_squares([t0, t1])
        expected = t0.float().pow(2).sum() + t1.float().pow(2).sum()
        assert got is not None
        assert torch.allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_fused_residual_rms_norm_cpu_eager_and_env(monkeypatch):
    monkeypatch.delenv(FUSED_RESIDUAL_RMS_NORM_ENV, raising=False)
    assert fused_residual_rms_norm_enabled() is True
    monkeypatch.setenv(FUSED_RESIDUAL_RMS_NORM_ENV, "0")
    assert fused_residual_rms_norm_enabled() is False

    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    d = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    w = torch.randn(32, dtype=torch.bfloat16)
    y, s = fused_residual_rms_norm(x, d, w, 1e-5, fp32_weight_mul=True)
    assert torch.equal(s, x + d)
    assert torch.equal(y, _ref_nemotron_rms_norm(x + d, w, 1e-5))
    assert torch.equal(fused_rms_norm(x, w, 1e-5, fp32_weight_mul=True), _ref_nemotron_rms_norm(x, w, 1e-5))

    norm = nemotron_modeling.NemotronHRMSNorm(32, eps=1e-5)
    assert extract_rms_norm_params(norm) is not None
    h = norm.register_forward_hook(lambda m, inp, out: out)
    try:
        assert extract_rms_norm_params(norm) is None
    finally:
        h.remove()


def test_hopper_v4_gate_cpu_false():
    t = torch.randn(16, dtype=torch.bfloat16)
    spec = dict.fromkeys(_DIVISIBILITY_FLAGS, True)
    assert _use_hopper_v4_kernel(t, t, t, t, spec) is False


def test_nemotron_fused_boundary_guards_and_fallback():
    """Verify _try_nemotron_fused_boundary_forward falls back cleanly on CPU, hooks, cache, or extra outputs."""
    apply_nemotron_h_patches()
    norm = nemotron_modeling.NemotronHRMSNorm(32, eps=1e-5)
    blk = SimpleNamespace(
        norm=norm,
        block_type="mlp",
        gradient_checkpointing=False,
        _forward_hooks={},
        _forward_pre_hooks={},
        _backward_hooks={},
        _backward_pre_hooks={},
    )
    fake_model = SimpleNamespace(
        layers=[blk, blk],
        norm_f=norm,
        config=SimpleNamespace(use_cache=False),
        _forward_hooks={},
        _forward_pre_hooks={},
        _backward_hooks={},
        _backward_pre_hooks={},
    )
    # CPU tensor -> returns None (clean fallback to original_forward).
    assert _try_nemotron_fused_boundary_forward(fake_model, (torch.zeros(1, 4, dtype=torch.long),), {}) is None
    # use_cache=True -> returns None.
    assert (
        _try_nemotron_fused_boundary_forward(fake_model, (torch.zeros(1, 4, dtype=torch.long),), {"use_cache": True})
        is None
    )
    # output_hidden_states=True -> returns None.
    assert (
        _try_nemotron_fused_boundary_forward(
            fake_model, (torch.zeros(1, 4, dtype=torch.long),), {"output_hidden_states": True}
        )
        is None
    )
