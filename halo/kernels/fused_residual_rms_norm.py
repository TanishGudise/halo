"""Fused residual-add + RMSNorm and standalone fused RMSNorm (``HALO_FUSED_RESIDUAL_RMS_NORM``, default on).

Collapses ``sum_out = residual + delta; y = rms_norm(sum_out, weight, eps)`` into one forward pass and one persistent
backward pass that fuses ``d_total = d_sum_out + dX_norm`` alongside deterministic zero-atomic ``dW``, eliminating
5 ``[N, H]`` HBM passes and half the kernel launches at every decoder residual+norm boundary.

Supports both Llama-mode (``fp32_weight_mul=False``: ``(x * rstd).to(dtype) * w``) and Nemotron-H fp32-weight mode
(``fp32_weight_mul=True``: ``(w.float() * (x.float() * rstd)).to(dtype)``), preserving exact model math.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

from halo.env import env_flag

FUSED_RESIDUAL_RMS_NORM_ENV = "HALO_FUSED_RESIDUAL_RMS_NORM"
_MAX_FUSED_COLS = 8192
_TORCH_TO_TRITON_DTYPE = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


def fused_residual_rms_norm_enabled() -> bool:
    return env_flag(FUSED_RESIDUAL_RMS_NORM_ENV, True)


def _num_warps_for_block(block_size: int) -> int:
    if block_size <= 1024:
        return 4
    if block_size <= 4096:
        return 8
    return 16


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def extract_rms_norm_params(norm: nn.Module) -> tuple[torch.Tensor, float, float] | None:
    """Return ``(weight, eps, offset)`` for a hook-free RMSNorm (HF or Liger), else ``None``."""
    if _has_hooks(norm):
        return None
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 1:
        return None
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
    if eps is None:
        return None
    casting_mode = getattr(norm, "casting_mode", "llama")
    if casting_mode not in ("llama", "none", None):
        return None
    if getattr(norm, "row_mode", None) is not None:
        return None
    offset = float(getattr(norm, "offset", 0.0))
    return weight, float(eps), offset


@triton.jit
def _fused_residual_rms_norm_fwd_kernel(
    RES_ptr,
    res_row_stride,
    DELTA_ptr,
    delta_row_stride,
    W_ptr,
    Y_ptr,
    y_row_stride,
    SUM_ptr,
    sum_row_stride,
    RSTD_ptr,
    n_cols,
    eps,
    offset,
    HAS_RESIDUAL: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    FP32_WEIGHT_MUL: tl.constexpr,
    X_DTYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    res = tl.load(RES_ptr + row * res_row_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first")
    if HAS_RESIDUAL:
        delta = tl.load(DELTA_ptr + row * delta_row_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        s = (res.to(tl.float32) + delta.to(tl.float32)).to(X_DTYPE)
        tl.store(SUM_ptr + row * sum_row_stride + cols, s, mask=mask)
    else:
        s = res

    s_f32 = s.to(tl.float32)
    mean_sq = tl.sum(s_f32 * s_f32, axis=0) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(RSTD_ptr + row, rstd)

    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    w_f32 = w.to(tl.float32) + offset if HAS_OFFSET else w.to(tl.float32)
    if FP32_WEIGHT_MUL:
        y = (s_f32 * rstd * w_f32).to(X_DTYPE)
    else:
        normed_f32 = (s_f32 * rstd).to(X_DTYPE).to(tl.float32)
        y = (normed_f32 * w_f32).to(X_DTYPE)
    tl.store(Y_ptr + row * y_row_stride + cols, y, mask=mask)


@triton.jit
def _fused_residual_rms_norm_bwd_kernel(
    DY_ptr,
    dy_row_stride,
    DSUM_ptr,
    dsum_row_stride,
    X_ptr,
    x_row_stride,
    W_ptr,
    RSTD_ptr,
    DTOTAL_ptr,
    dtotal_row_stride,
    DW_PARTIALS_ptr,
    dw_row_stride,
    n_rows,
    n_cols,
    rows_per_prog,
    offset,
    HAS_OFFSET: tl.constexpr,
    HAS_DSUM: tl.constexpr,
    FP32_WEIGHT_MUL: tl.constexpr,
    X_DTYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    w_f32 = w.to(tl.float32) + offset if HAS_OFFSET else w.to(tl.float32)
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, n_rows)
    inv_n_cols = -(1.0 / n_cols)

    for row in range(row_start, row_end):
        dy = tl.load(DY_ptr + row * dy_row_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        dy_f32 = dy.to(tl.float32)
        x_f32 = tl.load(X_ptr + row * x_row_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        rstd = tl.load(RSTD_ptr + row)

        m = dy_f32 * w_f32
        dot = tl.sum(m * x_f32, axis=0)
        dx = rstd * m + rstd * (inv_n_cols * rstd * rstd * dot * x_f32)
        dx_cast = dx.to(X_DTYPE)
        if HAS_DSUM:
            dsum = tl.load(
                DSUM_ptr + row * dsum_row_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            )
            dtotal = (dsum.to(tl.float32) + dx_cast.to(tl.float32)).to(X_DTYPE)
        else:
            dtotal = dx_cast
        tl.store(DTOTAL_ptr + row * dtotal_row_stride + cols, dtotal, mask=mask)

        normed_f32 = x_f32 * rstd if FP32_WEIGHT_MUL else (x_f32 * rstd).to(X_DTYPE).to(tl.float32)
        dw_acc += dy_f32 * normed_f32

    tl.store(DW_PARTIALS_ptr + pid * dw_row_stride + cols, dw_acc, mask=mask)


def _triton_forward(
    residual: torch.Tensor,
    delta: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    offset: float,
    fp32_weight_mul: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    shape = residual.shape
    res_2d = residual.contiguous().view(-1, shape[-1])
    has_residual = delta is not None
    delta_2d = delta.contiguous().view(-1, shape[-1]) if has_residual else res_2d
    n_rows, n_cols = res_2d.shape
    block_size = triton.next_power_of_2(n_cols)
    num_warps = _num_warps_for_block(block_size)

    y = torch.empty_like(res_2d)
    sum_out = torch.empty_like(res_2d) if has_residual else res_2d
    rstd = torch.empty(n_rows, dtype=torch.float32, device=res_2d.device)

    _fused_residual_rms_norm_fwd_kernel[(n_rows,)](
        res_2d,
        res_2d.stride(0),
        delta_2d,
        delta_2d.stride(0),
        weight.contiguous(),
        y,
        y.stride(0),
        sum_out,
        sum_out.stride(0),
        rstd,
        n_cols,
        eps,
        offset,
        HAS_RESIDUAL=has_residual,
        HAS_OFFSET=offset != 0.0,
        FP32_WEIGHT_MUL=fp32_weight_mul,
        X_DTYPE=_TORCH_TO_TRITON_DTYPE[res_2d.dtype],
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y.view(shape), sum_out.view(shape), rstd, block_size, num_warps


def _triton_backward(
    d_y: torch.Tensor,
    d_sum_out: torch.Tensor | None,
    sum_out: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    offset: float,
    fp32_weight_mul: bool,
    block_size: int,
    num_warps: int,
    programs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = d_y.shape
    dy_2d = d_y.contiguous().view(-1, shape[-1])
    x_2d = sum_out.contiguous().view(-1, shape[-1])
    n_rows, n_cols = dy_2d.shape
    has_dsum = d_sum_out is not None
    dsum_2d = d_sum_out.contiguous().view(-1, shape[-1]) if has_dsum else dy_2d

    active_programs = max(1, min(n_rows, programs))
    rows_per_prog = math.ceil(n_rows / active_programs)
    d_total = torch.empty_like(dy_2d)
    dw_partials = torch.empty((active_programs, n_cols), dtype=torch.float32, device=weight.device)

    _fused_residual_rms_norm_bwd_kernel[(active_programs,)](
        dy_2d,
        dy_2d.stride(0),
        dsum_2d,
        dsum_2d.stride(0),
        x_2d,
        x_2d.stride(0),
        weight.contiguous(),
        rstd,
        d_total,
        d_total.stride(0),
        dw_partials,
        dw_partials.stride(0),
        n_rows,
        n_cols,
        rows_per_prog,
        offset,
        HAS_OFFSET=offset != 0.0,
        HAS_DSUM=has_dsum,
        FP32_WEIGHT_MUL=fp32_weight_mul,
        X_DTYPE=_TORCH_TO_TRITON_DTYPE[x_2d.dtype],
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return d_total.view(shape), dw_partials.sum(dim=0).to(weight.dtype)


class _FusedResidualRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        offset: float,
        fp32_weight_mul: bool,
    ):
        y, sum_out, rstd, block_size, num_warps = _triton_forward(
            residual, delta, weight, eps, offset, fp32_weight_mul
        )
        ctx.save_for_backward(sum_out, weight, rstd)
        ctx.offset = offset
        ctx.fp32_weight_mul = fp32_weight_mul
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y, sum_out

    @staticmethod
    def backward(ctx, d_y: torch.Tensor | None, d_sum_out: torch.Tensor | None):
        if d_y is None:
            return d_sum_out, d_sum_out, None, None, None, None
        sum_out, weight, rstd = ctx.saved_tensors
        programs = torch.cuda.get_device_properties(sum_out.device).multi_processor_count * 2 if sum_out.is_cuda else 4
        d_total, d_weight = _triton_backward(
            d_y,
            d_sum_out,
            sum_out,
            weight,
            rstd,
            ctx.offset,
            ctx.fp32_weight_mul,
            ctx.block_size,
            ctx.num_warps,
            programs,
        )
        return d_total, d_total, d_weight if ctx.needs_input_grad[2] else None, None, None, None


class _FusedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        offset: float,
        fp32_weight_mul: bool,
    ):
        y, x_saved, rstd, block_size, num_warps = _triton_forward(x, None, weight, eps, offset, fp32_weight_mul)
        ctx.save_for_backward(x_saved, weight, rstd)
        ctx.offset = offset
        ctx.fp32_weight_mul = fp32_weight_mul
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y

    @staticmethod
    def backward(ctx, d_y: torch.Tensor | None):
        if d_y is None:
            return None, None, None, None, None
        x_saved, weight, rstd = ctx.saved_tensors
        programs = torch.cuda.get_device_properties(x_saved.device).multi_processor_count * 2 if x_saved.is_cuda else 4
        d_x, d_weight = _triton_backward(
            d_y,
            None,
            x_saved,
            weight,
            rstd,
            ctx.offset,
            ctx.fp32_weight_mul,
            ctx.block_size,
            ctx.num_warps,
            programs,
        )
        return d_x, d_weight if ctx.needs_input_grad[1] else None, None, None, None


def _eager_residual_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    offset: float,
    fp32_weight_mul: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sum_out = residual + delta
    s_f32 = sum_out.float()
    rstd = torch.rsqrt(s_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    if fp32_weight_mul:
        w_f32 = weight.float() + offset if offset != 0.0 else weight.float()
        y = (s_f32 * rstd * w_f32).to(residual.dtype)
    else:
        normed = (s_f32 * rstd).to(residual.dtype)
        y = normed * weight if offset == 0.0 else (normed.float() * (weight.float() + offset)).to(residual.dtype)
    return y, sum_out


def _eager_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    offset: float,
    fp32_weight_mul: bool,
) -> torch.Tensor:
    x_f32 = x.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    if fp32_weight_mul:
        w_f32 = weight.float() + offset if offset != 0.0 else weight.float()
        return (x_f32 * rstd * w_f32).to(x.dtype)
    normed = (x_f32 * rstd).to(x.dtype)
    return normed * weight if offset == 0.0 else (normed.float() * (weight.float() + offset)).to(x.dtype)


def fused_residual_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    offset: float = 0.0,
    *,
    fp32_weight_mul: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(rms_norm(residual + delta, weight, eps, offset), residual + delta)`` in one fused Triton pass."""
    if (
        residual.is_cuda
        and fused_residual_rms_norm_enabled()
        and residual.dtype in _TORCH_TO_TRITON_DTYPE
        and residual.shape == delta.shape
        and residual.dtype == delta.dtype == weight.dtype
        and residual.shape[-1] <= _MAX_FUSED_COLS
    ):
        return _FusedResidualRMSNormFunction.apply(
            residual, delta, weight, float(eps), float(offset), bool(fp32_weight_mul)
        )
    return _eager_residual_rms_norm(residual, delta, weight, float(eps), float(offset), bool(fp32_weight_mul))


def fused_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    offset: float = 0.0,
    *,
    fp32_weight_mul: bool = False,
) -> torch.Tensor:
    """Return ``rms_norm(x, weight, eps, offset)`` in one Triton pass (zero atomics, exact fp32 or llama math)."""
    if (
        x.is_cuda
        and fused_residual_rms_norm_enabled()
        and x.dtype in _TORCH_TO_TRITON_DTYPE
        and x.dtype == weight.dtype
        and x.shape[-1] <= _MAX_FUSED_COLS
    ):
        return _FusedRMSNormFunction.apply(x, weight, float(eps), float(offset), bool(fp32_weight_mul))
    return _eager_rms_norm(x, weight, float(eps), float(offset), bool(fp32_weight_mul))
