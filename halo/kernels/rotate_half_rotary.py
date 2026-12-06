"""Rotate-half rotary on one tensor, ``x * cos + rotate_half(x) * sin`` with ``cos``/``sin`` broadcast over the heads,
as one Triton launch forward and one backward. Each product and the sum round to the input dtype where transformers'
eager expression rounds them, so a bf16 or fp16 call is bit for bit the eager one, forward and backward. That holds
only with FMA contraction off (:data:`COMPILE_OPTIONS`): LLVM narrows each fp32 product rounded to bf16 into a native
bf16 multiply, and with fusion on the backend contracts it into the sum as ``fma.rn.bf16``, dropping the product's
rounding (on B300 that moved 11-23% of the elements off eager).

It serves Gemma 4's single-tensor ``apply_rotary_pos_emb``, which Liger's ``(q, k, cos, sin)`` kernel cannot take
(upstream Liger leaves Gemma 4's rotary eager for that reason). Proportional rotary needs nothing of its own: its
``cos``/``sin`` span the whole head with ``cos = 1`` and ``sin = 0`` on the unrotated tail, which the same arithmetic
passes through exactly."""

from __future__ import annotations

import importlib
import logging

import torch
import triton
import triton.language as tl

from halo.env import env_flag

logger = logging.getLogger(__name__)

# ``HALO_FUSED_ROTARY=0`` keeps the eager rotary, for a GPU where the kernel fails to build.
_FUSED_ROTARY_ENABLED = env_flag("HALO_FUSED_ROTARY", True)

_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)
# Elements of one half-head tile a program holds per operand.
_TILE_ELEMENTS = 2048
# Compile options of every launch: no product contracted into the sum, as eager rounds it before adding.
COMPILE_OPTIONS = {"enable_fp_fusion": False}


@triton.jit
def _rotate_half_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    seq_len,
    heads,
    half,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    stride_ob,
    stride_os,
    stride_oh,
    BACKWARD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One (batch, position) row and ``BLOCK_H`` heads per program. Forward, with ``x = [x1 | x2]``:
    ``out1 = x1*c1 - x2*s1`` and ``out2 = x2*c2 + x1*s2``. Backward, ``x`` holding the output gradient ``g``:
    ``dx1 = g1*c1 + g2*s2`` and ``dx2 = g2*c2 - g1*s1``, the transpose of the same map."""
    row = tl.program_id(0).to(tl.int64)
    batch, pos = row // seq_len, row % seq_len
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    h_mask, d_mask = h < heads, d < half
    mask = h_mask[:, None] & d_mask[None, :]

    io_dtype = out_ptr.dtype.element_ty
    # fp64 computes in fp64; every narrower dtype computes in fp32, as torch's elementwise ops do.
    compute_dtype = tl.float64 if io_dtype == tl.float64 else tl.float32

    c_row = cos_ptr + batch * stride_cb + pos * stride_cs
    s_row = sin_ptr + batch * stride_cb + pos * stride_cs
    c1 = tl.load(c_row + d, mask=d_mask, other=0.0).to(compute_dtype)[None, :]
    c2 = tl.load(c_row + half + d, mask=d_mask, other=0.0).to(compute_dtype)[None, :]
    s1 = tl.load(s_row + d, mask=d_mask, other=0.0).to(compute_dtype)[None, :]
    s2 = tl.load(s_row + half + d, mask=d_mask, other=0.0).to(compute_dtype)[None, :]

    x_off = batch * stride_xb + pos * stride_xs + h[:, None].to(tl.int64) * stride_xh + d[None, :]
    a = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(compute_dtype)
    b = tl.load(x_ptr + x_off + half, mask=mask, other=0.0).to(compute_dtype)

    # Round each product, then the sum, to the I/O dtype: the three roundings of the eager expression.
    if BACKWARD:
        lo = (a * c1).to(io_dtype).to(compute_dtype) + (b * s2).to(io_dtype).to(compute_dtype)
        hi = (b * c2).to(io_dtype).to(compute_dtype) - (a * s1).to(io_dtype).to(compute_dtype)
    else:
        lo = (a * c1).to(io_dtype).to(compute_dtype) - (b * s1).to(io_dtype).to(compute_dtype)
        hi = (b * c2).to(io_dtype).to(compute_dtype) + (a * s2).to(io_dtype).to(compute_dtype)

    o_off = batch * stride_ob + pos * stride_os + h[:, None].to(tl.int64) * stride_oh + d[None, :]
    tl.store(out_ptr + o_off, lo.to(io_dtype), mask=mask)
    tl.store(out_ptr + o_off + half, hi.to(io_dtype), mask=mask)


def _layout(x: torch.Tensor, unsqueeze_dim: int) -> tuple[int, int, int, int, int, int, int]:
    """``(batch, seq, heads, head_dim, stride_b, stride_s, stride_h)`` of ``x``, whose heads sit at ``unsqueeze_dim``
    (2: ``[B, S, H, D]``; 1: ``[B, H, S, D]``)."""
    if unsqueeze_dim == 2:
        batch, seq, heads, dim = x.shape
        return batch, seq, heads, dim, x.stride(0), x.stride(1), x.stride(2)
    batch, heads, seq, dim = x.shape
    return batch, seq, heads, dim, x.stride(0), x.stride(2), x.stride(1)


def _launch(src: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int, backward: bool):
    """``src`` and ``out`` share one layout; ``out`` is fresh and dense in ``src``'s shape."""
    out = torch.empty_like(src, memory_format=torch.contiguous_format)
    batch, seq, heads, dim, sxb, sxs, sxh = _layout(src, unsqueeze_dim)
    _, _, _, _, sob, sos, soh = _layout(out, unsqueeze_dim)
    half = dim // 2
    block_d = triton.next_power_of_2(half)
    block_h = max(1, min(triton.next_power_of_2(heads), _TILE_ELEMENTS // block_d))
    stride_cb = cos.stride(0) if cos.shape[0] > 1 else 0
    grid = (batch * seq, triton.cdiv(heads, block_h))
    _rotate_half_kernel[grid](
        src,
        cos,
        sin,
        out,
        seq,
        heads,
        half,
        sxb,
        sxs,
        sxh,
        stride_cb,
        cos.stride(1),
        sob,
        sos,
        soh,
        BACKWARD=backward,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        num_warps=4,
        **COMPILE_OPTIONS,
    )
    return out


class _RotateHalfRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        ctx.save_for_backward(cos, sin)
        ctx.unsqueeze_dim = unsqueeze_dim
        return _launch(x, cos, sin, unsqueeze_dim, backward=False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        return _launch(grad_out, cos, sin, ctx.unsqueeze_dim, backward=True), None, None, None


def rotate_half_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
    """The fused call on any device Triton runs on; the caller checks :func:`fusable` first."""
    return _RotateHalfRotary.apply(x, cos, sin, unsqueeze_dim)


def rotate_half_rotary_eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    """transformers' ``apply_rotary_pos_emb`` of Gemma 4 (and its ``rotate_half``), the reference the kernel matches."""
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    half = x.shape[-1] // 2
    return (x * cos) + (torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin)


def fusable(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> bool:
    """Whether the kernel computes this call: a 4-D ``x`` with heads at dim 1 or 2 and an even, unit-stride head dim;
    ``cos``/``sin`` of ``x``'s dtype, shaped ``[B or 1, S, D]`` with unit-stride last dims and no gradient. Anything
    else (a vision tower's axial split, a promoting dtype pair, a trainable table) keeps the eager expression."""
    if x.dim() != 4 or unsqueeze_dim not in (1, 2) or x.dtype not in _DTYPES:
        return False
    batch, seq, _, dim, *_ = _layout(x, unsqueeze_dim)
    if dim % 2 or x.stride(-1) != 1:
        return False
    for table in (cos, sin):
        if (
            table.dtype != x.dtype
            or table.device != x.device
            or table.requires_grad
            or table.dim() != 3
            or table.shape[0] not in (1, batch)
            or tuple(table.shape[1:]) != (seq, dim)
            or table.stride(-1) != 1
        ):
            return False
    return cos.stride() == sin.stride()


def fused_rotary_enabled() -> bool:
    return _FUSED_ROTARY_ENABLED


def gemma4_apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    """Drop-in for ``modeling_gemma4.apply_rotary_pos_emb``: the kernel on CUDA where :func:`fusable`, else eager."""
    if x.is_cuda and fused_rotary_enabled() and fusable(x, cos, sin, unsqueeze_dim):
        return rotate_half_rotary(x, cos, sin, unsqueeze_dim)
    return rotate_half_rotary_eager(x, cos, sin, unsqueeze_dim)


_PATCHED_MARKER = "_halo_fused_rotary"


def install_gemma4_fused_rotary() -> bool:
    """Point Gemma 4's module-level ``apply_rotary_pos_emb``, which its text attention calls once for the queries and
    once for the keys of every layer, at the fused drop-in. The vision tower reaches the same name through
    ``apply_multidimensional_rope`` and keeps eager on any call :func:`fusable` refuses. Idempotent; returns whether
    this call installed it."""
    if not fused_rotary_enabled():
        return False
    modeling_gemma4 = importlib.import_module("transformers.models.gemma4.modeling_gemma4")
    if getattr(modeling_gemma4.apply_rotary_pos_emb, _PATCHED_MARKER, False):
        return False
    setattr(gemma4_apply_rotary_pos_emb, _PATCHED_MARKER, True)
    modeling_gemma4.apply_rotary_pos_emb = gemma4_apply_rotary_pos_emb
    logger.info("Gemma 4 rotary: fused rotate-half kernel (one launch forward, one backward per call)")
    return True
