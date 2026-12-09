"""Liger's llama-mode RMSNorm backward, bit for bit, with every row in flight at once (``HALO_EXACT_RMS_NORM_BACKWARD``,
on by default). Liger launches one program per SM, each walking its share of the rows one tile at a time, so a call is
latency-bound: on one H200 at 16,384 tokens Qwen3-4B's per-head Q norm took 445 µs for 403 MB. Here dX runs one program
per tile, and the weight gradient adds each program's share in the order Liger's program would. Why, and the layout:
agent-docs/optimization/liger-kernels.md (Exact RMSNorm backward)."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from liger_kernel.ops.rms_norm import (
    _CASTING_MODE_LLAMA,
    LigerRMSNormFunction,
    _block_rms_norm_backward_kernel,
    _DTensor,
)
from liger_kernel.ops.utils import ensure_contiguous, torch_to_triton_dtype

from halo.env import env_flag

EXACT_RMS_NORM_BACKWARD_ENV = "HALO_EXACT_RMS_NORM_BACKWARD"
# Liger's own choice between its per-row and 16-row-block kernels (``rms_norm_backward``).
_BLOCK_ROW = 16
_BLOCK_KERNEL_MIN_ROWS = 4096 * 8
_BLOCK_KERNEL_MAX_COLS = 256
# Columns one weight-gradient chain program accumulates; the chains are elementwise, so any tiling adds the same bits.
_CHAIN_COLS = 256
# The calls this backward takes, from two gates on one H200 (42924b3c, c2d01c69), Qwen3-4B's norms, Liger's against
# this one in us. Wide rows (Liger's per-row kernel): the hidden norm at 16,384 tokens, 252 against 216 and 270 against
# 211; at 4,096 tokens it tied (208 against 209), and Liger's backward timed against itself there differed by 5% (162
# against 170). Narrow rows (Liger's 16-row block kernel): the Q norm at 16,384 tokens (524,288 rows), 486 against 407
# and 491 against 411; at 131,072 rows and fewer the gates disagree (the Q norm at 4,096 tokens 232 against 195, then
# 205 against 205; the K norm at 4,096 tokens 203 against 192, then 183 against 193). Narrow rows under Liger's block
# floor (its per-row kernel at 128 columns) were never measured.
WIDE_MIN_ROWS = 4096
NARROW_MIN_ROWS = 131072


def exact_rms_norm_backward_enabled() -> bool:
    return env_flag(EXACT_RMS_NORM_BACKWARD_ENV, True)


@triton.jit
def _rows_dx_kernel(
    dY_ptr,
    dY_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    X_dtype: tl.constexpr,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    offset,
    BLOCK_SIZE: tl.constexpr,
):
    """Liger's ``_rms_norm_backward_kernel`` in the llama casting mode with a weight, its dX for one row: the same
    loads, casts and expressions, without the weight-gradient accumulation."""
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
    W_row = W_row + offset.to(tl.float32)

    dY_row = tl.load(dY_ptr + row_idx * dY_row_stride + col_offsets, mask=mask, other=0.0)
    X_row = tl.load(X_ptr + row_idx * X_row_stride + col_offsets, mask=mask, other=0.0)
    rstd_row = tl.load(RSTD_ptr + row_idx * RSTD_row_stride)
    X_row = X_row.to(tl.float32)

    m = (dY_row * W_row).to(tl.float32)
    dX_row = rstd_row * m
    dX_row += (rstd_row) * (-(1 / n_cols) * rstd_row * rstd_row * tl.sum(m * X_row, axis=0) * X_row)
    tl.store(dX_ptr + row_idx * dX_row_stride + col_offsets, dX_row.to(X_dtype), mask=mask)


@triton.jit
def _rows_dw_chain_kernel(
    dY_ptr,
    dY_row_stride,
    X_ptr,
    X_row_stride,
    X_dtype: tl.constexpr,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    rows_per_program,
    CHAIN_COLS: tl.constexpr,
):
    """Program ``(p, c)``: Liger's program ``p``'s weight-gradient row over column tile ``c``, its rows added in its
    order. Each column's sum is independent of the others, so the tile changes no bit."""
    pid = tl.program_id(0).to(tl.int64)
    col_offsets = tl.program_id(1) * CHAIN_COLS + tl.arange(0, CHAIN_COLS)
    mask = col_offsets < n_cols
    row_start = pid * rows_per_program
    row_end = min((pid + 1) * rows_per_program, n_rows)
    dW_row = tl.zeros((CHAIN_COLS,), dtype=tl.float32)
    for row_idx in range(row_start, row_end):
        dY_row = tl.load(dY_ptr + row_idx * dY_row_stride + col_offsets, mask=mask, other=0.0)
        X_row = tl.load(X_ptr + row_idx * X_row_stride + col_offsets, mask=mask, other=0.0)
        rstd_row = tl.load(RSTD_ptr + row_idx * RSTD_row_stride)
        X_row = X_row.to(tl.float32)
        dW_row += dY_row * (X_row * rstd_row).to(X_dtype)
    tl.store(dW_ptr + pid * dW_row_stride + col_offsets, dW_row, mask=mask)


@triton.jit
def _blocks_dw_chain_kernel(
    partials_ptr,
    partials_row_stride,
    dW_ptr,
    dW_row_stride,
    n_blocks,
    n_cols,
    programs,
    CHAIN_COLS: tl.constexpr,
):
    """Program ``(p, c)``: Liger's block program ``p``'s weight-gradient row over column tile ``c``, the 16-row block
    sums ``p, p + programs, ...`` added in that order, as its loop adds them."""
    pid = tl.program_id(0).to(tl.int64)
    col_offsets = tl.program_id(1) * CHAIN_COLS + tl.arange(0, CHAIN_COLS)
    mask = col_offsets < n_cols
    dW_row = tl.zeros((CHAIN_COLS,), dtype=tl.float32)
    for block in range(pid, n_blocks, programs):
        dW_row += tl.load(partials_ptr + block * partials_row_stride + col_offsets, mask=mask, other=0.0)
    tl.store(dW_ptr + pid * dW_row_stride + col_offsets, dW_row, mask=mask)


def _chain_cols(n_cols: int) -> int:
    return min(_CHAIN_COLS, triton.next_power_of_2(n_cols))


def exact_rms_norm_backward(
    dY: torch.Tensor,
    X: torch.Tensor,
    W: torch.Tensor,
    RSTD: torch.Tensor,
    offset: float,
    BLOCK_SIZE: int,
    num_warps: int,
    in_place: bool,
    programs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``liger_kernel.ops.rms_norm.rms_norm_backward`` in the llama casting mode with a weight and no ``row_mode``, as
    it runs with ``programs`` (the SM count) programs: the same dX and dW bits. ``X`` is the saved ``[rows, cols]``
    input."""
    shape = dY.shape
    dY = dY.view(-1, shape[-1])
    n_rows, n_cols = dY.shape
    dX = dY if in_place else torch.zeros_like(dY)
    _dW = torch.empty((programs, n_cols), dtype=torch.float32, device=W.device)
    x_dtype = torch_to_triton_dtype[X.dtype]
    chain_cols = _chain_cols(n_cols)
    col_tiles = triton.cdiv(n_cols, chain_cols)
    if BLOCK_SIZE > _BLOCK_KERNEL_MAX_COLS or n_rows < _BLOCK_KERNEL_MIN_ROWS:
        # The chains read dY, which an in-place dX overwrites, so they run first.
        _rows_dw_chain_kernel[(programs, col_tiles)](
            dY,
            dY.stride(0),
            X,
            X.stride(0),
            x_dtype,
            RSTD,
            RSTD.stride(0),
            _dW,
            _dW.stride(0),
            n_rows,
            n_cols,
            math.ceil(n_rows / programs),
            CHAIN_COLS=chain_cols,
        )
        _rows_dx_kernel[(n_rows,)](
            dY,
            dY.stride(0),
            dX,
            dX.stride(0),
            X,
            X.stride(0),
            x_dtype,
            W,
            RSTD,
            RSTD.stride(0),
            n_cols,
            offset,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )
    else:
        # Liger's own block kernel with one program per block: its dX, and in its dW row that block's sum alone.
        n_blocks = triton.cdiv(n_rows, _BLOCK_ROW)
        partials = torch.empty((n_blocks, n_cols), dtype=torch.float32, device=W.device)
        _block_rms_norm_backward_kernel[(n_blocks,)](
            dY,
            dY.stride(0),
            dX,
            dX.stride(0),
            X,
            X.stride(0),
            x_dtype,
            W,
            W.stride(0),
            RSTD,
            RSTD.stride(0),
            partials,
            partials.stride(0),
            n_rows,
            n_cols,
            offset,
            _CASTING_MODE_LLAMA.value,
            elementwise_affine=True,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_ROW=_BLOCK_ROW,
            num_warps=num_warps,
        )
        _blocks_dw_chain_kernel[(programs, col_tiles)](
            partials,
            partials.stride(0),
            _dW,
            _dW.stride(0),
            n_blocks,
            n_cols,
            programs,
            CHAIN_COLS=chain_cols,
        )
    return dX.view(*shape), _dW.sum(dim=0).to(W.dtype)


def beats_ligers(n_rows: int, block_size: int) -> bool:
    """Whether :func:`exact_rms_norm_backward` serves a call of ``n_rows`` rows: above :data:`WIDE_MIN_ROWS` rows past
    Liger's block-kernel width, and above :data:`NARROW_MIN_ROWS` rows within it."""
    if block_size > _BLOCK_KERNEL_MAX_COLS:
        return n_rows > WIDE_MIN_ROWS
    return n_rows > NARROW_MIN_ROWS


def _takes_exact_backward(ctx, dY: torch.Tensor) -> bool:
    return (
        exact_rms_norm_backward_enabled()
        and ctx.elementwise_affine
        and ctx.casting_mode == _CASTING_MODE_LLAMA.value
        and ctx.row_mode is None
        and dY.is_cuda
        and not isinstance(dY, _DTensor)
        and beats_ligers(dY.numel() // dY.shape[-1], ctx.BLOCK_SIZE)
    )


class ExactRMSNormFunction(torch.autograd.Function):
    """``LigerRMSNormFunction``: its forward, and its backward through :func:`exact_rms_norm_backward` where that
    serves the call (llama casting mode, a weight, CUDA, no ``row_mode``, :func:`beats_ligers`), else Liger's own."""

    @staticmethod
    def forward(ctx, X, W, eps, offset=0.0, casting_mode="llama", in_place=True, row_mode=None):
        return LigerRMSNormFunction.forward(ctx, X, W, eps, offset, casting_mode, in_place, row_mode)

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dY):
        if not _takes_exact_backward(ctx, dY):
            return LigerRMSNormFunction.backward(ctx, dY)
        X, W, RSTD = ctx.saved_tensors
        dX, dW = exact_rms_norm_backward(
            dY,
            X,
            W,
            RSTD,
            ctx.offset,
            ctx.BLOCK_SIZE,
            ctx.num_warps,
            ctx.in_place,
            torch.cuda.get_device_properties(X.device).multi_processor_count,
        )
        return dX, dW, None, None, None, None, None
