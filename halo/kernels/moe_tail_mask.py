"""Zero-allocation in-place sentinel-row masking for sync-free EP2 grouped MoE (zeros rows ``>= end_row`` without
copying valid rows or allocating ``zeros_like`` tensors; 100% CUDA-graph-capturable)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_TAIL_MASK_BLOCK_H = 512


if triton is not None:

    @triton.jit
    def _zero_tail_rows_kernel(
        x_ptr,
        end_ptr,
        hidden_size,
        stride_row,
        BLOCK_H: tl.constexpr,
    ):
        """Zero every row ``pid >= *end_ptr`` in-place; valid rows exit after one scalar load."""
        row = tl.program_id(0)
        end_row = tl.load(end_ptr)
        if row < end_row:
            return
        row_base = x_ptr + row.to(tl.int64) * stride_row
        zeros = tl.zeros([BLOCK_H], dtype=x_ptr.dtype.element_ty)
        for col in range(0, hidden_size, BLOCK_H):
            offs = col + tl.arange(0, BLOCK_H)
            tl.store(row_base + offs, zeros, mask=offs < hidden_size)


def zero_tail_rows(x: torch.Tensor, end_row: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """Zero rows ``[end_row, x.shape[0])`` of 2D tensor ``x`` without host sync."""
    if x.numel() == 0:
        return x
    if x.is_cuda and triton is not None and x.ndim == 2 and x.stride(-1) == 1:
        out = x if inplace else x.clone()
        _zero_tail_rows_kernel[(out.shape[0],)](
            out,
            end_row,
            out.shape[1],
            out.stride(0),
            BLOCK_H=_TAIL_MASK_BLOCK_H,
            num_warps=4,
        )
        return out
    rows = torch.arange(x.shape[0], device=x.device)
    in_group = (rows < end_row).unsqueeze(-1)
    if inplace:
        x.masked_fill_(~in_group, 0)
        return x
    return torch.where(in_group, x, 0)


class _MaskPastEndBackwardOnly(torch.autograd.Function):
    """Identity in forward (``_grouped_mm`` ignores rows ``>= end_row``); zeros tail rows of ``grad_out`` in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, end_row: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(end_row)
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (end_row,) = ctx.saved_tensors
        # Autograd passes a freshly allocated grad tensor from _grouped_mm; zero sentinel rows without extra copies.
        return zero_tail_rows(grad_out.contiguous(), end_row, inplace=True), None


class _MaskPastEndForwardAndBackward(torch.autograd.Function):
    """Zeroes uninitialized sentinel rows ``>= end_row`` in-place in forward (and backward for exact gradient masking)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, end_row: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(end_row)
        # ``expert_ffn`` returns a fresh tensor; zeroing tail rows in-place saves 2x full-tensor allocations & traffic.
        return zero_tail_rows(x.contiguous(), end_row, inplace=True)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (end_row,) = ctx.saved_tensors
        return zero_tail_rows(grad_out.contiguous(), end_row, inplace=True), None


def mask_past_end_backward(x: torch.Tensor, end_row: torch.Tensor) -> torch.Tensor:
    """Mask sentinel rows ``>= end_row`` on the backward gradient only (zero forward overhead or saved memory)."""
    return _MaskPastEndBackwardOnly.apply(x, end_row)


def mask_past_end(x: torch.Tensor, end_row: torch.Tensor) -> torch.Tensor:
    """Mask sentinel rows ``>= end_row`` in forward and backward without allocating ``zeros_like`` tensors."""
    return _MaskPastEndForwardAndBackward.apply(x, end_row)
