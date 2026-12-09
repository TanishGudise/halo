"""Zero-copy Triton SwiGLU over a packed ``[*, 2*M]`` gate-up projection output (forward and backward).

Reads the ``gate`` and ``up`` halves directly at offsets ``[0:M]`` and ``[M:2M]`` without ``.contiguous()`` copies,
and writes the packed ``[*, 2*M]`` gradient directly for ``gate_up_proj`` backward. Falls back to eager PyTorch on CPU.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_BLOCK_M = 512
_NUM_WARPS = 4


@triton.jit
def _fused_gate_up_silu_fwd_kernel(
    gu_ptr,
    gu_row_stride,
    out_ptr,
    out_row_stride,
    n_cols,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_offs = tl.program_id(1).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = col_offs < n_cols
    base = gu_ptr + row * gu_row_stride
    gate = tl.load(base + col_offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base + n_cols + col_offs, mask=mask, other=0.0).to(tl.float32)
    out = (gate * tl.sigmoid(gate)) * up
    tl.store(out_ptr + row * out_row_stride + col_offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_gate_up_silu_bwd_kernel(
    dout_ptr,
    dout_row_stride,
    gu_ptr,
    gu_row_stride,
    dgu_ptr,
    dgu_row_stride,
    n_cols,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_offs = tl.program_id(1).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = col_offs < n_cols
    gu_base = gu_ptr + row * gu_row_stride
    dgu_base = dgu_ptr + row * dgu_row_stride
    dy = tl.load(dout_ptr + row * dout_row_stride + col_offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gu_base + col_offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gu_base + n_cols + col_offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    silu_g = gate * sig
    dg = dy * up * sig * (1.0 + gate * (1.0 - sig))
    du = dy * silu_g
    out_dtype = dgu_ptr.dtype.element_ty
    tl.store(dgu_base + col_offs, dg.to(out_dtype), mask=mask)
    tl.store(dgu_base + n_cols + col_offs, du.to(out_dtype), mask=mask)


class _FusedGateUpSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        gate_up_c = gate_up.contiguous()
        orig_shape = gate_up_c.shape
        n_cols = orig_shape[-1] // 2
        flat = gate_up_c.view(-1, 2 * n_cols)
        n_rows = flat.shape[0]
        out = torch.empty((n_rows, n_cols), device=flat.device, dtype=flat.dtype)
        grid = (n_rows, triton.cdiv(n_cols, _BLOCK_M))
        _fused_gate_up_silu_fwd_kernel[grid](
            flat,
            flat.stride(0),
            out,
            out.stride(0),
            n_cols,
            BLOCK_M=_BLOCK_M,
            num_warps=_NUM_WARPS,
        )
        ctx.save_for_backward(gate_up_c)
        return out.view(*orig_shape[:-1], n_cols)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (gate_up_c,) = ctx.saved_tensors
        orig_shape = gate_up_c.shape
        n_cols = orig_shape[-1] // 2
        flat_gu = gate_up_c.view(-1, 2 * n_cols)
        flat_dy = grad_output.contiguous().view(-1, n_cols)
        n_rows = flat_gu.shape[0]
        dgu = torch.empty_like(flat_gu)
        grid = (n_rows, triton.cdiv(n_cols, _BLOCK_M))
        _fused_gate_up_silu_bwd_kernel[grid](
            flat_dy,
            flat_dy.stride(0),
            flat_gu,
            flat_gu.stride(0),
            dgu,
            dgu.stride(0),
            n_cols,
            BLOCK_M=_BLOCK_M,
            num_warps=_NUM_WARPS,
        )
        return dgu.view(orig_shape)


def fused_gate_up_silu(gate_up: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up`` over packed ``[*, 2*M]`` gate-up output; Triton on CUDA, exact PyTorch on CPU."""
    if gate_up.is_cuda:
        return _FusedGateUpSiLU.apply(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)
