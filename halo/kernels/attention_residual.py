"""Triton kernels for Inkling 2's attention residuals: per token, RMS-normalize the finished block states and the partial
one, score them against a few learned queries, softmax over the blocks and sum, in fp32, forward and backward. One
program per token with no atomic; the hidden size, the block count and the token count are runtime arguments, so a
block dtype compiles one binary per stack and query padding."""

from __future__ import annotations

import itertools
import math
import threading

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Queries a call reads: one (sliding layers, the MLP input, the final norm), three (a full layer's attention input) or
# four (Inkling-2-Mini's messages); padded to a power of two, so one query takes no padding.
_MAX_QUERIES = 4
# Padded stack rows: a residual over more finished blocks than this, less the partial one, is refused.
_MAX_STACK_PAD = 16
# fp32 elements of one program's elementwise partial sums: the columns it sweeps at a time follow from it.
_ACCUMULATOR = 8192
# Attribute carrying the already-saved ``(blocks, partial, rstd, weights)`` recipe so downstream fused
# MessageGate+RMSNorm can drop fp32 ``h_2d``/``m_2d`` saves and reconstruct them in one streaming pass.
_RESIDUAL_RECIPE_ATTR = "_halo_res_recipe"
_recipe_tls = threading.local()


def _reconstruct_block(stack_pad: int) -> int:
    """1-CTA/token sweep width for ``_reconstruct_residual_query_kernel`` at 4 warps: 1024 for ``STACK_PAD <= 8``
    (32-80 regs, 0 B spills, 128-bit ``v4.b32`` on both bf16 loads and fp32 stores, 3 tiles across H=2304) and
    512 for ``STACK_PAD == 16`` (164 regs, 0 B spills)."""
    return 1024 if stack_pad <= 8 else 512


def _stack_pad(rows: int) -> int:
    """The stack's rows padded to a power of two, at least 2: 2, 4 and 8 cover a 24-layer model in blocks of 6, and 16 a
    48-layer one, each compiled at warm-up. A fixed 8 swept six or seven masked rows for every live one or two: on the
    H200 at 4096x5 the one-block backward ran 1.3 ms a call, about 0.7 TB/s."""
    if rows > _MAX_STACK_PAD:
        raise ValueError(
            f"attention_residual takes at most {_MAX_STACK_PAD - 1} finished blocks, got {rows - 1}: raise the kernels' "
            "_MAX_STACK_PAD, or set HALO_ATTENTION_RESIDUAL_KERNELS=0 to keep the eager residual"
        )
    return max(2, 1 << (rows - 1).bit_length())


def _query_pad(queries: int) -> int:
    return 1 << (queries - 1).bit_length()


def _columns(stack_pad: int, query_pad: int) -> int:
    """Backward sweep width with 2D per-tile ``[STACK_PAD, QUERY_PAD]`` accumulators at 4 warps: keeps ``BLOCK=512``
    through ``S*Q <= 16`` (56-150 regs, 2x wider on ``S=4,Q=4``), ``BLOCK=256`` at ``S*Q == 32`` (2x wider on
    ``S=8,Q=4``), and ``BLOCK=128`` at ``S=16,Q=4`` — all 0 B spills with 128-bit ``v4.b32`` on sm_90a."""
    product = stack_pad * query_pad
    if product <= 16:
        return 512
    if product <= 32:
        return 256
    return 128


def _columns_fwd(stack_pad: int, query_pad: int) -> int:
    """Forward sweep width with 2D per-tile accumulators at 4 warps: ``BLOCK=512`` across all ``STACK_PAD <= 8``
    (40-116 regs, 0 B spills, 4x wider than Wave-12 on ``S=8,Q=4``), ``256`` at ``(16,1)``, ``128`` at ``(16,4)``."""
    if stack_pad <= 8:
        return 512
    return 256 if query_pad == 1 else 128


def _aligned(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` contiguous on a 16-byte boundary: Triton specializes a pointer on that alignment, so an offset view
    would compile a binary the warm-up did not. An empty tensor is returned as it is: no kernel reads it."""
    tensor = tensor.contiguous()
    return tensor if tensor.numel() == 0 or tensor.data_ptr() % 16 == 0 else tensor.clone()


@triton.jit
def _stack_tile(
    blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col, EVICT_FIRST: tl.constexpr = False
):
    """``[rows, cols]`` of the token's stack in fp32: finished blocks, then the partial one, zeros past it."""
    block_rows = (rows < n_finished)[:, None] & in_col[None, :]
    partial_rows = (rows == n_finished)[:, None] & in_col[None, :]
    if EVICT_FIRST:
        blocks = tl.load(
            blocks_ptr + (token * n_finished + rows[:, None]) * hidden + cols[None, :],
            mask=block_rows,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        partial = tl.load(
            partial_ptr + token * hidden + cols[None, :] + 0 * rows[:, None],
            mask=partial_rows,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    else:
        blocks = tl.load(
            blocks_ptr + (token * n_finished + rows[:, None]) * hidden + cols[None, :], mask=block_rows, other=0.0
        ).to(tl.float32)
        partial = tl.load(
            partial_ptr + token * hidden + cols[None, :] + 0 * rows[:, None], mask=partial_rows, other=0.0
        ).to(tl.float32)
    return blocks + partial


@triton.jit
def _query_tile(query_ptr, lanes, cols, in_query, in_col, hidden):
    return tl.load(
        query_ptr + lanes[:, None] * hidden + cols[None, :], mask=in_query[:, None] & in_col[None, :], other=0.0
    )


@triton.jit(do_not_specialize=["n_finished", "n_queries", "hidden_units"])
def _residual_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    rstd_ptr,
    weight_ptr,
    n_finished,
    n_queries,
    hidden_units,
    eps,
    scale,
    STACK_PAD: tl.constexpr,
    QUERY_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    token = tl.program_id(0).to(tl.int64)
    hidden = hidden_units * STRIDE_SCALE
    rows = tl.arange(0, STACK_PAD)
    lanes = tl.arange(0, QUERY_PAD)
    in_stack = rows <= n_finished
    in_query = lanes < n_queries
    # Per-tile 2D reduction keeps register footprint tiny (40-116 regs across STACK_PAD <= 8 -> 2-4x higher occupancy)
    # while sweeping BLOCK=512 across hidden (only 5 tiles at H=2304).
    sq_sum = tl.zeros((STACK_PAD,), dtype=tl.float32)
    dots_sum = tl.zeros((STACK_PAD, QUERY_PAD), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col)
        q = _query_tile(query_ptr, lanes, cols, in_query, in_col, hidden)
        sq_sum += tl.sum(x * x, axis=1)
        dots_sum += tl.sum(x[:, None, :] * q[None, :, :], axis=2)
    rstd = tl.rsqrt(sq_sum / hidden + eps)
    # (r * x) . q = r * (x . q): the score of the normalized row.
    scores = tl.where(in_stack[:, None], dots_sum * rstd[:, None] * scale, float("-inf"))
    exps = tl.exp(scores - tl.max(scores, axis=0)[None, :])
    weights = exps / tl.sum(exps, axis=0)[None, :]
    tl.store(rstd_ptr + token * STACK_PAD + rows, rstd)
    tl.store(weight_ptr + (token * STACK_PAD + rows[:, None]) * QUERY_PAD + lanes[None, :], weights)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        y = (
            _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col, EVICT_FIRST=True)
            * rstd[:, None]
        )
        # Summed over the stack rows, which each thread holds: no reduction across threads.
        out = tl.sum(weights[:, :, None] * y[:, None, :], axis=0)
        tl.store(
            out_ptr + (token * n_queries + lanes[:, None]) * hidden + cols[None, :],
            out,
            mask=in_query[:, None] & in_col[None, :],
            eviction_policy="evict_first",
        )


@triton.jit(do_not_specialize=["n_finished", "n_queries", "hidden_units"])
def _residual_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    grad_ptr,
    rstd_ptr,
    weight_ptr,
    dblocks_ptr,
    dpartial_ptr,
    dscore_ptr,
    n_finished,
    n_queries,
    hidden_units,
    scale,
    STACK_PAD: tl.constexpr,
    QUERY_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    STORE_DSCORE: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    # With y_i = r_i * x_i, s_ij = scale * y_i . q_j, w = softmax_i(s) and out_j = sum_i w_ij y_i:
    #   g_ij = dout_j . y_i,  ds_ij = w_ij * (g_ij - sum_k w_kj g_kj),
    #   dy_i = sum_j w_ij dout_j + scale * sum_j ds_ij q_j,  y_i . dy_i = sum_j (w_ij g_ij + ds_ij s_ij),
    #   dx_i = r_i * (dy_i - y_i * (y_i . dy_i) / hidden).
    token = tl.program_id(0).to(tl.int64)
    hidden = hidden_units * STRIDE_SCALE
    rows = tl.arange(0, STACK_PAD)
    lanes = tl.arange(0, QUERY_PAD)
    in_stack = rows <= n_finished
    in_query = lanes < n_queries
    rstd = tl.load(rstd_ptr + token * STACK_PAD + rows)
    weights = tl.load(weight_ptr + (token * STACK_PAD + rows[:, None]) * QUERY_PAD + lanes[None, :])
    weights = tl.where(in_stack[:, None] & in_query[None, :], weights, 0.0)
    # Per-tile 2D reduction drops 3D [STACK_PAD, QUERY_PAD, BLOCK] register accumulators, cutting regs 20-35% and
    # doubling tile width on S=4..8, Q=4.
    g_sum = tl.zeros((STACK_PAD, QUERY_PAD), dtype=tl.float32)
    dots_sum = tl.zeros((STACK_PAD, QUERY_PAD), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        y = _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col) * rstd[:, None]
        dout = tl.load(
            grad_ptr + (token * n_queries + lanes[:, None]) * hidden + cols[None, :],
            mask=in_query[:, None] & in_col[None, :],
            other=0.0,
        )
        q = _query_tile(query_ptr, lanes, cols, in_query, in_col, hidden)
        g_sum += tl.sum(y[:, None, :] * dout[None, :, :], axis=2)
        dots_sum += tl.sum(y[:, None, :] * q[None, :, :], axis=2)
    scores = dots_sum * scale
    dscore = weights * (g_sum - tl.sum(weights * g_sum, axis=0)[None, :])
    y_dot_dy = tl.sum(weights * g_sum + dscore * scores, axis=1)
    if STORE_DSCORE:
        tl.store(dscore_ptr + (token * STACK_PAD + rows[:, None]) * QUERY_PAD + lanes[None, :], dscore)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        y = (
            _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col, EVICT_FIRST=True)
            * rstd[:, None]
        )
        dout = tl.load(
            grad_ptr + (token * n_queries + lanes[:, None]) * hidden + cols[None, :],
            mask=in_query[:, None] & in_col[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        q = _query_tile(query_ptr, lanes, cols, in_query, in_col, hidden)
        # Summed over the queries, which each thread holds.
        dy = tl.sum(weights[:, :, None] * dout[None, :, :] + scale * dscore[:, :, None] * q[None, :, :], axis=1)
        dx = rstd[:, None] * (dy - y * (y_dot_dy / hidden)[:, None])
        block_rows = (rows < n_finished)[:, None] & in_col[None, :]
        tl.store(
            dblocks_ptr + (token * n_finished + rows[:, None]) * hidden + cols[None, :],
            dx.to(dblocks_ptr.dtype.element_ty),
            mask=block_rows,
            eviction_policy="evict_first",
        )
        partial_rows = (rows == n_finished)[:, None] & in_col[None, :]
        tl.store(
            dpartial_ptr + token * hidden + cols[None, :] + 0 * rows[:, None],
            dx.to(dpartial_ptr.dtype.element_ty),
            mask=partial_rows,
            eviction_policy="evict_first",
        )


def _normalized_stack(blocks: torch.Tensor, partial: torch.Tensor, eps: float) -> torch.Tensor:
    stack = torch.cat([blocks.float(), partial.float().unsqueeze(-2)], dim=-2)
    return stack * torch.rsqrt(stack.square().mean(-1, keepdim=True) + eps)


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float, scale: float):
        tokens, finished, hidden = blocks.shape
        stack_pad, query_pad = _stack_pad(finished + 1), _query_pad(queries.shape[0])
        stride_scale = 8 if hidden % 8 == 0 else 1
        out = torch.empty(tokens, queries.shape[0], hidden, device=blocks.device, dtype=torch.float32)
        rstd = torch.empty(tokens, stack_pad, device=blocks.device, dtype=torch.float32)
        weights = torch.empty(tokens, stack_pad, query_pad, device=blocks.device, dtype=torch.float32)
        if tokens:
            # No finished block: a one-element buffer of the blocks' dtype stands in for the empty pointer, unread.
            _residual_fwd_kernel[(tokens,)](
                blocks if finished else blocks.new_empty(1), partial, queries, out, rstd, weights,
                finished, queries.shape[0], hidden // stride_scale, eps, scale,
                STACK_PAD=stack_pad, QUERY_PAD=query_pad, BLOCK=_columns_fwd(stack_pad, query_pad),
                STRIDE_SCALE=stride_scale,
            )  # fmt: skip
        ctx.save_for_backward(blocks, partial, queries, rstd, weights)
        ctx.eps, ctx.scale = eps, scale
        _recipe_tls.last = (out.data_ptr(), blocks, partial, rstd, weights, finished)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blocks, partial, queries, rstd, weights = ctx.saved_tensors
        tokens, finished, hidden = blocks.shape
        stack_pad, query_pad = rstd.shape[1], weights.shape[2]
        stride_scale = 8 if hidden % 8 == 0 else 1
        needs_queries = ctx.needs_input_grad[2]
        dblocks, dpartial = torch.empty_like(blocks), torch.empty_like(partial)
        # One row when unread: the kernel takes a real pointer whether it stores the score gradient or not.
        dscore = torch.empty(tokens if needs_queries else 1, stack_pad, query_pad, device=blocks.device)
        if tokens:
            _residual_bwd_kernel[(tokens,)](
                blocks if finished else blocks.new_empty(1), partial, queries, _aligned(grad_out), rstd, weights,
                dblocks if finished else blocks.new_empty(1), dpartial, dscore,
                finished, queries.shape[0], hidden // stride_scale, ctx.scale,
                STACK_PAD=stack_pad, QUERY_PAD=query_pad, BLOCK=_columns(stack_pad, query_pad),
                STORE_DSCORE=needs_queries, STRIDE_SCALE=stride_scale,
            )  # fmt: skip
        dqueries = None
        if needs_queries:
            # A trained query (a full fine-tune) sums over every token: the stack is renormalized for it alone.
            normalized = _normalized_stack(blocks, partial, ctx.eps)
            dscore = dscore[:, : finished + 1, : queries.shape[0]]
            dqueries = ctx.scale * torch.einsum("tnq,tnh->qh", dscore, normalized)
        return dblocks, dpartial, dqueries, None, None


@triton.jit(do_not_specialize=["n_finished", "q_idx", "hidden_units"])
def _reconstruct_residual_query_kernel(
    blocks_ptr,
    partial_ptr,
    rstd_ptr,
    weight_ptr,
    out_ptr,
    n_finished,
    q_idx,
    hidden_units,
    STACK_PAD: tl.constexpr,
    QUERY_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """1-CTA/token 128-bit ``v4.b32`` reconstruction of one ``AttentionResidual`` query output ``[N, H]`` fp32 from
    its already-saved ``(blocks, partial, rstd, weights)`` stack: loads ``rstd``/``weights`` once per token and sweeps
    ``BLOCK=1024`` (3 tiles at H=2304, 32-80 regs, 0 B spills)."""
    token = tl.program_id(0).to(tl.int64)
    hidden = hidden_units * STRIDE_SCALE
    rows = tl.arange(0, STACK_PAD)
    in_stack = rows <= n_finished
    rstd = tl.load(rstd_ptr + token * STACK_PAD + rows)
    w_q = tl.load(weight_ptr + (token * STACK_PAD + rows) * QUERY_PAD + q_idx)
    w_q = tl.where(in_stack, w_q, 0.0)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        y = (
            _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col, EVICT_FIRST=True)
            * rstd[:, None]
        )
        out = tl.sum(w_q[:, None] * y, axis=0)
        tl.store(out_ptr + token * hidden + cols, out, mask=in_col, eviction_policy="evict_first")


def reconstruct_attention_residual_query(
    blocks: torch.Tensor,
    partial: torch.Tensor,
    rstd: torch.Tensor,
    weights: torch.Tensor,
    q_idx: int,
) -> torch.Tensor:
    """Reconstruct ``attention_residual(...)[..., q_idx, :]`` as contiguous ``[N, H]`` fp32 from saved stack state."""
    tokens, finished, hidden = blocks.shape
    out = torch.empty((tokens, hidden), device=blocks.device, dtype=torch.float32)
    if tokens == 0 or hidden == 0:
        return out
    if blocks.is_cuda:
        stack_pad, query_pad = rstd.shape[1], weights.shape[2]
        stride_scale = 8 if hidden % 8 == 0 else 1
        block = _reconstruct_block(stack_pad)
        _reconstruct_residual_query_kernel[(tokens,)](
            blocks if finished else blocks.new_empty(1),
            partial,
            rstd,
            weights,
            out,
            finished,
            int(q_idx),
            hidden // stride_scale,
            STACK_PAD=stack_pad,
            QUERY_PAD=query_pad,
            BLOCK=block,
            STRIDE_SCALE=stride_scale,
            num_warps=4,
        )
        return out
    if finished:
        stack = torch.cat([blocks.float(), partial.float().unsqueeze(1)], dim=1)
    else:
        stack = partial.float().unsqueeze(1)
    y = stack * rstd[:, : finished + 1, None]
    w_q = weights[:, : finished + 1, int(q_idx), None]
    out.copy_((w_q * y).sum(dim=1))
    return out


def propagate_residual_recipes(out: torch.Tensor, slices: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Propagate a multi-query ``attention_residual`` recipe onto each ``unbind(-2)`` slice ``q_idx``."""
    raw = getattr(out, _RESIDUAL_RECIPE_ATTR, None)
    if raw is not None and len(raw) == 7 and raw[0] == out.data_ptr() and raw[1] == out._version:
        blocks, partial, rstd, weights, finished = raw[2], raw[3], raw[4], raw[5], raw[6]
        for q_idx, s in enumerate(slices):
            setattr(
                s,
                _RESIDUAL_RECIPE_ATTR,
                (s.data_ptr(), s._version, blocks, partial, rstd, weights, finished, q_idx),
            )
    return slices


def get_query_residual_recipe(
    tensor: torch.Tensor, n_rows: int, hidden_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Return ``(blocks, partial, rstd, weights, q_idx)`` if ``tensor`` carries an unmutated residual recipe."""
    if tensor.dtype != torch.float32:
        return None
    raw = getattr(tensor, _RESIDUAL_RECIPE_ATTR, None)
    if raw is None or len(raw) != 8:
        return None
    ptr, ver, blocks, partial, rstd, weights, finished, q_idx = raw
    if ptr != tensor.data_ptr() or ver != tensor._version:
        return None
    if (
        blocks.ndim != 3
        or blocks.shape[0] != n_rows
        or blocks.shape[1] != finished
        or blocks.shape[2] != hidden_size
        or partial.shape != (n_rows, hidden_size)
        or rstd.shape[0] != n_rows
        or weights.shape[0] != n_rows
        or not (0 <= q_idx < weights.shape[2])
    ):
        return None
    return blocks, partial, rstd, weights, q_idx


def _columns_gram(stack_pad: int, query_pad: int) -> int:
    """Sweep width for the Gram-matrix fused ``AttentionResidual + RMSNorm->bf16`` forward kernel (``STACK_PAD <= 8``):
    keeps ``gram`` (``S*S*B``) + ``dots`` (``S*Q*B``) inside 32-48 floats/thread at 4 warps (0 B spills on sm_90a)."""
    per_column = stack_pad * (stack_pad + query_pad)
    cap = 64 if stack_pad >= 8 else 256
    return min(cap, max(32, 1 << ((_ACCUMULATOR // per_column).bit_length() - 1)))


@triton.jit(do_not_specialize=["n_finished", "n_queries", "hidden_units"])
def _residual_rms_norm_cast_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    norm_w_ptr,
    out_ptr,
    rstd_ptr,
    weight_ptr,
    norm_rstd_ptr,
    y_dot_y_ptr,
    n_finished,
    n_queries,
    hidden_units,
    eps,
    scale,
    norm_eps,
    STACK_PAD: tl.constexpr,
    QUERY_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Zero-extra-pass fused ``AttentionResidual + frozen weighted RMSNorm(fp32)->bf16``.

    Pass 1 accumulates the tiny ``[STACK_PAD, STACK_PAD]`` Gram matrix ``x_i . x_j`` alongside ``x_i . q_j``, yielding
    exact ``||out_q||^2 = sum_{i,j} w_{iq} w_{jq} (y_i . y_j)`` and ``norm_rstd_q`` before Pass 2 begins so Pass 2
    writes bf16 directly with zero fp32 intermediate tensor.
    """
    token = tl.program_id(0).to(tl.int64)
    hidden = hidden_units * STRIDE_SCALE
    rows = tl.arange(0, STACK_PAD)
    lanes = tl.arange(0, QUERY_PAD)
    in_stack = rows <= n_finished
    in_query = lanes < n_queries

    gram = tl.zeros((STACK_PAD, STACK_PAD, BLOCK), dtype=tl.float32)
    dots = tl.zeros((STACK_PAD, QUERY_PAD, BLOCK), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col)
        q = _query_tile(query_ptr, lanes, cols, in_query, in_col, hidden)
        gram += x[:, None, :] * x[None, :, :]
        dots += x[:, None, :] * q[None, :, :]

    gram_sum = tl.sum(gram, axis=2)
    eye = rows[:, None] == rows[None, :]
    squares = tl.sum(tl.where(eye, gram_sum, 0.0), axis=1)
    rstd = tl.rsqrt(squares / hidden + eps)

    scores = tl.where(in_stack[:, None], tl.sum(dots, axis=2) * rstd[:, None] * scale, float("-inf"))
    exps = tl.exp(scores - tl.max(scores, axis=0)[None, :])
    weights = exps / tl.sum(exps, axis=0)[None, :]
    w_valid = tl.where(in_stack[:, None] & in_query[None, :], weights, 0.0)

    y_dot_y = gram_sum * (rstd[:, None] * rstd[None, :])
    t_iq = tl.sum(y_dot_y[:, :, None] * w_valid[None, :, :], axis=1)
    out_sq = tl.sum(w_valid * t_iq, axis=0)
    norm_rstd = tl.rsqrt(tl.maximum(out_sq, 0.0) / hidden + norm_eps)

    tl.store(rstd_ptr + token * STACK_PAD + rows, rstd)
    tl.store(weight_ptr + (token * STACK_PAD + rows[:, None]) * QUERY_PAD + lanes[None, :], weights)
    tl.store(norm_rstd_ptr + token * QUERY_PAD + lanes, norm_rstd)
    tl.store(y_dot_y_ptr + (token * STACK_PAD + rows[:, None]) * STACK_PAD + rows[None, :], y_dot_y)

    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        y = (
            _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col, EVICT_FIRST=True)
            * rstd[:, None]
        )
        out = tl.sum(w_valid[:, :, None] * y[:, None, :], axis=0)
        nw = _query_tile(norm_w_ptr, lanes, cols, in_query, in_col, hidden).to(tl.float32)
        res = (out * norm_rstd[:, None] * nw).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + (token * n_queries + lanes[:, None]) * hidden + cols[None, :],
            res,
            mask=in_query[:, None] & in_col[None, :],
            eviction_policy="evict_first",
        )


@triton.jit(do_not_specialize=["n_finished", "n_queries", "hidden_units"])
def _residual_rms_norm_cast_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    norm_w_ptr,
    grad_ptr,
    rstd_ptr,
    weight_ptr,
    norm_rstd_ptr,
    y_dot_y_ptr,
    dblocks_ptr,
    dpartial_ptr,
    dscore_ptr,
    n_finished,
    n_queries,
    hidden_units,
    scale,
    STACK_PAD: tl.constexpr,
    QUERY_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    STORE_DSCORE: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Exact backward for fused ``AttentionResidual + frozen weighted RMSNorm(fp32)->bf16`` using the saved
    ``[STACK_PAD, STACK_PAD]`` Gram matrix ``y_dot_y`` (zero extra pass, half the grad HBM reads)."""
    token = tl.program_id(0).to(tl.int64)
    hidden = hidden_units * STRIDE_SCALE
    rows = tl.arange(0, STACK_PAD)
    lanes = tl.arange(0, QUERY_PAD)
    in_stack = rows <= n_finished
    in_query = lanes < n_queries

    rstd = tl.load(rstd_ptr + token * STACK_PAD + rows)
    weights = tl.load(weight_ptr + (token * STACK_PAD + rows[:, None]) * QUERY_PAD + lanes[None, :])
    w_valid = tl.where(in_stack[:, None] & in_query[None, :], weights, 0.0)
    norm_rstd = tl.load(norm_rstd_ptr + token * QUERY_PAD + lanes)
    y_dot_y = tl.load(y_dot_y_ptr + (token * STACK_PAD + rows[:, None]) * STACK_PAD + rows[None, :])

    g_m = tl.zeros((STACK_PAD, QUERY_PAD), dtype=tl.float32)
    dots_sum = tl.zeros((STACK_PAD, QUERY_PAD), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        y = _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col) * rstd[:, None]
        dout = tl.load(
            grad_ptr + (token * n_queries + lanes[:, None]) * hidden + cols[None, :],
            mask=in_query[:, None] & in_col[None, :],
            other=0.0,
        ).to(tl.float32)
        nw = _query_tile(norm_w_ptr, lanes, cols, in_query, in_col, hidden).to(tl.float32)
        m = dout * nw
        q = _query_tile(query_ptr, lanes, cols, in_query, in_col, hidden)
        g_m += tl.sum(y[:, None, :] * m[None, :, :], axis=2)
        dots_sum += tl.sum(y[:, None, :] * q[None, :, :], axis=2)

    out_dot_m = tl.sum(w_valid * g_m, axis=0)
    c_q = out_dot_m * norm_rstd * norm_rstd / hidden
    t_iq = tl.sum(y_dot_y[:, :, None] * w_valid[None, :, :], axis=1)
    g_eff = norm_rstd[None, :] * (g_m - c_q[None, :] * t_iq)

    scores = dots_sum * scale
    dscore = w_valid * (g_eff - tl.sum(w_valid * g_eff, axis=0)[None, :])
    y_dot_dy = tl.sum(w_valid * g_eff + dscore * scores, axis=1)
    if STORE_DSCORE:
        tl.store(dscore_ptr + (token * STACK_PAD + rows[:, None]) * QUERY_PAD + lanes[None, :], dscore)

    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        y = (
            _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col, EVICT_FIRST=True)
            * rstd[:, None]
        )
        dout = tl.load(
            grad_ptr + (token * n_queries + lanes[:, None]) * hidden + cols[None, :],
            mask=in_query[:, None] & in_col[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        nw = _query_tile(norm_w_ptr, lanes, cols, in_query, in_col, hidden).to(tl.float32)
        q = _query_tile(query_ptr, lanes, cols, in_query, in_col, hidden)
        out = tl.sum(w_valid[:, :, None] * y[:, None, :], axis=0)
        dmix = norm_rstd[:, None] * (dout * nw - c_q[:, None] * out)
        dy = tl.sum(w_valid[:, :, None] * dmix[None, :, :] + scale * dscore[:, :, None] * q[None, :, :], axis=1)
        dx = rstd[:, None] * (dy - y * (y_dot_dy / hidden)[:, None])
        block_rows = (rows < n_finished)[:, None] & in_col[None, :]
        tl.store(
            dblocks_ptr + (token * n_finished + rows[:, None]) * hidden + cols[None, :],
            dx.to(dblocks_ptr.dtype.element_ty),
            mask=block_rows,
            eviction_policy="evict_first",
        )
        partial_rows = (rows == n_finished)[:, None] & in_col[None, :]
        tl.store(
            dpartial_ptr + token * hidden + cols[None, :] + 0 * rows[:, None],
            dx.to(dpartial_ptr.dtype.element_ty),
            mask=partial_rows,
            eviction_policy="evict_first",
        )


class _AttentionResidualRMSNormCast(torch.autograd.Function):
    """Fused ``AttentionResidual + frozen weighted RMSNorm(fp32)->out_dtype`` (``STACK_PAD <= 4``)."""

    @staticmethod
    def forward(
        ctx,
        blocks: torch.Tensor,
        partial: torch.Tensor,
        queries: torch.Tensor,
        norm_weights: torch.Tensor,
        eps: float,
        scale: float,
        norm_eps: float,
        out_dtype: torch.dtype,
    ):
        tokens, finished, hidden = blocks.shape
        n_queries = queries.shape[0]
        stack_pad, query_pad = _stack_pad(finished + 1), _query_pad(n_queries)
        stride_scale = 8 if hidden % 8 == 0 else 1
        out = torch.empty(tokens, n_queries, hidden, device=blocks.device, dtype=out_dtype)
        rstd = torch.empty(tokens, stack_pad, device=blocks.device, dtype=torch.float32)
        weights = torch.empty(tokens, stack_pad, query_pad, device=blocks.device, dtype=torch.float32)
        norm_rstd = torch.empty(tokens, query_pad, device=blocks.device, dtype=torch.float32)
        y_dot_y = torch.empty(tokens, stack_pad, stack_pad, device=blocks.device, dtype=torch.float32)
        if tokens:
            _residual_rms_norm_cast_fwd_kernel[(tokens,)](
                blocks if finished else blocks.new_empty(1), partial, queries, norm_weights,
                out, rstd, weights, norm_rstd, y_dot_y,
                finished, n_queries, hidden // stride_scale, eps, scale, norm_eps,
                STACK_PAD=stack_pad, QUERY_PAD=query_pad, BLOCK=_columns_gram(stack_pad, query_pad),
                STRIDE_SCALE=stride_scale,
            )  # fmt: skip
        ctx.save_for_backward(blocks, partial, queries, norm_weights, rstd, weights, norm_rstd, y_dot_y)
        ctx.eps, ctx.scale = eps, scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        blocks, partial, queries, norm_weights, rstd, weights, norm_rstd, y_dot_y = ctx.saved_tensors
        tokens, finished, hidden = blocks.shape
        stack_pad, query_pad = rstd.shape[1], weights.shape[2]
        stride_scale = 8 if hidden % 8 == 0 else 1
        needs_queries = ctx.needs_input_grad[2]
        dblocks, dpartial = torch.empty_like(blocks), torch.empty_like(partial)
        dscore = torch.empty(tokens if needs_queries else 1, stack_pad, query_pad, device=blocks.device)
        if tokens:
            _residual_rms_norm_cast_bwd_kernel[(tokens,)](
                blocks if finished else blocks.new_empty(1), partial, queries, norm_weights, _aligned(grad_out),
                rstd, weights, norm_rstd, y_dot_y,
                dblocks if finished else blocks.new_empty(1), dpartial, dscore,
                finished, queries.shape[0], hidden // stride_scale, ctx.scale,
                STACK_PAD=stack_pad, QUERY_PAD=query_pad, BLOCK=_columns(stack_pad, query_pad),
                STORE_DSCORE=needs_queries, STRIDE_SCALE=stride_scale,
            )  # fmt: skip
        dqueries = None
        if needs_queries:
            normalized = _normalized_stack(blocks, partial, ctx.eps)
            dscore = dscore[:, : finished + 1, : queries.shape[0]]
            dqueries = ctx.scale * torch.einsum("tnq,tnh->qh", dscore, normalized)
        return dblocks, dpartial, dqueries, None, None, None, None, None


_MAX_FUSED_NORM_STACK_PAD = 8


def attention_residual_rms_norm_cast(
    block_states: torch.Tensor,
    partial: torch.Tensor,
    queries: torch.Tensor,
    norm_weights: torch.Tensor,
    eps: float,
    scale: float,
    norm_eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused ``RMSNorm(attention_residual(...)) * norm_weights -> out_dtype`` for frozen ``norm_weights`` and
    ``finished + 1 <= 4``, eliminating fp32 ``[N, Q, H]`` saves (``-18 to -36 KiB/tok``) with zero extra HBM pass."""
    hidden = partial.shape[-1]
    lead = partial.shape[:-1]
    tokens = math.prod(lead)
    blocks = _aligned(block_states.reshape(tokens, block_states.shape[-2], hidden))
    flat_partial = _aligned(partial.reshape(tokens, hidden))
    out = _AttentionResidualRMSNormCast.apply(
        blocks,
        flat_partial,
        _aligned(queries.float()),
        _aligned(norm_weights.view(queries.shape[0], hidden)),
        eps,
        scale,
        norm_eps,
        out_dtype,
    )
    return out.view(*lead, queries.shape[0], hidden)


def attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float, scale: float
) -> torch.Tensor:
    """``[..., queries, hidden]`` fp32: ``softmax_blocks(scale * norm(stack) @ queries.T)`` applied to ``norm(stack)``,
    where ``stack`` is the ``[..., n, hidden]`` finished ``block_states`` and the ``[..., hidden]`` ``partial`` one,
    in fp32, and ``norm`` the weightless RMS norm at ``eps``. CUDA only; the caller keeps the eager form elsewhere."""
    hidden = partial.shape[-1]
    lead = partial.shape[:-1]
    if block_states.shape[:-2] != lead or block_states.shape[-1] != hidden:
        raise ValueError(
            f"attention_residual: block_states {tuple(block_states.shape)} do not stack with partial "
            f"{tuple(partial.shape)}"
        )
    if queries.ndim != 2 or queries.shape[1] != hidden or not 1 <= queries.shape[0] <= _MAX_QUERIES:
        raise ValueError(
            f"attention_residual takes 1 to {_MAX_QUERIES} queries of width {hidden}, got {tuple(queries.shape)}"
        )
    # Explicit counts, as a -1 cannot be resolved for a stack with no finished block (the first block of a forward).
    tokens = math.prod(lead)
    blocks = _aligned(block_states.reshape(tokens, block_states.shape[-2], hidden))
    # Keep ``partial`` in its native dtype (bf16 or fp32): ``_stack_tile`` upcasts to fp32 in registers and the
    # backward rounds ``dpartial`` back to ``partial.dtype`` in-kernel, saving eager bf16<->fp32 casts and activation HBM.
    flat_partial = _aligned(partial.reshape(tokens, hidden))
    _recipe_tls.last = None
    try:
        out = _AttentionResidual.apply(blocks, flat_partial, _aligned(queries.float()), eps, scale)
        last = _recipe_tls.last
    finally:
        _recipe_tls.last = None
    view = out.view(*lead, queries.shape[0], hidden)
    if last is not None and last[0] == out.data_ptr():
        _, b_r, p_r, rstd_r, w_r, fin_r = last
        setattr(view, _RESIDUAL_RECIPE_ATTR, (view.data_ptr(), view._version, b_r, p_r, rstd_r, w_r, fin_r))
    return view


def warm_attention_residual_kernels(device: torch.device, dtype: torch.dtype, hidden: int, max_finished: int) -> None:
    """Compile the forward and both backwards (with and without a query gradient) for blocks of ``dtype`` with native
    and fp32 ``partial`` dtypes, at every stack padding up to ``max_finished`` finished blocks and both query paddings,
    and run a stack with none. Rank-local."""
    widths = sorted({_stack_pad(rows) for rows in range(1, max_finished + 2)})
    # The widest stack of each padding, and no finished block at all (the first block of a forward), which takes the
    # stand-in blocks pointer: the same binaries, run once so load exercises that path.
    stacks = [0] + [stack_pad - 1 for stack_pad in widths]
    partial_dtypes = (dtype,) if dtype == torch.float32 else (dtype, torch.float32)
    for finished in stacks:
        for partial_dtype in partial_dtypes:
            blocks = torch.zeros(1, finished, hidden, device=device, dtype=dtype, requires_grad=True)
            partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
            # One query, and the four lanes three and four queries share.
            for n_queries, trained in itertools.product((1, _MAX_QUERIES), (False, True)):
                queries = torch.zeros(n_queries, hidden, device=device, dtype=torch.float32, requires_grad=trained)
                out = attention_residual(blocks, partial, queries, 1e-6, hidden**-0.5)
                if not trained:
                    raw = getattr(out, _RESIDUAL_RECIPE_ATTR, None)
                    if raw is not None:
                        reconstruct_attention_residual_query(raw[2], raw[3], raw[4], raw[5], 0)
                inputs = (blocks, partial, queries) if trained else (blocks, partial)
                torch.autograd.grad(out, inputs, torch.ones_like(out))
            # Also warm the Wave-10 fused AttentionResidual + RMSNorm->bf16 kernels for STACK_PAD <= 8.
            if _stack_pad(finished + 1) <= _MAX_FUSED_NORM_STACK_PAD:
                for n_queries in (1, 3):
                    queries = torch.zeros(n_queries, hidden, device=device, dtype=torch.float32)
                    norm_w = torch.ones(n_queries, hidden, device=device, dtype=dtype)
                    out = attention_residual_rms_norm_cast(
                        blocks, partial, queries, norm_w, 1e-6, hidden**-0.5, 1e-6, dtype
                    )
                    torch.autograd.grad(out, (blocks, partial), torch.ones_like(out))
