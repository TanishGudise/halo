"""Triton kernels for Inkling 2's attention residuals: per token, RMS-normalize the finished block states and the partial
one, score them against a few learned queries, softmax over the blocks and sum, in fp32, forward and backward. One
program per token with no atomic; the hidden size, the block count and the token count are runtime arguments, so a
block dtype compiles one binary per stack and query padding."""

from __future__ import annotations

import itertools
import math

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
    """The widest power-of-two sweep (capped at 512) whose accumulators fit ``_ACCUMULATOR``: the forward keeps one
    row-by-column sum of squares and one per query, the backward two per query. Capping at 512 keeps every load/store
    128-bit ``v4.b32`` at 4 warps while holding registers to 48-106 on ``STACK_PAD <= 4`` (0 B spills in Triton 3.6/3.7
    and 2-2.7x higher CTA occupancy)."""
    per_column = stack_pad * max(1 + query_pad, 2 * query_pad)
    return min(512, max(32, 1 << ((_ACCUMULATOR // per_column).bit_length() - 1)))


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
    # Elementwise partial sums over the sweep, each reduced across the columns once after it: a reduction across the
    # program's threads inside the sweep would stall it every tile.
    squares = tl.zeros((STACK_PAD, BLOCK), dtype=tl.float32)
    dots = tl.zeros((STACK_PAD, QUERY_PAD, BLOCK), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = _stack_tile(blocks_ptr, partial_ptr, token, rows, cols, n_finished, hidden, in_col)
        q = _query_tile(query_ptr, lanes, cols, in_query, in_col, hidden)
        squares += x * x
        dots += x[:, None, :] * q[None, :, :]
    rstd = tl.rsqrt(tl.sum(squares, axis=1) / hidden + eps)
    # (r * x) . q = r * (x . q): the score of the normalized row.
    scores = tl.where(in_stack[:, None], tl.sum(dots, axis=2) * rstd[:, None] * scale, float("-inf"))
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
    # Elementwise partial sums, reduced across the columns once after the sweep, as in the forward.
    g = tl.zeros((STACK_PAD, QUERY_PAD, BLOCK), dtype=tl.float32)
    dots = tl.zeros((STACK_PAD, QUERY_PAD, BLOCK), dtype=tl.float32)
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
        g += y[:, None, :] * dout[None, :, :]
        dots += y[:, None, :] * q[None, :, :]
    g_sum = tl.sum(g, axis=2)
    scores = tl.sum(dots, axis=2) * scale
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
                STACK_PAD=stack_pad, QUERY_PAD=query_pad, BLOCK=_columns(stack_pad, query_pad),
                STRIDE_SCALE=stride_scale,
            )  # fmt: skip
        ctx.save_for_backward(blocks, partial, queries, rstd, weights)
        ctx.eps, ctx.scale = eps, scale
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
    out = _AttentionResidual.apply(blocks, flat_partial, _aligned(queries.float()), eps, scale)
    return out.view(*lead, queries.shape[0], hidden)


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
                inputs = (blocks, partial, queries) if trained else (blocks, partial)
                torch.autograd.grad(out, inputs, torch.ones_like(out))
