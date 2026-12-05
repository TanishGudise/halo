"""Fused passes over the fp32 score tiles of chunked causal attention (``sdpa_flex_sliding``'s wide-head global
layers past the matmul budget), between the cuBLAS GEMMs that produce and consume them. Each replaces a chain of eager
mask / exp / subtract / multiply / cast kernels, every one a full read and write of the tile, with one or two reads.

Rows are a KV head's query heads interleaved per position (row ``r`` sits at position ``r // group``); a key at
position ``j`` is visible to a row at position ``i`` when ``j <= i``. ``logsumexp`` and ``row_dot`` are ``[N, rows]``
buffers over every row of the call, natural-log and ``dO . O`` respectively; each pass takes the offset of its tile's
first row. Tiles are small (a few thousand fp32 elements a program), so no head_dim reaches a register file.

Off CUDA, and without Triton, each pass runs the torch ops it fuses."""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: the torch passes serve
    triton = None

LOG2_E = 1.4426950408889634
_ROWS, _COLS, _ROW_WARPS = 8, 512, 4
_KEYS, _TILE_COLS, _TILE_WARPS = 32, 128, 4


def _use_triton(tensor: torch.Tensor) -> bool:
    return triton is not None and (tensor.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


if triton is not None:

    @triton.jit
    def _block_softmax_kernel(
        S,
        P,
        LSE,
        stride_sn,
        stride_sm,
        stride_pn,
        stride_pm,
        stride_ln,
        n_rows,
        n_cols,
        row0,
        qk_scale,
        GROUP: tl.constexpr,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
    ):
        n = tl.program_id(1)
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        row_ok = rows < n_rows
        pos = (row0 + rows) // GROUP
        m_i = tl.full([ROWS], float("-inf"), dtype=S.dtype.element_ty)
        l_i = tl.zeros([ROWS], dtype=S.dtype.element_ty)
        for start in range(0, n_cols, COLS):
            cols = start + tl.arange(0, COLS)
            ok = row_ok[:, None] & (cols[None, :] < n_cols)
            x = tl.load(S + n * stride_sn + rows[:, None] * stride_sm + cols[None, :], mask=ok, other=0.0)
            x = tl.where(ok & (cols[None, :] <= pos[:, None]), x * qk_scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(x, 1))
            l_i = l_i * tl.math.exp2(m_i - m_new) + tl.sum(tl.math.exp2(x - m_new[:, None]), 1)
            m_i = m_new
        lse2 = m_i + tl.math.log2(l_i)
        for start in range(0, n_cols, COLS):
            cols = start + tl.arange(0, COLS)
            ok = row_ok[:, None] & (cols[None, :] < n_cols)
            x = tl.load(S + n * stride_sn + rows[:, None] * stride_sm + cols[None, :], mask=ok, other=0.0)
            x = tl.where(ok & (cols[None, :] <= pos[:, None]), x * qk_scale, float("-inf"))
            p = tl.math.exp2(x - lse2[:, None])
            tl.store(P + n * stride_pn + rows[:, None] * stride_pm + cols[None, :], p.to(P.dtype.element_ty), mask=ok)
        tl.store(LSE + n * stride_ln + row0 + rows, lse2 / LOG2_E_CONST, mask=row_ok)

    @triton.jit
    def _query_grad_kernel(
        S,
        DP,
        LSE,
        ROW_DOT,
        DS,
        stride_sn,
        stride_sm,
        stride_dn,
        stride_dm,
        stride_gn,
        stride_gm,
        stride_ln,
        n_rows,
        n_cols,
        row0,
        qk_scale,
        scale,
        GROUP: tl.constexpr,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
    ):
        n = tl.program_id(1)
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        row_ok = rows < n_rows
        pos = (row0 + rows) // GROUP
        lse2 = tl.load(LSE + n * stride_ln + row0 + rows, mask=row_ok, other=0.0) * LOG2_E_CONST
        # The softmax row term sum_j p * dp, exact over the row's every key: this tile holds them all.
        row_dot = tl.zeros([ROWS], dtype=S.dtype.element_ty)
        for start in range(0, n_cols, COLS):
            cols = start + tl.arange(0, COLS)
            ok = row_ok[:, None] & (cols[None, :] < n_cols)
            x = tl.load(S + n * stride_sn + rows[:, None] * stride_sm + cols[None, :], mask=ok, other=0.0)
            p = tl.where(ok & (cols[None, :] <= pos[:, None]), tl.math.exp2(x * qk_scale - lse2[:, None]), 0.0)
            dp = tl.load(DP + n * stride_dn + rows[:, None] * stride_dm + cols[None, :], mask=ok, other=0.0)
            row_dot += tl.sum(p * dp, 1)
        tl.store(ROW_DOT + n * stride_ln + row0 + rows, row_dot, mask=row_ok)
        for start in range(0, n_cols, COLS):
            cols = start + tl.arange(0, COLS)
            ok = row_ok[:, None] & (cols[None, :] < n_cols)
            x = tl.load(S + n * stride_sn + rows[:, None] * stride_sm + cols[None, :], mask=ok, other=0.0)
            p = tl.where(ok & (cols[None, :] <= pos[:, None]), tl.math.exp2(x * qk_scale - lse2[:, None]), 0.0)
            dp = tl.load(DP + n * stride_dn + rows[:, None] * stride_dm + cols[None, :], mask=ok, other=0.0)
            ds = p * (dp - row_dot[:, None]) * scale
            tl.store(
                DS + n * stride_gn + rows[:, None] * stride_gm + cols[None, :], ds.to(DS.dtype.element_ty), mask=ok
            )

    @triton.jit
    def _key_grad_kernel(
        ST,
        DPT,
        LSE,
        ROW_DOT,
        PT,
        DST,
        stride_sn,
        stride_sk,
        stride_dn,
        stride_dk,
        stride_pn,
        stride_pk,
        stride_gn,
        stride_gk,
        stride_ln,
        n_keys,
        n_rows,
        key0,
        row0,
        qk_scale,
        scale,
        GROUP: tl.constexpr,
        KEYS: tl.constexpr,
        COLS: tl.constexpr,
    ):
        n = tl.program_id(2)
        keys = tl.program_id(0) * KEYS + tl.arange(0, KEYS)
        rows = tl.program_id(1) * COLS + tl.arange(0, COLS)
        row_ok = rows < n_rows
        ok = (keys < n_keys)[:, None] & row_ok[None, :]
        lse2 = tl.load(LSE + n * stride_ln + row0 + rows, mask=row_ok, other=0.0) * LOG2_E_CONST
        row_dot = tl.load(ROW_DOT + n * stride_ln + row0 + rows, mask=row_ok, other=0.0)
        visible = ok & ((key0 + keys)[:, None] <= ((row0 + rows) // GROUP)[None, :])
        x = tl.load(ST + n * stride_sn + keys[:, None] * stride_sk + rows[None, :], mask=ok, other=0.0)
        p = tl.where(visible, tl.math.exp2(x * qk_scale - lse2[None, :]), 0.0)
        tl.store(PT + n * stride_pn + keys[:, None] * stride_pk + rows[None, :], p.to(PT.dtype.element_ty), mask=ok)
        dp = tl.load(DPT + n * stride_dn + keys[:, None] * stride_dk + rows[None, :], mask=ok, other=0.0)
        ds = p * (dp - row_dot[None, :]) * scale
        tl.store(DST + n * stride_gn + keys[:, None] * stride_gk + rows[None, :], ds.to(DST.dtype.element_ty), mask=ok)

    LOG2_E_CONST = tl.constexpr(LOG2_E)


def _row_positions(row0: int, n_rows: int, group: int, device) -> torch.Tensor:
    return torch.arange(row0, row0 + n_rows, device=device) // group


def block_softmax(
    scores: torch.Tensor, logsumexp: torch.Tensor, row0: int, group: int, scale: float, dtype: torch.dtype
) -> torch.Tensor:
    """``scores [N, rows, keys]`` (unscaled logits of rows ``row0 ..`` against keys ``0 ..``) as causal softmax
    probabilities in ``dtype``; each row's natural logsumexp goes to ``logsumexp[:, row0 + i]``."""
    n, rows, cols = scores.shape
    if _use_triton(scores):
        probabilities = scores.new_empty(scores.shape, dtype=dtype)
        grid = (triton.cdiv(rows, _ROWS), n)
        _block_softmax_kernel[grid](
            scores,
            probabilities,
            logsumexp,
            scores.stride(0),
            scores.stride(1),
            probabilities.stride(0),
            probabilities.stride(1),
            logsumexp.stride(0),
            rows,
            cols,
            row0,
            scale * LOG2_E,
            GROUP=group,
            ROWS=_ROWS,
            COLS=_COLS,
            num_warps=_ROW_WARPS,
        )
        return probabilities
    future = (
        torch.arange(cols, device=scores.device)[None, :] > _row_positions(row0, rows, group, scores.device)[:, None]
    )
    logits = (scores * scale).masked_fill(future, float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    logsumexp[:, row0 : row0 + rows] = lse
    return (logits - lse[..., None]).exp().to(dtype)


def query_grad_scores(
    scores: torch.Tensor,
    grad_probabilities: torch.Tensor,
    logsumexp: torch.Tensor,
    row_dot: torch.Tensor,
    row0: int,
    group: int,
    scale: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    """The logit gradients ``scale * p * (dp - sum_j p dp)`` of rows ``row0 ..`` against keys ``0 ..`` in ``dtype``,
    from their unscaled logits and ``dp = dO @ V^T``. The tile spans each row's every visible key, so the row term is
    summed here exactly and goes to ``row_dot[:, row0 + i]``."""
    n, rows, cols = scores.shape
    if _use_triton(scores):
        grad_scores = scores.new_empty(scores.shape, dtype=dtype)
        grid = (triton.cdiv(rows, _ROWS), n)
        _query_grad_kernel[grid](
            scores,
            grad_probabilities,
            logsumexp,
            row_dot,
            grad_scores,
            scores.stride(0),
            scores.stride(1),
            grad_probabilities.stride(0),
            grad_probabilities.stride(1),
            grad_scores.stride(0),
            grad_scores.stride(1),
            logsumexp.stride(0),
            rows,
            cols,
            row0,
            scale * LOG2_E,
            scale,
            GROUP=group,
            ROWS=_ROWS,
            COLS=_COLS,
            num_warps=_ROW_WARPS,
        )
        return grad_scores
    future = (
        torch.arange(cols, device=scores.device)[None, :] > _row_positions(row0, rows, group, scores.device)[:, None]
    )
    p = (scores * scale - logsumexp[:, row0 : row0 + rows, None]).exp().masked_fill(future, 0.0)
    term = (p * grad_probabilities).sum(-1)
    row_dot[:, row0 : row0 + rows] = term
    return (p * (grad_probabilities - term[..., None]) * scale).to(dtype)


def key_grad_tiles(
    scores_t: torch.Tensor,
    grad_probabilities_t: torch.Tensor,
    logsumexp: torch.Tensor,
    row_dot: torch.Tensor,
    key0: int,
    row0: int,
    group: int,
    scale: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """For keys ``key0 ..`` against rows ``row0 ..`` (``[N, keys, rows]``, transposed): the probabilities ``p^T`` and
    the logit gradients ``scale * p^T * (dp^T - row term)``, both in ``dtype``, from the logsumexp and row term the
    forward and the query pass stored."""
    n, keys, rows = scores_t.shape
    if _use_triton(scores_t):
        probabilities_t = scores_t.new_empty(scores_t.shape, dtype=dtype)
        grad_scores_t = scores_t.new_empty(scores_t.shape, dtype=dtype)
        grid = (triton.cdiv(keys, _KEYS), triton.cdiv(rows, _TILE_COLS), n)
        _key_grad_kernel[grid](
            scores_t,
            grad_probabilities_t,
            logsumexp,
            row_dot,
            probabilities_t,
            grad_scores_t,
            scores_t.stride(0),
            scores_t.stride(1),
            grad_probabilities_t.stride(0),
            grad_probabilities_t.stride(1),
            probabilities_t.stride(0),
            probabilities_t.stride(1),
            grad_scores_t.stride(0),
            grad_scores_t.stride(1),
            logsumexp.stride(0),
            keys,
            rows,
            key0,
            row0,
            scale * LOG2_E,
            scale,
            GROUP=group,
            KEYS=_KEYS,
            COLS=_TILE_COLS,
            num_warps=_TILE_WARPS,
        )
        return probabilities_t, grad_scores_t
    positions = _row_positions(row0, rows, group, scores_t.device)
    hidden = torch.arange(key0, key0 + keys, device=scores_t.device)[:, None] > positions[None, :]
    p = (scores_t * scale - logsumexp[:, None, row0 : row0 + rows]).exp().masked_fill(hidden, 0.0)
    grad = p * (grad_probabilities_t - row_dot[:, None, row0 : row0 + rows]) * scale
    return p.to(dtype), grad.to(dtype)
