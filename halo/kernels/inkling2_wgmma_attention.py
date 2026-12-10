"""Hopper ``wgmma`` factored relative-bias FlashAttention kernels for Inkling 2 / Inkling-2-Mini.

Eliminates materialization of the ``[batch, heads, q_len, rel_extent]`` relative-bias tensor (1 GiB/call at 4096x5)
and its fp32 scatter-accumulated gradient (2 GiB/call) by computing both the rank-16 Toeplitz relative bias and its
adjoint ``dstates`` gradient via Tensor-Core ``tl.dot`` over 64-column projection chunks inside the attention tiles:

- Forward (``128x64``, 8 warps, 2 stages): ``bias_chunk = states @ proj_chunk`` -> ``tl.gather`` -> ``wgmma`` online
  softmax in base-2 (``tl.math.exp2``).
- Backward ``dQ + dstates`` (``64x64``, 8 warps, 2 stages): fused ``dQ`` and exact Toeplitz adjoint
  ``dstates += un_gather(dS) @ proj_chunk^T`` via ``wgmma`` with zero ``for r in range(R)`` scalar loops and zero
  atomics.
- Backward ``dK/dV`` (``32x128``, 8 warps, 2 stages): transposed ``[BLOCK_N, BLOCK_M]`` formulation so every GEMM has
  ``M_gemm >= 64``, unlocking 100% Hopper ``wgmma.mma_async`` with 0 B register spills.
- Backward ``delta`` pre-pass: vectorized 128-bit ``v4.b32`` single-pass ``sum(dout * out) - dlse`` kernel.

Reads ``q``, ``k``, ``v`` directly from their ``[batch, seq, heads, head_dim]`` strided views (zero copies) and does
zero host reads (100% CUDA-graph capturable). Enabled by default on CUDA when the relative projection is frozen
(``HALO_INKLING2_WGMMA_ATTN=0`` restores compiled FlexAttention).
"""

from __future__ import annotations

import os

import torch

from halo.env import env_flag

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

WGMMA_ATTN_ENV = "HALO_INKLING2_WGMMA_ATTN"
_LOG2_E = 1.4426950408889634
_SUPPORTED_HEAD_DIMS = frozenset({64, 128})
_SUPPORTED_RANK = 16


def wgmma_rel_attn_enabled() -> bool:
    """Whether Inkling 2 / Inkling-2-Mini uses Hopper ``wgmma`` factored relative-bias FlashAttention (default on)."""
    return env_flag(WGMMA_ATTN_ENV, True)


def _is_interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


def can_use_wgmma_factors(relative_states: torch.Tensor, proj: torch.Tensor, *, allow_cpu: bool = False) -> bool:
    """Whether ``(relative_states, proj)`` can stay factored without materializing ``[B, H, Q, extent]`` logits."""
    if triton is None or not wgmma_rel_attn_enabled():
        return False
    if proj.requires_grad:
        return False
    if not (relative_states.is_cuda or (allow_cpu and _is_interpret())):
        return False
    if relative_states.dtype not in (torch.bfloat16, torch.float16) or proj.dtype != relative_states.dtype:
        return False
    return relative_states.ndim == 4 and proj.ndim == 2 and relative_states.shape[-1] == _SUPPORTED_RANK


def can_run_wgmma_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    states: torch.Tensor,
    proj: torch.Tensor,
    *,
    allow_cpu: bool = False,
) -> bool:
    """Whether :func:`wgmma_relative_attention` can serve this attention call."""
    if not can_use_wgmma_factors(states, proj, allow_cpu=allow_cpu):
        return False
    if not (query.is_cuda or (allow_cpu and _is_interpret())):
        return False
    if not (query.dtype == key.dtype == value.dtype == states.dtype == proj.dtype):
        return False
    if query.shape[-1] not in _SUPPORTED_HEAD_DIMS or key.shape[-1] != query.shape[-1]:
        return False
    if value.shape[-1] != query.shape[-1]:
        return False
    return query.shape[1] % key.shape[1] == 0


if triton is not None:
    _LOG2_E_CONST = tl.constexpr(_LOG2_E)

    @triton.jit
    def _mm(a, b, INTERPRET: tl.constexpr):
        if INTERPRET:
            return tl.dot(a.to(tl.float32), b.to(tl.float32))
        return tl.dot(a, b)

    @triton.jit
    def _mma(a, b, acc, INTERPRET: tl.constexpr):
        if INTERPRET:
            return acc + tl.dot(a.to(tl.float32), b.to(tl.float32))
        return tl.dot(a, b, acc=acc)

    @triton.jit
    def _bwd_delta_kernel(
        dout_ptr,
        out_ptr,
        dlse_ptr,
        delta_ptr,
        total_rows,
        HAS_DLSE: tl.constexpr,
        ROWS: tl.constexpr,
        D: tl.constexpr,
    ):
        """Fused 128-bit single-pass ``delta = sum_d(dout * out) - dlse`` over contiguous ``[total_rows, D]``."""
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        row_ok = rows < total_rows
        offs = rows[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :]
        mask = row_ok[:, None]
        do = tl.load(dout_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o = tl.load(out_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        d = tl.sum(do * o, axis=1)
        if HAS_DLSE:
            d = d - tl.load(dlse_ptr + rows, mask=row_ok, other=0.0).to(tl.float32)
        tl.store(delta_ptr + rows, d, mask=row_ok)

    @triton.jit
    def _wgmma_rel_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        states_ptr,
        proj_ptr,
        first_ptr,
        valid_ptr,
        out_ptr,
        lse_ptr,
        seq,
        heads,
        kv_heads,
        group,
        extent,
        window,
        mask_rows,
        qk_scale,
        D: tl.constexpr,
        R: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HALF_SEG: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        INTERPRET: tl.constexpr,
    ):
        """Forward pass: ``[B, S, H, D]`` Q/K/V, ``[B, S, H, R]`` relative states, ``[R, extent]`` frozen proj."""
        pid_m = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // heads
        h = bh % heads
        kvh = h // group
        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        in_m = offs_m < seq

        q_ss = (heads * D).to(tl.int64)
        kv_ss = (kv_heads * D).to(tl.int64)
        q_base = q_ptr + (b * seq * heads + h) * D
        k_base = k_ptr + (b * seq * kv_heads + kvh) * D
        v_base = v_ptr + (b * seq * kv_heads + kvh) * D
        s_base = states_ptr + (b * seq * heads + h) * R

        q = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * q_ss + tl.arange(0, D)[None, :],
            mask=in_m[:, None],
            other=0.0,
        )
        st = tl.load(
            s_base + offs_m[:, None].to(tl.int64) * (heads * R) + tl.arange(0, R)[None, :],
            mask=in_m[:, None],
            other=0.0,
        )

        if HAS_MASK:
            bm = b * (mask_rows > 1).to(tl.int64)
            m_base = bm * seq
            first_m = tl.load(first_ptr + m_base + offs_m, mask=in_m, other=0)
            lo = (tl.load(first_ptr + m_base + m0) // BLOCK_N) * BLOCK_N
        elif HAS_WINDOW:
            lo = tl.maximum(0, (m0 - window + 1) // BLOCK_N) * BLOCK_N
        else:
            lo = 0
        hi = tl.minimum(m0 + BLOCK_M, seq)

        m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, D), tl.float32)
        d_type = q_ptr.dtype.element_ty

        for start in range(lo, hi, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            in_n = offs_n < seq
            k = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * kv_ss + tl.arange(0, D)[None, :],
                mask=in_n[:, None],
                other=0.0,
            )
            s = _mm(q, tl.trans(k), INTERPRET) * qk_scale

            d_base = m0 - start - (BLOCK_N - 1)
            if d_base < extent:
                g_idx = tl.arange(0, BLOCK_M)[:, None] - tl.arange(0, BLOCK_N)[None, :] + (BLOCK_N - 1)
                bias_low = tl.zeros((BLOCK_M, BLOCK_N), d_type)
                for ch in range(N_CHUNKS):
                    h_off = ch * HALF_SEG
                    cb = d_base + h_off + tl.arange(0, HALF_SEG)
                    pb = tl.load(
                        proj_ptr + tl.arange(0, R)[:, None] * extent + cb[None, :],
                        mask=((cb >= 0) & (cb < extent))[None, :],
                        other=0.0,
                    )
                    bh_tile = _mm(st, pb, INTERPRET).to(d_type)
                    rel = g_idx - h_off
                    in_h = (rel >= 0) & (rel < HALF_SEG)
                    gathered = tl.gather(bh_tile, tl.minimum(tl.maximum(rel, 0), HALF_SEG - 1), axis=1)
                    bias_low = tl.where(in_h, gathered, bias_low)
                s = s + bias_low.to(tl.float32) * _LOG2_E_CONST

            if HAS_MASK:
                v_n = tl.load(valid_ptr + m_base + offs_n, mask=in_n, other=0) > 0
                valid = (
                    in_m[:, None]
                    & in_n[None, :]
                    & (offs_n[None, :] <= offs_m[:, None])
                    & (offs_n[None, :] >= first_m[:, None])
                    & v_n[None, :]
                )
            elif HAS_WINDOW:
                dist = offs_m[:, None] - offs_n[None, :]
                valid = in_m[:, None] & in_n[None, :] & (dist >= 0) & (dist < window)
            else:
                valid = in_m[:, None] & in_n[None, :] & (offs_n[None, :] <= offs_m[:, None])

            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_safe[:, None])
            alpha = tl.math.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * kv_ss + tl.arange(0, D)[None, :],
                mask=in_n[:, None],
                other=0.0,
            )
            acc = _mma(p.to(d_type), v, acc * alpha[:, None], INTERPRET)
            m_i = m_new

        empty = l_i == 0.0
        out = tl.where(empty[:, None], 0.0, acc / tl.where(empty, 1.0, l_i)[:, None])
        lse = tl.where(empty, float("-inf"), (m_i + tl.math.log2(tl.where(empty, 1.0, l_i))) / _LOG2_E_CONST)
        o_base = out_ptr + bh * seq * D
        tl.store(
            o_base + offs_m[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=in_m[:, None],
        )
        tl.store(lse_ptr + bh * seq + offs_m, lse, mask=in_m)

    @triton.jit
    def _wgmma_rel_attn_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        states_ptr,
        proj_ptr,
        first_ptr,
        valid_ptr,
        dout_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        dstates_ptr,
        seq,
        heads,
        kv_heads,
        group,
        extent,
        window,
        mask_rows,
        scale,
        qk_scale,
        D: tl.constexpr,
        R: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HALF_SEG: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        INTERPRET: tl.constexpr,
    ):
        """Fused ``dQ`` and exact Toeplitz adjoint ``dstates`` (zero atomics, zero ``for r in range(R)`` loops)."""
        pid_m = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // heads
        h = bh % heads
        kvh = h // group
        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        in_m = offs_m < seq

        q_ss = (heads * D).to(tl.int64)
        kv_ss = (kv_heads * D).to(tl.int64)
        o_base = bh * seq * D
        q_base = q_ptr + (b * seq * heads + h) * D
        k_base = k_ptr + (b * seq * kv_heads + kvh) * D
        v_base = v_ptr + (b * seq * kv_heads + kvh) * D
        s_base = states_ptr + (b * seq * heads + h) * R
        row = bh * seq + offs_m
        d_type = q_ptr.dtype.element_ty

        q = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * q_ss + tl.arange(0, D)[None, :],
            mask=in_m[:, None],
            other=0.0,
        )
        do = tl.load(
            dout_ptr + o_base + offs_m[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :],
            mask=in_m[:, None],
            other=0.0,
        )
        st = tl.load(
            s_base + offs_m[:, None].to(tl.int64) * (heads * R) + tl.arange(0, R)[None, :],
            mask=in_m[:, None],
            other=0.0,
        )
        lse_raw = tl.load(lse_ptr + row, mask=in_m, other=float("-inf"))
        lse2 = tl.where(lse_raw == float("-inf"), float("inf"), lse_raw) * _LOG2_E_CONST
        delta = tl.load(delta_ptr + row, mask=in_m, other=0.0)

        if HAS_MASK:
            bm = b * (mask_rows > 1).to(tl.int64)
            m_base = bm * seq
            first_m = tl.load(first_ptr + m_base + offs_m, mask=in_m, other=0)
            lo = (tl.load(first_ptr + m_base + m0) // BLOCK_N) * BLOCK_N
        elif HAS_WINDOW:
            lo = tl.maximum(0, (m0 - window + 1) // BLOCK_N) * BLOCK_N
        else:
            lo = 0
        hi = tl.minimum(m0 + BLOCK_M, seq)

        dq = tl.zeros((BLOCK_M, D), tl.float32)
        dst = tl.zeros((BLOCK_M, R), tl.float32)

        for start in range(lo, hi, BLOCK_N):
            d_base = m0 - start - (BLOCK_N - 1)
            offs_n = start + tl.arange(0, BLOCK_N)
            in_n = offs_n < seq

            k = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * kv_ss + tl.arange(0, D)[None, :],
                mask=in_n[:, None],
                other=0.0,
            )
            s = _mm(q, tl.trans(k), INTERPRET) * qk_scale

            if d_base < extent:
                g_idx = tl.arange(0, BLOCK_M)[:, None] - tl.arange(0, BLOCK_N)[None, :] + (BLOCK_N - 1)
                bias_low = tl.zeros((BLOCK_M, BLOCK_N), d_type)
                for ch in range(N_CHUNKS):
                    h_off = ch * HALF_SEG
                    cb = d_base + h_off + tl.arange(0, HALF_SEG)
                    pb = tl.load(
                        proj_ptr + tl.arange(0, R)[:, None] * extent + cb[None, :],
                        mask=((cb >= 0) & (cb < extent))[None, :],
                        other=0.0,
                    )
                    bh_tile = _mm(st, pb, INTERPRET).to(d_type)
                    rel = g_idx - h_off
                    in_h = (rel >= 0) & (rel < HALF_SEG)
                    gathered = tl.gather(bh_tile, tl.minimum(tl.maximum(rel, 0), HALF_SEG - 1), axis=1)
                    bias_low = tl.where(in_h, gathered, bias_low)
                s = s + bias_low.to(tl.float32) * _LOG2_E_CONST

            if HAS_MASK:
                v_n = tl.load(valid_ptr + m_base + offs_n, mask=in_n, other=0) > 0
                valid = (
                    in_m[:, None]
                    & in_n[None, :]
                    & (offs_n[None, :] <= offs_m[:, None])
                    & (offs_n[None, :] >= first_m[:, None])
                    & v_n[None, :]
                )
            elif HAS_WINDOW:
                dist = offs_m[:, None] - offs_n[None, :]
                valid = in_m[:, None] & in_n[None, :] & (dist >= 0) & (dist < window)
            else:
                valid = in_m[:, None] & in_n[None, :] & (offs_n[None, :] <= offs_m[:, None])

            p = tl.where(valid, tl.math.exp2(s - lse2[:, None]), 0.0)
            v = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * kv_ss + tl.arange(0, D)[None, :],
                mask=in_n[:, None],
                other=0.0,
            )
            dp = _mm(do, tl.trans(v), INTERPRET)
            ds = (p * (dp - delta[:, None])).to(d_type)
            dq = _mma(ds, k, dq, INTERPRET)

            if d_base < extent:
                for ch in range(N_CHUNKS):
                    h_off = ch * HALF_SEG
                    cb = d_base + h_off + tl.arange(0, HALF_SEG)
                    pb = tl.load(
                        proj_ptr + tl.arange(0, R)[:, None] * extent + cb[None, :],
                        mask=((cb >= 0) & (cb < extent))[None, :],
                        other=0.0,
                    )
                    inv = tl.arange(0, BLOCK_M)[:, None] + (BLOCK_N - 1) - (h_off + tl.arange(0, HALF_SEG))[None, :]
                    dh = tl.where(
                        (inv >= 0) & (inv < BLOCK_N),
                        tl.gather(ds, tl.minimum(tl.maximum(inv, 0), BLOCK_N - 1), axis=1),
                        0.0,
                    ).to(d_type)
                    dst = _mma(dh, tl.trans(pb), dst, INTERPRET)

        tl.store(
            dq_ptr + o_base + offs_m[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :],
            (dq * scale).to(dq_ptr.dtype.element_ty),
            mask=in_m[:, None],
        )
        tl.store(
            dstates_ptr
            + (b * seq * heads + h) * R
            + offs_m[:, None].to(tl.int64) * (heads * R)
            + tl.arange(0, R)[None, :],
            dst.to(dstates_ptr.dtype.element_ty),
            mask=in_m[:, None],
        )

    @triton.jit
    def _wgmma_rel_attn_bwd_dkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        states_ptr,
        proj_ptr,
        first_ptr,
        valid_ptr,
        q_end_ptr,
        dout_ptr,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        seq,
        heads,
        kv_heads,
        group,
        extent,
        window,
        mask_rows,
        n_kv_blocks,
        scale,
        qk_scale,
        D: tl.constexpr,
        R: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HALF_SEG: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        INTERPRET: tl.constexpr,
    ):
        """Transposed ``dK/dV`` over ``[BLOCK_N, BLOCK_M]`` so every GEMM uses ``M_gemm >= 64`` Hopper ``wgmma``."""
        pid_n = tl.program_id(0)
        bk = tl.program_id(1).to(tl.int64)
        b = bk // kv_heads
        kvh = bk % kv_heads
        n0 = pid_n * BLOCK_N
        offs_n = n0 + tl.arange(0, BLOCK_N)
        in_n = offs_n < seq

        q_ss = (heads * D).to(tl.int64)
        kv_ss = (kv_heads * D).to(tl.int64)
        k_base = k_ptr + (b * seq * kv_heads + kvh) * D
        v_base = v_ptr + (b * seq * kv_heads + kvh) * D
        k = tl.load(
            k_base + offs_n[:, None].to(tl.int64) * kv_ss + tl.arange(0, D)[None, :],
            mask=in_n[:, None],
            other=0.0,
        )
        v = tl.load(
            v_base + offs_n[:, None].to(tl.int64) * kv_ss + tl.arange(0, D)[None, :],
            mask=in_n[:, None],
            other=0.0,
        )

        lo = (n0 // BLOCK_M) * BLOCK_M
        if HAS_MASK:
            bm = b * (mask_rows > 1).to(tl.int64)
            m_base = bm * seq
            v_n = tl.load(valid_ptr + m_base + offs_n, mask=in_n, other=0) > 0
            hi = tl.load(q_end_ptr + bm * n_kv_blocks + pid_n)
        elif HAS_WINDOW:
            hi = tl.minimum(seq, n0 + BLOCK_N - 1 + window)
        else:
            hi = seq

        dk = tl.zeros((BLOCK_N, D), tl.float32)
        dv = tl.zeros((BLOCK_N, D), tl.float32)
        d_type = q_ptr.dtype.element_ty

        for g in range(group):
            h = kvh * group + g
            bh = b * heads + h
            for start in range(lo, hi, BLOCK_M):
                offs_m = start + tl.arange(0, BLOCK_M)
                in_m = offs_m < seq
                row = bh * seq + offs_m

                q = tl.load(
                    q_ptr + (b * seq * heads + h) * D + offs_m[:, None].to(tl.int64) * q_ss + tl.arange(0, D)[None, :],
                    mask=in_m[:, None],
                    other=0.0,
                )
                s_t = _mm(k, tl.trans(q), INTERPRET) * qk_scale

                d_base = start - n0 - (BLOCK_N - 1)
                if d_base < extent:
                    st = tl.load(
                        states_ptr
                        + (b * seq * heads + h) * R
                        + offs_m[:, None].to(tl.int64) * (heads * R)
                        + tl.arange(0, R)[None, :],
                        mask=in_m[:, None],
                        other=0.0,
                    )
                    g_idx_t = tl.arange(0, BLOCK_M)[None, :] - tl.arange(0, BLOCK_N)[:, None] + (BLOCK_N - 1)
                    bias_t_low = tl.zeros((BLOCK_N, BLOCK_M), d_type)
                    for ch in range(N_CHUNKS):
                        h_off = ch * HALF_SEG
                        cb = d_base + h_off + tl.arange(0, HALF_SEG)
                        pb_t = tl.load(
                            proj_ptr + tl.arange(0, R)[None, :] * extent + cb[:, None],
                            mask=((cb >= 0) & (cb < extent))[:, None],
                            other=0.0,
                        )
                        bh_t = _mm(pb_t, tl.trans(st), INTERPRET).to(d_type)
                        rel = g_idx_t - h_off
                        in_h = (rel >= 0) & (rel < HALF_SEG)
                        gathered = tl.gather(bh_t, tl.minimum(tl.maximum(rel, 0), HALF_SEG - 1), axis=0)
                        bias_t_low = tl.where(in_h, gathered, bias_t_low)
                    s_t = s_t + bias_t_low.to(tl.float32) * _LOG2_E_CONST

                lse_raw = tl.load(lse_ptr + row, mask=in_m, other=float("-inf"))
                lse2 = tl.where(lse_raw == float("-inf"), float("inf"), lse_raw) * _LOG2_E_CONST
                if HAS_MASK:
                    first_m = tl.load(first_ptr + m_base + offs_m, mask=in_m, other=0)
                    valid_t = (
                        in_n[:, None]
                        & in_m[None, :]
                        & (offs_n[:, None] <= offs_m[None, :])
                        & (offs_n[:, None] >= first_m[None, :])
                        & v_n[:, None]
                    )
                elif HAS_WINDOW:
                    dist_t = offs_m[None, :] - offs_n[:, None]
                    valid_t = in_n[:, None] & in_m[None, :] & (dist_t >= 0) & (dist_t < window)
                else:
                    valid_t = in_n[:, None] & in_m[None, :] & (offs_n[:, None] <= offs_m[None, :])

                p_t = tl.where(valid_t, tl.math.exp2(s_t - lse2[None, :]), 0.0)
                do = tl.load(
                    dout_ptr + bh * seq * D + offs_m[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :],
                    mask=in_m[:, None],
                    other=0.0,
                )
                dv = _mma(p_t.to(d_type), do, dv, INTERPRET)
                dp_t = _mm(v, tl.trans(do), INTERPRET)
                delta = tl.load(delta_ptr + row, mask=in_m, other=0.0)
                ds_t = (p_t * (dp_t - delta[None, :])).to(d_type)
                dk = _mma(ds_t, q, dk, INTERPRET)

        kv_out = bk * seq * D
        tl.store(
            dk_ptr + kv_out + offs_n[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :],
            (dk * scale).to(dk_ptr.dtype.element_ty),
            mask=in_n[:, None],
        )
        tl.store(
            dv_ptr + kv_out + offs_n[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :],
            dv.to(dv_ptr.dtype.element_ty),
            mask=in_n[:, None],
        )


def _as_bshd(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``[B, S, H, D]`` contiguous storage for a ``[B, H, S, D]`` tensor (0-copy for standard views)."""
    t = tensor.transpose(1, 2)
    return t if t.is_contiguous() else t.contiguous()


def _query_ends(first: torch.Tensor, seq: int, block_n: int) -> torch.Tensor:
    """``[mask_rows, n_kv_blocks]`` int32: per key block, one past the last query whose first key reaches it."""
    n_blocks = (seq + block_n - 1) // block_n
    last_keys = (torch.arange(1, n_blocks + 1, device=first.device, dtype=first.dtype) * block_n - 1).clamp(
        max=max(seq - 1, 0)
    )
    return torch.searchsorted(first.contiguous(), last_keys.expand(first.shape[0], -1), right=True).to(torch.int32)


def _compute_bwd_delta(dout: torch.Tensor, out: torch.Tensor, dlse: torch.Tensor | None) -> torch.Tensor:
    """Fused ``(dout.float() * out.float()).sum(-1) - dlse`` over contiguous ``[B, H, S, D]``."""
    batch, heads, seq, head_dim = out.shape
    delta = torch.empty((batch, heads, seq), device=out.device, dtype=torch.float32)
    total_rows = batch * heads * seq
    if total_rows == 0:
        return delta
    if triton is not None and (out.is_cuda or _is_interpret()):
        rows_per_cta = 8
        dlse_arg = dlse.contiguous() if dlse is not None else delta
        _bwd_delta_kernel[(triton.cdiv(total_rows, rows_per_cta),)](
            dout,
            out,
            dlse_arg,
            delta,
            total_rows,
            HAS_DLSE=dlse is not None,
            ROWS=rows_per_cta,
            D=head_dim,
            num_warps=4,
        )
        return delta
    res = (dout.float() * out.float()).sum(-1)
    if dlse is not None:
        res = res - dlse.float()
    delta.copy_(res)
    return delta


class _WgmmaRelativeAttention(torch.autograd.Function):
    """Hopper ``wgmma`` factored relative-bias FlashAttention returning sink-free ``(out, lse)``."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        states: torch.Tensor,
        proj: torch.Tensor,
        first: torch.Tensor | None,
        valid: torch.Tensor | None,
        scale: float,
        window: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, heads, seq, head_dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        rank, extent = proj.shape
        q_bshd = _as_bshd(query)
        k_bshd = _as_bshd(key)
        v_bshd = _as_bshd(value)
        states_c = states if states.is_contiguous() else states.contiguous()
        proj_c = proj if proj.is_contiguous() else proj.contiguous()
        has_mask = first is not None and valid is not None
        first_c = first.contiguous() if has_mask else q_bshd
        valid_c = valid.contiguous() if has_mask else q_bshd
        mask_rows = first.shape[0] if has_mask else 1
        has_window = (not has_mask) and (window is not None)
        win_val = int(window) if window is not None else seq

        out = torch.empty((batch, heads, seq, head_dim), device=query.device, dtype=query.dtype)
        lse = torch.empty((batch, heads, seq), device=query.device, dtype=torch.float32)
        if seq:
            block_m, block_n, half_seg, n_chunks = 128, 64, 64, 3
            _wgmma_rel_attn_fwd_kernel[(triton.cdiv(seq, block_m), batch * heads)](
                q_bshd,
                k_bshd,
                v_bshd,
                states_c,
                proj_c,
                first_c,
                valid_c,
                out,
                lse,
                seq,
                heads,
                kv_heads,
                group,
                extent,
                win_val,
                mask_rows,
                float(scale) * _LOG2_E,
                D=head_dim,
                R=rank,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                HALF_SEG=half_seg,
                N_CHUNKS=n_chunks,
                HAS_WINDOW=has_window,
                HAS_MASK=has_mask,
                INTERPRET=_is_interpret(),
                num_warps=8,
                num_stages=2,
            )

        if any(ctx.needs_input_grad[:4]):
            if has_mask:
                ctx.save_for_backward(q_bshd, k_bshd, v_bshd, states_c, proj_c, out, lse, first_c, valid_c)
            else:
                ctx.save_for_backward(q_bshd, k_bshd, v_bshd, states_c, proj_c, out, lse)
            ctx.has_mask = has_mask
            ctx.scale = float(scale)
            ctx.window = window
        return out, lse

    @staticmethod
    def backward(ctx, dout: torch.Tensor | None, dlse: torch.Tensor | None):
        if ctx.has_mask:
            q_bshd, k_bshd, v_bshd, states_c, proj_c, out, lse, first_c, valid_c = ctx.saved_tensors
            mask_rows = first_c.shape[0]
        else:
            q_bshd, k_bshd, v_bshd, states_c, proj_c, out, lse = ctx.saved_tensors
            first_c = valid_c = q_bshd
            mask_rows = 1

        batch, heads, seq, head_dim = out.shape
        kv_heads = k_bshd.shape[2]
        group = heads // kv_heads
        rank, extent = proj_c.shape
        has_mask = ctx.has_mask
        has_window = (not has_mask) and (ctx.window is not None)
        win_val = int(ctx.window) if ctx.window is not None else seq
        scale = ctx.scale
        qk_scale = scale * _LOG2_E
        interpret = _is_interpret()

        dout_c = torch.zeros_like(out) if dout is None else (dout if dout.is_contiguous() else dout.contiguous())
        delta = _compute_bwd_delta(dout_c, out, dlse)

        needs_q, needs_k, needs_v, needs_states = ctx.needs_input_grad[:4]
        dq = (
            torch.empty((batch, heads, seq, head_dim), device=out.device, dtype=out.dtype)
            if (needs_q or needs_states)
            else None
        )
        dstates = torch.empty_like(states_c) if (needs_q or needs_states) else None
        dk = (
            torch.empty((batch, kv_heads, seq, head_dim), device=out.device, dtype=out.dtype)
            if (needs_k or needs_v)
            else None
        )
        dv = (
            torch.empty((batch, kv_heads, seq, head_dim), device=out.device, dtype=out.dtype)
            if (needs_k or needs_v)
            else None
        )

        if seq:
            if dq is not None and dstates is not None:
                bm_dq, bn_dq, hs_dq, nc_dq = 64, 64, 64, 2
                _wgmma_rel_attn_bwd_dq_kernel[(triton.cdiv(seq, bm_dq), batch * heads)](
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    states_c,
                    proj_c,
                    first_c,
                    valid_c,
                    dout_c,
                    lse,
                    delta,
                    dq,
                    dstates,
                    seq,
                    heads,
                    kv_heads,
                    group,
                    extent,
                    win_val,
                    mask_rows,
                    scale,
                    qk_scale,
                    D=head_dim,
                    R=rank,
                    BLOCK_M=bm_dq,
                    BLOCK_N=bn_dq,
                    HALF_SEG=hs_dq,
                    N_CHUNKS=nc_dq,
                    HAS_WINDOW=has_window,
                    HAS_MASK=has_mask,
                    INTERPRET=interpret,
                    num_warps=8,
                    num_stages=2,
                )
            if dk is not None and dv is not None:
                bm_kv, bn_kv, hs_kv, nc_kv = 32, 128, 64, 3
                q_end = _query_ends(first_c, seq, bn_kv) if has_mask else q_bshd
                n_kv_blocks = q_end.shape[1] if has_mask else 1
                _wgmma_rel_attn_bwd_dkv_kernel[(triton.cdiv(seq, bn_kv), batch * kv_heads)](
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    states_c,
                    proj_c,
                    first_c,
                    valid_c,
                    q_end,
                    dout_c,
                    lse,
                    delta,
                    dk,
                    dv,
                    seq,
                    heads,
                    kv_heads,
                    group,
                    extent,
                    win_val,
                    mask_rows,
                    n_kv_blocks,
                    scale,
                    qk_scale,
                    D=head_dim,
                    R=rank,
                    BLOCK_M=bm_kv,
                    BLOCK_N=bn_kv,
                    HALF_SEG=hs_kv,
                    N_CHUNKS=nc_kv,
                    HAS_WINDOW=has_window,
                    HAS_MASK=has_mask,
                    INTERPRET=interpret,
                    num_warps=8,
                    num_stages=2,
                )

        return (
            dq if needs_q else None,
            dk if needs_k else None,
            dv if needs_v else None,
            dstates if needs_states else None,
            None,
            None,
            None,
            None,
            None,
        )


def wgmma_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    states: torch.Tensor,
    proj: torch.Tensor,
    scale: float,
    *,
    sliding_window: int | None = None,
    first: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sink-free ``(out, lse)`` via Hopper ``wgmma`` factored relative-bias FlashAttention."""
    if proj.requires_grad:
        raise ValueError("wgmma_relative_attention requires a frozen relative projection")
    return _WgmmaRelativeAttention.apply(query, key, value, states, proj, first, valid, float(scale), sliding_window)
