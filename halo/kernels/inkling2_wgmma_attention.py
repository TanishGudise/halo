"""Hopper ``wgmma`` zero-gather coalesced relative-bias FlashAttention kernels for Inkling 2 / Inkling-2-Mini.

Eliminates retained relative-bias activations (1 GiB/call saved between layers) and FlexAttention's 2 GiB/call fp32
atomic-scatter backward by keeping ``(relative_states, proj)`` factored across autograd boundaries and running
zero-gather Hopper ``wgmma`` kernels over transient column-reversed relative logits ``rel_rev = states @ proj_rev``:

- **Zero ``tl.gather`` / zero inner bias loops:** Column-reversing the frozen projection (``proj_rev = proj.flip(-1)``)
  maps relative distance ``d = m - n`` to contiguous ``+1``-stride key indexing ``col = (extent - 1) - m + n``.
- **Native ``wgmma`` accumulator preload (``acc = bias * (1/scale)``):** Passing ``bias`` as the ``tl.dot`` accumulator
  loads relative logits directly into Hopper's ``#ttg.nvidia_mma<v3>`` register layout, avoiding SMEM/shuffle layout
  conversions (``bar.sync`` cut 3.3-4.5x, ``shfl.sync`` cut 25-65x vs Wave-6's ``tl.gather`` kernels, 0 B spills).
- **Forward (``128x64``, 8 warps, 2 stages):** Computes ``rel_rev`` transiently, runs 100% ``wgmma`` online base-2
  softmax, and frees ``rel_rev`` before saving ``(q, k, v, states, proj_rev, out, lse)`` (16.8 KiB/token).
- **Backward ``dK/dV`` (``128x64``, 8 warps, 2 stages):** Non-transposed 100% ``wgmma`` with 4x fewer inner-loop
  iterations than Wave-6's ``32x128`` kernel; parallelizes across all query heads on small grids (``1024x1`` /
  ``2048x1``) with a fused 128-bit ``v4.b32`` GQA reduction, and shares K/V loads across the GQA group on large grids.
- **Backward ``dQ + dstates`` (``128x64``, 8 warps, 2 stages):** Computes ``dQ`` via ``wgmma`` while writing ``dS`` in
  BF16 directly back into ``rel_rev`` in-place (zero extra HBM, zero atomics, zero memset on uniform causal shapes),
  followed by a single cuBLAS matmul ``dstates = drel_rev @ proj_rev.T``.
- **Backward ``delta`` pre-pass:** Vectorized 128-bit ``v4.b32`` single-pass ``sum(dout * out) - dlse`` kernel.

Reads ``q``, ``k``, ``v`` directly from their ``[batch, seq, heads, head_dim]`` strided views (zero copies) and does
zero host reads (100% CUDA-graph capturable). Enabled by default on CUDA when the relative projection is frozen
(``HALO_INKLING2_WGMMA_ATTN=0`` restores compiled FlexAttention).
"""

from __future__ import annotations

import contextlib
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
# Parallelize dK/dV across query heads when the KV-head grid falls under ~2 waves on a 132-SM Hopper GPU.
_DKV_PARALLEL_HEADS_GRID_THRESHOLD = 264
_PROJ_REV_CACHE_ATTR = "_halo_wgmma_proj_rev_cache"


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


def _reversed_proj(proj: torch.Tensor) -> torch.Tensor:
    """Return contiguous ``proj.flip(-1)``, cached on frozen ``proj`` by version/device/dtype (graph-safe)."""
    version = proj._version
    cached = getattr(proj, _PROJ_REV_CACHE_ATTR, None)
    if (
        cached is not None
        and cached[0] == version
        and cached[1] == proj.device
        and cached[2] == proj.dtype
        and cached[3].shape == proj.shape
    ):
        return cached[3]
    proj_rev = proj.flip(-1).contiguous()
    if not (proj.is_cuda and torch.cuda.is_current_stream_capturing()):
        with contextlib.suppress(Exception):
            setattr(proj, _PROJ_REV_CACHE_ATTR, (version, proj.device, proj.dtype, proj_rev))
    return proj_rev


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
    def _gqa_sum_dkv_kernel(
        dk_h_ptr,
        dv_h_ptr,
        dk_ptr,
        dv_ptr,
        seq,
        kv_heads,
        group,
        ROWS: tl.constexpr,
        D: tl.constexpr,
    ):
        """Fused 128-bit GQA reduction summing ``[B, KV, G, S, D]`` fp32 head grads into ``[B, KV, S, D]``."""
        pid_s = tl.program_id(0)
        bk = tl.program_id(1).to(tl.int64)
        offs_s = pid_s * ROWS + tl.arange(0, ROWS)
        in_s = offs_s < seq
        cols = tl.arange(0, D)[None, :]
        mask = in_s[:, None]
        row_d = offs_s[:, None].to(tl.int64) * D + cols
        head_stride = seq.to(tl.int64) * D
        src_base = bk * group * head_stride + row_d

        acc_k = tl.zeros((ROWS, D), dtype=tl.float32)
        acc_v = tl.zeros((ROWS, D), dtype=tl.float32)
        for g in range(group):
            off = src_base + g * head_stride
            acc_k = acc_k + tl.load(dk_h_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")
            acc_v = acc_v + tl.load(dv_h_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first")

        dst_off = bk * head_stride + row_d
        tl.store(dk_ptr + dst_off, acc_k.to(dk_ptr.dtype.element_ty), mask=mask)
        tl.store(dv_ptr + dst_off, acc_v.to(dv_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _wgmma_rel_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rel_rev_ptr,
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
        inv_scale,
        qk_scale,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        INTERPRET: tl.constexpr,
    ):
        """Zero-gather Hopper ``wgmma`` forward preloading coalesced ``rel_rev`` directly into ``tl.dot`` ``acc``."""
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
        rel_base = rel_rev_ptr + bh * seq * extent

        q = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * q_ss + tl.arange(0, D)[None, :],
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
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = in_m[:, None] & (dist >= 0) & (dist < extent)
            rel_off = offs_m[:, None].to(tl.int64) * (extent - 1) + (extent - 1) + offs_n[None, :]
            bias = (
                tl.load(rel_base + rel_off, mask=in_rel, other=0.0, eviction_policy="evict_first").to(tl.float32)
                * inv_scale
            )
            s = _mma(q, tl.trans(k), bias, INTERPRET) * qk_scale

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
        rel_rev_ptr,
        drel_rev_ptr,
        first_ptr,
        valid_ptr,
        dout_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        seq,
        heads,
        kv_heads,
        group,
        extent,
        window,
        mask_rows,
        scale,
        inv_scale,
        qk_scale,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        WRITE_DREL: tl.constexpr,
        ZERO_PREFIX: tl.constexpr,
        INTERPRET: tl.constexpr,
    ):
        """Zero-gather Hopper ``wgmma`` ``dQ`` + race-free coalesced ``dS -> drel_rev`` (in-place on uniform causal)."""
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
        rel_base = rel_rev_ptr + bh * seq * extent
        drel_base = drel_rev_ptr + bh * seq * extent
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

        for start in range(lo, hi, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            in_n = offs_n < seq
            k = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * kv_ss + tl.arange(0, D)[None, :],
                mask=in_n[:, None],
                other=0.0,
            )
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = in_m[:, None] & (dist >= 0) & (dist < extent)
            rel_off = offs_m[:, None].to(tl.int64) * (extent - 1) + (extent - 1) + offs_n[None, :]
            bias = (
                tl.load(rel_base + rel_off, mask=in_rel, other=0.0, eviction_policy="evict_first").to(tl.float32)
                * inv_scale
            )
            s = _mma(q, tl.trans(k), bias, INTERPRET) * qk_scale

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
            if WRITE_DREL:
                tl.store(drel_base + rel_off, ds, mask=in_rel, eviction_policy="evict_first")

        if WRITE_DREL and ZERO_PREFIX:  # noqa: SIM102 - keep constexpr guard separate from runtime branch
            if m0 < extent - 1:
                zeros = tl.zeros((BLOCK_M, BLOCK_N), d_type)
                col_lim = (extent - 1) - offs_m[:, None]
                row_off = offs_m[:, None].to(tl.int64) * extent
                max_zero_col = (extent - 1) - m0
                for c0 in range(0, max_zero_col, BLOCK_N):
                    c = c0 + tl.arange(0, BLOCK_N)[None, :]
                    zmask = in_m[:, None] & (c < col_lim)
                    tl.store(drel_base + row_off + c, zeros, mask=zmask, eviction_policy="evict_first")

        tl.store(
            dq_ptr + o_base + offs_m[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :],
            (dq * scale).to(dq_ptr.dtype.element_ty),
            mask=in_m[:, None],
        )

    @triton.jit
    def _wgmma_rel_attn_bwd_dkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        rel_rev_ptr,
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
        inv_scale,
        qk_scale,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        PARALLEL_HEADS: tl.constexpr,
        INTERPRET: tl.constexpr,
    ):
        """Zero-gather non-transposed ``128x64`` Hopper ``wgmma`` ``dK/dV`` (parallel or GQA-shared over heads)."""
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        if PARALLEL_HEADS:
            b = pid_bh // heads
            h_start = pid_bh % heads
            kvh = h_start // group
            g_iters = 1
        else:
            b = pid_bh // kv_heads
            kvh = pid_bh % kv_heads
            h_start = kvh * group
            g_iters = group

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

        for g in range(g_iters):
            h = h_start + g
            bh = b * heads + h
            rel_base = rel_rev_ptr + bh * seq * extent
            for start in range(lo, hi, BLOCK_M):
                offs_m = start + tl.arange(0, BLOCK_M)
                in_m = offs_m < seq
                row = bh * seq + offs_m

                q = tl.load(
                    q_ptr + (b * seq * heads + h) * D + offs_m[:, None].to(tl.int64) * q_ss + tl.arange(0, D)[None, :],
                    mask=in_m[:, None],
                    other=0.0,
                )
                dist = offs_m[:, None] - offs_n[None, :]
                in_rel = in_m[:, None] & (dist >= 0) & (dist < extent)
                rel_off = offs_m[:, None].to(tl.int64) * (extent - 1) + (extent - 1) + offs_n[None, :]
                bias = (
                    tl.load(rel_base + rel_off, mask=in_rel, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    * inv_scale
                )
                s = _mma(q, tl.trans(k), bias, INTERPRET) * qk_scale

                lse_raw = tl.load(lse_ptr + row, mask=in_m, other=float("-inf"))
                lse2 = tl.where(lse_raw == float("-inf"), float("inf"), lse_raw) * _LOG2_E_CONST
                if HAS_MASK:
                    first_m = tl.load(first_ptr + m_base + offs_m, mask=in_m, other=0)
                    valid = (
                        in_m[:, None]
                        & in_n[None, :]
                        & (offs_n[None, :] <= offs_m[:, None])
                        & (offs_n[None, :] >= first_m[:, None])
                        & v_n[None, :]
                    )
                elif HAS_WINDOW:
                    valid = in_m[:, None] & in_n[None, :] & (dist >= 0) & (dist < window)
                else:
                    valid = in_m[:, None] & in_n[None, :] & (offs_n[None, :] <= offs_m[:, None])

                p = tl.where(valid, tl.math.exp2(s - lse2[:, None]), 0.0)
                do = tl.load(
                    dout_ptr + bh * seq * D + offs_m[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :],
                    mask=in_m[:, None],
                    other=0.0,
                )
                dv = _mma(tl.trans(p.to(d_type)), do, dv, INTERPRET)
                dp = _mm(do, tl.trans(v), INTERPRET)
                delta = tl.load(delta_ptr + row, mask=in_m, other=0.0)
                ds = (p * (dp - delta[:, None])).to(d_type)
                dk = _mma(tl.trans(ds), q, dk, INTERPRET)

        kv_out = pid_bh * seq * D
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


def _gqa_reduce_dkv(
    dk_h: torch.Tensor,
    dv_h: torch.Tensor,
    *,
    batch: int,
    kv_heads: int,
    group: int,
    seq: int,
    head_dim: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum fp32 per-query-head ``(dk_h, dv_h)`` into ``[B, KV, S, D]`` in one vectorized pass."""
    dk = torch.empty((batch, kv_heads, seq, head_dim), device=dk_h.device, dtype=out_dtype)
    dv = torch.empty((batch, kv_heads, seq, head_dim), device=dv_h.device, dtype=out_dtype)
    if seq == 0:
        return dk, dv
    if triton is not None and (dk_h.is_cuda or _is_interpret()):
        rows_per_cta = 8
        _gqa_sum_dkv_kernel[(triton.cdiv(seq, rows_per_cta), batch * kv_heads)](
            dk_h,
            dv_h,
            dk,
            dv,
            seq,
            kv_heads,
            group,
            ROWS=rows_per_cta,
            D=head_dim,
            num_warps=4,
        )
        return dk, dv
    dk.copy_(dk_h.view(batch, kv_heads, group, seq, head_dim).sum(dim=2).to(out_dtype))
    dv.copy_(dv_h.view(batch, kv_heads, group, seq, head_dim).sum(dim=2).to(out_dtype))
    return dk, dv


class _WgmmaRelativeAttention(torch.autograd.Function):
    """Hopper ``wgmma`` zero-gather coalesced relative-bias FlashAttention returning sink-free ``(out, lse)``."""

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
        extent = proj.shape[1]
        q_bshd = _as_bshd(query)
        k_bshd = _as_bshd(key)
        v_bshd = _as_bshd(value)
        states_c = states if states.is_contiguous() else states.contiguous()
        proj_rev = _reversed_proj(proj)
        has_mask = first is not None and valid is not None
        first_c = first.contiguous() if has_mask else q_bshd
        valid_c = valid.contiguous() if has_mask else q_bshd
        mask_rows = first.shape[0] if has_mask else 1
        has_window = (not has_mask) and (window is not None)
        win_val = int(window) if window is not None else seq

        out = torch.empty((batch, heads, seq, head_dim), device=query.device, dtype=query.dtype)
        lse = torch.empty((batch, heads, seq), device=query.device, dtype=torch.float32)
        if seq:
            # Materialize transient reversed relative logits [B, H, S, extent] and free immediately after forward.
            rel_rev = torch.matmul(states_c.transpose(1, 2), proj_rev)
            block_m, block_n = 128, 64
            _wgmma_rel_attn_fwd_kernel[(triton.cdiv(seq, block_m), batch * heads)](
                q_bshd,
                k_bshd,
                v_bshd,
                rel_rev,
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
                1.0 / float(scale),
                float(scale) * _LOG2_E,
                D=head_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                HAS_WINDOW=has_window,
                HAS_MASK=has_mask,
                INTERPRET=_is_interpret(),
                num_warps=8,
                num_stages=2,
            )
            del rel_rev

        if any(ctx.needs_input_grad[:4]):
            if has_mask:
                ctx.save_for_backward(q_bshd, k_bshd, v_bshd, states_c, proj_rev, out, lse, first_c, valid_c)
            else:
                ctx.save_for_backward(q_bshd, k_bshd, v_bshd, states_c, proj_rev, out, lse)
            ctx.has_mask = has_mask
            ctx.scale = float(scale)
            ctx.window = window
        return out, lse

    @staticmethod
    def backward(ctx, dout: torch.Tensor | None, dlse: torch.Tensor | None):
        if ctx.has_mask:
            q_bshd, k_bshd, v_bshd, states_c, proj_rev, out, lse, first_c, valid_c = ctx.saved_tensors
            mask_rows = first_c.shape[0]
        else:
            q_bshd, k_bshd, v_bshd, states_c, proj_rev, out, lse = ctx.saved_tensors
            first_c = valid_c = q_bshd
            mask_rows = 1

        batch, heads, seq, head_dim = out.shape
        kv_heads = k_bshd.shape[2]
        group = heads // kv_heads
        extent = proj_rev.shape[1]
        has_mask = ctx.has_mask
        has_window = (not has_mask) and (ctx.window is not None)
        win_val = int(ctx.window) if ctx.window is not None else seq
        scale = ctx.scale
        inv_scale = 1.0 / scale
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
        dstates = None
        dk = None
        dv = None

        if seq:
            rel_rev = torch.matmul(states_c.transpose(1, 2), proj_rev)

            # Run dK/dV first so dQ can overwrite rel_rev in-place on uniform causal shapes (0 extra HBM).
            if needs_k or needs_v:
                bm_kv, bn_kv = 128, 64
                q_end = _query_ends(first_c, seq, bn_kv) if has_mask else q_bshd
                n_kv_blocks = q_end.shape[1] if has_mask else 1
                n_kv_ctas = triton.cdiv(seq, bn_kv) * batch * kv_heads
                parallel_heads = (group > 1) and (n_kv_ctas < _DKV_PARALLEL_HEADS_GRID_THRESHOLD)
                if parallel_heads:
                    dk_h = torch.empty((batch, heads, seq, head_dim), device=out.device, dtype=torch.float32)
                    dv_h = torch.empty((batch, heads, seq, head_dim), device=out.device, dtype=torch.float32)
                    _wgmma_rel_attn_bwd_dkv_kernel[(triton.cdiv(seq, bn_kv), batch * heads)](
                        q_bshd,
                        k_bshd,
                        v_bshd,
                        rel_rev,
                        first_c,
                        valid_c,
                        q_end,
                        dout_c,
                        lse,
                        delta,
                        dk_h,
                        dv_h,
                        seq,
                        heads,
                        kv_heads,
                        group,
                        extent,
                        win_val,
                        mask_rows,
                        n_kv_blocks,
                        scale,
                        inv_scale,
                        qk_scale,
                        D=head_dim,
                        BLOCK_M=bm_kv,
                        BLOCK_N=bn_kv,
                        HAS_WINDOW=has_window,
                        HAS_MASK=has_mask,
                        PARALLEL_HEADS=True,
                        INTERPRET=interpret,
                        num_warps=8,
                        num_stages=2,
                    )
                    dk, dv = _gqa_reduce_dkv(
                        dk_h,
                        dv_h,
                        batch=batch,
                        kv_heads=kv_heads,
                        group=group,
                        seq=seq,
                        head_dim=head_dim,
                        out_dtype=out.dtype,
                    )
                    del dk_h, dv_h
                else:
                    dk = torch.empty((batch, kv_heads, seq, head_dim), device=out.device, dtype=out.dtype)
                    dv = torch.empty((batch, kv_heads, seq, head_dim), device=out.device, dtype=out.dtype)
                    _wgmma_rel_attn_bwd_dkv_kernel[(triton.cdiv(seq, bn_kv), batch * kv_heads)](
                        q_bshd,
                        k_bshd,
                        v_bshd,
                        rel_rev,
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
                        inv_scale,
                        qk_scale,
                        D=head_dim,
                        BLOCK_M=bm_kv,
                        BLOCK_N=bn_kv,
                        HAS_WINDOW=has_window,
                        HAS_MASK=has_mask,
                        PARALLEL_HEADS=False,
                        INTERPRET=interpret,
                        num_warps=8,
                        num_stages=2,
                    )

            if dq is not None:
                # 128x64 hits 0 B spills on uniform causal/sliding shapes; 64x32 keeps HAS_MASK=True at 0 B spills.
                bm_dq, bn_dq = (64, 32) if has_mask else (128, 64)
                # Uniform causal with window >= extent visits every valid (m, d) <= min(m, extent-1) once, so dS
                # safely overwrites rel_rev in-place and clears the m < extent-1 prefix with zero extra HBM.
                in_place_drel = (
                    bool(needs_states) and (not has_mask) and (ctx.window is None or int(ctx.window) >= extent)
                )
                drel_rev = (rel_rev if in_place_drel else torch.zeros_like(rel_rev)) if needs_states else rel_rev
                _wgmma_rel_attn_bwd_dq_kernel[(triton.cdiv(seq, bm_dq), batch * heads)](
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    rel_rev,
                    drel_rev,
                    first_c,
                    valid_c,
                    dout_c,
                    lse,
                    delta,
                    dq,
                    seq,
                    heads,
                    kv_heads,
                    group,
                    extent,
                    win_val,
                    mask_rows,
                    scale,
                    inv_scale,
                    qk_scale,
                    D=head_dim,
                    BLOCK_M=bm_dq,
                    BLOCK_N=bn_dq,
                    HAS_WINDOW=has_window,
                    HAS_MASK=has_mask,
                    WRITE_DREL=bool(needs_states),
                    ZERO_PREFIX=in_place_drel,
                    INTERPRET=interpret,
                    num_warps=8,
                    num_stages=2,
                )
                if needs_states:
                    dstates = torch.matmul(drel_rev, proj_rev.t()).transpose(1, 2).contiguous()
                del drel_rev
            del rel_rev
        else:
            if needs_states:
                dstates = torch.zeros_like(states_c)
            if needs_k:
                dk = torch.zeros((batch, kv_heads, seq, head_dim), device=out.device, dtype=out.dtype)
            if needs_v:
                dv = torch.zeros((batch, kv_heads, seq, head_dim), device=out.device, dtype=out.dtype)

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
    """Sink-free ``(out, lse)`` via Hopper ``wgmma`` zero-gather coalesced relative-bias FlashAttention."""
    if proj.requires_grad:
        raise ValueError("wgmma_relative_attention requires a frozen relative projection")
    return _WgmmaRelativeAttention.apply(query, key, value, states, proj, first, valid, float(scale), sliding_window)
