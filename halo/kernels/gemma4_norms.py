"""Fused Triton RMSNorm and Gemma-4 decoder norm-chain kernels (forward and backward).

Replaces ATen's two-pass ``F.rms_norm`` backward (which hits low SM occupancy on non-power-of-two hidden sizes
such as ``2816 = 11 * 256`` and high-row-count QK-norms) with single-pass persistent ``dX + partial dW`` Triton
kernels, and fuses Gemma 4's redundant decoder-layer norm chains:

1. ``fused_rms_norm``: Gemma-mode ``x * rsqrt(mean(x^2) + eps) * (offset + w)`` (with ``weight=None`` support).
2. ``fused_post_attn_add_tri_norm``: fuses ``post_attention_layernorm(attn) + residual`` together with the three
   norms that all read the resulting ``residual_mid`` (``pre_feedforward_layernorm``, ``router.norm * scale *
   scalar_root_size``, and ``pre_feedforward_layernorm_2``), sharing a single ``rstd`` and one linear Jacobian in
   backward.
3. ``fused_post_ffn_dual_norm_residual``: fuses ``post_feedforward_layernorm(norm1(mlp) + norm2(experts)) +
   residual`` (and optional ``* layer_scalar``), eliminating four full-hidden intermediate tensors per layer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

# Persistent grid ceiling for single-pass dX + partial-dW backward kernels (covers 160-SM Blackwell B300).
_MAX_PERSISTENT_CTAS = 256
# Target at least 32 rows per CTA so small-batch steps (1024x1/2048x1) avoid oversized partial-dW buffers & reductions.
_MIN_ROWS_PER_PERSISTENT_CTA = 32
# Maximum hidden dimension handled by single-pass register-resident kernels before falling back to eager.
_MAX_FUSED_HIDDEN = 8192
_REDUCE_BLOCK_D = 256


def _persistent_ctas(n_rows: int) -> int:
    """Scale persistent backward CTAs proportionally to ``n_rows``, capping at ``_MAX_PERSISTENT_CTAS``."""
    return max(
        1, min(_MAX_PERSISTENT_CTAS, (n_rows + _MIN_ROWS_PER_PERSISTENT_CTA - 1) // _MIN_ROWS_PER_PERSISTENT_CTA)
    )


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _num_warps_for_block(block_d: int) -> int:
    if block_d >= 4096:
        return 8
    if block_d >= 1024:
        return 4
    return 2


def _num_warps_for_fused_chain_bwd(block_d: int) -> int:
    """Use 16 warps (512 threads) at ``BLOCK_D >= 4096`` to halve per-thread registers and avoid local-memory spills."""
    if block_d >= 4096:
        return 16
    return _num_warps_for_block(block_d)


def _small_d_rows(block_d: int) -> int:
    return 8 if block_d <= 256 else 4


def _norm_epsilon(module: torch.nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    if eps is None:
        raise AttributeError(f"{type(module).__name__} exposes neither `variance_epsilon` nor `eps`.")
    return float(eps)


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows", "eps", "offset"])
    def _rms_norm_fwd_small_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        D: tl.constexpr,
        eps,
        offset,
        HAS_WEIGHT: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        rows = row0 + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK_D)
        row_mask = rows < n_rows
        col_mask = cols < D
        mask = row_mask[:, None] & col_mask[None, :]

        x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        var = tl.div_rn(tl.sum(x * x, axis=1), D * 1.0)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
        tl.store(rstd_ptr + rows, rstd, mask=row_mask)

        y = x * rstd[:, None]
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            if HAS_OFFSET:
                w = w + offset
            y = y * w[None, :]
        tl.store(y_ptr + rows[:, None] * D + cols[None, :], y, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "eps", "offset"])
    def _rms_norm_fwd_large_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        D: tl.constexpr,
        eps,
        offset,
        HAS_WEIGHT: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D

        x = tl.load(x_ptr + row * D + cols, mask=col_mask, other=0.0).to(tl.float32)
        var = tl.div_rn(tl.sum(x * x, axis=0), D * 1.0)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
        tl.store(rstd_ptr + row, rstd)

        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            if HAS_OFFSET:
                w = w + offset
            y = y * w
        tl.store(y_ptr + row * D + cols, y, mask=col_mask)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas", "offset"])
    def _rms_norm_bwd_persistent_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        n_rows,
        num_ctas,
        D: tl.constexpr,
        offset,
        HAS_WEIGHT: tl.constexpr,
        HAS_WEIGHT_GRAD: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D
        inv_d = 1.0 / D

        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            if HAS_OFFSET:
                w = w + offset
        if HAS_WEIGHT_GRAD:
            dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for row in range(pid, n_rows, num_ctas):
            off = row * D + cols
            x = tl.load(x_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            m = dy * w if HAS_WEIGHT else dy
            if HAS_WEIGHT_GRAD:
                dw_acc += dy * x_hat
            c = tl.sum(m * x_hat, axis=0) * inv_d
            dx = (m - x_hat * c) * rstd
            tl.store(dx_ptr + off, dx, mask=col_mask)

        if HAS_WEIGHT_GRAD:
            tl.store(partial_dw_ptr + pid * D + cols, dw_acc, mask=col_mask)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas", "offset"])
    def _rms_norm_bwd_small_persistent_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        n_rows,
        num_ctas,
        D: tl.constexpr,
        offset,
        HAS_WEIGHT: tl.constexpr,
        HAS_WEIGHT_GRAD: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D
        inv_d = 1.0 / D

        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            if HAS_OFFSET:
                w = w + offset
        if HAS_WEIGHT_GRAD:
            dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        row_offs = tl.arange(0, ROWS)
        stride_rows = num_ctas * ROWS
        for row0 in range(pid * ROWS, n_rows, stride_rows):
            rows = row0 + row_offs
            row_mask = rows < n_rows
            mask = row_mask[:, None] & col_mask[None, :]
            offs = rows[:, None] * D + cols[None, :]
            x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
            x_hat = x * rstd[:, None]
            m = dy * w[None, :] if HAS_WEIGHT else dy
            if HAS_WEIGHT_GRAD:
                dw_acc += tl.sum(dy * x_hat, axis=0)
            c = tl.sum(m * x_hat, axis=1) * inv_d
            dx = (m - x_hat * c[:, None]) * rstd[:, None]
            tl.store(dx_ptr + offs, dx, mask=mask)

        if HAS_WEIGHT_GRAD:
            tl.store(partial_dw_ptr + pid * D + cols, dw_acc, mask=col_mask)

    @triton.jit(do_not_specialize=["num_ctas"])
    def _reduce_partial_dw_kernel(
        partial_ptr,
        out_ptr,
        num_ctas,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Grid: (cdiv(D, BLOCK_D), num_weights). Each weight block occupies [num_ctas, D].
        col_block = tl.program_id(0).to(tl.int64)
        w_idx = tl.program_id(1).to(tl.int64)
        cols = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
        col_mask = cols < D
        base = w_idx * num_ctas * D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for cta in range(0, num_ctas):
            acc += tl.load(partial_ptr + base + cta * D + cols, mask=col_mask, other=0.0)
        tl.store(out_ptr + w_idx * D + cols, acc, mask=col_mask)

    @triton.jit(do_not_specialize=["n_rows", "eps", "scalar_root_size"])
    def _post_attn_add_tri_norm_fwd_kernel(
        attn_ptr,
        res_ptr,
        w_post_attn_ptr,
        w_pre1_ptr,
        w_rtr_scale_ptr,
        w_pre2_ptr,
        res_mid_ptr,
        h_mlp_ptr,
        h_rtr_ptr,
        h_moe_ptr,
        rstd_a_ptr,
        rstd_m_ptr,
        n_rows,
        D: tl.constexpr,
        eps,
        scalar_root_size,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D
        off = row * D + cols
        d_f32 = D * 1.0

        attn = tl.load(attn_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
        w_post = tl.load(w_post_attn_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w_pre1 = tl.load(w_pre1_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w_rtr = tl.load(w_rtr_scale_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w_pre2 = tl.load(w_pre2_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

        rstd_a = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(attn * attn, axis=0), d_f32) + eps))
        tl.store(rstd_a_ptr + row, rstd_a)

        # Round post-attn norm to activation dtype before residual add to match eager Gemma 4 order.
        normed_attn = (attn * rstd_a * w_post).to(res_mid_ptr.dtype.element_ty)
        res_mid_cast = (res + normed_attn.to(tl.float32)).to(res_mid_ptr.dtype.element_ty)
        tl.store(res_mid_ptr + off, res_mid_cast, mask=col_mask)

        res_mid = res_mid_cast.to(tl.float32)
        rstd_m = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(res_mid * res_mid, axis=0), d_f32) + eps))
        tl.store(rstd_m_ptr + row, rstd_m)
        x_hat_m = res_mid * rstd_m

        tl.store(h_mlp_ptr + off, x_hat_m * w_pre1, mask=col_mask)
        # Match Gemma4TextRouter: norm(residual) casts to input dtype, multiplies by scale (cast), then scalar_root_size.
        x_hat_rtr = x_hat_m.to(h_rtr_ptr.dtype.element_ty).to(tl.float32)
        scaled_rtr = (x_hat_rtr * w_rtr).to(h_rtr_ptr.dtype.element_ty).to(tl.float32)
        tl.store(h_rtr_ptr + off, scaled_rtr * scalar_root_size, mask=col_mask)
        tl.store(h_moe_ptr + off, x_hat_m * w_pre2, mask=col_mask)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas", "scalar_root_size"])
    def _post_attn_add_tri_norm_bwd_persistent_kernel(
        d_res_mid_ptr,
        d_h_mlp_ptr,
        d_h_rtr_ptr,
        d_h_moe_ptr,
        attn_ptr,
        res_mid_ptr,
        rstd_a_ptr,
        rstd_m_ptr,
        w_post_attn_ptr,
        w_pre1_ptr,
        w_rtr_scale_ptr,
        w_pre2_ptr,
        d_attn_ptr,
        d_res_ptr,
        partial_dw_ptr,
        n_rows,
        num_ctas,
        D: tl.constexpr,
        scalar_root_size,
        NEED_W_POST: tl.constexpr,
        NEED_W_PRE1: tl.constexpr,
        NEED_W_RTR: tl.constexpr,
        NEED_W_PRE2: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D
        inv_d = 1.0 / D

        w_post = tl.load(w_post_attn_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w_pre1 = tl.load(w_pre1_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w_rtr = tl.load(w_rtr_scale_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) * scalar_root_size
        w_pre2 = tl.load(w_pre2_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

        dw_post = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw_pre1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw_rtr = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw_pre2 = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for row in range(pid, n_rows, num_ctas):
            off = row * D + cols
            d_res_mid = tl.load(d_res_mid_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            d_mlp = tl.load(d_h_mlp_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d_rtr = tl.load(d_h_rtr_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            d_moe = tl.load(d_h_moe_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            res_mid = tl.load(res_mid_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            attn = tl.load(attn_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd_m = tl.load(rstd_m_ptr + row).to(tl.float32)
            rstd_a = tl.load(rstd_a_ptr + row).to(tl.float32)

            x_hat_m = res_mid * rstd_m
            if NEED_W_PRE1:
                dw_pre1 += d_mlp * x_hat_m
            if NEED_W_RTR:
                dw_rtr += d_rtr * x_hat_m * scalar_root_size
            if NEED_W_PRE2:
                dw_pre2 += d_moe * x_hat_m

            # All three norms share x_hat_m and rstd_m; linearity of the RMSNorm Jacobian collapses them into one dot.
            m_tot = d_mlp * w_pre1 + d_rtr * w_rtr + d_moe * w_pre2
            c_m = tl.sum(m_tot * x_hat_m, axis=0) * inv_d
            d_res_total = d_res_mid + (m_tot - x_hat_m * c_m) * rstd_m

            tl.store(d_res_ptr + off, d_res_total, mask=col_mask)

            x_hat_a = attn * rstd_a
            if NEED_W_POST:
                dw_post += d_res_total * x_hat_a
            m_a = d_res_total * w_post
            c_a = tl.sum(m_a * x_hat_a, axis=0) * inv_d
            d_attn = (m_a - x_hat_a * c_a) * rstd_a
            tl.store(d_attn_ptr + off, d_attn, mask=col_mask)

        # Layout: [4, num_ctas, D]; num_ctas * D <= 256 * 8192 << 2**31 and pid is int64.
        stride_w = num_ctas * D
        if NEED_W_POST:
            tl.store(partial_dw_ptr + 0 * stride_w + pid * D + cols, dw_post, mask=col_mask)
        if NEED_W_PRE1:
            tl.store(partial_dw_ptr + 1 * stride_w + pid * D + cols, dw_pre1, mask=col_mask)
        if NEED_W_RTR:
            tl.store(partial_dw_ptr + 2 * stride_w + pid * D + cols, dw_rtr, mask=col_mask)
        if NEED_W_PRE2:
            tl.store(partial_dw_ptr + 3 * stride_w + pid * D + cols, dw_pre2, mask=col_mask)

    @triton.jit(do_not_specialize=["n_rows", "eps"])
    def _post_ffn_dual_norm_residual_fwd_kernel(
        mlp_ptr,
        moe_ptr,
        res_ptr,
        w1_ptr,
        w2_ptr,
        w_post_ptr,
        layer_scalar_ptr,
        out_ptr,
        rstd1_ptr,
        rstd2_ptr,
        rstd_post_ptr,
        n_rows,
        D: tl.constexpr,
        eps,
        HAS_SCALAR: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D
        off = row * D + cols
        d_f32 = D * 1.0

        mlp = tl.load(mlp_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
        moe = tl.load(moe_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + off, mask=col_mask, other=0.0).to(tl.float32)
        w1 = tl.load(w1_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w2_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w_post = tl.load(w_post_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

        rstd1 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(mlp * mlp, axis=0), d_f32) + eps))
        rstd2 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(moe * moe, axis=0), d_f32) + eps))
        tl.store(rstd1_ptr + row, rstd1)
        tl.store(rstd2_ptr + row, rstd2)

        h1 = (mlp * rstd1 * w1).to(out_ptr.dtype.element_ty)
        h2 = (moe * rstd2 * w2).to(out_ptr.dtype.element_ty)
        h_sum_cast = (h1.to(tl.float32) + h2.to(tl.float32)).to(out_ptr.dtype.element_ty)
        h_sum = h_sum_cast.to(tl.float32)

        rstd_post = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(h_sum * h_sum, axis=0), d_f32) + eps))
        tl.store(rstd_post_ptr + row, rstd_post)

        h_post = (h_sum * rstd_post * w_post).to(out_ptr.dtype.element_ty)
        out = (res + h_post.to(tl.float32)).to(out_ptr.dtype.element_ty)
        if HAS_SCALAR:
            scalar = tl.load(layer_scalar_ptr).to(tl.float32)
            out = (out.to(tl.float32) * scalar).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + off, out, mask=col_mask)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas"])
    def _post_ffn_dual_norm_residual_bwd_persistent_kernel(
        d_out_ptr,
        mlp_ptr,
        moe_ptr,
        rstd1_ptr,
        rstd2_ptr,
        rstd_post_ptr,
        w1_ptr,
        w2_ptr,
        w_post_ptr,
        layer_scalar_ptr,
        d_mlp_ptr,
        d_moe_ptr,
        d_res_ptr,
        partial_dw_ptr,
        n_rows,
        num_ctas,
        D: tl.constexpr,
        HAS_SCALAR: tl.constexpr,
        NEED_W1: tl.constexpr,
        NEED_W2: tl.constexpr,
        NEED_W_POST: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D
        inv_d = 1.0 / D

        w1 = tl.load(w1_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w2_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        w_post = tl.load(w_post_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        scalar = tl.load(layer_scalar_ptr).to(tl.float32) if HAS_SCALAR else 1.0

        dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw_post = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for row in range(pid, n_rows, num_ctas):
            off = row * D + cols
            d_out = tl.load(d_out_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            mlp = tl.load(mlp_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            moe = tl.load(moe_ptr + off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd1 = tl.load(rstd1_ptr + row).to(tl.float32)
            rstd2 = tl.load(rstd2_ptr + row).to(tl.float32)
            rstd_post = tl.load(rstd_post_ptr + row).to(tl.float32)

            g = d_out * scalar if HAS_SCALAR else d_out
            tl.store(d_res_ptr + off, g, mask=col_mask)

            # Recompute h1, h2, h_sum in registers (zero extra HBM reads).
            x_hat1 = mlp * rstd1
            x_hat2 = moe * rstd2
            h1 = (x_hat1 * w1).to(d_out_ptr.dtype.element_ty)
            h2 = (x_hat2 * w2).to(d_out_ptr.dtype.element_ty)
            h_sum = (h1.to(tl.float32) + h2.to(tl.float32)).to(d_out_ptr.dtype.element_ty).to(tl.float32)
            x_hat_post = h_sum * rstd_post

            if NEED_W_POST:
                dw_post += g * x_hat_post
            m_post = g * w_post
            c_post = tl.sum(m_post * x_hat_post, axis=0) * inv_d
            d_h_sum = (m_post - x_hat_post * c_post) * rstd_post

            if NEED_W1:
                dw1 += d_h_sum * x_hat1
            m1 = d_h_sum * w1
            c1 = tl.sum(m1 * x_hat1, axis=0) * inv_d
            d_mlp = (m1 - x_hat1 * c1) * rstd1
            tl.store(d_mlp_ptr + off, d_mlp, mask=col_mask)

            if NEED_W2:
                dw2 += d_h_sum * x_hat2
            m2 = d_h_sum * w2
            c2 = tl.sum(m2 * x_hat2, axis=0) * inv_d
            d_moe = (m2 - x_hat2 * c2) * rstd2
            tl.store(d_moe_ptr + off, d_moe, mask=col_mask)

        stride_w = num_ctas * D
        if NEED_W1:
            tl.store(partial_dw_ptr + 0 * stride_w + pid * D + cols, dw1, mask=col_mask)
        if NEED_W2:
            tl.store(partial_dw_ptr + 1 * stride_w + pid * D + cols, dw2, mask=col_mask)
        if NEED_W_POST:
            tl.store(partial_dw_ptr + 2 * stride_w + pid * D + cols, dw_post, mask=col_mask)


def _reduce_partial_dw(partial: torch.Tensor, num_weights: int) -> torch.Tensor:
    """Sum ``[num_weights, num_ctas, D]`` fp32 partials to ``[num_weights, D]`` fp32."""
    num_ctas, hidden = partial.shape[1], partial.shape[2]
    out = torch.empty((num_weights, hidden), device=partial.device, dtype=torch.float32)
    grid = (triton.cdiv(hidden, _REDUCE_BLOCK_D), num_weights)
    _reduce_partial_dw_kernel[grid](partial, out, num_ctas, D=hidden, BLOCK_D=_REDUCE_BLOCK_D, num_warps=4)
    return out


def _rms_norm_eager(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float = 0.0) -> torch.Tensor:
    """Exact Gemma-mode RMSNorm reference: fp32 normalize and weight multiply, cast back once."""
    x_f32 = x.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + eps)
    out = x_f32 * rstd
    if weight is not None:
        w = weight.float()
        if offset != 0.0:
            w = w + offset
        out = out * w
    return out.to(x.dtype)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        offset: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        hidden = orig_shape[-1]
        x2d = x.contiguous().view(-1, hidden)
        n_rows = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)

        has_weight = weight is not None
        has_offset = offset != 0.0
        w_arg = weight.contiguous() if has_weight else x2d
        block_d = _next_pow2(hidden)

        if n_rows > 0:
            if block_d <= 512:
                rows = _small_d_rows(block_d)
                grid = (triton.cdiv(n_rows, rows),)
                _rms_norm_fwd_small_kernel[grid](
                    x2d,
                    w_arg,
                    y,
                    rstd,
                    n_rows,
                    D=hidden,
                    eps=eps,
                    offset=offset,
                    HAS_WEIGHT=has_weight,
                    HAS_OFFSET=has_offset,
                    BLOCK_D=block_d,
                    ROWS=rows,
                    num_warps=4,
                )
            else:
                _rms_norm_fwd_large_kernel[(n_rows,)](
                    x2d,
                    w_arg,
                    y,
                    rstd,
                    n_rows,
                    D=hidden,
                    eps=eps,
                    offset=offset,
                    HAS_WEIGHT=has_weight,
                    HAS_OFFSET=has_offset,
                    BLOCK_D=block_d,
                    num_warps=_num_warps_for_block(block_d),
                )

        ctx.save_for_backward(x2d, weight.contiguous() if has_weight else None, rstd)
        ctx.orig_shape = orig_shape
        ctx.hidden = hidden
        ctx.offset = offset
        ctx.has_weight = has_weight
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        hidden = ctx.hidden
        n_rows = x2d.shape[0]
        dy2d = grad_out.contiguous().view(n_rows, hidden)
        dx = torch.empty_like(x2d)

        has_weight = ctx.has_weight
        need_w_grad = has_weight and ctx.needs_input_grad[1]
        has_offset = ctx.offset != 0.0
        w_arg = weight if has_weight else x2d
        block_d = _next_pow2(hidden)

        if n_rows == 0:
            dw = torch.zeros_like(weight) if need_w_grad else None
            return dx.view(ctx.orig_shape), dw, None, None

        if block_d <= 512:
            rows = _small_d_rows(block_d)
            num_ctas = min(triton.cdiv(n_rows, rows * 4), _MAX_PERSISTENT_CTAS)
            partial_dw = (
                torch.empty((1, num_ctas, hidden), device=x2d.device, dtype=torch.float32) if need_w_grad else dx
            )
            _rms_norm_bwd_small_persistent_kernel[(num_ctas,)](
                dy2d,
                x2d,
                w_arg,
                rstd,
                dx,
                partial_dw,
                n_rows,
                num_ctas,
                D=hidden,
                offset=ctx.offset,
                HAS_WEIGHT=has_weight,
                HAS_WEIGHT_GRAD=need_w_grad,
                HAS_OFFSET=has_offset,
                BLOCK_D=block_d,
                ROWS=rows,
                num_warps=4,
            )
        else:
            num_ctas = _persistent_ctas(n_rows)
            partial_dw = (
                torch.empty((1, num_ctas, hidden), device=x2d.device, dtype=torch.float32) if need_w_grad else dx
            )
            _rms_norm_bwd_persistent_kernel[(num_ctas,)](
                dy2d,
                x2d,
                w_arg,
                rstd,
                dx,
                partial_dw,
                n_rows,
                num_ctas,
                D=hidden,
                offset=ctx.offset,
                HAS_WEIGHT=has_weight,
                HAS_WEIGHT_GRAD=need_w_grad,
                HAS_OFFSET=has_offset,
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )

        dw = _reduce_partial_dw(partial_dw, 1)[0].to(weight.dtype) if need_w_grad else None
        return dx.view(ctx.orig_shape), dw, None, None


def fused_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    offset: float = 0.0,
) -> torch.Tensor:
    """Gemma-mode RMSNorm: single-pass persistent Triton on CUDA, exact ``F.rms_norm``/eager fallback elsewhere."""
    hidden = x.shape[-1]
    if triton is not None and x.is_cuda and 0 < hidden <= _MAX_FUSED_HIDDEN:
        return _FusedRMSNorm.apply(x, weight, float(eps), float(offset))
    if offset == 0.0 and (weight is None or weight.dtype == x.dtype):
        return F.rms_norm(x, (hidden,), weight, float(eps))
    return _rms_norm_eager(x, weight, float(eps), float(offset))


def gemma4_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Drop-in ``Gemma4RMSNorm.forward`` bound via ``functools.partial`` (picklable across ``torch.save``)."""
    weight = self.weight if getattr(self, "with_scale", True) else None
    return fused_rms_norm(hidden_states, weight, _norm_epsilon(self))


class _FusedPostAttnAddTriNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre_ffn1: torch.Tensor,
        w_router_scale: torch.Tensor,
        w_pre_ffn2: torch.Tensor,
        scalar_root_size: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = attn_out.shape
        hidden = orig_shape[-1]
        attn2d = attn_out.contiguous().view(-1, hidden)
        res2d = residual.contiguous().view(-1, hidden)
        n_rows = attn2d.shape[0]
        w_post = w_post_attn.contiguous()
        w_pre1 = w_pre_ffn1.contiguous()
        w_rtr = w_router_scale.contiguous()
        w_pre2 = w_pre_ffn2.contiguous()

        res_mid = torch.empty_like(attn2d)
        h_mlp = torch.empty_like(attn2d)
        h_rtr = torch.empty_like(attn2d)
        h_moe = torch.empty_like(attn2d)
        rstd_a = torch.empty((n_rows,), device=attn_out.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=attn_out.device, dtype=torch.float32)

        block_d = _next_pow2(hidden)
        if n_rows > 0:
            _post_attn_add_tri_norm_fwd_kernel[(n_rows,)](
                attn2d,
                res2d,
                w_post,
                w_pre1,
                w_rtr,
                w_pre2,
                res_mid,
                h_mlp,
                h_rtr,
                h_moe,
                rstd_a,
                rstd_m,
                n_rows,
                D=hidden,
                eps=eps,
                scalar_root_size=scalar_root_size,
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )

        ctx.save_for_backward(attn2d, res_mid, rstd_a, rstd_m, w_post, w_pre1, w_rtr, w_pre2)
        ctx.orig_shape = orig_shape
        ctx.hidden = hidden
        ctx.scalar_root_size = scalar_root_size
        return res_mid.view(orig_shape), h_mlp.view(orig_shape), h_rtr, h_moe

    @staticmethod
    def backward(ctx, d_res_mid: torch.Tensor, d_h_mlp: torch.Tensor, d_h_rtr: torch.Tensor, d_h_moe: torch.Tensor):
        attn2d, res_mid, rstd_a, rstd_m, w_post, w_pre1, w_rtr, w_pre2 = ctx.saved_tensors
        hidden = ctx.hidden
        n_rows = attn2d.shape[0]
        need_w_post, need_w_pre1, need_w_rtr, need_w_pre2 = ctx.needs_input_grad[2:6]

        d_attn = torch.empty_like(attn2d)
        d_res = torch.empty_like(attn2d)
        if n_rows == 0:
            return (
                d_attn.view(ctx.orig_shape),
                d_res.view(ctx.orig_shape),
                torch.zeros_like(w_post) if need_w_post else None,
                torch.zeros_like(w_pre1) if need_w_pre1 else None,
                torch.zeros_like(w_rtr) if need_w_rtr else None,
                torch.zeros_like(w_pre2) if need_w_pre2 else None,
                None,
                None,
            )

        d_res_mid2d = torch.zeros_like(attn2d) if d_res_mid is None else d_res_mid.contiguous().view(n_rows, hidden)
        d_h_mlp2d = torch.zeros_like(attn2d) if d_h_mlp is None else d_h_mlp.contiguous().view(n_rows, hidden)
        d_h_rtr2d = torch.zeros_like(attn2d) if d_h_rtr is None else d_h_rtr.contiguous().view(n_rows, hidden)
        d_h_moe2d = torch.zeros_like(attn2d) if d_h_moe is None else d_h_moe.contiguous().view(n_rows, hidden)

        block_d = _next_pow2(hidden)
        num_ctas = _persistent_ctas(n_rows)
        any_w_grad = need_w_post or need_w_pre1 or need_w_rtr or need_w_pre2
        partial_dw = (
            torch.empty((4, num_ctas, hidden), device=attn2d.device, dtype=torch.float32) if any_w_grad else d_attn
        )

        _post_attn_add_tri_norm_bwd_persistent_kernel[(num_ctas,)](
            d_res_mid2d,
            d_h_mlp2d,
            d_h_rtr2d,
            d_h_moe2d,
            attn2d,
            res_mid,
            rstd_a,
            rstd_m,
            w_post,
            w_pre1,
            w_rtr,
            w_pre2,
            d_attn,
            d_res,
            partial_dw,
            n_rows,
            num_ctas,
            D=hidden,
            scalar_root_size=ctx.scalar_root_size,
            NEED_W_POST=need_w_post,
            NEED_W_PRE1=need_w_pre1,
            NEED_W_RTR=need_w_rtr,
            NEED_W_PRE2=need_w_pre2,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_fused_chain_bwd(block_d),
        )

        if any_w_grad:
            reduced = _reduce_partial_dw(partial_dw, 4)
            dw_post = reduced[0].to(w_post.dtype) if need_w_post else None
            dw_pre1 = reduced[1].to(w_pre1.dtype) if need_w_pre1 else None
            dw_rtr = reduced[2].to(w_rtr.dtype) if need_w_rtr else None
            dw_pre2 = reduced[3].to(w_pre2.dtype) if need_w_pre2 else None
        else:
            dw_post = dw_pre1 = dw_rtr = dw_pre2 = None

        return d_attn.view(ctx.orig_shape), d_res.view(ctx.orig_shape), dw_post, dw_pre1, dw_rtr, dw_pre2, None, None


def fused_post_attn_add_tri_norm(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_ffn1: torch.Tensor,
    w_router_scale: torch.Tensor,
    w_pre_ffn2: torch.Tensor,
    scalar_root_size: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(residual_mid, h_mlp, h_router_flat, h_moe_flat)`` in one kernel on CUDA or eager fallback."""
    hidden = attn_out.shape[-1]
    if triton is not None and attn_out.is_cuda and 0 < hidden <= _MAX_FUSED_HIDDEN:
        return _FusedPostAttnAddTriNorm.apply(
            attn_out,
            residual,
            w_post_attn,
            w_pre_ffn1,
            w_router_scale,
            w_pre_ffn2,
            float(scalar_root_size),
            float(eps),
        )
    residual_mid = residual + _rms_norm_eager(attn_out, w_post_attn, eps)
    h_mlp = _rms_norm_eager(residual_mid, w_pre_ffn1, eps)
    flat = residual_mid.reshape(-1, hidden)
    h_rtr = _rms_norm_eager(flat, None, eps) * w_router_scale * scalar_root_size
    h_moe = _rms_norm_eager(flat, w_pre_ffn2, eps)
    return residual_mid, h_mlp, h_rtr, h_moe


class _FusedPostFFNDualNormResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        mlp_out: torch.Tensor,
        experts_out: torch.Tensor,
        residual: torch.Tensor,
        w_post1: torch.Tensor,
        w_post2: torch.Tensor,
        w_post_ffn: torch.Tensor,
        layer_scalar: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = residual.shape
        hidden = orig_shape[-1]
        mlp2d = mlp_out.contiguous().view(-1, hidden)
        moe2d = experts_out.contiguous().view(-1, hidden)
        res2d = residual.contiguous().view(-1, hidden)
        n_rows = mlp2d.shape[0]
        w1 = w_post1.contiguous()
        w2 = w_post2.contiguous()
        w_post = w_post_ffn.contiguous()

        has_scalar = layer_scalar is not None
        scalar_arg = layer_scalar.contiguous() if has_scalar else mlp2d

        out = torch.empty_like(mlp2d)
        rstd1 = torch.empty((n_rows,), device=mlp_out.device, dtype=torch.float32)
        rstd2 = torch.empty((n_rows,), device=mlp_out.device, dtype=torch.float32)
        rstd_post = torch.empty((n_rows,), device=mlp_out.device, dtype=torch.float32)

        block_d = _next_pow2(hidden)
        if n_rows > 0:
            _post_ffn_dual_norm_residual_fwd_kernel[(n_rows,)](
                mlp2d,
                moe2d,
                res2d,
                w1,
                w2,
                w_post,
                scalar_arg,
                out,
                rstd1,
                rstd2,
                rstd_post,
                n_rows,
                D=hidden,
                eps=eps,
                HAS_SCALAR=has_scalar,
                BLOCK_D=block_d,
                num_warps=_num_warps_for_block(block_d),
            )

        ctx.save_for_backward(
            mlp2d,
            moe2d,
            rstd1,
            rstd2,
            rstd_post,
            w1,
            w2,
            w_post,
            layer_scalar.contiguous() if has_scalar else None,
        )
        ctx.orig_shape = orig_shape
        ctx.hidden = hidden
        ctx.has_scalar = has_scalar
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        mlp2d, moe2d, rstd1, rstd2, rstd_post, w1, w2, w_post, layer_scalar = ctx.saved_tensors
        hidden = ctx.hidden
        n_rows = mlp2d.shape[0]
        need_w1, need_w2, need_w_post = ctx.needs_input_grad[3:6]

        d_mlp = torch.empty_like(mlp2d)
        d_moe = torch.empty_like(moe2d)
        d_res = torch.empty_like(mlp2d)
        if n_rows == 0:
            return (
                d_mlp.view(ctx.orig_shape),
                d_moe.view(ctx.orig_shape),
                d_res.view(ctx.orig_shape),
                torch.zeros_like(w1) if need_w1 else None,
                torch.zeros_like(w2) if need_w2 else None,
                torch.zeros_like(w_post) if need_w_post else None,
                None,
                None,
            )

        d_out2d = d_out.contiguous().view(n_rows, hidden)
        block_d = _next_pow2(hidden)
        num_ctas = _persistent_ctas(n_rows)
        any_w_grad = need_w1 or need_w2 or need_w_post
        partial_dw = (
            torch.empty((3, num_ctas, hidden), device=mlp2d.device, dtype=torch.float32) if any_w_grad else d_mlp
        )
        scalar_arg = layer_scalar if ctx.has_scalar else mlp2d

        _post_ffn_dual_norm_residual_bwd_persistent_kernel[(num_ctas,)](
            d_out2d,
            mlp2d,
            moe2d,
            rstd1,
            rstd2,
            rstd_post,
            w1,
            w2,
            w_post,
            scalar_arg,
            d_mlp,
            d_moe,
            d_res,
            partial_dw,
            n_rows,
            num_ctas,
            D=hidden,
            HAS_SCALAR=ctx.has_scalar,
            NEED_W1=need_w1,
            NEED_W2=need_w2,
            NEED_W_POST=need_w_post,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_fused_chain_bwd(block_d),
        )

        if any_w_grad:
            reduced = _reduce_partial_dw(partial_dw, 3)
            dw1 = reduced[0].to(w1.dtype) if need_w1 else None
            dw2 = reduced[1].to(w2.dtype) if need_w2 else None
            dw_post = reduced[2].to(w_post.dtype) if need_w_post else None
        else:
            dw1 = dw2 = dw_post = None

        return (
            d_mlp.view(ctx.orig_shape),
            d_moe.view(ctx.orig_shape),
            d_res.view(ctx.orig_shape),
            dw1,
            dw2,
            dw_post,
            None,
            None,
        )


def fused_post_ffn_dual_norm_residual(
    mlp_out: torch.Tensor,
    experts_out: torch.Tensor,
    residual: torch.Tensor,
    w_post1: torch.Tensor,
    w_post2: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Compute ``(residual + norm_post(norm1(mlp) + norm2(experts))) * layer_scalar`` in one kernel on CUDA."""
    hidden = residual.shape[-1]
    if (
        triton is not None
        and residual.is_cuda
        and 0 < hidden <= _MAX_FUSED_HIDDEN
        and (layer_scalar is None or (layer_scalar.numel() == 1 and not layer_scalar.requires_grad))
    ):
        return _FusedPostFFNDualNormResidual.apply(
            mlp_out,
            experts_out.reshape(residual.shape),
            residual,
            w_post1,
            w_post2,
            w_post_ffn,
            layer_scalar,
            float(eps),
        )
    h1 = _rms_norm_eager(mlp_out, w_post1, eps)
    h2 = _rms_norm_eager(experts_out.reshape(residual.shape), w_post2, eps)
    out = residual + _rms_norm_eager(h1 + h2, w_post_ffn, eps)
    if layer_scalar is not None:
        out = out * layer_scalar
    return out
