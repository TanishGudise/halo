"""Vectorized 2D-tiled fused QKV-split + QK-RMSNorm (llama mode) + transpose + RoPE Triton kernel.

Replaces ``qkv.split`` + ``q_norm`` + ``k_norm`` + 3× ``transpose(1, 2)`` + ``apply_rotary_pos_emb`` on dense Qwen3
with one 2D-tiled forward launch ``(cdiv(N, BLOCK_T), n_q + 2*n_kv)`` and one head-parallel 2D-tiled backward launch
``(min(cdiv(N, BLOCK_T), 16), n_q + 2*n_kv)``, achieving full SM occupancy (768 CTAs on H200, zero serial head loops,
all 4 warps active, 128-bit vector loads/stores, zero register spills on ``sm_90a``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

QWEN3_FUSED_QK_NORM_ROPE_ENV = "HALO_QWEN3_FUSED_QK_NORM_ROPE"
_BLOCK_T = 16
_BWD_TOK_PROGRAMS = 16
_FWD_WARPS = 4
_BWD_WARPS = 4


def qwen3_fused_qk_norm_rope_enabled() -> bool:
    return env_flag(QWEN3_FUSED_QK_NORM_ROPE_ENV, True)


@triton.jit
def _fused_qk_norm_rope_fwd_kernel(
    qkv_ptr,
    qkv_row_stride,
    q_w_ptr,
    k_w_ptr,
    cos_ptr,
    cos_row_stride,
    sin_ptr,
    sin_row_stride,
    q_out_ptr,
    q_out_b_stride,
    q_out_h_stride,
    q_out_s_stride,
    k_out_ptr,
    k_out_b_stride,
    k_out_h_stride,
    k_out_s_stride,
    v_out_ptr,
    v_out_b_stride,
    v_out_h_stride,
    v_out_s_stride,
    q_rstd_ptr,
    q_rstd_row_stride,
    k_rstd_ptr,
    k_rstd_row_stride,
    n_tokens,
    seq_len,
    n_q_heads,
    n_kv_heads,
    eps,
    HALF_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """One program per ``(token_tile[BLOCK_T], head)`` across ``n_q_heads + 2 * n_kv_heads``."""
    tile = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    toks = tile * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    tok_mask = toks < n_tokens
    mask_2d = tok_mask[:, None]
    b = toks // seq_len
    s = toks - b * seq_len
    half_offs = tl.arange(0, HALF_DIM)
    HEAD_DIM: tl.constexpr = 2 * HALF_DIM
    act_dtype = qkv_ptr.dtype.element_ty

    if head < n_q_heads:
        w0 = tl.load(q_w_ptr + half_offs)
        w1 = tl.load(q_w_ptr + HALF_DIM + half_offs)
        q_offs = toks[:, None] * qkv_row_stride + head * HEAD_DIM
        x0 = tl.load(qkv_ptr + q_offs + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        x1 = tl.load(qkv_ptr + q_offs + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        mean_sq = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / HEAD_DIM
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(q_rstd_ptr + toks * q_rstd_row_stride + head, rstd, mask=tok_mask)

        # Exact llama-mode RMSNorm: cast normalized x back to activation dtype before multiplying by weight.
        y0 = ((x0 * rstd[:, None]).to(act_dtype) * w0[None, :]).to(tl.float32)
        y1 = ((x1 * rstd[:, None]).to(act_dtype) * w1[None, :]).to(tl.float32)

        c0 = tl.load(cos_ptr + toks[:, None] * cos_row_stride + half_offs[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        c1 = tl.load(
            cos_ptr + toks[:, None] * cos_row_stride + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0
        ).to(tl.float32)
        s0 = tl.load(sin_ptr + toks[:, None] * sin_row_stride + half_offs[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        s1 = tl.load(
            sin_ptr + toks[:, None] * sin_row_stride + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0
        ).to(tl.float32)
        o0 = y0 * c0 - y1 * s0
        o1 = y1 * c1 + y0 * s1

        dst = q_out_ptr + b[:, None] * q_out_b_stride + head * q_out_h_stride + s[:, None] * q_out_s_stride
        tl.store(dst + half_offs[None, :], o0.to(act_dtype), mask=mask_2d)
        tl.store(dst + HALF_DIM + half_offs[None, :], o1.to(act_dtype), mask=mask_2d)
    elif head < n_q_heads + n_kv_heads:
        hk = head - n_q_heads
        w0 = tl.load(k_w_ptr + half_offs)
        w1 = tl.load(k_w_ptr + HALF_DIM + half_offs)
        k_offs = toks[:, None] * qkv_row_stride + (n_q_heads + hk) * HEAD_DIM
        x0 = tl.load(qkv_ptr + k_offs + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        x1 = tl.load(qkv_ptr + k_offs + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        mean_sq = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / HEAD_DIM
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(k_rstd_ptr + toks * k_rstd_row_stride + hk, rstd, mask=tok_mask)

        y0 = ((x0 * rstd[:, None]).to(act_dtype) * w0[None, :]).to(tl.float32)
        y1 = ((x1 * rstd[:, None]).to(act_dtype) * w1[None, :]).to(tl.float32)

        c0 = tl.load(cos_ptr + toks[:, None] * cos_row_stride + half_offs[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        c1 = tl.load(
            cos_ptr + toks[:, None] * cos_row_stride + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0
        ).to(tl.float32)
        s0 = tl.load(sin_ptr + toks[:, None] * sin_row_stride + half_offs[None, :], mask=mask_2d, other=0.0).to(
            tl.float32
        )
        s1 = tl.load(
            sin_ptr + toks[:, None] * sin_row_stride + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0
        ).to(tl.float32)
        o0 = y0 * c0 - y1 * s0
        o1 = y1 * c1 + y0 * s1

        dst = k_out_ptr + b[:, None] * k_out_b_stride + hk * k_out_h_stride + s[:, None] * k_out_s_stride
        tl.store(dst + half_offs[None, :], o0.to(act_dtype), mask=mask_2d)
        tl.store(dst + HALF_DIM + half_offs[None, :], o1.to(act_dtype), mask=mask_2d)
    else:
        hv = head - n_q_heads - n_kv_heads
        v_offs = toks[:, None] * qkv_row_stride + (n_q_heads + n_kv_heads + hv) * HEAD_DIM
        v0 = tl.load(qkv_ptr + v_offs + half_offs[None, :], mask=mask_2d, other=0.0)
        v1 = tl.load(qkv_ptr + v_offs + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0)
        dst = v_out_ptr + b[:, None] * v_out_b_stride + hv * v_out_h_stride + s[:, None] * v_out_s_stride
        tl.store(dst + half_offs[None, :], v0, mask=mask_2d)
        tl.store(dst + HALF_DIM + half_offs[None, :], v1, mask=mask_2d)


@triton.jit
def _fused_qk_norm_rope_bwd_kernel(
    dq_ptr,
    dq_b_stride,
    dq_h_stride,
    dq_s_stride,
    dk_ptr,
    dk_b_stride,
    dk_h_stride,
    dk_s_stride,
    dv_ptr,
    dv_b_stride,
    dv_h_stride,
    dv_s_stride,
    qkv_ptr,
    qkv_row_stride,
    q_w_ptr,
    k_w_ptr,
    q_rstd_ptr,
    q_rstd_row_stride,
    k_rstd_ptr,
    k_rstd_row_stride,
    cos_ptr,
    cos_row_stride,
    sin_ptr,
    sin_row_stride,
    dqkv_ptr,
    dqkv_row_stride,
    dq_w_partial_ptr,
    dk_w_partial_ptr,
    n_tokens,
    seq_len,
    n_q_heads,
    n_kv_heads,
    n_tiles,
    p_tok_programs,
    HALF_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Head-parallel 2D-tiled backward: grid ``(p_tok_programs, n_q + 2*n_kv)`` eliminates serial head loops."""
    p_tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    half_offs = tl.arange(0, HALF_DIM)
    HEAD_DIM: tl.constexpr = 2 * HALF_DIM
    act_dtype = qkv_ptr.dtype.element_ty

    if head < n_q_heads:
        qw0 = tl.load(q_w_ptr + half_offs)
        qw1 = tl.load(q_w_ptr + HALF_DIM + half_offs)
        dqw0_acc = tl.zeros((HALF_DIM,), dtype=tl.float32)
        dqw1_acc = tl.zeros((HALF_DIM,), dtype=tl.float32)

        for tile_idx in range(p_tok, n_tiles, p_tok_programs):
            toks = tl.cast(tile_idx, tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            tok_mask = toks < n_tokens
            mask_2d = tok_mask[:, None]
            b = toks // seq_len
            s = toks - b * seq_len

            c0 = tl.load(cos_ptr + toks[:, None] * cos_row_stride + half_offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            c1 = tl.load(
                cos_ptr + toks[:, None] * cos_row_stride + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)
            s0 = tl.load(sin_ptr + toks[:, None] * sin_row_stride + half_offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            s1 = tl.load(
                sin_ptr + toks[:, None] * sin_row_stride + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)

            dq_src = dq_ptr + b[:, None] * dq_b_stride + head * dq_h_stride + s[:, None] * dq_s_stride
            g0 = tl.load(dq_src + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            g1 = tl.load(dq_src + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            # Inverse RoPE Jacobian: dy0 = g0*c0 + g1*s1, dy1 = -g0*s0 + g1*c1
            dy0 = g0 * c0 + g1 * s1
            dy1 = -g0 * s0 + g1 * c1

            q_offs = toks[:, None] * qkv_row_stride + head * HEAD_DIM
            x0 = tl.load(qkv_ptr + q_offs + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            x1 = tl.load(qkv_ptr + q_offs + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            rstd = tl.load(q_rstd_ptr + toks * q_rstd_row_stride + head, mask=tok_mask, other=0.0)

            xh0 = (x0 * rstd[:, None]).to(act_dtype).to(tl.float32)
            xh1 = (x1 * rstd[:, None]).to(act_dtype).to(tl.float32)
            dqw0_acc += tl.sum(dy0 * xh0, axis=0)
            dqw1_acc += tl.sum(dy1 * xh1, axis=0)

            m0 = (dy0.to(act_dtype) * qw0[None, :]).to(tl.float32)
            m1 = (dy1.to(act_dtype) * qw1[None, :]).to(tl.float32)
            dot = (tl.sum(m0 * x0, axis=1) + tl.sum(m1 * x1, axis=1)) / HEAD_DIM
            scale = rstd * rstd * dot
            dx0 = rstd[:, None] * (m0 - x0 * scale[:, None])
            dx1 = rstd[:, None] * (m1 - x1 * scale[:, None])

            dst = dqkv_ptr + toks[:, None] * dqkv_row_stride + head * HEAD_DIM
            tl.store(dst + half_offs[None, :], dx0.to(act_dtype), mask=mask_2d)
            tl.store(dst + HALF_DIM + half_offs[None, :], dx1.to(act_dtype), mask=mask_2d)

        slot = p_tok * n_q_heads + head
        tl.store(dq_w_partial_ptr + slot * HEAD_DIM + half_offs, dqw0_acc)
        tl.store(dq_w_partial_ptr + slot * HEAD_DIM + HALF_DIM + half_offs, dqw1_acc)
    elif head < n_q_heads + n_kv_heads:
        hk = head - n_q_heads
        kw0 = tl.load(k_w_ptr + half_offs)
        kw1 = tl.load(k_w_ptr + HALF_DIM + half_offs)
        dkw0_acc = tl.zeros((HALF_DIM,), dtype=tl.float32)
        dkw1_acc = tl.zeros((HALF_DIM,), dtype=tl.float32)

        for tile_idx in range(p_tok, n_tiles, p_tok_programs):
            toks = tl.cast(tile_idx, tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            tok_mask = toks < n_tokens
            mask_2d = tok_mask[:, None]
            b = toks // seq_len
            s = toks - b * seq_len

            c0 = tl.load(cos_ptr + toks[:, None] * cos_row_stride + half_offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            c1 = tl.load(
                cos_ptr + toks[:, None] * cos_row_stride + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)
            s0 = tl.load(sin_ptr + toks[:, None] * sin_row_stride + half_offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            s1 = tl.load(
                sin_ptr + toks[:, None] * sin_row_stride + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)

            dk_src = dk_ptr + b[:, None] * dk_b_stride + hk * dk_h_stride + s[:, None] * dk_s_stride
            g0 = tl.load(dk_src + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            g1 = tl.load(dk_src + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            dy0 = g0 * c0 + g1 * s1
            dy1 = -g0 * s0 + g1 * c1

            k_offs = toks[:, None] * qkv_row_stride + (n_q_heads + hk) * HEAD_DIM
            x0 = tl.load(qkv_ptr + k_offs + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            x1 = tl.load(qkv_ptr + k_offs + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            rstd = tl.load(k_rstd_ptr + toks * k_rstd_row_stride + hk, mask=tok_mask, other=0.0)

            xh0 = (x0 * rstd[:, None]).to(act_dtype).to(tl.float32)
            xh1 = (x1 * rstd[:, None]).to(act_dtype).to(tl.float32)
            dkw0_acc += tl.sum(dy0 * xh0, axis=0)
            dkw1_acc += tl.sum(dy1 * xh1, axis=0)

            m0 = (dy0.to(act_dtype) * kw0[None, :]).to(tl.float32)
            m1 = (dy1.to(act_dtype) * kw1[None, :]).to(tl.float32)
            dot = (tl.sum(m0 * x0, axis=1) + tl.sum(m1 * x1, axis=1)) / HEAD_DIM
            scale = rstd * rstd * dot
            dx0 = rstd[:, None] * (m0 - x0 * scale[:, None])
            dx1 = rstd[:, None] * (m1 - x1 * scale[:, None])

            dst = dqkv_ptr + toks[:, None] * dqkv_row_stride + (n_q_heads + hk) * HEAD_DIM
            tl.store(dst + half_offs[None, :], dx0.to(act_dtype), mask=mask_2d)
            tl.store(dst + HALF_DIM + half_offs[None, :], dx1.to(act_dtype), mask=mask_2d)

        slot = p_tok * n_kv_heads + hk
        tl.store(dk_w_partial_ptr + slot * HEAD_DIM + half_offs, dkw0_acc)
        tl.store(dk_w_partial_ptr + slot * HEAD_DIM + HALF_DIM + half_offs, dkw1_acc)
    else:
        hv = head - n_q_heads - n_kv_heads
        for tile_idx in range(p_tok, n_tiles, p_tok_programs):
            toks = tl.cast(tile_idx, tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            tok_mask = toks < n_tokens
            mask_2d = tok_mask[:, None]
            b = toks // seq_len
            s = toks - b * seq_len
            dv_src = dv_ptr + b[:, None] * dv_b_stride + hv * dv_h_stride + s[:, None] * dv_s_stride
            v0 = tl.load(dv_src + half_offs[None, :], mask=mask_2d, other=0.0)
            v1 = tl.load(dv_src + HALF_DIM + half_offs[None, :], mask=mask_2d, other=0.0)
            dst = dqkv_ptr + toks[:, None] * dqkv_row_stride + (n_q_heads + n_kv_heads + hv) * HEAD_DIM
            tl.store(dst + half_offs[None, :], v0, mask=mask_2d)
            tl.store(dst + HALF_DIM + half_offs[None, :], v1, mask=mask_2d)


class _FusedQKNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_c = qkv.contiguous()
        bsz, seq_len, _ = qkv_c.shape
        n_tokens = bsz * seq_len
        qkv_2d = qkv_c.view(n_tokens, -1)
        cos_2d = cos.contiguous().view(n_tokens, head_dim)
        sin_2d = sin.contiguous().view(n_tokens, head_dim)

        q_out = torch.empty((bsz, n_q_heads, seq_len, head_dim), device=qkv.device, dtype=qkv.dtype)
        k_out = torch.empty((bsz, n_kv_heads, seq_len, head_dim), device=qkv.device, dtype=qkv.dtype)
        v_out = torch.empty((bsz, n_kv_heads, seq_len, head_dim), device=qkv.device, dtype=qkv.dtype)
        q_rstd = torch.empty((n_tokens, n_q_heads), device=qkv.device, dtype=torch.float32)
        k_rstd = torch.empty((n_tokens, n_kv_heads), device=qkv.device, dtype=torch.float32)

        n_tiles = triton.cdiv(n_tokens, _BLOCK_T)
        _fused_qk_norm_rope_fwd_kernel[(n_tiles, n_q_heads + 2 * n_kv_heads)](
            qkv_2d,
            qkv_2d.stride(0),
            q_weight.contiguous(),
            k_weight.contiguous(),
            cos_2d,
            cos_2d.stride(0),
            sin_2d,
            sin_2d.stride(0),
            q_out,
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out,
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            v_out,
            v_out.stride(0),
            v_out.stride(1),
            v_out.stride(2),
            q_rstd,
            q_rstd.stride(0),
            k_rstd,
            k_rstd.stride(0),
            n_tokens,
            seq_len,
            n_q_heads,
            n_kv_heads,
            eps,
            HALF_DIM=head_dim // 2,
            BLOCK_T=_BLOCK_T,
            num_warps=_FWD_WARPS,
        )
        ctx.save_for_backward(qkv_c, q_weight, k_weight, q_rstd, k_rstd, cos_2d, sin_2d)
        ctx.n_q_heads = n_q_heads
        ctx.n_kv_heads = n_kv_heads
        ctx.head_dim = head_dim
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        qkv_c, q_weight, k_weight, q_rstd, k_rstd, cos_2d, sin_2d = ctx.saved_tensors
        bsz, seq_len, _ = qkv_c.shape
        n_tokens = bsz * seq_len
        head_dim = ctx.head_dim
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        qkv_2d = qkv_c.view(n_tokens, -1)
        dqkv = torch.empty_like(qkv_2d)

        n_tiles = triton.cdiv(n_tokens, _BLOCK_T)
        p_tok_programs = max(1, min(n_tiles, _BWD_TOK_PROGRAMS if qkv_c.is_cuda else 2))
        dq_w_partial = torch.empty(
            (p_tok_programs * ctx.n_q_heads, head_dim), device=qkv_c.device, dtype=torch.float32
        )
        dk_w_partial = torch.empty(
            (p_tok_programs * ctx.n_kv_heads, head_dim), device=qkv_c.device, dtype=torch.float32
        )

        _fused_qk_norm_rope_bwd_kernel[(p_tok_programs, ctx.n_q_heads + 2 * ctx.n_kv_heads)](
            dq_c,
            dq_c.stride(0),
            dq_c.stride(1),
            dq_c.stride(2),
            dk_c,
            dk_c.stride(0),
            dk_c.stride(1),
            dk_c.stride(2),
            dv_c,
            dv_c.stride(0),
            dv_c.stride(1),
            dv_c.stride(2),
            qkv_2d,
            qkv_2d.stride(0),
            q_weight.contiguous(),
            k_weight.contiguous(),
            q_rstd,
            q_rstd.stride(0),
            k_rstd,
            k_rstd.stride(0),
            cos_2d,
            cos_2d.stride(0),
            sin_2d,
            sin_2d.stride(0),
            dqkv,
            dqkv.stride(0),
            dq_w_partial,
            dk_w_partial,
            n_tokens,
            seq_len,
            ctx.n_q_heads,
            ctx.n_kv_heads,
            n_tiles,
            p_tok_programs,
            HALF_DIM=head_dim // 2,
            BLOCK_T=_BLOCK_T,
            num_warps=_BWD_WARPS,
        )
        dq_w = dq_w_partial.sum(dim=0).to(q_weight.dtype)
        dk_w = dk_w_partial.sum(dim=0).to(k_weight.dtype)
        return dqkv.view_as(qkv_c), dq_w, dk_w, None, None, None, None, None, None


def _norm_eps(norm: torch.nn.Module) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    return float(eps if eps is not None else getattr(norm, "eps", 1e-6))


def can_fuse_qk_norm_rope(
    qkv: torch.Tensor,
    q_norm: torch.nn.Module,
    k_norm: torch.nn.Module,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qkv_sizes: tuple[int, int, int],
    head_dim: int,
) -> bool:
    if not qwen3_fused_qk_norm_rope_enabled():
        return False
    if head_dim < 4 or (head_dim & (head_dim - 1)) != 0:
        return False
    q_size, k_size, v_size = qkv_sizes
    if k_size != v_size or q_size % head_dim != 0 or k_size % head_dim != 0:
        return False
    if not (hasattr(q_norm, "weight") and hasattr(k_norm, "weight")):
        return False
    if q_norm.weight.dtype != qkv.dtype or k_norm.weight.dtype != qkv.dtype:
        return False
    if getattr(q_norm, "offset", 0.0) != 0.0 or getattr(k_norm, "offset", 0.0) != 0.0:
        return False
    if cos.shape[-1] != head_dim or sin.shape[-1] != head_dim:
        return False
    if _norm_eps(q_norm) != _norm_eps(k_norm):
        return False
    return qkv.dim() == 3 and cos.shape[:2] == qkv.shape[:2] and sin.shape[:2] == qkv.shape[:2]


def fused_qkv_qk_norm_rope(
    qkv: torch.Tensor,
    q_norm: torch.nn.Module,
    k_norm: torch.nn.Module,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qkv_sizes: tuple[int, int, int],
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run fused QKV-split + QK-RMSNorm + transpose + RoPE, or return ``None`` if preconditions do not match."""
    if not can_fuse_qk_norm_rope(qkv, q_norm, k_norm, cos, sin, qkv_sizes, head_dim):
        return None
    q_size, k_size, _ = qkv_sizes
    return _FusedQKNormRoPE.apply(
        qkv,
        q_norm.weight,
        k_norm.weight,
        cos,
        sin,
        q_size // head_dim,
        k_size // head_dim,
        head_dim,
        _norm_eps(q_norm),
    )
