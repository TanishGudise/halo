"""Fused Triton kernels and overlap helpers for Mistral-4 (Mistral-Small-4-119B MLA + Group-Limited Softmax MoE).

Provides:
1. ``fused_mistral4_router``: single-launch pure-FP32 Triton softmax + optional selection bias + group-limited top-k
   (``n_group >= 1``) + unbiased renormalization + scaling (forward + exact-Jacobian zero-atomic backward).
2. ``fused_mistral4_mla_q_rope_scale``: single-launch fused Q transpose + YaRN RoPE (standard or interleaved) +
   llama-4 logarithmic position scale (forward + backward), eliminating transpose/split/cat/scale HBM traffic.
3. ``fused_mistral4_mla_k_rope_expand``: single-launch fused shared-key YaRN RoPE + KV expand/split/concat into
   ``[B, H, S, D_nope + D_rope]`` and ``[B, H, S, D_v]`` (forward + zero-atomic FP32-reduced backward).
4. ``run_shared_overlap_bidirectional``: FSDP2-safe bidirectional shared-expert x DeepEP stream overlap.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from halo.env import env_flag

MISTRAL4_FUSED_OPS_ENV = "HALO_MISTRAL4_FUSED_OPS"
EP_SHARED_OVERLAP_BWD_ENV = "HALO_EP_SHARED_OVERLAP_BWD"


def mistral4_fused_ops_enabled() -> bool:
    """Whether Mistral-4 uses fused Triton router and MLA RoPE+scale+expand kernels on CUDA."""
    return env_flag(MISTRAL4_FUSED_OPS_ENV, True)


def ep_shared_overlap_bwd_enabled() -> bool:
    """Whether shared-expert overlap runs concurrently with DeepEP in backward as well as forward."""
    return env_flag(EP_SHARED_OVERLAP_BWD_ENV, True)


# ---------------------------------------------------------------------------
# 1. Single-launch group-limited softmax router (E <= 256, n_group <= 16)
# ---------------------------------------------------------------------------


@triton.jit
def _mistral4_router_fwd_kernel(
    logits_ptr,
    bias_ptr,
    indices_ptr,
    weights_ptr,
    n_tokens,
    n_experts,
    scale,
    N_GROUP: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    EXPERTS_PER_GROUP: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    """One program per token: pure-FP32 softmax -> optional bias -> group-limited top-2 sum -> top-k."""
    pid = tl.program_id(0)
    if pid >= n_tokens:
        return

    offs_e = tl.arange(0, BLOCK_E)
    valid_e = offs_e < n_experts

    logits = tl.load(logits_ptr + pid * n_experts + offs_e, mask=valid_e, other=-float("inf")).to(tl.float32)
    max_logit = tl.max(logits, axis=0)
    exp_l = tl.where(valid_e, tl.exp(logits - max_logit), 0.0)
    scores = exp_l / tl.sum(exp_l, axis=0)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_e, mask=valid_e, other=0.0).to(tl.float32)
        sel = tl.where(valid_e, scores + bias, -float("inf"))
    else:
        sel = tl.where(valid_e, scores, -float("inf"))

    if N_GROUP > 1:
        group_ids = offs_e // EXPERTS_PER_GROUP
        offs_g = tl.arange(0, BLOCK_G)
        group_scores = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
        for g in tl.static_range(N_GROUP):
            vals_g = tl.where(valid_e & (group_ids == g), sel, -float("inf"))
            best1 = tl.max(vals_g, axis=0)
            idx1 = tl.argmax(vals_g, axis=0)
            vals_g2 = tl.where(offs_e == idx1, -float("inf"), vals_g)
            best2 = tl.max(vals_g2, axis=0)
            group_scores = tl.where(offs_g == g, best1 + best2, group_scores)

        keep_mask = tl.zeros([BLOCK_E], dtype=tl.int1)
        for _ in tl.static_range(TOPK_GROUP):
            win_g = tl.argmax(group_scores, axis=0)
            keep_mask = keep_mask | (group_ids == win_g)
            group_scores = tl.where(offs_g == win_g, -float("inf"), group_scores)
        sel = tl.where(keep_mask, sel, -float("inf"))

    offs_k = tl.arange(0, BLOCK_K)
    idx_vec = tl.zeros([BLOCK_K], dtype=tl.int64)
    w_vec = tl.zeros([BLOCK_K], dtype=tl.float32)
    w_sum = 0.0
    for k in tl.static_range(TOP_K):
        idx = tl.argmax(sel, axis=0)
        sel = tl.where(offs_e == idx, -float("inf"), sel)
        w = tl.sum(tl.where(offs_e == idx, scores, 0.0), axis=0)
        idx_vec = tl.where(offs_k == k, idx.to(tl.int64), idx_vec)
        w_vec = tl.where(offs_k == k, w, w_vec)
        w_sum += w

    w_vec = (w_vec / (w_sum + 1e-20)) * scale if NORM_TOPK_PROB else w_vec * scale

    valid_k = offs_k < TOP_K
    tl.store(indices_ptr + pid * TOP_K + offs_k, idx_vec, mask=valid_k)
    tl.store(weights_ptr + pid * TOP_K + offs_k, w_vec, mask=valid_k)


@triton.jit
def _mistral4_router_bwd_kernel(
    logits_ptr,
    indices_ptr,
    weights_ptr,
    grad_weights_ptr,
    dlogits_ptr,
    n_tokens,
    n_experts,
    scale,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    """Exact pure-FP32 backward of softmax -> top-k gather -> optional norm -> scale."""
    pid = tl.program_id(0)
    if pid >= n_tokens:
        return

    offs_e = tl.arange(0, BLOCK_E)
    valid_e = offs_e < n_experts

    logits = tl.load(logits_ptr + pid * n_experts + offs_e, mask=valid_e, other=-float("inf")).to(tl.float32)
    max_logit = tl.max(logits, axis=0)
    exp_l = tl.where(valid_e, tl.exp(logits - max_logit), 0.0)
    scores = exp_l / tl.sum(exp_l, axis=0)

    s_sum = 0.0
    dot_dw_w = 0.0
    if NORM_TOPK_PROB:
        for k in tl.static_range(TOP_K):
            idx_k = tl.load(indices_ptr + pid * TOP_K + k)
            w_k = tl.load(weights_ptr + pid * TOP_K + k).to(tl.float32)
            dw_k = tl.load(grad_weights_ptr + pid * TOP_K + k).to(tl.float32)
            s_k = tl.sum(tl.where(offs_e == idx_k, scores, 0.0), axis=0)
            s_sum += s_k
            dot_dw_w += dw_k * w_k
    denom = s_sum + 1e-20

    g_vec = tl.zeros([BLOCK_E], dtype=tl.float32)
    dot_s_g = 0.0
    for k in tl.static_range(TOP_K):
        idx_k = tl.load(indices_ptr + pid * TOP_K + k)
        dw_k = tl.load(grad_weights_ptr + pid * TOP_K + k).to(tl.float32)
        s_k = tl.sum(tl.where(offs_e == idx_k, scores, 0.0), axis=0)
        g_k = (scale * dw_k - dot_dw_w) / denom if NORM_TOPK_PROB else scale * dw_k
        g_vec = tl.where(offs_e == idx_k, g_vec + g_k, g_vec)
        dot_s_g += s_k * g_k

    dlogits = scores * (g_vec - dot_s_g)
    tl.store(dlogits_ptr + pid * n_experts + offs_e, dlogits, mask=valid_e)


class _FusedMistral4Router(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        selection_bias: torch.Tensor | None,
        n_group: int,
        topk_group: int,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
    ):
        logits_c = router_logits.contiguous()
        n_tokens, n_experts = logits_c.shape
        device = logits_c.device
        indices = torch.empty((n_tokens, top_k), device=device, dtype=torch.int64)
        weights = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        block_e = triton.next_power_of_2(max(n_experts, 16))
        block_g = triton.next_power_of_2(max(n_group, 2))
        block_k = triton.next_power_of_2(max(top_k, 2))
        has_bias = selection_bias is not None
        bias_c = selection_bias.contiguous() if has_bias else logits_c
        if n_tokens > 0:
            _mistral4_router_fwd_kernel[(n_tokens,)](
                logits_c,
                bias_c,
                indices,
                weights,
                n_tokens,
                n_experts,
                float(routed_scaling_factor),
                N_GROUP=n_group,
                TOPK_GROUP=topk_group,
                EXPERTS_PER_GROUP=n_experts // n_group,
                TOP_K=top_k,
                BLOCK_E=block_e,
                BLOCK_G=block_g,
                BLOCK_K=block_k,
                HAS_BIAS=has_bias,
                NORM_TOPK_PROB=norm_topk_prob,
                num_warps=4,
            )
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.save_for_backward(logits_c, indices, weights)
        ctx.mark_non_differentiable(indices)
        return indices, weights

    @staticmethod
    def backward(ctx, _grad_indices, grad_weights: torch.Tensor):
        logits_c, indices, weights = ctx.saved_tensors
        n_tokens, n_experts = logits_c.shape
        dlogits = torch.empty_like(logits_c, dtype=torch.float32)
        if n_tokens > 0:
            block_e = triton.next_power_of_2(max(n_experts, 16))
            _mistral4_router_bwd_kernel[(n_tokens,)](
                logits_c,
                indices,
                weights,
                grad_weights.contiguous(),
                dlogits,
                n_tokens,
                n_experts,
                ctx.routed_scaling_factor,
                TOP_K=ctx.top_k,
                BLOCK_E=block_e,
                NORM_TOPK_PROB=ctx.norm_topk_prob,
                num_warps=4,
            )
        return dlogits.to(logits_c.dtype), None, None, None, None, None, None


def supports_fused_mistral4_router(
    router_logits: torch.Tensor,
    n_group: int,
    topk_group: int,
    top_k: int,
    routing_replay: bool,
) -> bool:
    """Eligible when ``E <= 256``, ``1 <= n_group <= 16``, ``E % n_group == 0``, ``1 <= top_k <= 16``, no replay."""
    if not mistral4_fused_ops_enabled() or router_logits.ndim != 2 or routing_replay:
        return False
    n_experts = router_logits.shape[1]
    if not (1 <= n_experts <= 256 and 1 <= top_k <= 16 and 1 <= n_group <= 16):
        return False
    if n_experts % n_group != 0:
        return False
    return not (n_group > 1 and (n_experts // n_group < 2 or not (1 <= topk_group <= n_group)))


def fused_mistral4_router(
    router_logits: torch.Tensor,
    selection_bias: torch.Tensor | None,
    *,
    n_group: int,
    topk_group: int,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch softmax + optional bias + group-limited top-k + unbiased renormalization + scaling."""
    return _FusedMistral4Router.apply(
        router_logits,
        selection_bias,
        int(n_group),
        int(topk_group),
        int(top_k),
        bool(norm_topk_prob),
        float(routed_scaling_factor),
    )


# ---------------------------------------------------------------------------
# 2. Fused MLA YaRN RoPE + Llama-4 log scale (Q) and shared-key RoPE + KV expand
# ---------------------------------------------------------------------------


@triton.jit
def _mistral4_mla_q_rope_scale_fwd_kernel(
    q_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_ptr,
    stride_q_b,
    stride_q_s,
    stride_q_h,
    stride_c_b,
    stride_c_s,
    stride_p_b,
    stride_p_s,
    stride_o_b,
    stride_o_h,
    stride_o_s,
    seq_len,
    n_heads,
    beta,
    orig_max_pos,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    HAS_LLAMA4_SCALE: tl.constexpr,
):
    """Fuses ``q[B,S,H,D_nope+D_rope]`` -> transpose ``[B,H,S,D]`` + RoPE on trailing ``D_rope`` + llama-4 scale."""
    pid_bs = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = pid_bs // seq_len
    pid_s = pid_bs - pid_b * seq_len

    q_base = pid_b * stride_q_b + pid_s * stride_q_s + pid_h * stride_q_h
    o_base = pid_b * stride_o_b + pid_h * stride_o_h + pid_s * stride_o_s
    c_base = pid_b * stride_c_b + pid_s * stride_c_s

    scale_f = 1.0
    if HAS_LLAMA4_SCALE:
        pos = tl.load(pos_ptr + pid_b * stride_p_b + pid_s * stride_p_s).to(tl.float32)
        scale_f = 1.0 + beta * tl.log(1.0 + tl.floor(pos / orig_max_pos))

    # 1. Nope slice: load -> multiply by llama-4 scale (cast to q dtype to match PyTorch's .to(q.dtype)) -> store
    offs_n = tl.arange(0, BLOCK_NOPE)
    mask_n = offs_n < D_NOPE
    q_nope = tl.load(q_ptr + q_base + offs_n, mask=mask_n, other=0.0)
    if HAS_LLAMA4_SCALE:
        scale_q = scale_f.to(q_nope.dtype)
        out_nope = q_nope * scale_q
    else:
        out_nope = q_nope
    tl.store(out_ptr + o_base + offs_n, out_nope, mask=mask_n)

    # 2. RoPE slice: rotate + scale -> store split halves at [D_NOPE .. D_NOPE + D_ROPE)
    half = D_ROPE // 2
    offs_r = tl.arange(0, BLOCK_HALF)
    mask_r = offs_r < half

    if ROPE_INTERLEAVE:
        q1 = tl.load(q_ptr + q_base + D_NOPE + offs_r * 2, mask=mask_r, other=0.0)
        q2 = tl.load(q_ptr + q_base + D_NOPE + offs_r * 2 + 1, mask=mask_r, other=0.0)
        c1 = tl.load(cos_ptr + c_base + offs_r, mask=mask_r, other=1.0).to(q1.dtype)
        s1 = tl.load(sin_ptr + c_base + offs_r, mask=mask_r, other=0.0).to(q1.dtype)
        r1 = q1 * c1 - q2 * s1
        r2 = q2 * c1 + q1 * s1
    else:
        q1 = tl.load(q_ptr + q_base + D_NOPE + offs_r, mask=mask_r, other=0.0)
        q2 = tl.load(q_ptr + q_base + D_NOPE + half + offs_r, mask=mask_r, other=0.0)
        c1 = tl.load(cos_ptr + c_base + offs_r, mask=mask_r, other=1.0).to(q1.dtype)
        s1 = tl.load(sin_ptr + c_base + offs_r, mask=mask_r, other=0.0).to(q1.dtype)
        c2 = tl.load(cos_ptr + c_base + half + offs_r, mask=mask_r, other=1.0).to(q1.dtype)
        s2 = tl.load(sin_ptr + c_base + half + offs_r, mask=mask_r, other=0.0).to(q1.dtype)
        r1 = q1 * c1 - q2 * s1
        r2 = q2 * c2 + q1 * s2

    if HAS_LLAMA4_SCALE:
        scale_r = scale_f.to(r1.dtype)
        r1 = r1 * scale_r
        r2 = r2 * scale_r

    tl.store(out_ptr + o_base + D_NOPE + offs_r, r1, mask=mask_r)
    tl.store(out_ptr + o_base + D_NOPE + half + offs_r, r2, mask=mask_r)


@triton.jit
def _mistral4_mla_q_rope_scale_bwd_kernel(
    do_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_ptr,
    stride_o_b,
    stride_o_h,
    stride_o_s,
    stride_c_b,
    stride_c_s,
    stride_p_b,
    stride_p_s,
    stride_q_b,
    stride_q_s,
    stride_q_h,
    seq_len,
    n_heads,
    beta,
    orig_max_pos,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    HAS_LLAMA4_SCALE: tl.constexpr,
):
    """Exact backward of ``_mistral4_mla_q_rope_scale_fwd_kernel`` directly into ``[B, S, H, D_nope + D_rope]``."""
    pid_bs = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = pid_bs // seq_len
    pid_s = pid_bs - pid_b * seq_len

    o_base = pid_b * stride_o_b + pid_h * stride_o_h + pid_s * stride_o_s
    q_base = pid_b * stride_q_b + pid_s * stride_q_s + pid_h * stride_q_h
    c_base = pid_b * stride_c_b + pid_s * stride_c_s

    scale_f = 1.0
    if HAS_LLAMA4_SCALE:
        pos = tl.load(pos_ptr + pid_b * stride_p_b + pid_s * stride_p_s).to(tl.float32)
        scale_f = 1.0 + beta * tl.log(1.0 + tl.floor(pos / orig_max_pos))

    offs_n = tl.arange(0, BLOCK_NOPE)
    mask_n = offs_n < D_NOPE
    do_nope = tl.load(do_ptr + o_base + offs_n, mask=mask_n, other=0.0)
    if HAS_LLAMA4_SCALE:
        scale_q = scale_f.to(do_nope.dtype)
        dq_nope = do_nope * scale_q
    else:
        dq_nope = do_nope
    tl.store(dq_ptr + q_base + offs_n, dq_nope, mask=mask_n)

    half = D_ROPE // 2
    offs_r = tl.arange(0, BLOCK_HALF)
    mask_r = offs_r < half

    dr1 = tl.load(do_ptr + o_base + D_NOPE + offs_r, mask=mask_r, other=0.0)
    dr2 = tl.load(do_ptr + o_base + D_NOPE + half + offs_r, mask=mask_r, other=0.0)
    if HAS_LLAMA4_SCALE:
        scale_r = scale_f.to(dr1.dtype)
        dr1 = dr1 * scale_r
        dr2 = dr2 * scale_r

    if ROPE_INTERLEAVE:
        c1 = tl.load(cos_ptr + c_base + offs_r, mask=mask_r, other=1.0).to(dr1.dtype)
        s1 = tl.load(sin_ptr + c_base + offs_r, mask=mask_r, other=0.0).to(dr1.dtype)
        dq1 = dr1 * c1 + dr2 * s1
        dq2 = -dr1 * s1 + dr2 * c1
        tl.store(dq_ptr + q_base + D_NOPE + offs_r * 2, dq1, mask=mask_r)
        tl.store(dq_ptr + q_base + D_NOPE + offs_r * 2 + 1, dq2, mask=mask_r)
    else:
        c1 = tl.load(cos_ptr + c_base + offs_r, mask=mask_r, other=1.0).to(dr1.dtype)
        s1 = tl.load(sin_ptr + c_base + offs_r, mask=mask_r, other=0.0).to(dr1.dtype)
        c2 = tl.load(cos_ptr + c_base + half + offs_r, mask=mask_r, other=1.0).to(dr1.dtype)
        s2 = tl.load(sin_ptr + c_base + half + offs_r, mask=mask_r, other=0.0).to(dr1.dtype)
        dq1 = dr1 * c1 + dr2 * s2
        dq2 = -dr1 * s1 + dr2 * c2
        tl.store(dq_ptr + q_base + D_NOPE + offs_r, dq1, mask=mask_r)
        tl.store(dq_ptr + q_base + D_NOPE + half + offs_r, dq2, mask=mask_r)


@triton.jit
def _mistral4_mla_k_rope_expand_fwd_kernel(
    kv_b_ptr,
    k_rot_ptr,
    cos_ptr,
    sin_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_kv_b,
    stride_kv_s,
    stride_kv_h,
    stride_kr_b,
    stride_kr_s,
    stride_c_b,
    stride_c_s,
    stride_ko_b,
    stride_ko_h,
    stride_ko_s,
    stride_vo_b,
    stride_vo_h,
    stride_vo_s,
    seq_len,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
):
    """Fuses ``kv_b[B,S,H,D_nope+D_v]`` split + shared ``k_rot[B,S,D_rope]`` RoPE + broadcast concat."""
    pid_bs = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = pid_bs // seq_len
    pid_s = pid_bs - pid_b * seq_len

    kv_base = pid_b * stride_kv_b + pid_s * stride_kv_s + pid_h * stride_kv_h
    kr_base = pid_b * stride_kr_b + pid_s * stride_kr_s
    c_base = pid_b * stride_c_b + pid_s * stride_c_s
    ko_base = pid_b * stride_ko_b + pid_h * stride_ko_h + pid_s * stride_ko_s
    vo_base = pid_b * stride_vo_b + pid_h * stride_vo_h + pid_s * stride_vo_s

    # 1. k_nope -> key_states[..., :D_NOPE]
    offs_n = tl.arange(0, BLOCK_NOPE)
    mask_n = offs_n < D_NOPE
    k_nope = tl.load(kv_b_ptr + kv_base + offs_n, mask=mask_n, other=0.0)
    tl.store(k_out_ptr + ko_base + offs_n, k_nope, mask=mask_n)

    # 2. v -> value_states[..., :D_V]
    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < D_V
    val = tl.load(kv_b_ptr + kv_base + D_NOPE + offs_v, mask=mask_v, other=0.0)
    tl.store(v_out_ptr + vo_base + offs_v, val, mask=mask_v)

    # 3. shared k_rot + RoPE -> key_states[..., D_NOPE:]
    half = D_ROPE // 2
    offs_r = tl.arange(0, BLOCK_HALF)
    mask_r = offs_r < half

    if ROPE_INTERLEAVE:
        k1 = tl.load(k_rot_ptr + kr_base + offs_r * 2, mask=mask_r, other=0.0)
        k2 = tl.load(k_rot_ptr + kr_base + offs_r * 2 + 1, mask=mask_r, other=0.0)
        c1 = tl.load(cos_ptr + c_base + offs_r, mask=mask_r, other=1.0).to(k1.dtype)
        s1 = tl.load(sin_ptr + c_base + offs_r, mask=mask_r, other=0.0).to(k1.dtype)
        rk1 = k1 * c1 - k2 * s1
        rk2 = k2 * c1 + k1 * s1
    else:
        k1 = tl.load(k_rot_ptr + kr_base + offs_r, mask=mask_r, other=0.0)
        k2 = tl.load(k_rot_ptr + kr_base + half + offs_r, mask=mask_r, other=0.0)
        c1 = tl.load(cos_ptr + c_base + offs_r, mask=mask_r, other=1.0).to(k1.dtype)
        s1 = tl.load(sin_ptr + c_base + offs_r, mask=mask_r, other=0.0).to(k1.dtype)
        c2 = tl.load(cos_ptr + c_base + half + offs_r, mask=mask_r, other=1.0).to(k1.dtype)
        s2 = tl.load(sin_ptr + c_base + half + offs_r, mask=mask_r, other=0.0).to(k1.dtype)
        rk1 = k1 * c1 - k2 * s1
        rk2 = k2 * c2 + k1 * s2

    tl.store(k_out_ptr + ko_base + D_NOPE + offs_r, rk1, mask=mask_r)
    tl.store(k_out_ptr + ko_base + D_NOPE + half + offs_r, rk2, mask=mask_r)


@triton.jit
def _mistral4_mla_kv_b_bwd_kernel(
    dk_ptr,
    dv_ptr,
    dkv_b_ptr,
    stride_ko_b,
    stride_ko_h,
    stride_ko_s,
    stride_vo_b,
    stride_vo_h,
    stride_vo_s,
    stride_kv_b,
    stride_kv_s,
    stride_kv_h,
    seq_len,
    D_NOPE: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Packs ``dk_nope`` and ``dv`` from ``[B, H, S, *]`` back into ``dkv_b[B, S, H, D_nope + D_v]``."""
    pid_bs = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = pid_bs // seq_len
    pid_s = pid_bs - pid_b * seq_len

    ko_base = pid_b * stride_ko_b + pid_h * stride_ko_h + pid_s * stride_ko_s
    vo_base = pid_b * stride_vo_b + pid_h * stride_vo_h + pid_s * stride_vo_s
    kv_base = pid_b * stride_kv_b + pid_s * stride_kv_s + pid_h * stride_kv_h

    offs_n = tl.arange(0, BLOCK_NOPE)
    mask_n = offs_n < D_NOPE
    dk_nope = tl.load(dk_ptr + ko_base + offs_n, mask=mask_n, other=0.0)
    tl.store(dkv_b_ptr + kv_base + offs_n, dk_nope, mask=mask_n)

    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < D_V
    dv = tl.load(dv_ptr + vo_base + offs_v, mask=mask_v, other=0.0)
    tl.store(dkv_b_ptr + kv_base + D_NOPE + offs_v, dv, mask=mask_v)


@triton.jit
def _mistral4_mla_k_rot_bwd_kernel(
    dk_ptr,
    cos_ptr,
    sin_ptr,
    dk_rot_ptr,
    stride_ko_b,
    stride_ko_h,
    stride_ko_s,
    stride_c_b,
    stride_c_s,
    stride_kr_b,
    stride_kr_s,
    seq_len,
    n_heads,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
):
    """Zero-atomic FP32 head reduction of ``dkey[..., D_NOPE:]`` + inverse RoPE -> ``dk_rot[B, S, D_ROPE]``."""
    pid_bs = tl.program_id(0)
    pid_b = pid_bs // seq_len
    pid_s = pid_bs - pid_b * seq_len

    half = D_ROPE // 2
    offs_r = tl.arange(0, BLOCK_HALF)
    mask_r = offs_r < half

    acc1 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    k_bs_base = pid_b * stride_ko_b + pid_s * stride_ko_s
    for h in range(n_heads):
        h_base = k_bs_base + h * stride_ko_h
        acc1 += tl.load(dk_ptr + h_base + D_NOPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        acc2 += tl.load(dk_ptr + h_base + D_NOPE + half + offs_r, mask=mask_r, other=0.0).to(tl.float32)

    c_base = pid_b * stride_c_b + pid_s * stride_c_s
    kr_base = pid_b * stride_kr_b + pid_s * stride_kr_s

    if ROPE_INTERLEAVE:
        c1 = tl.load(cos_ptr + c_base + offs_r, mask=mask_r, other=1.0).to(tl.float32)
        s1 = tl.load(sin_ptr + c_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        dk1 = acc1 * c1 + acc2 * s1
        dk2 = -acc1 * s1 + acc2 * c1
        tl.store(dk_rot_ptr + kr_base + offs_r * 2, dk1, mask=mask_r)
        tl.store(dk_rot_ptr + kr_base + offs_r * 2 + 1, dk2, mask=mask_r)
    else:
        c1 = tl.load(cos_ptr + c_base + offs_r, mask=mask_r, other=1.0).to(tl.float32)
        s1 = tl.load(sin_ptr + c_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + c_base + half + offs_r, mask=mask_r, other=1.0).to(tl.float32)
        s2 = tl.load(sin_ptr + c_base + half + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        dk1 = acc1 * c1 + acc2 * s2
        dk2 = -acc1 * s1 + acc2 * c2
        tl.store(dk_rot_ptr + kr_base + offs_r, dk1, mask=mask_r)
        tl.store(dk_rot_ptr + kr_base + half + offs_r, dk2, mask=mask_r)


def _heads_view(batch: int, seq_len: int, n_heads: int, head_dim: int, like: torch.Tensor) -> torch.Tensor:
    """An empty ``[B, H, S, D]`` output. Where ``D`` is a multiple of 16 it is a view of ``[B, S, H, D]`` storage, the
    layout the flash attention wrapper transposes it back to, so its ``.contiguous()`` copies nothing. Every stride
    the kernels take stays a multiple of 16 either way, so they compile and compute as for a contiguous output."""
    if head_dim % 16:
        return torch.empty((batch, n_heads, seq_len, head_dim), device=like.device, dtype=like.dtype)
    return torch.empty((batch, seq_len, n_heads, head_dim), device=like.device, dtype=like.dtype).transpose(1, 2)


def _strided_as_contiguous(t: torch.Tensor, ndim_strides: int) -> torch.Tensor:
    """``t`` itself where a kernel reading it by its leading strides compiles as for ``t.contiguous()``: unit last
    stride, 16-aligned start and leading strides that are multiples of 16 (the contiguous copy's own, since every
    caller's last dimension is a multiple of 16). Anything else is copied, as before."""
    if (
        t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(t.stride(i) % 16 == 0 for i in range(ndim_strides))
        and t.shape[-1] % 16 == 0
    ):
        return t
    return t.contiguous()


class _FusedMistral4MLAQRoPEScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        rope_interleave: bool,
        llama4_beta: float | None,
        orig_max_pos: int | None,
    ) -> torch.Tensor:
        q_c = q_states.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        batch, seq_len, n_heads, qk_dim = q_c.shape
        out = _heads_view(batch, seq_len, n_heads, qk_dim, q_c)

        has_scale = llama4_beta is not None and orig_max_pos is not None and float(llama4_beta) != 0.0
        if has_scale:
            assert position_ids is not None
            pos_c = position_ids.contiguous()
            if pos_c.shape[0] == 1 and batch > 1:
                pos_c = pos_c.expand(batch, seq_len).contiguous()
        else:
            pos_c = q_c  # unused sentinel

        if batch * seq_len * n_heads > 0:
            _mistral4_mla_q_rope_scale_fwd_kernel[(batch * seq_len, n_heads)](
                q_c,
                cos_c,
                sin_c,
                pos_c,
                out,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                cos_c.stride(0) if cos_c.shape[0] > 1 else 0,
                cos_c.stride(1),
                pos_c.stride(0) if has_scale else 0,
                pos_c.stride(1) if has_scale else 0,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                seq_len,
                n_heads,
                float(llama4_beta) if has_scale else 0.0,
                float(orig_max_pos) if has_scale else 1.0,
                D_NOPE=qk_nope_head_dim,
                D_ROPE=qk_rope_head_dim,
                BLOCK_NOPE=triton.next_power_of_2(max(qk_nope_head_dim, 16)),
                BLOCK_HALF=triton.next_power_of_2(max(qk_rope_head_dim // 2, 8)),
                ROPE_INTERLEAVE=rope_interleave,
                HAS_LLAMA4_SCALE=has_scale,
                num_warps=4,
            )

        ctx.qk_nope_head_dim = qk_nope_head_dim
        ctx.qk_rope_head_dim = qk_rope_head_dim
        ctx.rope_interleave = rope_interleave
        ctx.has_scale = has_scale
        ctx.llama4_beta = float(llama4_beta) if has_scale else 0.0
        ctx.orig_max_pos = float(orig_max_pos) if has_scale else 1.0
        ctx.q_shape = q_c.shape
        ctx.save_for_backward(cos_c, sin_c, pos_c if has_scale else None)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos_c, sin_c, pos_c = ctx.saved_tensors
        do_c = _strided_as_contiguous(grad_out, 3)
        batch, seq_len, n_heads, qk_dim = ctx.q_shape
        dq = torch.empty((batch, seq_len, n_heads, qk_dim), device=do_c.device, dtype=do_c.dtype)
        has_scale = ctx.has_scale
        pos_arg = pos_c if has_scale else do_c
        if batch * seq_len * n_heads > 0:
            _mistral4_mla_q_rope_scale_bwd_kernel[(batch * seq_len, n_heads)](
                do_c,
                cos_c,
                sin_c,
                pos_arg,
                dq,
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                cos_c.stride(0) if cos_c.shape[0] > 1 else 0,
                cos_c.stride(1),
                pos_arg.stride(0) if has_scale else 0,
                pos_arg.stride(1) if has_scale else 0,
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                seq_len,
                n_heads,
                ctx.llama4_beta,
                ctx.orig_max_pos,
                D_NOPE=ctx.qk_nope_head_dim,
                D_ROPE=ctx.qk_rope_head_dim,
                BLOCK_NOPE=triton.next_power_of_2(max(ctx.qk_nope_head_dim, 16)),
                BLOCK_HALF=triton.next_power_of_2(max(ctx.qk_rope_head_dim // 2, 8)),
                ROPE_INTERLEAVE=ctx.rope_interleave,
                HAS_LLAMA4_SCALE=has_scale,
                num_warps=4,
            )
        return dq, None, None, None, None, None, None, None, None


class _FusedMistral4MLAKRoPEExpand(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        kv_b: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rope_interleave: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_c = kv_b.contiguous()
        kr_c = _strided_as_contiguous(k_rot, 2)
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        batch, seq_len, n_heads, _ = kv_c.shape
        k_out = _heads_view(batch, seq_len, n_heads, qk_nope_head_dim + qk_rope_head_dim, kv_c)
        v_out = _heads_view(batch, seq_len, n_heads, v_head_dim, kv_c)

        if batch * seq_len * n_heads > 0:
            _mistral4_mla_k_rope_expand_fwd_kernel[(batch * seq_len, n_heads)](
                kv_c,
                kr_c,
                cos_c,
                sin_c,
                k_out,
                v_out,
                kv_c.stride(0),
                kv_c.stride(1),
                kv_c.stride(2),
                kr_c.stride(0),
                kr_c.stride(1),
                cos_c.stride(0) if cos_c.shape[0] > 1 else 0,
                cos_c.stride(1),
                k_out.stride(0),
                k_out.stride(1),
                k_out.stride(2),
                v_out.stride(0),
                v_out.stride(1),
                v_out.stride(2),
                seq_len,
                D_NOPE=qk_nope_head_dim,
                D_ROPE=qk_rope_head_dim,
                D_V=v_head_dim,
                BLOCK_NOPE=triton.next_power_of_2(max(qk_nope_head_dim, 16)),
                BLOCK_HALF=triton.next_power_of_2(max(qk_rope_head_dim // 2, 8)),
                BLOCK_V=triton.next_power_of_2(max(v_head_dim, 16)),
                ROPE_INTERLEAVE=rope_interleave,
                num_warps=4,
            )

        ctx.qk_nope_head_dim = qk_nope_head_dim
        ctx.qk_rope_head_dim = qk_rope_head_dim
        ctx.v_head_dim = v_head_dim
        ctx.rope_interleave = rope_interleave
        ctx.kv_shape = kv_c.shape
        ctx.kr_dtype = kr_c.dtype
        ctx.save_for_backward(cos_c, sin_c)
        return k_out, v_out

    @staticmethod
    def backward(ctx, grad_k: torch.Tensor, grad_v: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        dk_c = _strided_as_contiguous(grad_k, 3)
        dv_c = _strided_as_contiguous(grad_v, 3)
        batch, seq_len, n_heads, kv_dim = ctx.kv_shape
        dkv_b = torch.empty((batch, seq_len, n_heads, kv_dim), device=dk_c.device, dtype=dk_c.dtype)
        dk_rot = torch.empty((batch, seq_len, ctx.qk_rope_head_dim), device=dk_c.device, dtype=ctx.kr_dtype)

        if batch * seq_len * n_heads > 0:
            _mistral4_mla_kv_b_bwd_kernel[(batch * seq_len, n_heads)](
                dk_c,
                dv_c,
                dkv_b,
                dk_c.stride(0),
                dk_c.stride(1),
                dk_c.stride(2),
                dv_c.stride(0),
                dv_c.stride(1),
                dv_c.stride(2),
                dkv_b.stride(0),
                dkv_b.stride(1),
                dkv_b.stride(2),
                seq_len,
                D_NOPE=ctx.qk_nope_head_dim,
                D_V=ctx.v_head_dim,
                BLOCK_NOPE=triton.next_power_of_2(max(ctx.qk_nope_head_dim, 16)),
                BLOCK_V=triton.next_power_of_2(max(ctx.v_head_dim, 16)),
                num_warps=4,
            )
            _mistral4_mla_k_rot_bwd_kernel[(batch * seq_len,)](
                dk_c,
                cos_c,
                sin_c,
                dk_rot,
                dk_c.stride(0),
                dk_c.stride(1),
                dk_c.stride(2),
                cos_c.stride(0) if cos_c.shape[0] > 1 else 0,
                cos_c.stride(1),
                dk_rot.stride(0),
                dk_rot.stride(1),
                seq_len,
                n_heads,
                D_NOPE=ctx.qk_nope_head_dim,
                D_ROPE=ctx.qk_rope_head_dim,
                BLOCK_HALF=triton.next_power_of_2(max(ctx.qk_rope_head_dim // 2, 8)),
                ROPE_INTERLEAVE=ctx.rope_interleave,
                num_warps=4,
            )

        return dkv_b, dk_rot, None, None, None, None, None, None


def supports_fused_mistral4_mla(qk_nope_head_dim: int, qk_rope_head_dim: int, v_head_dim: int) -> bool:
    """Eligible when dimensions fit single-CTA register tiles (``<= 256`` and even ``qk_rope_head_dim``)."""
    return (
        mistral4_fused_ops_enabled()
        and 1 <= qk_nope_head_dim <= 256
        and 2 <= qk_rope_head_dim <= 256
        and qk_rope_head_dim % 2 == 0
        and 1 <= v_head_dim <= 256
    )


def fused_mistral4_mla_q_rope_scale(
    q_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    rope_interleave: bool,
    llama4_beta: float | None,
    orig_max_pos: int | None,
) -> torch.Tensor:
    """Fused ``[B, S, H, D_nope + D_rope]`` -> ``[B, H, S, D_nope + D_rope]`` with RoPE + llama-4 scale."""
    return _FusedMistral4MLAQRoPEScale.apply(
        q_states,
        cos,
        sin,
        position_ids,
        int(qk_nope_head_dim),
        int(qk_rope_head_dim),
        bool(rope_interleave),
        llama4_beta,
        orig_max_pos,
    )


def fused_mistral4_mla_k_rope_expand(
    kv_b: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    rope_interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused shared-key RoPE + KV split/broadcast-concat into ``(key_states, value_states)``."""
    return _FusedMistral4MLAKRoPEExpand.apply(
        kv_b,
        k_rot,
        cos,
        sin,
        int(qk_nope_head_dim),
        int(qk_rope_head_dim),
        int(v_head_dim),
        bool(rope_interleave),
    )


# ---------------------------------------------------------------------------
# 3. FSDP2-safe bidirectional shared-expert overlap helper
# ---------------------------------------------------------------------------


class _SharedOverlapBwdSplit(torch.autograd.Function):
    """Forward passes ``(routed, shared)`` through unchanged; backward synchronizes ``side_stream`` with the
    current stream at grad entry so shared-expert backward runs on ``side_stream`` concurrently with DeepEP
    combine/compute/dispatch backward on the main stream, then joins before returning to the residual."""

    @staticmethod
    def forward(ctx, routed: torch.Tensor, shared: torch.Tensor, side_stream: torch.cuda.Stream):
        ctx.side_stream = side_stream
        return routed + shared

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        main = torch.cuda.current_stream(grad_output.device)
        side = ctx.side_stream
        side.wait_stream(main)
        grad_output.record_stream(side)
        with torch.cuda.stream(side):
            grad_shared = grad_output.clone()
        return grad_output, grad_shared, None


def run_shared_overlap_bidirectional(
    shared_fn: Callable[[], torch.Tensor],
    routed_fn: Callable[[], torch.Tensor],
    side_stream: torch.cuda.Stream,
    device: torch.device,
) -> torch.Tensor:
    """Run ``shared_fn`` on ``side_stream`` beside ``routed_fn`` on the current stream in forward, and when
    ``HALO_EP_SHARED_OVERLAP_BWD=1`` overlap their backward branches via stream-synchronized grad split."""
    main = torch.cuda.current_stream(device)
    side_stream.wait_stream(main)
    with torch.cuda.stream(side_stream):
        shared_out = shared_fn()
    routed = routed_fn()
    main.wait_stream(side_stream)
    shared_out.record_stream(main)
    if ep_shared_overlap_bwd_enabled() and torch.is_grad_enabled() and shared_out.requires_grad:
        return _SharedOverlapBwdSplit.apply(routed, shared_out, side_stream)
    return routed + shared_out
