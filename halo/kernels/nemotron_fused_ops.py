"""Fused Triton kernels and bidirectional shared-expert overlap for Nemotron-H MoE layers.

Includes:
- ``fused_relu2``: 128-bit ``v4.b32`` forward + backward for ``relu(x)^2`` (used by Nemotron-H gateless experts
  and shared MLP).
- ``fused_nemotron_router``: single-launch sigmoid + selection-bias top-k + unbiased renormalization + scaling
  for ``n_group == 1`` routers (replaces ~8 eager PyTorch ops per MoE layer).
- ``bidirectional_shared_overlap``: FSDP2-safe forward+backward side-stream overlap for a replicated shared
  expert running concurrently with DeepEP dispatch/compute/combine.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from halo.env import env_flag

NEMOTRON_FUSED_OPS_ENV = "HALO_NEMOTRON_FUSED_OPS"
EP_SHARED_OVERLAP_BWD_ENV = "HALO_EP_SHARED_OVERLAP_BWD"


def nemotron_fused_ops_enabled() -> bool:
    """Whether Nemotron-H runs fused Triton ``relu2`` and router kernels on CUDA."""
    return env_flag(NEMOTRON_FUSED_OPS_ENV, True)


def ep_shared_overlap_bwd_enabled() -> bool:
    """Whether ``HALO_EP_SHARED_OVERLAP`` also overlaps shared-expert backward with DeepEP combine backward."""
    return env_flag(EP_SHARED_OVERLAP_BWD_ENV, True)


# ---------------------------------------------------------------------------
# 1. Fused 128-bit relu2 forward + backward
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements", "hidden_dim"])
def _relu2_fwd_kernel(
    x_ptr,
    y_ptr,
    valid_rows_ptr,
    n_elements,
    hidden_dim,
    HAS_VALID_ROWS: tl.constexpr = False,
    BLOCK_SIZE: tl.constexpr = 1024,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_SIZE
    if HAS_VALID_ROWS:
        limit = tl.load(valid_rows_ptr).to(tl.int64) * hidden_dim
        if base >= limit:
            return
        eff_n = tl.minimum(n_elements, limit)
    else:
        eff_n = n_elements
    if base + BLOCK_SIZE <= eff_n:
        offs = tl.max_contiguous(tl.multiple_of(base + tl.arange(0, BLOCK_SIZE), BLOCK_SIZE), BLOCK_SIZE)
        x = tl.load(x_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(y_ptr + offs, r * r)
    else:
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < eff_n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(y_ptr + offs, r * r, mask=mask)


@triton.jit(do_not_specialize=["n_elements", "hidden_dim"])
def _relu2_bwd_kernel(
    x_ptr,
    dy_ptr,
    dx_ptr,
    valid_rows_ptr,
    n_elements,
    hidden_dim,
    HAS_VALID_ROWS: tl.constexpr = False,
    BLOCK_SIZE: tl.constexpr = 1024,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_SIZE
    if HAS_VALID_ROWS:
        limit = tl.load(valid_rows_ptr).to(tl.int64) * hidden_dim
        if base >= limit:
            return
        eff_n = tl.minimum(n_elements, limit)
    else:
        eff_n = n_elements
    if base + BLOCK_SIZE <= eff_n:
        offs = tl.max_contiguous(tl.multiple_of(base + tl.arange(0, BLOCK_SIZE), BLOCK_SIZE), BLOCK_SIZE)
        x = tl.load(x_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        dy = tl.load(dy_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx)
    else:
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < eff_n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, dx, mask=mask)


class _FusedRelu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, valid_rows: torch.Tensor | None = None) -> torch.Tensor:
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        n = x_c.numel()
        has_valid = valid_rows is not None and x_c.ndim >= 2
        hidden_dim = x_c.shape[-1] if has_valid else 1
        vr_ptr = valid_rows if has_valid else x_c
        if n > 0:
            block = 1024
            _relu2_fwd_kernel[(triton.cdiv(n, block),)](
                x_c,
                y,
                vr_ptr,
                n,
                hidden_dim,
                HAS_VALID_ROWS=has_valid,
                BLOCK_SIZE=block,
                num_warps=4,
            )
        ctx.has_valid = has_valid
        ctx.save_for_backward(x_c, valid_rows if has_valid else None)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, valid_rows = ctx.saved_tensors
        dy = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        has_valid = ctx.has_valid
        hidden_dim = x_c.shape[-1] if has_valid else 1
        vr_ptr = valid_rows if has_valid else x_c
        if n > 0:
            block = 1024
            _relu2_bwd_kernel[(triton.cdiv(n, block),)](
                x_c,
                dy,
                dx,
                vr_ptr,
                n,
                hidden_dim,
                HAS_VALID_ROWS=has_valid,
                BLOCK_SIZE=block,
                num_warps=4,
            )
        return dx, None


def fused_relu2(x: torch.Tensor, *, valid_rows: torch.Tensor | None = None) -> torch.Tensor:
    """Fused ``relu(x)^2`` keeping ``x.dtype`` (fp32 math inside kernel), with eager fallback on CPU.

    When ``valid_rows`` (1-element int32 GPU scalar, e.g. ``offs[-1:]``) is provided, blocks past
    ``valid_rows * x.shape[-1]`` return immediately with zero host sync (skipping dead ``sync_free_ep`` tail rows).
    """
    if x.is_cuda and nemotron_fused_ops_enabled():
        return _FusedRelu2.apply(x, valid_rows)
    r = torch.relu(x)
    return (r * r).to(x.dtype)


# ---------------------------------------------------------------------------
# 2. Fused Nemotron-H sigmoid + selection-bias top-k router (n_group == 1)
# ---------------------------------------------------------------------------


@triton.jit
def _nemotron_router_fwd_kernel(
    logits_ptr,
    bias_ptr,
    indices_ptr,
    weights_ptr,
    n_tokens,
    n_experts,
    routed_scaling,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    """One program per token: fp32 sigmoid, optional selection bias, exact top-k selection, unbiased renorm + scale."""
    tok = tl.program_id(0)
    if tok >= n_tokens:
        return
    offs_e = tl.arange(0, BLOCK_E)
    e_mask = offs_e < n_experts

    logits = tl.load(logits_ptr + tok * n_experts + offs_e, mask=e_mask, other=-1e9).to(tl.float32)
    scores = tl.sigmoid(logits)
    scores = tl.where(e_mask, scores, 0.0)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_e, mask=e_mask, other=0.0).to(tl.float32)
        sel = tl.where(e_mask, scores + bias, -1e9)
    else:
        sel = tl.where(e_mask, scores, -1e9)

    # Iterative exact argmax extraction (TOP_K=6 on Lightning; deterministic, zero sorting scratchpad).
    # Mask already-selected positions with -inf.
    sum_w = 0.0
    out_idx_base = tok * TOP_K
    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(sel, axis=0)
        is_best = offs_e == best_idx
        best_w = tl.sum(tl.where(is_best, scores, 0.0), axis=0)
        tl.store(indices_ptr + out_idx_base + k, best_idx.to(tl.int64))
        tl.store(weights_ptr + out_idx_base + k, best_w)
        sum_w += best_w
        sel = tl.where(is_best, -1e9, sel)

    # Apply unbiased renormalization and routed_scaling_factor in registers via reload of TOP_K weights.
    if NORM_TOPK_PROB:
        denom = tl.maximum(sum_w, 1e-20)
        scale = routed_scaling / denom
    else:
        scale = routed_scaling
    for k in tl.static_range(TOP_K):
        w = tl.load(weights_ptr + out_idx_base + k)
        tl.store(weights_ptr + out_idx_base + k, w * scale)


@triton.jit
def _nemotron_router_bwd_kernel(
    logits_ptr,
    indices_ptr,
    weights_ptr,
    dweights_ptr,
    dlogits_ptr,
    n_tokens,
    n_experts,
    routed_scaling,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
):
    """Exact backward through ``w_k = routed_scaling * (s_k / sum_j s_j)`` (or unnormalized) and ``s_k = sigmoid(l_k)``."""
    tok = tl.program_id(0)
    if tok >= n_tokens:
        return
    offs_e = tl.arange(0, BLOCK_E)
    e_mask = offs_e < n_experts
    # Zero full row first (sparse TOP_K scatter into E=128).
    tl.store(dlogits_ptr + tok * n_experts + offs_e, 0.0, mask=e_mask)

    row_in_base = tok * TOP_K
    # Compute dot = sum_k dweights_k * weights_k and sum_s = sum_k s_k.
    dot_dw_w = 0.0
    sum_s = 0.0
    for k in tl.static_range(TOP_K):
        idx = tl.load(indices_ptr + row_in_base + k)
        l_k = tl.load(logits_ptr + tok * n_experts + idx).to(tl.float32)
        s_k = tl.sigmoid(l_k)
        dw_k = tl.load(dweights_ptr + row_in_base + k).to(tl.float32)
        w_k = tl.load(weights_ptr + row_in_base + k).to(tl.float32)
        dot_dw_w += dw_k * w_k
        sum_s += s_k

    denom = tl.maximum(sum_s, 1e-20)
    for k in tl.static_range(TOP_K):
        idx = tl.load(indices_ptr + row_in_base + k)
        l_k = tl.load(logits_ptr + tok * n_experts + idx).to(tl.float32)
        s_k = tl.sigmoid(l_k)
        dw_k = tl.load(dweights_ptr + row_in_base + k).to(tl.float32)
        # w_k = routed_scaling * s_k / denom => dL/ds_k = (routed_scaling * dw_k - dot_dw_w) / denom
        ds_k = (routed_scaling * dw_k - dot_dw_w) / denom if NORM_TOPK_PROB else routed_scaling * dw_k
        dl_k = ds_k * s_k * (1.0 - s_k)
        tl.store(dlogits_ptr + tok * n_experts + idx, dl_k)


class _FusedNemotronRouter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        selection_bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_c = router_logits.contiguous()
        n_tokens, n_experts = logits_c.shape
        device = logits_c.device
        indices = torch.empty((n_tokens, top_k), device=device, dtype=torch.int64)
        weights = torch.empty((n_tokens, top_k), device=device, dtype=torch.float32)
        block_e = triton.next_power_of_2(max(n_experts, 16))
        has_bias = selection_bias is not None
        bias_c = selection_bias.contiguous() if has_bias else logits_c
        if n_tokens > 0:
            _nemotron_router_fwd_kernel[(n_tokens,)](
                logits_c,
                bias_c,
                indices,
                weights,
                n_tokens,
                n_experts,
                float(routed_scaling_factor),
                TOP_K=top_k,
                BLOCK_E=block_e,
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
            _nemotron_router_bwd_kernel[(n_tokens,)](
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
        return dlogits.to(logits_c.dtype), None, None, None, None


def supports_fused_nemotron_router(
    router_logits: torch.Tensor, n_group: int, top_k: int, routing_replay: bool
) -> bool:
    """Eligible when ``n_group == 1``, no routing replay, ``E <= 256``, and ``1 <= top_k <= 16``."""
    return (
        nemotron_fused_ops_enabled()
        and router_logits.ndim == 2
        and n_group == 1
        and not routing_replay
        and 1 <= top_k <= 16
        and 1 <= router_logits.shape[1] <= 256
    )


def fused_nemotron_router(
    router_logits: torch.Tensor,
    selection_bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch sigmoid + optional bias top-k + unbiased renormalization + scaling."""
    return _FusedNemotronRouter.apply(
        router_logits, selection_bias, top_k, norm_topk_prob, float(routed_scaling_factor)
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
    def backward(ctx, grad_out: torch.Tensor):
        side = ctx.side_stream
        current = torch.cuda.current_stream(grad_out.device)
        side.wait_stream(current)
        grad_out.record_stream(side)
        return grad_out, grad_out, None


class _SharedOverlapBwdJoin(torch.autograd.Function):
    """Wraps the shared-expert input so its backward executes on ``side_stream`` and joins back onto the
    main stream before the layer input's gradient is accumulated."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, side_stream: torch.cuda.Stream):
        ctx.side_stream = side_stream
        return x

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor):
        side = ctx.side_stream
        current = torch.cuda.current_stream(grad_x.device)
        current.wait_stream(side)
        grad_x.record_stream(current)
        return grad_x, None


def run_shared_overlap_bidirectional(
    shared_fn: Callable[[], torch.Tensor],
    routed_fn: Callable[[], torch.Tensor],
    side_stream: torch.cuda.Stream,
    device: torch.device,
) -> torch.Tensor:
    """Run ``shared_fn()`` on ``side_stream`` concurrently with ``routed_fn()`` on the main stream in forward,
    and overlap their backward passes cleanly when ``ep_shared_overlap_bwd_enabled()``."""
    current = torch.cuda.current_stream(device)
    side_stream.wait_stream(current)
    with torch.cuda.stream(side_stream):
        shared = shared_fn()
    routed = routed_fn()
    current.wait_stream(side_stream)
    shared.record_stream(current)
    if ep_shared_overlap_bwd_enabled() and torch.is_grad_enabled() and (routed.requires_grad or shared.requires_grad):
        return _SharedOverlapBwdSplit.apply(routed, shared, side_stream)
    return routed + shared


# ---------------------------------------------------------------------------
# 4. Fused per-group gated RMSNorm for NemotronHRMSNormGated (23 Mamba layers)
# ---------------------------------------------------------------------------

_RMS_BWD_CHUNK_T = 64


@triton.jit
def _nemotron_rms_norm_gated_fwd_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_x_t,
    stride_g_t,
    stride_y_t,
    n_tokens,
    n_groups,
    group_size,
    eps,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Per ``(token, group)``: ``z = x * silu(gate)``, ``rstd = rsqrt(mean(z^2) + eps)``, ``y = (z * rstd).to(dtype) * w``."""
    pid_t = tl.program_id(0)
    pid_g = tl.program_id(1)
    if pid_t >= n_tokens:
        return

    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = pid_g * group_size + offs

    x_raw = tl.load(x_ptr + pid_t * stride_x_t + col, mask=mask, other=0.0)
    x_f = x_raw.to(tl.float32)
    if HAS_GATE:
        g_f = tl.load(gate_ptr + pid_t * stride_g_t + col, mask=mask, other=0.0).to(tl.float32)
        z = x_f * (g_f * tl.sigmoid(g_f))
    else:
        z = x_f

    mean_sq = tl.sum(tl.where(mask, z * z, 0.0), axis=0) / group_size
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + pid_t * n_groups + pid_g, rstd)

    w = tl.load(w_ptr + col, mask=mask, other=0.0)
    normed_cast = (z * rstd).to(x_raw.dtype)
    y = normed_cast * w.to(x_raw.dtype)
    tl.store(y_ptr + pid_t * stride_y_t + col, y, mask=mask)


@triton.jit
def _nemotron_rms_norm_gated_bwd_dx_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dgate_ptr,
    dw_partial_ptr,
    stride_x_t,
    stride_g_t,
    stride_dy_t,
    stride_dx_t,
    stride_dg_t,
    n_tokens,
    n_groups,
    group_size,
    total_dim,
    HAS_GATE: tl.constexpr,
    CHUNK_T: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Chunked over ``CHUNK_T`` tokens per CTA: exact ``dx`` + ``dgate`` + zero-atomic ``dw_partial``."""
    pid_c = tl.program_id(0)
    pid_g = tl.program_id(1)
    t_start = pid_c * CHUNK_T
    t_end = tl.minimum(t_start + CHUNK_T, n_tokens)

    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = pid_g * group_size + offs

    w_f = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_G], dtype=tl.float32)

    for t in range(t_start, t_end):
        x_raw = tl.load(x_ptr + t * stride_x_t + col, mask=mask, other=0.0)
        x_f = x_raw.to(tl.float32)
        dy_f = tl.load(dy_ptr + t * stride_dy_t + col, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + t * n_groups + pid_g)

        if HAS_GATE:
            g_f = tl.load(gate_ptr + t * stride_g_t + col, mask=mask, other=0.0).to(tl.float32)
            sig_g = tl.sigmoid(g_f)
            silu_g = g_f * sig_g
            z = x_f * silu_g
        else:
            silu_g = 1.0
            z = x_f

        normed = z * rstd
        dw_acc += dy_f * normed

        dnormed = dy_f * w_f
        c = tl.sum(tl.where(mask, dnormed * normed, 0.0), axis=0) / group_size
        dz = rstd * (dnormed - normed * c)

        if HAS_GATE:
            dx = dz * silu_g
            dsilu = sig_g * (1.0 + g_f * (1.0 - sig_g))
            dgate = dz * x_f * dsilu
            tl.store(dgate_ptr + t * stride_dg_t + col, dgate.to(x_raw.dtype), mask=mask)
        else:
            dx = dz
        tl.store(dx_ptr + t * stride_dx_t + col, dx.to(x_raw.dtype), mask=mask)

    tl.store(dw_partial_ptr + pid_c * total_dim + col, dw_acc, mask=mask)


@triton.jit
def _nemotron_rms_norm_gated_bwd_dw_kernel(
    dw_partial_ptr,
    dw_ptr,
    n_chunks,
    total_dim,
    BLOCK_D: tl.constexpr,
):
    """Deterministic zero-atomic reduction of ``dw_partial[n_chunks, total_dim]`` -> ``dw[total_dim]``."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < total_dim
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for c in range(n_chunks):
        acc += tl.load(dw_partial_ptr + c * total_dim + offs, mask=mask, other=0.0)
    tl.store(dw_ptr + offs, acc, mask=mask)


class _FusedNemotronRMSNormGated(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        total_dim = orig_shape[-1]
        x_2d = hidden_states.reshape(-1, total_dim)
        x_c = x_2d if x_2d.stride(-1) == 1 else x_2d.contiguous()
        n_tokens = x_c.shape[0]
        n_groups = total_dim // group_size
        has_gate = gate is not None
        if has_gate:
            g_2d = gate.reshape(-1, total_dim)
            g_c = g_2d if g_2d.stride(-1) == 1 else g_2d.contiguous()
        else:
            g_c = x_c
        w_c = weight.contiguous()

        y = torch.empty((n_tokens, total_dim), device=x_c.device, dtype=x_c.dtype)
        rstd = torch.empty((n_tokens, n_groups), device=x_c.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(max(group_size, 16))
        if n_tokens > 0:
            _nemotron_rms_norm_gated_fwd_kernel[(n_tokens, n_groups)](
                x_c,
                g_c,
                w_c,
                y,
                rstd,
                x_c.stride(0),
                g_c.stride(0) if has_gate else 0,
                y.stride(0),
                n_tokens,
                n_groups,
                group_size,
                float(eps),
                HAS_GATE=has_gate,
                BLOCK_G=block_g,
                num_warps=4,
            )

        ctx.has_gate = has_gate
        ctx.group_size = group_size
        ctx.orig_shape = orig_shape
        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(x_c, g_c if has_gate else None, w_c, rstd)
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_c, g_c, w_c, rstd = ctx.saved_tensors
        total_dim = x_c.shape[-1]
        n_tokens = x_c.shape[0]
        group_size = ctx.group_size
        n_groups = total_dim // group_size
        has_gate = ctx.has_gate

        dy_2d = grad_output.reshape(-1, total_dim)
        dy_c = dy_2d if dy_2d.stride(-1) == 1 else dy_2d.contiguous()
        dx = torch.empty((n_tokens, total_dim), device=x_c.device, dtype=x_c.dtype)
        dgate = torch.empty((n_tokens, total_dim), device=x_c.device, dtype=g_c.dtype) if has_gate else dx
        dw = torch.zeros((total_dim,), device=x_c.device, dtype=torch.float32)

        if n_tokens > 0:
            n_chunks = triton.cdiv(n_tokens, _RMS_BWD_CHUNK_T)
            dw_partial = torch.empty((n_chunks, total_dim), device=x_c.device, dtype=torch.float32)
            block_g = triton.next_power_of_2(max(group_size, 16))
            _nemotron_rms_norm_gated_bwd_dx_kernel[(n_chunks, n_groups)](
                x_c,
                g_c if has_gate else x_c,
                w_c,
                rstd,
                dy_c,
                dx,
                dgate,
                dw_partial,
                x_c.stride(0),
                g_c.stride(0) if has_gate else 0,
                dy_c.stride(0),
                dx.stride(0),
                dgate.stride(0) if has_gate else 0,
                n_tokens,
                n_groups,
                group_size,
                total_dim,
                HAS_GATE=has_gate,
                CHUNK_T=_RMS_BWD_CHUNK_T,
                BLOCK_G=block_g,
                num_warps=4,
            )
            block_d = 256
            _nemotron_rms_norm_gated_bwd_dw_kernel[(triton.cdiv(total_dim, block_d),)](
                dw_partial,
                dw,
                n_chunks,
                total_dim,
                BLOCK_D=block_d,
                num_warps=4,
            )

        return (
            dx.view(ctx.orig_shape),
            dgate.view(ctx.orig_shape) if has_gate else None,
            dw.to(ctx.weight_dtype),
            None,
            None,
        )


def supports_fused_nemotron_rms_norm_gated(hidden_states: torch.Tensor, group_size: int) -> bool:
    """Eligible when ``group_size`` divides ``hidden_states.shape[-1]`` and fits in ``<= 2048`` register tiles."""
    last_dim = hidden_states.shape[-1]
    return nemotron_fused_ops_enabled() and 1 <= group_size <= 2048 and last_dim % group_size == 0


def fused_nemotron_rms_norm_gated(
    hidden_states: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """Fused per-group SiLU-gated RMSNorm matching ``NemotronHRMSNormGated`` with zero atomics and 0 spills."""
    return _FusedNemotronRMSNormGated.apply(hidden_states, gate, weight, int(group_size), float(eps))
