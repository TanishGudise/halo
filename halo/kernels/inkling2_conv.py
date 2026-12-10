"""Fused ``[B, S, D]``-native Triton kernels for Inkling 2's ``ShortConvolution`` and ``DynamicShortConvolution``,
eliminating ``[B, S, D] <-> [B, D, S]`` transposes, fp32 full-tensor copies, and 5D dynamic-window materialization."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_SHORT_BLOCK_T = 16
_SHORT_BLOCK_D = 128
_DYN_BLOCK_T = 16
_TORCH_TO_TRITON_DTYPE = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


def _strided_3d_seq(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(t, row_stride)`` for a ``[B, S, D]`` tensor with unit column stride and ``stride(0) == S * stride(1)``,
    copying only when it has no such view (e.g., packed QKV column slices stay zero-copy)."""
    _, seq_len, hidden_size = tensor.shape
    if (
        tensor.ndim == 3
        and tensor.stride(2) == 1
        and (tensor.shape[0] <= 1 or tensor.stride(0) == seq_len * tensor.stride(1))
    ):
        return tensor, int(tensor.stride(1))
    contig = tensor.contiguous()
    return contig, hidden_size


@triton.jit(do_not_specialize=["seq_len", "hidden_units", "x_row_stride_units", "inv_scale"])
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    seq_len,
    hidden_units,
    x_row_stride_units,
    inv_scale,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    hidden_size = hidden_units * STRIDE_SCALE
    x_row_stride = x_row_stride_units * STRIDE_SCALE
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < hidden_size
    x_b_off = pid_b * seq_len * x_row_stride
    out_b_off = pid_b * seq_len * hidden_size

    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for lag in tl.static_range(K):
        # conv1d.weight.squeeze(1) is [D, K] where index (K - 1 - lag) weights token (t - lag).
        w_lag = tl.load(w_ptr + d_offs * K + (K - 1 - lag), mask=d_mask, other=0.0).to(tl.float32)
        if lag == 0:
            w_lag = w_lag + 1.0  # Fuse residual connection: (conv(x) + x) * inv_scale
        t_src = t_offs - lag
        src_mask = (t_src >= 0)[:, None] & (t_src < seq_len)[:, None] & d_mask[None, :]
        x_src = tl.load(
            x_ptr + x_b_off + t_src[:, None] * x_row_stride + d_offs[None, :], mask=src_mask, other=0.0
        ).to(tl.float32)
        acc += x_src * w_lag[None, :]

    out = acc * inv_scale
    out_mask = t_mask[:, None] & d_mask[None, :]
    tl.store(
        out_ptr + out_b_off + t_offs[:, None] * hidden_size + d_offs[None, :],
        out,
        mask=out_mask,
        eviction_policy="evict_first",
    )


@triton.jit(do_not_specialize=["seq_len", "hidden_units", "inv_scale"])
def _short_conv_bwd_dx_kernel(
    dy_ptr,
    w_ptr,
    dx_ptr,
    seq_len,
    hidden_units,
    inv_scale,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    hidden_size = hidden_units * STRIDE_SCALE
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < hidden_size
    b_off = pid_b * seq_len * hidden_size

    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for lag in tl.static_range(K):
        w_lag = tl.load(w_ptr + d_offs * K + (K - 1 - lag), mask=d_mask, other=0.0).to(tl.float32)
        if lag == 0:
            w_lag = w_lag + 1.0
        t_dst = t_offs + lag
        dst_mask = (t_dst < seq_len)[:, None] & d_mask[None, :]
        dy_dst = tl.load(dy_ptr + b_off + t_dst[:, None] * hidden_size + d_offs[None, :], mask=dst_mask, other=0.0).to(
            tl.float32
        )
        acc += dy_dst * w_lag[None, :]

    dx = acc * inv_scale
    out_mask = t_mask[:, None] & d_mask[None, :]
    tl.store(
        dx_ptr + b_off + t_offs[:, None] * hidden_size + d_offs[None, :],
        dx,
        mask=out_mask,
        eviction_policy="evict_first",
    )


@triton.jit(
    do_not_specialize=["seq_len", "hidden_units", "x_row_stride_units", "num_heads", "head_dim_units", "inv_scale"]
)
def _dynamic_short_conv_fwd_kernel(
    x_ptr,
    dyn_w_ptr,
    static_w_ptr,
    out_ptr,
    seq_len,
    hidden_units,
    x_row_stride_units,
    num_heads,
    head_dim_units,
    inv_scale,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    pid_h = tl.program_id(2).to(tl.int64)

    hidden_size = hidden_units * STRIDE_SCALE
    x_row_stride = x_row_stride_units * STRIDE_SCALE
    head_dim = head_dim_units * STRIDE_SCALE
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    c_offs = tl.arange(0, BLOCK_C)
    t_mask = t_offs < seq_len
    c_mask = c_offs < head_dim
    d_offs = pid_h * head_dim + c_offs
    x_b_off = pid_b * seq_len * x_row_stride
    out_b_off = pid_b * seq_len * hidden_size
    dw_b_off = pid_b * seq_len * num_heads * K

    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(K):
        sw = tl.load(static_w_ptr + lag * hidden_size + d_offs, mask=c_mask, other=0.0).to(tl.float32)
        dw = tl.load(dw_b_off + dyn_w_ptr + (t_offs * num_heads + pid_h) * K + lag, mask=t_mask, other=0.0).to(
            tl.float32
        )
        w_eff = sw[None, :] + dw[:, None]
        if lag == 0:
            w_eff = w_eff + 1.0
        t_src = t_offs - lag
        src_mask = (t_src >= 0)[:, None] & (t_src < seq_len)[:, None] & c_mask[None, :]
        x_src = tl.load(
            x_ptr + x_b_off + t_src[:, None] * x_row_stride + d_offs[None, :], mask=src_mask, other=0.0
        ).to(tl.float32)
        acc += x_src * w_eff

    out = acc * inv_scale
    out_mask = t_mask[:, None] & c_mask[None, :]
    tl.store(
        out_ptr + out_b_off + t_offs[:, None] * hidden_size + d_offs[None, :],
        out,
        mask=out_mask,
        eviction_policy="evict_first",
    )


@triton.jit(
    do_not_specialize=["seq_len", "hidden_units", "x_row_stride_units", "num_heads", "head_dim_units", "inv_scale"]
)
def _dynamic_short_conv_bwd_kernel(
    dy_ptr,
    x_ptr,
    dyn_w_ptr,
    static_w_ptr,
    dx_ptr,
    d_dyn_w_ptr,
    seq_len,
    hidden_units,
    x_row_stride_units,
    num_heads,
    head_dim_units,
    inv_scale,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DYN_GRAD: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    pid_h = tl.program_id(2).to(tl.int64)

    hidden_size = hidden_units * STRIDE_SCALE
    x_row_stride = x_row_stride_units * STRIDE_SCALE
    head_dim = head_dim_units * STRIDE_SCALE
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    c_offs = tl.arange(0, BLOCK_C)
    t_mask = t_offs < seq_len
    c_mask = c_offs < head_dim
    d_offs = pid_h * head_dim + c_offs
    x_b_off = pid_b * seq_len * x_row_stride
    b_off = pid_b * seq_len * hidden_size
    dw_b_off = pid_b * seq_len * num_heads * K

    cur_mask = t_mask[:, None] & c_mask[None, :]
    dy_cur = tl.load(dy_ptr + b_off + t_offs[:, None] * hidden_size + d_offs[None, :], mask=cur_mask, other=0.0).to(
        tl.float32
    )

    dx_acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(K):
        sw = tl.load(static_w_ptr + lag * hidden_size + d_offs, mask=c_mask, other=0.0).to(tl.float32)

        if NEED_DYN_GRAD:
            t_src = t_offs - lag
            src_mask = (t_src >= 0)[:, None] & (t_src < seq_len)[:, None] & c_mask[None, :]
            x_src = tl.load(
                x_ptr + x_b_off + t_src[:, None] * x_row_stride + d_offs[None, :], mask=src_mask, other=0.0
            ).to(tl.float32)
            ddw = tl.sum(dy_cur * x_src, axis=1) * inv_scale
            tl.store(d_dyn_w_ptr + dw_b_off + (t_offs * num_heads + pid_h) * K + lag, ddw, mask=t_mask)

        if NEED_DX:
            t_dst = t_offs + lag
            dst_t_mask = t_dst < seq_len
            dst_mask = dst_t_mask[:, None] & c_mask[None, :]
            dy_dst = tl.load(
                dy_ptr + b_off + t_dst[:, None] * hidden_size + d_offs[None, :], mask=dst_mask, other=0.0
            ).to(tl.float32)
            dw_dst = tl.load(
                dyn_w_ptr + dw_b_off + (t_dst * num_heads + pid_h) * K + lag, mask=dst_t_mask, other=0.0
            ).to(tl.float32)
            w_eff = sw[None, :] + dw_dst[:, None]
            if lag == 0:
                w_eff = w_eff + 1.0
            dx_acc += dy_dst * w_eff

    if NEED_DX:
        tl.store(
            dx_ptr + b_off + t_offs[:, None] * hidden_size + d_offs[None, :],
            dx_acc * inv_scale,
            mask=cur_mask,
            eviction_policy="evict_first",
        )


class _FusedShortConv(torch.autograd.Function):
    """``[B, S, D]``-native causal depthwise short conv + residual + scale. Saves zero activations when ``weight`` is frozen."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_s, x_row_stride = _strided_3d_seq(x)
        w_c = weight.contiguous()
        batch_size, seq_len, hidden_size = x_s.shape
        kernel_size = int(w_c.shape[1])
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)
        stride_scale = 8 if (hidden_size % 8 == 0 and x_row_stride % 8 == 0 and x_s.data_ptr() % 16 == 0) else 1

        out = torch.empty((batch_size, seq_len, hidden_size), device=x_s.device, dtype=x_s.dtype)
        if batch_size > 0 and seq_len > 0 and hidden_size > 0:
            grid = (batch_size, triton.cdiv(seq_len, _SHORT_BLOCK_T), triton.cdiv(hidden_size, _SHORT_BLOCK_D))
            _short_conv_fwd_kernel[grid](
                x_s,
                w_c,
                out,
                seq_len,
                hidden_size // stride_scale,
                x_row_stride // stride_scale,
                inv_scale,
                K=kernel_size,
                BLOCK_T=_SHORT_BLOCK_T,
                BLOCK_D=_SHORT_BLOCK_D,
                STRIDE_SCALE=stride_scale,
            )

        ctx.kernel_size = kernel_size
        ctx.inv_scale = inv_scale
        ctx.stride_scale = 8 if hidden_size % 8 == 0 else 1
        ctx.save_x = bool(ctx.needs_input_grad[1])
        ctx.save_for_backward(x_s if ctx.save_x else None, w_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        dy = grad_out.contiguous()
        batch_size, seq_len, hidden_size = dy.shape
        kernel_size = ctx.kernel_size
        inv_scale = ctx.inv_scale
        stride_scale = ctx.stride_scale

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(dy)
            if batch_size > 0 and seq_len > 0 and hidden_size > 0:
                grid = (batch_size, triton.cdiv(seq_len, _SHORT_BLOCK_T), triton.cdiv(hidden_size, _SHORT_BLOCK_D))
                _short_conv_bwd_dx_kernel[grid](
                    dy,
                    w_c,
                    dx,
                    seq_len,
                    hidden_size // stride_scale,
                    inv_scale,
                    K=kernel_size,
                    BLOCK_T=_SHORT_BLOCK_T,
                    BLOCK_D=_SHORT_BLOCK_D,
                    STRIDE_SCALE=stride_scale,
                )

        dw = None
        if ctx.needs_input_grad[1]:
            dy_f = dy.float()
            x_f = x_c.float()
            dw_f = torch.zeros((hidden_size, kernel_size), device=dy.device, dtype=torch.float32)
            for lag in range(kernel_size):
                if lag < seq_len:
                    dw_f[:, kernel_size - 1 - lag] = (dy_f[:, lag:, :] * x_f[:, : seq_len - lag, :]).sum(dim=(0, 1))
            dw = (dw_f * inv_scale).to(w_c.dtype)

        return dx, dw


class _FusedDynamicShortConv(torch.autograd.Function):
    """``[B, S, D]``-native dynamic short conv + residual + scale without 5D window materialization."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, dynamic_weights: torch.Tensor, static_weight: torch.Tensor) -> torch.Tensor:
        x_s, x_row_stride = _strided_3d_seq(x)
        dyn_c = dynamic_weights.contiguous()  # [B, S, H, K]
        static_c = static_weight.contiguous()  # [K, D]
        batch_size, seq_len, hidden_size = x_s.shape
        num_heads, kernel_size = int(dyn_c.shape[2]), int(dyn_c.shape[3])
        head_dim = hidden_size // num_heads
        block_c = triton.next_power_of_2(head_dim)
        inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)
        stride_scale = (
            8
            if (hidden_size % 8 == 0 and head_dim % 8 == 0 and x_row_stride % 8 == 0 and x_s.data_ptr() % 16 == 0)
            else 1
        )

        out = torch.empty((batch_size, seq_len, hidden_size), device=x_s.device, dtype=x_s.dtype)
        if batch_size > 0 and seq_len > 0 and hidden_size > 0:
            grid = (batch_size, triton.cdiv(seq_len, _DYN_BLOCK_T), num_heads)
            _dynamic_short_conv_fwd_kernel[grid](
                x_s,
                dyn_c,
                static_c,
                out,
                seq_len,
                hidden_size // stride_scale,
                x_row_stride // stride_scale,
                num_heads,
                head_dim // stride_scale,
                inv_scale,
                K=kernel_size,
                BLOCK_T=_DYN_BLOCK_T,
                BLOCK_C=block_c,
                STRIDE_SCALE=stride_scale,
            )

        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.kernel_size = kernel_size
        ctx.block_c = block_c
        ctx.inv_scale = inv_scale
        ctx.stride_scale = stride_scale
        ctx.x_row_stride = x_row_stride
        need_x = bool(ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        ctx.save_for_backward(x_s if need_x else None, dyn_c, static_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, dyn_c, static_c = ctx.saved_tensors
        dy = grad_out.contiguous()
        batch_size, seq_len, hidden_size = dy.shape
        num_heads = ctx.num_heads
        head_dim = ctx.head_dim
        kernel_size = ctx.kernel_size
        block_c = ctx.block_c
        inv_scale = ctx.inv_scale
        x_row_stride = ctx.x_row_stride if x_c is not None else hidden_size
        stride_scale = ctx.stride_scale if (x_c is not None or hidden_size % 8 == 0) else 1

        need_dx = bool(ctx.needs_input_grad[0])
        need_ddyn = bool(ctx.needs_input_grad[1])
        dx = torch.empty_like(dy) if need_dx else None
        d_dyn = torch.empty_like(dyn_c, dtype=torch.float32) if need_ddyn else None

        if (need_dx or need_ddyn) and batch_size > 0 and seq_len > 0 and hidden_size > 0:
            grid = (batch_size, triton.cdiv(seq_len, _DYN_BLOCK_T), num_heads)
            _dynamic_short_conv_bwd_kernel[grid](
                dy,
                x_c if x_c is not None else dy,
                dyn_c,
                static_c,
                dx if dx is not None else dy,
                d_dyn if d_dyn is not None else dyn_c,
                seq_len,
                hidden_size // stride_scale,
                x_row_stride // stride_scale,
                num_heads,
                head_dim // stride_scale,
                inv_scale,
                K=kernel_size,
                BLOCK_T=_DYN_BLOCK_T,
                BLOCK_C=block_c,
                NEED_DX=need_dx,
                NEED_DYN_GRAD=need_ddyn,
                STRIDE_SCALE=stride_scale,
            )

        d_static = None
        if ctx.needs_input_grad[2]:
            dy_f = dy.float()
            x_f = x_c.float()
            ds_f = torch.zeros((kernel_size, hidden_size), device=dy.device, dtype=torch.float32)
            for lag in range(kernel_size):
                if lag < seq_len:
                    ds_f[lag] = (dy_f[:, lag:, :] * x_f[:, : seq_len - lag, :]).sum(dim=(0, 1))
            d_static = (ds_f * inv_scale).to(static_c.dtype)

        return dx, d_dyn.to(dyn_c.dtype) if d_dyn is not None else None, d_static


def fused_short_conv(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``[B, S, D]``-native causal depthwise short conv + residual + ``1/sqrt(K+1)`` scale."""
    return _FusedShortConv.apply(hidden_states, weight)


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor, dynamic_weights: torch.Tensor, static_weight: torch.Tensor
) -> torch.Tensor:
    """``[B, S, D]``-native dynamic causal short conv + residual + ``1/sqrt(2*K+1)`` scale."""
    return _FusedDynamicShortConv.apply(hidden_states, dynamic_weights, static_weight)


@triton.jit(do_not_specialize=["seq_len", "hidden_units", "inv_scale"])
def _short_conv_add_fwd_kernel(
    x_ptr,
    w_ptr,
    res_ptr,
    out_ptr,
    seq_len,
    hidden_units,
    inv_scale,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    X_DTYPE: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Causal depthwise short conv rounded to ``X_DTYPE`` + optional fp32 residual add, stored directly to ``out_ptr``."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    hidden_size = hidden_units * STRIDE_SCALE
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < hidden_size
    b_off = pid_b * seq_len * hidden_size

    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for lag in tl.static_range(K):
        w_lag = tl.load(w_ptr + d_offs * K + (K - 1 - lag), mask=d_mask, other=0.0).to(tl.float32)
        if lag == 0:
            w_lag = w_lag + 1.0
        t_src = t_offs - lag
        src_mask = (t_src >= 0)[:, None] & (t_src < seq_len)[:, None] & d_mask[None, :]
        x_src = tl.load(x_ptr + b_off + t_src[:, None] * hidden_size + d_offs[None, :], mask=src_mask, other=0.0).to(
            tl.float32
        )
        acc += x_src * w_lag[None, :]

    # Round conv output to input dtype before adding residual, matching separate conv + residual.float() + conv.float().
    conv_rounded = (acc * inv_scale).to(X_DTYPE).to(tl.float32)
    out_mask = t_mask[:, None] & d_mask[None, :]
    out_offs = b_off + t_offs[:, None] * hidden_size + d_offs[None, :]
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + out_offs, mask=out_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        val = res + conv_rounded
    else:
        val = conv_rounded
    tl.store(out_ptr + out_offs, val.to(out_ptr.dtype.element_ty), mask=out_mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["seq_len", "hidden_units", "inv_scale"])
def _short_conv_add_bwd_kernel(
    dy_ptr,
    w_ptr,
    dx_ptr,
    dres_ptr,
    seq_len,
    hidden_units,
    inv_scale,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_DX: tl.constexpr,
    WRITE_DRES: tl.constexpr,
    X_DTYPE: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    hidden_size = hidden_units * STRIDE_SCALE
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    t_mask = t_offs < seq_len
    d_mask = d_offs < hidden_size
    b_off = pid_b * seq_len * hidden_size
    out_mask = t_mask[:, None] & d_mask[None, :]
    out_offs = b_off + t_offs[:, None] * hidden_size + d_offs[None, :]

    if WRITE_DRES:
        dy_cur = tl.load(dy_ptr + out_offs, mask=out_mask, other=0.0).to(tl.float32)
        tl.store(
            dres_ptr + out_offs,
            dy_cur.to(dres_ptr.dtype.element_ty),
            mask=out_mask,
            eviction_policy="evict_first",
        )

    if NEED_DX:
        acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        for lag in tl.static_range(K):
            w_lag = tl.load(w_ptr + d_offs * K + (K - 1 - lag), mask=d_mask, other=0.0).to(tl.float32)
            if lag == 0:
                w_lag = w_lag + 1.0
            t_dst = t_offs + lag
            dst_mask = (t_dst < seq_len)[:, None] & d_mask[None, :]
            # Match backward through conv_rounded (cast to X_DTYPE): dy entering conv was rounded to X_DTYPE.
            dy_dst = (
                tl.load(dy_ptr + b_off + t_dst[:, None] * hidden_size + d_offs[None, :], mask=dst_mask, other=0.0)
                .to(X_DTYPE)
                .to(tl.float32)
            )
            acc += dy_dst * w_lag[None, :]
        tl.store(
            dx_ptr + out_offs,
            (acc * inv_scale).to(dx_ptr.dtype.element_ty),
            mask=out_mask,
            eviction_policy="evict_first",
        )


class _FusedShortConvAdd(torch.autograd.Function):
    """Fused ``[B, S, D]`` short conv + optional residual add + output dtype cast in one pass per direction."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        has_res = residual is not None
        res_c = residual.contiguous() if has_res else x_c
        batch_size, seq_len, hidden_size = x_c.shape
        kernel_size = int(w_c.shape[1])
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)
        stride_scale = 8 if hidden_size % 8 == 0 else 1

        out = torch.empty((batch_size, seq_len, hidden_size), device=x_c.device, dtype=out_dtype)
        if batch_size > 0 and seq_len > 0 and hidden_size > 0:
            grid = (batch_size, triton.cdiv(seq_len, _SHORT_BLOCK_T), triton.cdiv(hidden_size, _SHORT_BLOCK_D))
            _short_conv_add_fwd_kernel[grid](
                x_c,
                w_c,
                res_c,
                out,
                seq_len,
                hidden_size // stride_scale,
                inv_scale,
                K=kernel_size,
                BLOCK_T=_SHORT_BLOCK_T,
                BLOCK_D=_SHORT_BLOCK_D,
                HAS_RESIDUAL=has_res,
                X_DTYPE=_TORCH_TO_TRITON_DTYPE[x_c.dtype],
                STRIDE_SCALE=stride_scale,
            )

        ctx.kernel_size = kernel_size
        ctx.inv_scale = inv_scale
        ctx.stride_scale = stride_scale
        ctx.x_dtype = x_c.dtype
        ctx.res_dtype = residual.dtype if has_res else None
        ctx.save_for_backward(x_c if ctx.needs_input_grad[1] else None, w_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        dy = grad_out.contiguous()
        batch_size, seq_len, hidden_size = dy.shape
        kernel_size = ctx.kernel_size
        inv_scale = ctx.inv_scale
        stride_scale = ctx.stride_scale

        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.res_dtype is not None and ctx.needs_input_grad[2])
        dx = torch.empty((batch_size, seq_len, hidden_size), device=dy.device, dtype=ctx.x_dtype) if need_dx else None
        # Zero-copy when grad_out already matches residual's dtype!
        write_dres = need_dres and dy.dtype != ctx.res_dtype
        if write_dres:
            dres = torch.empty((batch_size, seq_len, hidden_size), device=dy.device, dtype=ctx.res_dtype)
        elif need_dres:
            dres = dy
        else:
            dres = None

        if (need_dx or write_dres) and batch_size > 0 and seq_len > 0 and hidden_size > 0:
            grid = (batch_size, triton.cdiv(seq_len, _SHORT_BLOCK_T), triton.cdiv(hidden_size, _SHORT_BLOCK_D))
            _short_conv_add_bwd_kernel[grid](
                dy,
                w_c,
                dx if dx is not None else dy,
                dres if write_dres else dy,
                seq_len,
                hidden_size // stride_scale,
                inv_scale,
                K=kernel_size,
                BLOCK_T=_SHORT_BLOCK_T,
                BLOCK_D=_SHORT_BLOCK_D,
                NEED_DX=need_dx,
                WRITE_DRES=write_dres,
                X_DTYPE=_TORCH_TO_TRITON_DTYPE[ctx.x_dtype],
                STRIDE_SCALE=stride_scale,
            )

        dw = None
        if ctx.needs_input_grad[1]:
            dy_f = dy.to(ctx.x_dtype).float()
            x_f = x_c.float()
            dw_f = torch.zeros((hidden_size, kernel_size), device=dy.device, dtype=torch.float32)
            for lag in range(kernel_size):
                if lag < seq_len:
                    dw_f[:, kernel_size - 1 - lag] = (dy_f[:, lag:, :] * x_f[:, : seq_len - lag, :]).sum(dim=(0, 1))
            dw = (dw_f * inv_scale).to(w_c.dtype)

        return dx, dw, dres, None


def fused_short_conv_add(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``[B, S, D]``-native short conv rounded to ``hidden_states.dtype`` + optional fp32 ``residual`` add + cast."""
    return _FusedShortConvAdd.apply(hidden_states, weight, residual, out_dtype or hidden_states.dtype)
