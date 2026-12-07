"""Fused Triton kernels for Inkling 2 / Inkling-2-Mini Wave 2: ``MessageGate`` dual-norm-cat and tanh-mix (P3),
``L2Clip``/``LogScaledL2Clip``, ``o_proj`` sigmoid gate, LoRA scaled ``addmm`` (P4), and sigmoid top-k router renorm (P5)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TOPK_WEIGHT_NORM_EPS = 1e-20
_ELEM_BLOCK = 256
_NORM_BLOCK = 256


# ---------------------------------------------------------------------------
# P3: Fused Dual UnweightedRMSNorm + Concat (MessageGate input)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["eps"])
def _dual_rms_norm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = row * HIDDEN_SIZE
    out_base = row * (2 * HIDDEN_SIZE)

    ss_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
    ss_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, HIDDEN_SIZE, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < HIDDEN_SIZE
        hv = tl.load(h_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        ss_h += hv * hv
        ss_m += mv * mv

    inv_h = float(HIDDEN_SIZE)
    rstd_h = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(ss_h, axis=0), inv_h) + eps))
    rstd_m = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(ss_m, axis=0), inv_h) + eps))
    tl.store(rstd_h_ptr + row, rstd_h)
    tl.store(rstd_m_ptr + row, rstd_m)

    for start in range(0, HIDDEN_SIZE, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < HIDDEN_SIZE
        hv = tl.load(h_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_base + cols, hv * rstd_h, mask=mask)
        tl.store(out_ptr + out_base + HIDDEN_SIZE + cols, mv * rstd_m, mask=mask)


@triton.jit
def _dual_rms_norm_cat_bwd_kernel(
    dout_ptr,
    h_ptr,
    m_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    dh_ptr,
    dm_ptr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = row * HIDDEN_SIZE
    out_base = row * (2 * HIDDEN_SIZE)

    rstd_h = tl.load(rstd_h_ptr + row).to(tl.float32)
    rstd_m = tl.load(rstd_m_ptr + row).to(tl.float32)

    dot_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dot_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, HIDDEN_SIZE, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < HIDDEN_SIZE
        gh = tl.load(dout_ptr + out_base + cols, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(dout_ptr + out_base + HIDDEN_SIZE + cols, mask=mask, other=0.0).to(tl.float32)
        hv = tl.load(h_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        dot_h += gh * hv
        dot_m += gm * mv

    inv_n = tl.div_rn(1.0, float(HIDDEN_SIZE))
    scale_h = tl.sum(dot_h, axis=0) * rstd_h * rstd_h * inv_n
    scale_m = tl.sum(dot_m, axis=0) * rstd_m * rstd_m * inv_n

    for start in range(0, HIDDEN_SIZE, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = cols < HIDDEN_SIZE
        gh = tl.load(dout_ptr + out_base + cols, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(dout_ptr + out_base + HIDDEN_SIZE + cols, mask=mask, other=0.0).to(tl.float32)
        hv = tl.load(h_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + in_base + cols, rstd_h * (gh - hv * scale_h), mask=mask)
        tl.store(dm_ptr + in_base + cols, rstd_m * (gm - mv * scale_m), mask=mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        h_2d = hidden_states.contiguous().view(-1, hidden_size)
        m_2d = message.contiguous().view(-1, hidden_size)
        n_rows = h_2d.shape[0]
        out = torch.empty((n_rows, 2 * hidden_size), device=h_2d.device, dtype=out_dtype)
        rstd_h = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden_size > 0:
            _dual_rms_norm_cat_fwd_kernel[(n_rows,)](
                h_2d, m_2d, out, rstd_h, rstd_m, float(eps), HIDDEN_SIZE=hidden_size, BLOCK_H=_NORM_BLOCK
            )
        ctx.save_for_backward(h_2d, m_2d, rstd_h, rstd_m)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], 2 * hidden_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, rstd_h, rstd_m = ctx.saved_tensors
        n_rows, hidden_size = h_2d.shape
        dout = grad_out.contiguous().view(n_rows, 2 * hidden_size)
        dh = torch.empty_like(h_2d)
        dm = torch.empty_like(m_2d)
        if n_rows > 0 and hidden_size > 0:
            _dual_rms_norm_cat_bwd_kernel[(n_rows,)](
                dout, h_2d, m_2d, rstd_h, rstd_m, dh, dm, HIDDEN_SIZE=hidden_size, BLOCK_H=_NORM_BLOCK
            )
        return dh.view(ctx.orig_shape), dm.view(ctx.orig_shape), None, None


def fused_dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``torch.cat([rmsnorm(h), rmsnorm(m)], dim=-1).to(out_dtype)`` in one Triton pass."""
    return _FusedDualRMSNormCat.apply(hidden_states, message, eps, out_dtype)


# ---------------------------------------------------------------------------
# P3: Fused tanh + MessageGate Mix
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["hidden_size"])
def _message_gate_mix_fwd_kernel(
    raw_gates_ptr,
    h_ptr,
    m_ptr,
    out_ptr,
    hidden_size,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < hidden_size
    base_h = row * hidden_size + cols
    base_g = row * (2 * hidden_size) + cols

    raw_fg = tl.load(raw_gates_ptr + base_g, mask=mask, other=0.0).to(tl.float32)
    raw_mg = tl.load(raw_gates_ptr + base_g + hidden_size, mask=mask, other=0.0).to(tl.float32)
    hv = tl.load(h_ptr + base_h, mask=mask, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + base_h, mask=mask, other=0.0).to(tl.float32)

    fg = 2.0 * tl.sigmoid(2.0 * raw_fg) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * raw_mg) - 1.0
    out = (1.0 - fg) * hv + mg * mv
    tl.store(out_ptr + base_h, out, mask=mask)


@triton.jit(do_not_specialize=["hidden_size"])
def _message_gate_mix_bwd_kernel(
    dout_ptr,
    raw_gates_ptr,
    h_ptr,
    m_ptr,
    d_raw_gates_ptr,
    dh_ptr,
    dm_ptr,
    hidden_size,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = cols < hidden_size
    base_h = row * hidden_size + cols
    base_g = row * (2 * hidden_size) + cols

    dout = tl.load(dout_ptr + base_h, mask=mask, other=0.0).to(tl.float32)
    raw_fg = tl.load(raw_gates_ptr + base_g, mask=mask, other=0.0).to(tl.float32)
    raw_mg = tl.load(raw_gates_ptr + base_g + hidden_size, mask=mask, other=0.0).to(tl.float32)
    hv = tl.load(h_ptr + base_h, mask=mask, other=0.0).to(tl.float32)
    mv = tl.load(m_ptr + base_h, mask=mask, other=0.0).to(tl.float32)

    fg = 2.0 * tl.sigmoid(2.0 * raw_fg) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * raw_mg) - 1.0

    tl.store(dh_ptr + base_h, dout * (1.0 - fg), mask=mask)
    tl.store(dm_ptr + base_h, dout * mg, mask=mask)
    tl.store(d_raw_gates_ptr + base_g, -dout * hv * (1.0 - fg * fg), mask=mask)
    tl.store(d_raw_gates_ptr + base_g + hidden_size, dout * mv * (1.0 - mg * mg), mask=mask)


class _FusedMessageGateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_gates: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        g_2d = raw_gates.contiguous().view(-1, 2 * hidden_size)
        h_2d = hidden_states.contiguous().view(-1, hidden_size)
        m_2d = message.contiguous().view(-1, hidden_size)
        n_rows = h_2d.shape[0]
        # Upstream Inkling2LoopMessageGate returns fp32.
        out = torch.empty((n_rows, hidden_size), device=h_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden_size > 0:
            grid = (n_rows, triton.cdiv(hidden_size, _ELEM_BLOCK))
            _message_gate_mix_fwd_kernel[grid](g_2d, h_2d, m_2d, out, hidden_size, BLOCK_H=_ELEM_BLOCK)
        ctx.save_for_backward(g_2d, h_2d, m_2d)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g_2d, h_2d, m_2d = ctx.saved_tensors
        n_rows, hidden_size = h_2d.shape
        dout = grad_out.contiguous().view(n_rows, hidden_size)
        dg = torch.empty_like(g_2d)
        dh = torch.empty_like(h_2d)
        dm = torch.empty_like(m_2d)
        if n_rows > 0 and hidden_size > 0:
            grid = (n_rows, triton.cdiv(hidden_size, _ELEM_BLOCK))
            _message_gate_mix_bwd_kernel[grid](dout, g_2d, h_2d, m_2d, dg, dh, dm, hidden_size, BLOCK_H=_ELEM_BLOCK)
        return dg.view(*ctx.orig_shape[:-1], 2 * hidden_size), dh.view(ctx.orig_shape), dm.view(ctx.orig_shape)


def fused_message_gate_mix(
    raw_gates: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(raw_fg)) * h + tanh(raw_mg) * m`` (fp32 output) off packed ``raw_gates [..., 2*H]``."""
    return _FusedMessageGateMix.apply(raw_gates, hidden_states, message)


# ---------------------------------------------------------------------------
# P4: Fused L2Clip / ScaledL2Clip / LogScaledL2Clip
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=["seq_len", "num_heads", "head_dim", "pos_rows", "threshold", "log_alpha", "log_n_floor"]
)
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    seq_len,
    num_heads,
    head_dim,
    pos_rows,
    threshold,
    log_alpha,
    log_n_floor,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = row % num_heads
    tok = row // num_heads
    b = tok // seq_len
    s = tok % seq_len

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < head_dim

    x = tl.load(x_ptr + row * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        v = x * sc
    else:
        v = x

    norm = tl.sqrt_rn(tl.sum(v * v, axis=0))
    tl.store(norm_ptr + row, norm)
    clip = tl.minimum(tl.div_rn(threshold, norm + 1e-6), 1.0)
    y = v * clip

    if HAS_LOG_SCALE:
        pos_b = b * (pos_rows > 1).to(tl.int64)
        pos = tl.load(pos_ptr + pos_b * seq_len + s).to(tl.float32)
        tau = 1.0 + log_alpha * tl.log(tl.maximum(tl.div_rn(pos + 1.0, log_n_floor), 1.0))
        y = y * tau

    tl.store(out_ptr + row * head_dim + d_offs, y, mask=d_mask)


@triton.jit(
    do_not_specialize=["seq_len", "num_heads", "head_dim", "pos_rows", "threshold", "log_alpha", "log_n_floor"]
)
def _l2_clip_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    scale_ptr,
    pos_ptr,
    norm_ptr,
    dx_ptr,
    seq_len,
    num_heads,
    head_dim,
    pos_rows,
    threshold,
    log_alpha,
    log_n_floor,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = row % num_heads
    tok = row // num_heads
    b = tok // seq_len
    s = tok % seq_len

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < head_dim

    dy = tl.load(dy_ptr + row * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    if HAS_LOG_SCALE:
        pos_b = b * (pos_rows > 1).to(tl.int64)
        pos = tl.load(pos_ptr + pos_b * seq_len + s).to(tl.float32)
        tau = 1.0 + log_alpha * tl.log(tl.maximum(tl.div_rn(pos + 1.0, log_n_floor), 1.0))
        g = dy * tau
    else:
        g = dy

    x = tl.load(x_ptr + row * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        v = x * sc
    else:
        v = x

    norm = tl.load(norm_ptr + row).to(tl.float32)
    ratio = tl.div_rn(threshold, norm + 1e-6)
    clipped = ratio < 1.0
    dot = tl.sum(g * v, axis=0)
    # In the clipped region: d(v * T/(r+eps))/dv = ratio * g - (ratio / (r * (r + eps))) * <g, v> * v.
    denom = tl.maximum(norm * (norm + 1e-6), 1e-12)
    dv_clipped = ratio * g - tl.div_rn(ratio, denom) * dot * v
    dv = tl.where(clipped, dv_clipped, g)

    dx = dv * sc if HAS_SCALE else dv
    tl.store(dx_ptr + row * head_dim + d_offs, dx, mask=d_mask)


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        batch_size, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch_size * seq_len * num_heads
        block_d = triton.next_power_of_2(head_dim)
        has_scale = scale is not None
        has_log_scale = position_ids is not None and log_alpha != 0.0
        scale_c = scale.contiguous() if has_scale else x_c
        pos_c = position_ids.contiguous() if has_log_scale else x_c
        pos_rows = int(position_ids.shape[0]) if has_log_scale else 1

        out = torch.empty_like(x_c)
        norms = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        if n_rows > 0 and head_dim > 0:
            _l2_clip_fwd_kernel[(n_rows,)](
                x_c,
                scale_c,
                pos_c,
                out,
                norms,
                seq_len,
                num_heads,
                head_dim,
                pos_rows,
                float(threshold),
                float(log_alpha),
                float(log_n_floor),
                BLOCK_D=block_d,
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log_scale,
            )

        ctx.has_scale = has_scale
        ctx.has_log_scale = has_log_scale
        ctx.threshold = float(threshold)
        ctx.log_alpha = float(log_alpha)
        ctx.log_n_floor = float(log_n_floor)
        ctx.block_d = block_d
        ctx.pos_rows = pos_rows
        ctx.save_for_backward(x_c, scale_c if has_scale else None, pos_c if has_log_scale else None, norms)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, scale_c, pos_c, norms = ctx.saved_tensors
        dy = grad_out.contiguous()
        batch_size, seq_len, num_heads, head_dim = dy.shape
        n_rows = batch_size * seq_len * num_heads

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(dy)
            if n_rows > 0 and head_dim > 0:
                _l2_clip_bwd_dx_kernel[(n_rows,)](
                    dy,
                    x_c,
                    scale_c if ctx.has_scale else dy,
                    pos_c if ctx.has_log_scale else dy,
                    norms,
                    dx,
                    seq_len,
                    num_heads,
                    head_dim,
                    ctx.pos_rows,
                    ctx.threshold,
                    ctx.log_alpha,
                    ctx.log_n_floor,
                    BLOCK_D=ctx.block_d,
                    HAS_SCALE=ctx.has_scale,
                    HAS_LOG_SCALE=ctx.has_log_scale,
                )

        d_scale = None
        if ctx.has_scale and ctx.needs_input_grad[1]:
            g = dy.float()
            if ctx.has_log_scale:
                tau = 1.0 + ctx.log_alpha * torch.log(((pos_c + 1).float() / ctx.log_n_floor).clamp(min=1.0))
                g = g * tau[..., None, None]
            v = x_c.float() * scale_c.float()
            r = norms.view(batch_size, seq_len, num_heads, 1)
            ratio = ctx.threshold / (r + 1e-6)
            clipped = ratio < 1.0
            dot = (g * v).sum(dim=-1, keepdim=True)
            denom = (r * (r + 1e-6)).clamp(min=1e-12)
            dv = torch.where(clipped, ratio * g - (ratio / denom) * dot * v, g)
            d_scale = (dv * x_c.float()).sum(dim=(0, 1)).to(scale_c.dtype)

        return dx, d_scale, None, None, None, None


def fused_l2_clip(
    hidden_states: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    threshold: float,
    log_alpha: float = 0.0,
    log_n_floor: float = 1.0,
) -> torch.Tensor:
    """Unified fused Triton ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip``."""
    return _FusedL2Clip.apply(hidden_states, scale, position_ids, threshold, log_alpha, log_n_floor)


# ---------------------------------------------------------------------------
# P4: Fused o_proj Sigmoid Gate + Multiply
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_mul_fwd_kernel(attn_ptr, gate_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    a = tl.load(attn_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, a * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_mul_bwd_kernel(
    dout_ptr, attn_ptr, gate_ptr, d_attn_ptr, d_gate_ptr, n_elements, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(attn_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(d_attn_ptr + offs, dout * s, mask=mask)
    tl.store(d_gate_ptr + offs, dout * a * s * (1.0 - s), mask=mask)


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        a_c = attn_output.contiguous()
        g_c = gate_logits.contiguous()
        out = torch.empty_like(a_c)
        n_el = a_c.numel()
        if n_el > 0:
            _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(n_el, _ELEM_BLOCK),)](a_c, g_c, out, n_el, BLOCK=_ELEM_BLOCK)
        ctx.save_for_backward(a_c, g_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_c, g_c = ctx.saved_tensors
        dout = grad_out.contiguous()
        d_a = torch.empty_like(a_c)
        d_g = torch.empty_like(g_c)
        n_el = a_c.numel()
        if n_el > 0:
            _sigmoid_gate_mul_bwd_kernel[(triton.cdiv(n_el, _ELEM_BLOCK),)](
                dout, a_c, g_c, d_a, d_g, n_el, BLOCK=_ELEM_BLOCK
            )
        return d_a, d_g


def fused_sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``(attn_output.float() * sigmoid(gate_logits.float())).to(attn_output.dtype)`` in one Triton pass."""
    return _FusedSigmoidGateMul.apply(attn_output, gate_logits)


# ---------------------------------------------------------------------------
# P4: Fused LoRA Scaled Addmm (base + scaling * (h_a @ B.T))
# ---------------------------------------------------------------------------


class _FusedLoraScaledAddmm(torch.autograd.Function):
    """Fuses ``lora_B`` GEMM + ``* scaling`` + ``+ base_out`` into one cuBLAS ``torch.addmm`` epilogue."""

    @staticmethod
    def forward(ctx, base_out: torch.Tensor, h_a: torch.Tensor, lora_b_weight: torch.Tensor, scaling: float):
        orig_shape = base_out.shape
        out_features = orig_shape[-1]
        base_2d = base_out.reshape(-1, out_features)
        h_a_2d = h_a.reshape(-1, h_a.shape[-1])
        b_w = lora_b_weight
        if h_a_2d.dtype != base_2d.dtype:
            h_a_2d = h_a_2d.to(base_2d.dtype)
        if b_w.dtype != base_2d.dtype:
            b_w = b_w.to(base_2d.dtype)
        out = torch.addmm(base_2d, h_a_2d, b_w.t(), beta=1.0, alpha=float(scaling))
        ctx.scaling = float(scaling)
        ctx.h_a_shape = h_a.shape
        ctx.h_a_dtype = h_a.dtype
        ctx.b_dtype = lora_b_weight.dtype
        ctx.save_for_backward(h_a_2d, b_w)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_a_2d, b_w = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        d_base = grad_out if ctx.needs_input_grad[0] else None
        d_h_a = None
        if ctx.needs_input_grad[1]:
            d_h_a = (g_2d @ b_w).mul_(ctx.scaling).to(ctx.h_a_dtype).view(ctx.h_a_shape)
        d_b = None
        if ctx.needs_input_grad[2]:
            d_b = (g_2d.t() @ h_a_2d).mul_(ctx.scaling).to(ctx.b_dtype)
        return d_base, d_h_a, d_b, None


def fused_lora_scaled_addmm(
    base_out: torch.Tensor, h_a: torch.Tensor, lora_b_weight: torch.Tensor, scaling: float
) -> torch.Tensor:
    """Compute ``base_out + scaling * F.linear(h_a, lora_b_weight)`` via a single ``torch.addmm``."""
    return _FusedLoraScaledAddmm.apply(base_out, h_a, lora_b_weight, scaling)


# ---------------------------------------------------------------------------
# P5: Fused Sigmoid Top-K Router Renorm + Atomic-Free Backward
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["num_experts", "routed_scaling_factor"])
def _sigmoid_topk_renorm_fwd_kernel(
    logits_ptr,
    indices_ptr,
    weights_ptr,
    num_experts,
    routed_scaling_factor,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, K_PAD).to(tl.int64)
    k_mask = k < TOP_K

    idx = tl.load(indices_ptr + row * TOP_K + k, mask=k_mask, other=0).to(tl.int64)
    z = tl.load(logits_ptr + row * num_experts + idx, mask=k_mask, other=0.0).to(tl.float32)
    s = tl.where(k_mask, tl.sigmoid(z), 0.0)
    denom = tl.sum(s, axis=0) + NORM_EPS
    w = tl.div_rn(s, denom) * routed_scaling_factor
    tl.store(weights_ptr + row * TOP_K + k, w, mask=k_mask)


@triton.jit(do_not_specialize=["num_experts", "routed_scaling_factor"])
def _sigmoid_topk_renorm_bwd_kernel(
    d_weights_ptr,
    logits_ptr,
    indices_ptr,
    d_logits_ptr,
    num_experts,
    routed_scaling_factor,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, K_PAD).to(tl.int64)
    k_mask = k < TOP_K

    idx = tl.load(indices_ptr + row * TOP_K + k, mask=k_mask, other=0).to(tl.int64)
    z = tl.load(logits_ptr + row * num_experts + idx, mask=k_mask, other=0.0).to(tl.float32)
    dw = tl.load(d_weights_ptr + row * TOP_K + k, mask=k_mask, other=0.0).to(tl.float32)

    s = tl.where(k_mask, tl.sigmoid(z), 0.0)
    denom = tl.sum(s, axis=0) + NORM_EPS
    inv_denom = tl.div_rn(1.0, denom)
    dot = tl.sum(dw * s, axis=0)
    ds = (routed_scaling_factor * inv_denom) * (dw - dot * inv_denom)
    dz = ds * s * (1.0 - s)
    # topk indices per row are distinct -> atomic-free scatter into zero-initialized d_logits.
    tl.store(d_logits_ptr + row * num_experts + idx, dz, mask=k_mask)


class _FusedSigmoidTopKRenorm(torch.autograd.Function):
    """Fuses ``sigmoid -> gather(topk) -> renorm -> scale`` and its sparse backward without autograd intermediate graphs."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, topk_indices: torch.Tensor, routed_scaling_factor: float) -> torch.Tensor:
        logits_c = logits.contiguous()
        idx_c = topk_indices.contiguous()
        n_rows, num_experts = logits_c.shape
        top_k = idx_c.shape[1]
        k_pad = triton.next_power_of_2(top_k)

        weights = torch.empty((n_rows, top_k), device=logits_c.device, dtype=torch.float32)
        if n_rows > 0:
            _sigmoid_topk_renorm_fwd_kernel[(n_rows,)](
                logits_c,
                idx_c,
                weights,
                num_experts,
                float(routed_scaling_factor),
                TOP_K=top_k,
                K_PAD=k_pad,
                NORM_EPS=_TOPK_WEIGHT_NORM_EPS,
            )

        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.top_k = top_k
        ctx.k_pad = k_pad
        ctx.save_for_backward(logits_c, idx_c)
        return weights

    @staticmethod
    def backward(ctx, grad_weights: torch.Tensor):
        logits_c, idx_c = ctx.saved_tensors
        dw = grad_weights.contiguous()
        n_rows, num_experts = logits_c.shape
        d_logits = torch.zeros_like(logits_c, dtype=torch.float32)
        if n_rows > 0:
            _sigmoid_topk_renorm_bwd_kernel[(n_rows,)](
                dw,
                logits_c,
                idx_c,
                d_logits,
                num_experts,
                ctx.routed_scaling_factor,
                TOP_K=ctx.top_k,
                K_PAD=ctx.k_pad,
                NORM_EPS=_TOPK_WEIGHT_NORM_EPS,
            )
        return d_logits.to(logits_c.dtype), None, None


def fused_sigmoid_topk_renorm(
    logits: torch.Tensor, topk_indices: torch.Tensor, routed_scaling_factor: float
) -> torch.Tensor:
    """``sigmoid(logits).gather(1, idx)`` renormalized by ``sum + 1e-20`` and scaled by ``routed_scaling_factor``."""
    return _FusedSigmoidTopKRenorm.apply(logits, topk_indices, routed_scaling_factor)
