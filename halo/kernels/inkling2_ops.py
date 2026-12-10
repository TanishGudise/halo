"""Fused Triton kernels for Inkling 2 / Inkling-2-Mini Wave 2: ``MessageGate`` dual-norm-cat and tanh-mix (P3),
``L2Clip``/``LogScaledL2Clip``, ``o_proj`` sigmoid gate, LoRA scaled ``addmm`` (P4), and sigmoid top-k router renorm (P5)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TOPK_WEIGHT_NORM_EPS = 1e-20
_ELEM_BLOCK = 256
_MSG_GATE_BLOCK = 1024
_GATE_BLOCK = 1024
_NORM_BLOCK = 256
_DUAL_NORM_SINGLE_PASS_MAX_H = 4096
# Elements one L2Clip program covers: rows of a head each, so a 16-wide head takes 64 rows a program and a 128-wide one
# 8. At 2048 elements (16 rows x 128), live x/v/sc/g/dv fp32 tiles overflowed the 255-reg RF and spilled 124-280 B/CTA
# on sm_90a; 1024 elements eliminates all spills while keeping 128-bit v4.b32 streaming loads/stores.
_L2_CLIP_TILE = 1024


def _strided_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` as ``[rows, width]`` with unit column stride and evenly strided rows, copied only when it has no such
    view. The loop's messages arrive as slices of a ``[batch, seq, 4, hidden]`` tensor, rows four widths apart, and the
    projections' gate as a slice of their packed output: ``.contiguous()`` copied them, about 53 ms a step at 4096x5."""
    width = tensor.shape[-1]
    if tensor.stride(-1) == 1:
        try:
            return tensor.view(-1, width)
        except RuntimeError:
            pass
    return tensor.contiguous().view(-1, width)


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
    h_stride,
    m_stride,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    h_base = row * h_stride
    m_base = row * m_stride
    out_base = row * (2 * HIDDEN_SIZE)
    inv_h = float(HIDDEN_SIZE)

    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN_SIZE
        hv = tl.load(h_ptr + h_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        mv = tl.load(m_ptr + m_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd_h = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(hv * hv, axis=0), inv_h) + eps))
        rstd_m = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(mv * mv, axis=0), inv_h) + eps))
        tl.store(rstd_h_ptr + row, rstd_h)
        tl.store(rstd_m_ptr + row, rstd_m)
        tl.store(out_ptr + out_base + cols, hv * rstd_h, mask=mask, eviction_policy="evict_first")
        tl.store(out_ptr + out_base + HIDDEN_SIZE + cols, mv * rstd_m, mask=mask, eviction_policy="evict_first")
        return

    ss_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
    ss_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, HIDDEN_SIZE, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN_SIZE
        hv = tl.load(h_ptr + h_base + cols, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + m_base + cols, mask=mask, other=0.0).to(tl.float32)
        ss_h += hv * hv
        ss_m += mv * mv

    rstd_h = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(ss_h, axis=0), inv_h) + eps))
    rstd_m = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(ss_m, axis=0), inv_h) + eps))
    tl.store(rstd_h_ptr + row, rstd_h)
    tl.store(rstd_m_ptr + row, rstd_m)

    for start in range(0, HIDDEN_SIZE, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN_SIZE
        hv = tl.load(h_ptr + h_base + cols, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + m_base + cols, mask=mask, other=0.0).to(tl.float32)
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
    h_stride,
    m_stride,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = row * HIDDEN_SIZE
    h_base = row * h_stride
    m_base = row * m_stride
    out_base = row * (2 * HIDDEN_SIZE)

    rstd_h = tl.load(rstd_h_ptr + row).to(tl.float32)
    rstd_m = tl.load(rstd_m_ptr + row).to(tl.float32)
    inv_n = tl.div_rn(1.0, float(HIDDEN_SIZE))

    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN_SIZE
        gh = tl.load(dout_ptr + out_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gm = tl.load(dout_ptr + out_base + HIDDEN_SIZE + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        hv = tl.load(h_ptr + h_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        mv = tl.load(m_ptr + m_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        scale_h = tl.sum(gh * hv, axis=0) * rstd_h * rstd_h * inv_n
        scale_m = tl.sum(gm * mv, axis=0) * rstd_m * rstd_m * inv_n
        tl.store(dh_ptr + in_base + cols, rstd_h * (gh - hv * scale_h), mask=mask, eviction_policy="evict_first")
        tl.store(dm_ptr + in_base + cols, rstd_m * (gm - mv * scale_m), mask=mask, eviction_policy="evict_first")
        return

    dot_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dot_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, HIDDEN_SIZE, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN_SIZE
        gh = tl.load(dout_ptr + out_base + cols, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(dout_ptr + out_base + HIDDEN_SIZE + cols, mask=mask, other=0.0).to(tl.float32)
        hv = tl.load(h_ptr + h_base + cols, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + m_base + cols, mask=mask, other=0.0).to(tl.float32)
        dot_h += gh * hv
        dot_m += gm * mv

    scale_h = tl.sum(dot_h, axis=0) * rstd_h * rstd_h * inv_n
    scale_m = tl.sum(dot_m, axis=0) * rstd_m * rstd_m * inv_n

    for start in range(0, HIDDEN_SIZE, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < HIDDEN_SIZE
        gh = tl.load(dout_ptr + out_base + cols, mask=mask, other=0.0).to(tl.float32)
        gm = tl.load(dout_ptr + out_base + HIDDEN_SIZE + cols, mask=mask, other=0.0).to(tl.float32)
        hv = tl.load(h_ptr + h_base + cols, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + m_base + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + in_base + cols, rstd_h * (gh - hv * scale_h), mask=mask)
        tl.store(dm_ptr + in_base + cols, rstd_m * (gm - mv * scale_m), mask=mask)


def _dual_norm_launch_cfg(hidden_size: int) -> tuple[int, bool, int]:
    if hidden_size <= _DUAL_NORM_SINGLE_PASS_MAX_H:
        block_h = max(64, triton.next_power_of_2(hidden_size))
        num_warps = 8 if block_h >= 2048 else 4
        return block_h, True, num_warps
    return _NORM_BLOCK, False, 4


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        h_2d = _strided_rows(hidden_states)
        m_2d = _strided_rows(message)
        n_rows = h_2d.shape[0]
        out = torch.empty((n_rows, 2 * hidden_size), device=h_2d.device, dtype=out_dtype)
        rstd_h = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden_size > 0:
            block_h, single_pass, num_warps = _dual_norm_launch_cfg(hidden_size)
            _dual_rms_norm_cat_fwd_kernel[(n_rows,)](
                h_2d, m_2d, out, rstd_h, rstd_m, float(eps), h_2d.stride(0), m_2d.stride(0),
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, SINGLE_PASS=single_pass, num_warps=num_warps,
            )  # fmt: skip
        ctx.save_for_backward(h_2d, m_2d, rstd_h, rstd_m)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], 2 * hidden_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, rstd_h, rstd_m = ctx.saved_tensors
        n_rows, hidden_size = h_2d.shape
        dout = grad_out.contiguous().view(n_rows, 2 * hidden_size)
        dh = torch.empty((n_rows, hidden_size), device=h_2d.device, dtype=h_2d.dtype)
        dm = torch.empty((n_rows, hidden_size), device=m_2d.device, dtype=m_2d.dtype)
        if n_rows > 0 and hidden_size > 0:
            block_h, single_pass, num_warps = _dual_norm_launch_cfg(hidden_size)
            _dual_rms_norm_cat_bwd_kernel[(n_rows,)](
                dout, h_2d, m_2d, rstd_h, rstd_m, dh, dm, h_2d.stride(0), m_2d.stride(0),
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, SINGLE_PASS=single_pass, num_warps=num_warps,
            )  # fmt: skip
        return dh.view(ctx.orig_shape), dm.view(ctx.orig_shape), None, None


def fused_dual_rms_norm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``torch.cat([rmsnorm(h), rmsnorm(m)], dim=-1).to(out_dtype)`` in one Triton pass."""
    return _FusedDualRMSNormCat.apply(hidden_states, message, eps, out_dtype)


# ---------------------------------------------------------------------------
# P3: Fused tanh + MessageGate Mix
# ---------------------------------------------------------------------------


@triton.jit
def _message_gate_mix_fwd_kernel(
    raw_gates_ptr,
    h_ptr,
    m_ptr,
    out_ptr,
    hidden_size,
    h_stride,
    m_stride,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden_size
    base_h = row * hidden_size + cols
    base_g = row * (2 * hidden_size) + cols

    raw_fg = tl.load(raw_gates_ptr + base_g, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    raw_mg = tl.load(raw_gates_ptr + base_g + hidden_size, mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    hv = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    mv = tl.load(m_ptr + row * m_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    fg = 2.0 * tl.sigmoid(2.0 * raw_fg) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * raw_mg) - 1.0
    out = (1.0 - fg) * hv + mg * mv
    tl.store(out_ptr + base_h, out, mask=mask, eviction_policy="evict_first")


@triton.jit
def _message_gate_mix_bwd_kernel(
    dout_ptr,
    raw_gates_ptr,
    h_ptr,
    m_ptr,
    d_raw_gates_ptr,
    dh_ptr,
    dm_ptr,
    hidden_size,
    h_stride,
    m_stride,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden_size
    base_h = row * hidden_size + cols
    base_g = row * (2 * hidden_size) + cols

    dout = tl.load(dout_ptr + base_h, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    raw_fg = tl.load(raw_gates_ptr + base_g, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    raw_mg = tl.load(raw_gates_ptr + base_g + hidden_size, mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    hv = tl.load(h_ptr + row * h_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    mv = tl.load(m_ptr + row * m_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    fg = 2.0 * tl.sigmoid(2.0 * raw_fg) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * raw_mg) - 1.0

    tl.store(dh_ptr + base_h, dout * (1.0 - fg), mask=mask, eviction_policy="evict_first")
    tl.store(dm_ptr + base_h, dout * mg, mask=mask, eviction_policy="evict_first")
    tl.store(d_raw_gates_ptr + base_g, -dout * hv * (1.0 - fg * fg), mask=mask, eviction_policy="evict_first")
    tl.store(
        d_raw_gates_ptr + base_g + hidden_size, dout * mv * (1.0 - mg * mg), mask=mask, eviction_policy="evict_first"
    )


class _FusedMessageGateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_gates: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        g_2d = raw_gates.contiguous().view(-1, 2 * hidden_size)
        h_2d = _strided_rows(hidden_states)
        m_2d = _strided_rows(message)
        n_rows = h_2d.shape[0]
        # Upstream Inkling2LoopMessageGate returns fp32.
        out = torch.empty((n_rows, hidden_size), device=h_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden_size > 0:
            block_h = _MSG_GATE_BLOCK if hidden_size >= _MSG_GATE_BLOCK else _ELEM_BLOCK
            grid = (n_rows, triton.cdiv(hidden_size, block_h))
            _message_gate_mix_fwd_kernel[grid](
                g_2d, h_2d, m_2d, out, hidden_size, h_2d.stride(0), m_2d.stride(0), BLOCK_H=block_h, num_warps=4
            )
        ctx.save_for_backward(g_2d, h_2d, m_2d)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g_2d, h_2d, m_2d = ctx.saved_tensors
        n_rows, hidden_size = h_2d.shape
        dout = grad_out.contiguous().view(n_rows, hidden_size)
        dg = torch.empty_like(g_2d)
        dh = torch.empty((n_rows, hidden_size), device=h_2d.device, dtype=h_2d.dtype)
        dm = torch.empty((n_rows, hidden_size), device=m_2d.device, dtype=m_2d.dtype)
        if n_rows > 0 and hidden_size > 0:
            block_h = _MSG_GATE_BLOCK if hidden_size >= _MSG_GATE_BLOCK else _ELEM_BLOCK
            grid = (n_rows, triton.cdiv(hidden_size, block_h))
            _message_gate_mix_bwd_kernel[grid](
                dout, g_2d, h_2d, m_2d, dg, dh, dm, hidden_size, h_2d.stride(0), m_2d.stride(0),
                BLOCK_H=block_h, num_warps=4,
            )  # fmt: skip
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
    do_not_specialize=[
        "n_rows",
        "seq_len",
        "num_heads",
        "head_dim_units",
        "pos_rows",
        "threshold",
        "log_alpha",
        "log_n_floor",
    ]
)
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    n_rows,
    seq_len,
    num_heads,
    head_dim_units,
    pos_rows,
    threshold,
    log_alpha,
    log_n_floor,
    ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
    EXACT_D: tl.constexpr = False,
):
    """``ROWS`` heads a program, each normalized on its own: a head's sum of squares reduces along its row only."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
    row_mask = rows < n_rows
    head_dim = head_dim_units * STRIDE_SCALE
    h = rows % num_heads
    tok = rows // num_heads
    b = tok // seq_len
    s = tok % seq_len

    d_offs = tl.arange(0, BLOCK_D)
    mask = row_mask[:, None] if EXACT_D else (row_mask[:, None] & (d_offs < head_dim)[None, :])

    x = tl.load(
        x_ptr + rows[:, None] * head_dim + d_offs[None, :],
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h[:, None] * head_dim + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        v = x * sc
    else:
        v = x

    norm = tl.sqrt_rn(tl.sum(v * v, axis=1))
    tl.store(norm_ptr + rows, norm, mask=row_mask)
    clip = tl.minimum(tl.div_rn(threshold, norm + 1e-6), 1.0)
    y = v * clip[:, None]

    if HAS_LOG_SCALE:
        pos_b = b * (pos_rows > 1).to(tl.int64)
        pos = tl.load(pos_ptr + pos_b * seq_len + s, mask=row_mask, other=0).to(tl.float32)
        tau = 1.0 + log_alpha * tl.log(tl.maximum(tl.div_rn(pos + 1.0, log_n_floor), 1.0))
        y = y * tau[:, None]

    tl.store(
        out_ptr + rows[:, None] * head_dim + d_offs[None, :],
        y,
        mask=mask,
        eviction_policy="evict_first",
    )


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "seq_len",
        "num_heads",
        "head_dim_units",
        "pos_rows",
        "threshold",
        "log_alpha",
        "log_n_floor",
    ]
)
def _l2_clip_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    scale_ptr,
    pos_ptr,
    norm_ptr,
    dx_ptr,
    n_rows,
    seq_len,
    num_heads,
    head_dim_units,
    pos_rows,
    threshold,
    log_alpha,
    log_n_floor,
    ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
    EXACT_D: tl.constexpr = False,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
    row_mask = rows < n_rows
    head_dim = head_dim_units * STRIDE_SCALE
    h = rows % num_heads
    tok = rows // num_heads
    b = tok // seq_len
    s = tok % seq_len

    d_offs = tl.arange(0, BLOCK_D)
    mask = row_mask[:, None] if EXACT_D else (row_mask[:, None] & (d_offs < head_dim)[None, :])
    offs = rows[:, None] * head_dim + d_offs[None, :]

    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if HAS_LOG_SCALE:
        pos_b = b * (pos_rows > 1).to(tl.int64)
        pos = tl.load(pos_ptr + pos_b * seq_len + s, mask=row_mask, other=0).to(tl.float32)
        tau = 1.0 + log_alpha * tl.log(tl.maximum(tl.div_rn(pos + 1.0, log_n_floor), 1.0))
        g = dy * tau[:, None]
    else:
        g = dy

    x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h[:, None] * head_dim + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        v = x * sc
    else:
        v = x

    norm = tl.load(norm_ptr + rows, mask=row_mask, other=1.0).to(tl.float32)
    ratio = tl.div_rn(threshold, norm + 1e-6)
    clipped = ratio < 1.0
    dot = tl.sum(g * v, axis=1)
    # In the clipped region: d(v * T/(r+eps))/dv = ratio * g - (ratio / (r * (r + eps))) * <g, v> * v.
    denom = tl.maximum(norm * (norm + 1e-6), 1e-12)
    dv_clipped = ratio[:, None] * g - (tl.div_rn(ratio, denom) * dot)[:, None] * v
    dv = tl.where(clipped[:, None], dv_clipped, g)

    dx = dv * sc if HAS_SCALE else dv
    tl.store(dx_ptr + offs, dx, mask=mask, eviction_policy="evict_first")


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
        rows_per_program = max(1, _L2_CLIP_TILE // block_d)
        stride_scale = 8 if head_dim % 8 == 0 else 1
        exact_d = head_dim == block_d
        has_scale = scale is not None
        has_log_scale = position_ids is not None and log_alpha != 0.0
        scale_c = scale.contiguous() if has_scale else x_c
        pos_c = position_ids.contiguous() if has_log_scale else x_c
        pos_rows = int(position_ids.shape[0]) if has_log_scale else 1

        out = torch.empty_like(x_c)
        norms = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        if n_rows > 0 and head_dim > 0:
            _l2_clip_fwd_kernel[(triton.cdiv(n_rows, rows_per_program),)](
                x_c,
                scale_c,
                pos_c,
                out,
                norms,
                n_rows,
                seq_len,
                num_heads,
                head_dim // stride_scale,
                pos_rows,
                float(threshold),
                float(log_alpha),
                float(log_n_floor),
                ROWS=rows_per_program,
                BLOCK_D=block_d,
                HAS_SCALE=has_scale,
                HAS_LOG_SCALE=has_log_scale,
                STRIDE_SCALE=stride_scale,
                EXACT_D=exact_d,
            )

        ctx.has_scale = has_scale
        ctx.has_log_scale = has_log_scale
        ctx.threshold = float(threshold)
        ctx.log_alpha = float(log_alpha)
        ctx.log_n_floor = float(log_n_floor)
        ctx.block_d = block_d
        ctx.rows_per_program = rows_per_program
        ctx.stride_scale = stride_scale
        ctx.exact_d = exact_d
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
                _l2_clip_bwd_dx_kernel[(triton.cdiv(n_rows, ctx.rows_per_program),)](
                    dy,
                    x_c,
                    scale_c if ctx.has_scale else dy,
                    pos_c if ctx.has_log_scale else dy,
                    norms,
                    dx,
                    n_rows,
                    seq_len,
                    num_heads,
                    head_dim // ctx.stride_scale,
                    ctx.pos_rows,
                    ctx.threshold,
                    ctx.log_alpha,
                    ctx.log_n_floor,
                    ROWS=ctx.rows_per_program,
                    BLOCK_D=ctx.block_d,
                    HAS_SCALE=ctx.has_scale,
                    HAS_LOG_SCALE=ctx.has_log_scale,
                    STRIDE_SCALE=ctx.stride_scale,
                    EXACT_D=ctx.exact_d,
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


@triton.jit(do_not_specialize=["width_units", "gate_stride_units"])
def _sigmoid_gate_mul_fwd_kernel(
    attn_ptr,
    gate_ptr,
    out_ptr,
    width_units,
    gate_stride_units,
    BLOCK: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    width = width_units * STRIDE_SCALE
    gate_stride = gate_stride_units * STRIDE_SCALE
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    a = tl.load(attn_ptr + row * width + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(gate_ptr + row * gate_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    tl.store(out_ptr + row * width + cols, a * tl.sigmoid(g), mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["width_units", "gate_stride_units"])
def _sigmoid_gate_mul_bwd_kernel(
    dout_ptr,
    attn_ptr,
    gate_ptr,
    d_attn_ptr,
    d_gate_ptr,
    width_units,
    gate_stride_units,
    BLOCK: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    width = width_units * STRIDE_SCALE
    gate_stride = gate_stride_units * STRIDE_SCALE
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    offs = row * width + cols
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    a = tl.load(attn_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    g = tl.load(gate_ptr + row * gate_stride + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    s = tl.sigmoid(g)
    tl.store(d_attn_ptr + offs, dout * s, mask=mask, eviction_policy="evict_first")
    tl.store(d_gate_ptr + offs, dout * a * s * (1.0 - s), mask=mask, eviction_policy="evict_first")


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        width = attn_output.shape[-1]
        a_2d = attn_output.contiguous().view(-1, width)
        # The gate is a slice of the packed projection's output: its rows are read a full packed row apart.
        g_2d = _strided_rows(gate_logits)
        out = torch.empty_like(a_2d)
        n_rows = a_2d.shape[0]
        gate_stride = g_2d.stride(0)
        stride_scale = (
            8
            if (width % 8 == 0 and gate_stride % 8 == 0 and a_2d.data_ptr() % 16 == 0 and g_2d.data_ptr() % 16 == 0)
            else 1
        )
        block = _GATE_BLOCK if width >= _GATE_BLOCK else _ELEM_BLOCK
        if n_rows > 0 and width > 0:
            grid = (n_rows, triton.cdiv(width, block))
            _sigmoid_gate_mul_fwd_kernel[grid](
                a_2d,
                g_2d,
                out,
                width // stride_scale,
                gate_stride // stride_scale,
                BLOCK=block,
                STRIDE_SCALE=stride_scale,
            )
        ctx.save_for_backward(a_2d, g_2d)
        ctx.shapes = (attn_output.shape, gate_logits.shape)
        ctx.stride_scale = stride_scale
        ctx.block = block
        return out.view(attn_output.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, g_2d = ctx.saved_tensors
        n_rows, width = a_2d.shape
        dout = grad_out.contiguous().view(n_rows, width)
        d_a = torch.empty_like(a_2d)
        d_g = torch.empty((n_rows, width), device=g_2d.device, dtype=g_2d.dtype)
        gate_stride = g_2d.stride(0)
        stride_scale = ctx.stride_scale if dout.data_ptr() % 16 == 0 else 1
        if n_rows > 0 and width > 0:
            grid = (n_rows, triton.cdiv(width, ctx.block))
            _sigmoid_gate_mul_bwd_kernel[grid](
                dout,
                a_2d,
                g_2d,
                d_a,
                d_g,
                width // stride_scale,
                gate_stride // stride_scale,
                BLOCK=ctx.block,
                STRIDE_SCALE=stride_scale,
            )
        attn_shape, gate_shape = ctx.shapes
        return d_a.view(attn_shape), d_g.view(gate_shape)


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


# ---------------------------------------------------------------------------
# Attention sink epilogue backward (``_SinkScaledTransposed`` in inkling2_relative_flex)
# ---------------------------------------------------------------------------

_SINK_ROWS = 16


@triton.jit
def _round_to_bf16(x):
    """fp32 to bf16 rounding to nearest, ties to even, by bits: the GPU's cast, and what the interpreter's truncating
    cast is not."""
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + (((bits >> 16) & 1) + 0x7FFF)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True).to(tl.bfloat16)


@triton.jit(do_not_specialize=["heads", "length"])
def _sink_scaled_bwd_kernel(
    grad_ptr,
    out_ptr,
    share_ptr,
    d_out_ptr,
    d_share_ptr,
    heads,
    length,
    g_sb,
    g_ss,
    g_sh,
    o_sb,
    o_sh,
    o_ss,
    s_sb,
    s_sh,
    s_ss,
    HEAD_DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    """One ``(batch, head)`` and ``ROWS`` queries: ``d_out = bf16(grad * share)`` into ``[batch, heads, q_len,
    head_dim]`` contiguous, ``d_share = sum(grad * out)`` over the head width, both in fp32."""
    pid = tl.program_id(0).to(tl.int64)
    batch, head = pid // heads, pid % heads
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, HEAD_DIM)
    in_rows = rows < length
    mask = in_rows[:, None]
    grad = tl.load(
        grad_ptr + batch * g_sb + head * g_sh + rows[:, None] * g_ss + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    out = tl.load(out_ptr + batch * o_sb + head * o_sh + rows[:, None] * o_ss + cols[None, :], mask=mask, other=0.0)
    share = tl.load(share_ptr + batch * s_sb + head * s_sh + rows * s_ss, mask=in_rows, other=0.0)
    d_out = _round_to_bf16(grad * share[:, None])
    base = (batch * heads + head) * length
    tl.store(d_out_ptr + (base + rows[:, None]) * HEAD_DIM + cols[None, :], d_out, mask=mask)
    tl.store(d_share_ptr + base + rows, tl.sum(grad * out.to(tl.float32), axis=1), mask=in_rows)


def sink_scaled_backward(
    grad: torch.Tensor, out: torch.Tensor, share: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``grad`` ``[batch, q_len, heads, head_dim]``, ``out`` ``[batch, heads, q_len, head_dim]`` bf16 and ``share``
    ``[batch, heads, q_len]`` fp32: ``(d_out, d_share)`` in one pass, ``d_out`` contiguous as the FlexAttention backward
    reads it. None where the kernel does not apply (off CUDA outside the interpreter, another dtype, a head width
    that is not a power of two)."""
    import os  # noqa: PLC0415

    batch, length, heads, head_dim = grad.shape
    if (
        not (grad.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
        or out.dtype != torch.bfloat16
        or grad.dtype != torch.bfloat16
        or share.dtype != torch.float32
        or head_dim & (head_dim - 1)
        or head_dim > 256
        or grad.stride(-1) != 1
        or out.stride(-1) != 1
    ):
        return None
    d_out = torch.empty((batch, heads, length, head_dim), device=grad.device, dtype=out.dtype)
    d_share = torch.empty((batch, heads, length), device=grad.device, dtype=torch.float32)
    grid = (batch * heads, triton.cdiv(length, _SINK_ROWS))
    _sink_scaled_bwd_kernel[grid](
        grad, out, share, d_out, d_share, heads, length,
        grad.stride(0), grad.stride(1), grad.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        share.stride(0), share.stride(1), share.stride(2),
        HEAD_DIM=head_dim, ROWS=_SINK_ROWS, num_warps=4,
    )  # fmt: skip
    return d_out, d_share


# ---------------------------------------------------------------------------
# Wave 5: Fused fp32-RMSNorm + bf16 output cast (and bf16->fp32 fused backward)
# ---------------------------------------------------------------------------

_RMS_NORM_CAST_MAX_COLS = 8192


def _rms_norm_cast_warps(block_size: int) -> int:
    if block_size <= 1024:
        return 4
    if block_size <= 4096:
        return 8
    return 16


@triton.jit
def _rms_norm_cast_fwd_kernel(
    x_ptr,
    x_row_stride,
    w_ptr,
    y_ptr,
    y_row_stride,
    rstd_ptr,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x_f32 = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=0) / n_cols + eps)
    tl.store(rstd_ptr + row, rstd)

    w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x_f32 * rstd * w_f32).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row * y_row_stride + cols, y, mask=mask)


@triton.jit
def _rms_norm_cast_bwd_dx_kernel(
    dy_ptr,
    dy_row_stride,
    x_ptr,
    x_row_stride,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dx_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass dX for frozen weighted RMSNorm: reads bf16 dY directly and writes fp32 dX (zero dW overhead)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    dy_f32 = tl.load(dy_ptr + row * dy_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    x_f32 = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    m = dy_f32 * w_f32
    dot = tl.sum(m * x_f32, axis=0)
    dx = rstd * (m - x_f32 * (dot * rstd * rstd / n_cols))
    tl.store(dx_ptr + row * dx_row_stride + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rms_norm_cast_bwd_dx_dw_kernel(
    dy_ptr,
    dy_row_stride,
    x_ptr,
    x_row_stride,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dx_row_stride,
    dw_partials_ptr,
    dw_row_stride,
    n_rows,
    n_cols,
    rows_per_prog,
    BLOCK_SIZE: tl.constexpr,
):
    """Persistent dX + dW for trainable weighted RMSNorm reading bf16 dY directly."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, n_rows)
    inv_n_cols = 1.0 / n_cols

    for row in range(row_start, row_end):
        dy_f32 = tl.load(dy_ptr + row * dy_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        x_f32 = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)

        m = dy_f32 * w_f32
        dot = tl.sum(m * x_f32, axis=0)
        dx = rstd * (m - x_f32 * (dot * rstd * rstd * inv_n_cols))
        tl.store(dx_ptr + row * dx_row_stride + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        dw_acc += dy_f32 * (x_f32 * rstd)

    tl.store(dw_partials_ptr + pid * dw_row_stride + cols, dw_acc, mask=mask)


class _FusedRMSNormCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = _strided_rows(x)
        n_rows, n_cols = x_2d.shape
        block_size = triton.next_power_of_2(n_cols)
        num_warps = _rms_norm_cast_warps(block_size)

        y = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x_2d.device, dtype=torch.float32)
        if n_rows > 0 and n_cols > 0:
            _rms_norm_cast_fwd_kernel[(n_rows,)](
                x_2d,
                x_2d.stride(0),
                weight.contiguous(),
                y,
                y.stride(0),
                rstd,
                n_cols,
                float(eps),
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        dy_2d = grad_out.contiguous().view(n_rows, n_cols)
        dx = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype)
        dw = None
        if n_rows > 0 and n_cols > 0:
            if not ctx.needs_input_grad[1]:
                _rms_norm_cast_bwd_dx_kernel[(n_rows,)](
                    dy_2d,
                    dy_2d.stride(0),
                    x_2d,
                    x_2d.stride(0),
                    weight.contiguous(),
                    rstd,
                    dx,
                    dx.stride(0),
                    n_cols,
                    BLOCK_SIZE=ctx.block_size,
                    num_warps=ctx.num_warps,
                )
            else:
                programs = (
                    torch.cuda.get_device_properties(x_2d.device).multi_processor_count * 2 if x_2d.is_cuda else 4
                )
                active = max(1, min(n_rows, programs))
                rows_per_prog = (n_rows + active - 1) // active
                dw_partials = torch.empty((active, n_cols), device=weight.device, dtype=torch.float32)
                _rms_norm_cast_bwd_dx_dw_kernel[(active,)](
                    dy_2d,
                    dy_2d.stride(0),
                    x_2d,
                    x_2d.stride(0),
                    weight.contiguous(),
                    rstd,
                    dx,
                    dx.stride(0),
                    dw_partials,
                    dw_partials.stride(0),
                    n_rows,
                    n_cols,
                    rows_per_prog,
                    BLOCK_SIZE=ctx.block_size,
                    num_warps=ctx.num_warps,
                )
                dw = dw_partials.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.orig_shape), dw, None, None


def fused_rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """Weighted fp32 RMSNorm fused with cast to ``out_dtype`` (bf16), with single-pass frozen-weight backward."""
    return _FusedRMSNormCast.apply(x, weight, float(eps), out_dtype)
