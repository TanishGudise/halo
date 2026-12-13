"""Fused Triton kernels for Inkling 2 / Inkling-2-Mini Wave 2: ``MessageGate`` dual-norm-cat and tanh-mix (P3),
``L2Clip``/``LogScaledL2Clip``, ``o_proj`` sigmoid gate, LoRA scaled ``addmm`` (P4), and sigmoid top-k router renorm (P5)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.attention_residual import (
    get_query_residual_recipe,
    propagate_residual_recipes,
    reconstruct_attention_residual_query,
)
from halo.models.gradient_checkpointing import active_recompute_scope

_TOPK_WEIGHT_NORM_EPS = 1e-20
_ELEM_BLOCK = 256
_MSG_GATE_BLOCK = 1024
# Above the unified CUDA graph ceiling (8,192 tokens), drop fp32 h_2d/m_2d saves from MessageGate+RMSNorm
# (-54 to -72 KiB/tok per looped call) and reconstruct them in backward from AttentionResidual's already-saved
# (blocks, partial, rstd, weights) stack. Below this threshold unified graphs keep h_2d/m_2d with zero extra work.
_MSG_GATE_RECIPE_MIN_ROWS = 8192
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


@triton.jit(do_not_specialize=["eps", "h_stride_units", "m_stride_units"])
def _dual_rms_norm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    eps,
    h_stride_units,
    m_stride_units,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr = False,
    STRIDE_SCALE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    h_base = row * (h_stride_units * STRIDE_SCALE)
    m_base = row * (m_stride_units * STRIDE_SCALE)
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


@triton.jit(do_not_specialize=["h_stride_units", "m_stride_units"])
def _dual_rms_norm_cat_bwd_kernel(
    dout_ptr,
    h_ptr,
    m_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    dh_ptr,
    dm_ptr,
    h_stride_units,
    m_stride_units,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr = False,
    ACCUMULATE: tl.constexpr = False,
    STRIDE_SCALE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = row * HIDDEN_SIZE
    h_base = row * (h_stride_units * STRIDE_SCALE)
    m_base = row * (m_stride_units * STRIDE_SCALE)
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
        dh_val = rstd_h * (gh - hv * scale_h)
        dm_val = rstd_m * (gm - mv * scale_m)
        if ACCUMULATE:
            dh_val += tl.load(dh_ptr + in_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dm_val += tl.load(dm_ptr + in_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        tl.store(dh_ptr + in_base + cols, dh_val, mask=mask, eviction_policy="evict_first")
        tl.store(dm_ptr + in_base + cols, dm_val, mask=mask, eviction_policy="evict_first")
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
        dh_val = rstd_h * (gh - hv * scale_h)
        dm_val = rstd_m * (gm - mv * scale_m)
        if ACCUMULATE:
            dh_val += tl.load(dh_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
            dm_val += tl.load(dm_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + in_base + cols, dh_val, mask=mask)
        tl.store(dm_ptr + in_base + cols, dm_val, mask=mask)


def _dual_norm_launch_cfg(hidden_size: int) -> tuple[int, bool, int]:
    if hidden_size <= _DUAL_NORM_SINGLE_PASS_MAX_H:
        block_h = max(64, triton.next_power_of_2(hidden_size))
        num_warps = 8 if block_h >= 2048 else 4
        return block_h, True, num_warps
    return _NORM_BLOCK, False, 4


def _stride_scale_pair(h_2d: torch.Tensor, m_2d: torch.Tensor) -> int:
    """Return ``8`` when both row strides and pointers are 16-byte aligned (for fp32/bf16 ``v4.b32`` loads)."""
    if h_2d.stride(0) % 8 == 0 and m_2d.stride(0) % 8 == 0 and h_2d.data_ptr() % 16 == 0 and m_2d.data_ptr() % 16 == 0:
        return 8
    return 1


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
            ss = _stride_scale_pair(h_2d, m_2d)
            _dual_rms_norm_cat_fwd_kernel[(n_rows,)](
                h_2d, m_2d, out, rstd_h, rstd_m, float(eps), h_2d.stride(0) // ss, m_2d.stride(0) // ss,
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, SINGLE_PASS=single_pass, STRIDE_SCALE=ss,
                num_warps=num_warps,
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
            ss = _stride_scale_pair(h_2d, m_2d)
            _dual_rms_norm_cat_bwd_kernel[(n_rows,)](
                dout, h_2d, m_2d, rstd_h, rstd_m, dh, dm, h_2d.stride(0) // ss, m_2d.stride(0) // ss,
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, SINGLE_PASS=single_pass, STRIDE_SCALE=ss,
                num_warps=num_warps,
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


class _FusedMessageGate(torch.autograd.Function):
    """Single-autograd ``MessageGate``: fuses ``dual_rms_norm_cat``, ``down_proj``, packed ``forget/message`` GEMM, and
    ``message_gate_mix`` so backward accumulates ``dh``/``dm`` in-place inside ``_dual_rms_norm_cat_bwd_kernel`` without
    duplicate-input ``aten::add`` kernels or extra gradient allocations."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        down_weight: torch.Tensor,
        packed_gate_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        h_2d = _strided_rows(hidden_states)
        m_2d = _strided_rows(message)
        n_rows = h_2d.shape[0]
        down_dtype = down_weight.dtype
        gate_dtype = packed_gate_weight.dtype

        normed_cat = torch.empty((n_rows, 2 * hidden_size), device=h_2d.device, dtype=down_dtype)
        rstd_h = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden_size > 0:
            block_h, single_pass, num_warps = _dual_norm_launch_cfg(hidden_size)
            ss = _stride_scale_pair(h_2d, m_2d)
            _dual_rms_norm_cat_fwd_kernel[(n_rows,)](
                h_2d, m_2d, normed_cat, rstd_h, rstd_m, float(eps), h_2d.stride(0) // ss, m_2d.stride(0) // ss,
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, SINGLE_PASS=single_pass, STRIDE_SCALE=ss,
                num_warps=num_warps,
            )  # fmt: skip

        # Use torch.mm so SAC's TorchDispatchMode sees contraction K = 2*H >= 2048 and saves gate_hidden.
        gate_hidden = torch.mm(normed_cat, down_weight.t())
        gate_in = gate_hidden if gate_hidden.dtype == gate_dtype else gate_hidden.to(gate_dtype)
        raw_gates = torch.mm(gate_in, packed_gate_weight.t())

        out = torch.empty((n_rows, hidden_size), device=h_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden_size > 0:
            mix_block = _MSG_GATE_BLOCK if hidden_size >= _MSG_GATE_BLOCK else _ELEM_BLOCK
            grid = (n_rows, triton.cdiv(hidden_size, mix_block))
            _message_gate_mix_fwd_kernel[grid](
                raw_gates, h_2d, m_2d, out, hidden_size, h_2d.stride(0), m_2d.stride(0), BLOCK_H=mix_block, num_warps=4
            )

        need_down_w = bool(ctx.needs_input_grad[2])
        need_gate_w = bool(ctx.needs_input_grad[3])
        # ``gate_in`` is [N, rank] (rank=64), 72x smaller than ``raw_gates`` [N, 2*H] (4608): save ``gate_in`` and
        # recompute the tiny [N, 64] @ [64, 4608] matmul in backward to save ~35.5 KiB/tok per looped call (~6.7 GiB
        # at 8192x1) with bit-identical ``raw_gates``.
        compact_gate = gate_in.shape[-1] * 8 <= raw_gates.shape[-1]
        ctx.orig_shape = orig_shape
        ctx.save_for_backward(
            h_2d,
            m_2d,
            rstd_h,
            rstd_m,
            None if compact_gate else raw_gates,
            down_weight,
            packed_gate_weight,
            normed_cat if need_down_w else None,
            gate_in if (compact_gate or need_gate_w) else None,
        )
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, rstd_h, rstd_m, raw_gates, down_w, gate_w, normed_cat, gate_in = ctx.saved_tensors
        if raw_gates is None:
            raw_gates = torch.mm(gate_in, gate_w.t())
        n_rows, hidden_size = h_2d.shape
        dout = grad_out.contiguous().view(n_rows, hidden_size)
        dg = torch.empty_like(raw_gates)
        dh = torch.empty((n_rows, hidden_size), device=h_2d.device, dtype=h_2d.dtype)
        dm = torch.empty((n_rows, hidden_size), device=m_2d.device, dtype=m_2d.dtype)
        if n_rows > 0 and hidden_size > 0:
            mix_block = _MSG_GATE_BLOCK if hidden_size >= _MSG_GATE_BLOCK else _ELEM_BLOCK
            grid = (n_rows, triton.cdiv(hidden_size, mix_block))
            _message_gate_mix_bwd_kernel[grid](
                dout, raw_gates, h_2d, m_2d, dg, dh, dm, hidden_size, h_2d.stride(0), m_2d.stride(0),
                BLOCK_H=mix_block, num_warps=4,
            )  # fmt: skip

        d_gate_w = torch.mm(dg.t(), gate_in) if ctx.needs_input_grad[3] else None
        d_gate_in = torch.mm(dg, gate_w)
        d_gate_h = d_gate_in if d_gate_in.dtype == down_w.dtype else d_gate_in.to(down_w.dtype)
        d_down_w = torch.mm(d_gate_h.t(), normed_cat) if ctx.needs_input_grad[2] else None
        d_normed_cat = torch.mm(d_gate_h, down_w)

        if n_rows > 0 and hidden_size > 0:
            block_h, single_pass, num_warps = _dual_norm_launch_cfg(hidden_size)
            ss = _stride_scale_pair(h_2d, m_2d)
            _dual_rms_norm_cat_bwd_kernel[(n_rows,)](
                d_normed_cat, h_2d, m_2d, rstd_h, rstd_m, dh, dm, h_2d.stride(0) // ss, m_2d.stride(0) // ss,
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, SINGLE_PASS=single_pass, ACCUMULATE=True,
                STRIDE_SCALE=ss, num_warps=num_warps,
            )  # fmt: skip

        return (
            dh.view(ctx.orig_shape) if ctx.needs_input_grad[0] else None,
            dm.view(ctx.orig_shape) if ctx.needs_input_grad[1] else None,
            d_down_w,
            d_gate_w,
            None,
        )


def fused_message_gate(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    packed_gate_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Single-autograd fused ``MessageGate`` avoiding duplicate-input ``aten::add`` in backward."""
    return _FusedMessageGate.apply(hidden_states, message, down_weight, packed_gate_weight, eps)


@triton.jit(do_not_specialize=["norm_eps", "h_stride_units", "m_stride_units"])
def _message_gate_mix_rms_norm_cast_fwd_kernel(
    raw_gates_ptr,
    h_ptr,
    m_ptr,
    norm_w_ptr,
    out_ptr,
    rstd_ptr,
    norm_eps,
    h_stride_units,
    m_stride_units,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Single-pass ``RMSNorm((1 - tanh(f)) * h + tanh(g) * m) * norm_w -> bf16`` with zero fp32 intermediate."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN_SIZE
    base_g = row * (2 * HIDDEN_SIZE) + cols
    h_base = row * (h_stride_units * STRIDE_SCALE) + cols
    m_base = row * (m_stride_units * STRIDE_SCALE) + cols

    raw_fg = tl.load(raw_gates_ptr + base_g, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    raw_mg = tl.load(raw_gates_ptr + base_g + HIDDEN_SIZE, mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    hv = tl.load(h_ptr + h_base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    mv = tl.load(m_ptr + m_base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    fg = 2.0 * tl.sigmoid(2.0 * raw_fg) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * raw_mg) - 1.0
    mix = (1.0 - fg) * hv + mg * mv

    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(mix * mix, axis=0), float(HIDDEN_SIZE)) + norm_eps))
    tl.store(rstd_ptr + row, rstd)

    nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (mix * rstd * nw).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * HIDDEN_SIZE + cols, y, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["h_stride_units", "m_stride_units"])
def _message_gate_mix_rms_norm_cast_bwd_kernel(
    dy_ptr,
    raw_gates_ptr,
    h_ptr,
    m_ptr,
    norm_w_ptr,
    rstd_ptr,
    d_raw_gates_ptr,
    dh_ptr,
    dm_ptr,
    h_stride_units,
    m_stride_units,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Single-pass frozen-norm RMSNorm + MessageGate mix backward recomputing ``mix`` in registers (zero fp32 save)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < HIDDEN_SIZE
    base_h = row * HIDDEN_SIZE + cols
    base_g = row * (2 * HIDDEN_SIZE) + cols
    h_base = row * (h_stride_units * STRIDE_SCALE) + cols
    m_base = row * (m_stride_units * STRIDE_SCALE) + cols

    dy = tl.load(dy_ptr + base_h, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    raw_fg = tl.load(raw_gates_ptr + base_g, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    raw_mg = tl.load(raw_gates_ptr + base_g + HIDDEN_SIZE, mask=mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    hv = tl.load(h_ptr + h_base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    mv = tl.load(m_ptr + m_base, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    fg = 2.0 * tl.sigmoid(2.0 * raw_fg) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * raw_mg) - 1.0
    mix = (1.0 - fg) * hv + mg * mv

    mw = dy * nw
    dot = tl.sum(mw * mix, axis=0)
    dmix = rstd * (mw - mix * (dot * rstd * rstd / float(HIDDEN_SIZE)))

    tl.store(dh_ptr + base_h, dmix * (1.0 - fg), mask=mask, eviction_policy="evict_first")
    tl.store(dm_ptr + base_h, dmix * mg, mask=mask, eviction_policy="evict_first")
    tl.store(d_raw_gates_ptr + base_g, -dmix * hv * (1.0 - fg * fg), mask=mask, eviction_policy="evict_first")
    tl.store(
        d_raw_gates_ptr + base_g + HIDDEN_SIZE, dmix * mv * (1.0 - mg * mg), mask=mask, eviction_policy="evict_first"
    )


class _FusedMessageGateRMSNormCast(torch.autograd.Function):
    """Wave 10 single-autograd ``MessageGate + frozen RMSNorm(fp32)->bf16`` eliminating 96 fp32 ``[N, H]`` saves
    (``-36.0 KiB/tok`` per looped call) and 192 kernel launches/step with exact fp32/bf16 math."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        down_weight: torch.Tensor,
        packed_gate_weight: torch.Tensor,
        gate_eps: float,
        norm_weight: torch.Tensor,
        norm_eps: float,
        out_dtype: torch.dtype,
        allow_h_recipe: bool = True,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        h_2d = _strided_rows(hidden_states)
        m_2d = _strided_rows(message)
        n_rows = h_2d.shape[0]
        down_dtype = down_weight.dtype
        gate_dtype = packed_gate_weight.dtype
        norm_w_c = norm_weight.contiguous()

        normed_cat = torch.empty((n_rows, 2 * hidden_size), device=h_2d.device, dtype=down_dtype)
        rstd_h = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        rstd_m = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        block_h, single_pass, num_warps = _dual_norm_launch_cfg(hidden_size)
        ss = _stride_scale_pair(h_2d, m_2d)
        if n_rows > 0 and hidden_size > 0:
            _dual_rms_norm_cat_fwd_kernel[(n_rows,)](
                h_2d, m_2d, normed_cat, rstd_h, rstd_m, float(gate_eps),
                h_2d.stride(0) // ss, m_2d.stride(0) // ss,
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, SINGLE_PASS=single_pass, STRIDE_SCALE=ss,
                num_warps=num_warps,
            )  # fmt: skip

        # Keep torch.mm so SAC's TorchDispatchMode sees contraction K = 2*H >= 2048 and saves gate_hidden.
        gate_hidden = torch.mm(normed_cat, down_weight.t())
        gate_in = gate_hidden if gate_hidden.dtype == gate_dtype else gate_hidden.to(gate_dtype)
        raw_gates = torch.mm(gate_in, packed_gate_weight.t())

        out = torch.empty((n_rows, hidden_size), device=h_2d.device, dtype=out_dtype)
        rstd_out = torch.empty((n_rows,), device=h_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden_size > 0:
            _message_gate_mix_rms_norm_cast_fwd_kernel[(n_rows,)](
                raw_gates, h_2d, m_2d, norm_w_c, out, rstd_out, float(norm_eps),
                h_2d.stride(0) // ss, m_2d.stride(0) // ss,
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, STRIDE_SCALE=ss, num_warps=num_warps,
            )  # fmt: skip

        need_down_w = bool(ctx.needs_input_grad[2])
        need_gate_w = bool(ctx.needs_input_grad[3])
        compact_gate = gate_in.shape[-1] * 8 <= raw_gates.shape[-1]
        # Only drop fp32 h_2d/m_2d on uncheckpointed calls (active_recompute_scope() is None): inside SAC or full GC
        # checkpoints, activations are discarded after the single layer's recompute anyway so recipe reconstruction
        # would save 0 GiB while burning ~88-140 ms/step on 4096x5 and 32768x1.
        use_recipe = (
            n_rows > _MSG_GATE_RECIPE_MIN_ROWS
            and active_recompute_scope() is None
            and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        )
        h_recipe = (
            get_query_residual_recipe(hidden_states, n_rows, hidden_size) if (use_recipe and allow_h_recipe) else None
        )
        m_recipe = get_query_residual_recipe(message, n_rows, hidden_size) if use_recipe else None
        ctx.orig_shape = orig_shape
        ctx.h_q_idx = h_recipe[4] if h_recipe is not None else -1
        ctx.m_q_idx = m_recipe[4] if m_recipe is not None else -1
        ctx.save_for_backward(
            None if h_recipe is not None else h_2d,
            None if m_recipe is not None else m_2d,
            rstd_h,
            rstd_m,
            None if compact_gate else raw_gates,
            down_weight,
            packed_gate_weight,
            normed_cat if need_down_w else None,
            gate_in if (compact_gate or need_gate_w) else None,
            norm_w_c,
            rstd_out,
            *(h_recipe[:4] if h_recipe is not None else (None, None, None, None)),
            *(m_recipe[:4] if m_recipe is not None else (None, None, None, None)),
        )
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            h_2d,
            m_2d,
            rstd_h,
            rstd_m,
            raw_gates,
            down_w,
            gate_w,
            normed_cat,
            gate_in,
            norm_w_c,
            rstd_out,
            h_blocks,
            h_partial,
            h_rstd,
            h_weights,
            m_blocks,
            m_partial,
            m_rstd,
            m_weights,
        ) = ctx.saved_tensors
        if h_2d is None:
            h_2d = reconstruct_attention_residual_query(h_blocks, h_partial, h_rstd, h_weights, ctx.h_q_idx)
        if m_2d is None:
            m_2d = reconstruct_attention_residual_query(m_blocks, m_partial, m_rstd, m_weights, ctx.m_q_idx)
        if raw_gates is None:
            raw_gates = torch.mm(gate_in, gate_w.t())
        n_rows, hidden_size = h_2d.shape
        dy = grad_out.contiguous().view(n_rows, hidden_size)
        dg = torch.empty_like(raw_gates)
        dh = torch.empty((n_rows, hidden_size), device=h_2d.device, dtype=h_2d.dtype)
        dm = torch.empty((n_rows, hidden_size), device=m_2d.device, dtype=m_2d.dtype)
        block_h, single_pass, num_warps = _dual_norm_launch_cfg(hidden_size)
        ss = _stride_scale_pair(h_2d, m_2d)
        if n_rows > 0 and hidden_size > 0:
            _message_gate_mix_rms_norm_cast_bwd_kernel[(n_rows,)](
                dy, raw_gates, h_2d, m_2d, norm_w_c, rstd_out, dg, dh, dm,
                h_2d.stride(0) // ss, m_2d.stride(0) // ss,
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, STRIDE_SCALE=ss, num_warps=num_warps,
            )  # fmt: skip

        d_gate_w = torch.mm(dg.t(), gate_in) if ctx.needs_input_grad[3] else None
        d_gate_in = torch.mm(dg, gate_w)
        d_gate_h = d_gate_in if d_gate_in.dtype == down_w.dtype else d_gate_in.to(down_w.dtype)
        d_down_w = torch.mm(d_gate_h.t(), normed_cat) if ctx.needs_input_grad[2] else None
        d_normed_cat = torch.mm(d_gate_h, down_w)

        if n_rows > 0 and hidden_size > 0:
            _dual_rms_norm_cat_bwd_kernel[(n_rows,)](
                d_normed_cat, h_2d, m_2d, rstd_h, rstd_m, dh, dm,
                h_2d.stride(0) // ss, m_2d.stride(0) // ss,
                HIDDEN_SIZE=hidden_size, BLOCK_H=block_h, SINGLE_PASS=single_pass, ACCUMULATE=True,
                STRIDE_SCALE=ss, num_warps=num_warps,
            )  # fmt: skip

        return (
            dh.view(ctx.orig_shape) if ctx.needs_input_grad[0] else None,
            dm.view(ctx.orig_shape) if ctx.needs_input_grad[1] else None,
            d_down_w,
            d_gate_w,
            None,
            None,
            None,
            None,
            None,
        )


def fused_message_gate_rms_norm_cast(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    packed_gate_weight: torch.Tensor,
    gate_eps: float,
    norm_weight: torch.Tensor,
    norm_eps: float,
    out_dtype: torch.dtype,
    *,
    allow_h_recipe: bool = True,
) -> torch.Tensor:
    """Fused ``MessageGate + frozen weighted RMSNorm(fp32)->out_dtype`` with zero fp32 intermediate save."""
    return _FusedMessageGateRMSNormCast.apply(
        hidden_states,
        message,
        down_weight,
        packed_gate_weight,
        gate_eps,
        norm_weight,
        norm_eps,
        out_dtype,
        allow_h_recipe,
    )


@triton.jit(do_not_specialize=["hidden_units"])
def _stack4_last2_kernel(
    g0_ptr,
    g1_ptr,
    g2_ptr,
    g3_ptr,
    out_ptr,
    hidden_units,
    BLOCK_H: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Interleave four ``[N, H]`` tensors into ``[N, 4, H]`` in one 128-bit ``v4.b32`` streaming pass."""
    row = tl.program_id(0).to(tl.int64)
    lane = tl.program_id(1).to(tl.int64)
    hidden = hidden_units * STRIDE_SCALE
    cols = tl.program_id(2).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    in_offs = row * hidden + cols
    out_offs = (row * 4 + lane) * hidden + cols
    if lane == 0:
        val = tl.load(g0_ptr + in_offs, mask=mask, other=0.0, eviction_policy="evict_first")
    elif lane == 1:
        val = tl.load(g1_ptr + in_offs, mask=mask, other=0.0, eviction_policy="evict_first")
    elif lane == 2:
        val = tl.load(g2_ptr + in_offs, mask=mask, other=0.0, eviction_policy="evict_first")
    else:
        val = tl.load(g3_ptr + in_offs, mask=mask, other=0.0, eviction_policy="evict_first")
    tl.store(out_ptr + out_offs, val, mask=mask, eviction_policy="evict_first")


class _FastUnbind4(torch.autograd.Function):
    """Zero-copy ``messages.unbind(-2)`` on ``[..., 4, H]`` with a 128-bit ``v4.b32`` Triton backward stack."""

    @staticmethod
    def forward(ctx, messages: torch.Tensor):
        ctx.orig_shape = messages.shape
        ctx.dtype = messages.dtype
        ctx.device = messages.device
        return messages.unbind(-2)

    @staticmethod
    def backward(
        ctx, g0: torch.Tensor | None, g1: torch.Tensor | None, g2: torch.Tensor | None, g3: torch.Tensor | None
    ):
        shape = ctx.orig_shape
        lead = shape[:-2]
        hidden = shape[-1]
        slice_shape = (*lead, hidden)
        grads = [
            torch.zeros(slice_shape, device=ctx.device, dtype=ctx.dtype) if g is None else g.contiguous()
            for g in (g0, g1, g2, g3)
        ]
        n_rows = grads[0].numel() // hidden if hidden > 0 else 0
        if (
            grads[0].is_cuda
            and n_rows > 0
            and hidden > 0
            and hidden % 8 == 0
            and all(g.dtype == ctx.dtype and g.data_ptr() % 16 == 0 for g in grads)
        ):
            out = torch.empty((n_rows, 4, hidden), device=ctx.device, dtype=ctx.dtype)
            block_h = _MSG_GATE_BLOCK if hidden >= _MSG_GATE_BLOCK else _ELEM_BLOCK
            grid = (n_rows, 4, triton.cdiv(hidden, block_h))
            _stack4_last2_kernel[grid](
                grads[0], grads[1], grads[2], grads[3], out, hidden // 8, BLOCK_H=block_h, STRIDE_SCALE=8, num_warps=4
            )
            return out.view(shape)
        return torch.stack(grads, dim=-2)


def fast_unbind4(messages: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``messages.unbind(-2)`` on ``[..., 4, H]`` with a fused 128-bit Triton backward stack on CUDA."""
    return propagate_residual_recipes(messages, _FastUnbind4.apply(messages))


# ---------------------------------------------------------------------------
# P4: Fused L2Clip / ScaledL2Clip / LogScaledL2Clip
# ---------------------------------------------------------------------------


def _strided_4d_heads(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return ``(t, tok_stride)`` for a ``[B, S, H, D]`` tensor whose rows are evenly strided per token (e.g., packed
    Q/Rel slices stay zero-copy), copying only when no such view exists."""
    batch_size, seq_len, num_heads, head_dim = tensor.shape
    if (
        tensor.ndim == 4
        and tensor.stride(3) == 1
        and tensor.stride(2) == head_dim
        and (batch_size <= 1 or tensor.stride(0) == seq_len * tensor.stride(1))
    ):
        return tensor, int(tensor.stride(1))
    contig = tensor.contiguous()
    return contig, num_heads * head_dim


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "seq_len",
        "num_heads",
        "head_dim_units",
        "x_tok_stride_units",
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
    x_tok_stride_units,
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
    x_tok_stride = x_tok_stride_units * STRIDE_SCALE
    h = rows % num_heads
    tok = rows // num_heads
    b = tok // seq_len
    s = tok % seq_len

    d_offs = tl.arange(0, BLOCK_D)
    mask = row_mask[:, None] if EXACT_D else (row_mask[:, None] & (d_offs < head_dim)[None, :])
    x_offs = tok[:, None] * x_tok_stride + h[:, None] * head_dim + d_offs[None, :]

    x = tl.load(
        x_ptr + x_offs,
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
        "x_tok_stride_units",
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
    x_tok_stride_units,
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
    SAVE_OUT: tl.constexpr = False,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
    row_mask = rows < n_rows
    head_dim = head_dim_units * STRIDE_SCALE
    x_tok_stride = x_tok_stride_units * STRIDE_SCALE
    h = rows % num_heads
    tok = rows // num_heads
    b = tok // seq_len
    s = tok % seq_len

    d_offs = tl.arange(0, BLOCK_D)
    mask = row_mask[:, None] if EXACT_D else (row_mask[:, None] & (d_offs < head_dim)[None, :])
    offs = rows[:, None] * head_dim + d_offs[None, :]
    x_offs = tok[:, None] * x_tok_stride + h[:, None] * head_dim + d_offs[None, :]

    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if HAS_LOG_SCALE:
        pos_b = b * (pos_rows > 1).to(tl.int64)
        pos = tl.load(pos_ptr + pos_b * seq_len + s, mask=row_mask, other=0).to(tl.float32)
        tau = 1.0 + log_alpha * tl.log(tl.maximum(tl.div_rn(pos + 1.0, log_n_floor), 1.0))
        g = dy * tau[:, None]
    else:
        g = dy

    norm = tl.load(norm_ptr + rows, mask=row_mask, other=1.0).to(tl.float32)
    if SAVE_OUT:
        # Plain L2Clip (HAS_SCALE=False, HAS_LOG_SCALE=False): x_ptr holds the forward output (already shared with
        # attention's saved K/V), so unclipped rows return g exactly and clipped rows invert out = x * threshold/(r+eps).
        out_val = tl.load(x_ptr + x_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        v = out_val * tl.div_rn(norm + 1e-6, threshold)[:, None]
    else:
        x = tl.load(x_ptr + x_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(scale_ptr + h[:, None] * head_dim + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            v = x * sc
        else:
            v = x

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
        x_s, x_tok_stride = _strided_4d_heads(x)
        batch_size, seq_len, num_heads, head_dim = x_s.shape
        n_rows = batch_size * seq_len * num_heads
        block_d = triton.next_power_of_2(head_dim)
        rows_per_program = max(1, _L2_CLIP_TILE // block_d)
        stride_scale = 8 if (head_dim % 8 == 0 and x_tok_stride % 8 == 0 and x_s.data_ptr() % 16 == 0) else 1
        exact_d = head_dim == block_d
        has_scale = scale is not None
        has_log_scale = position_ids is not None and log_alpha != 0.0
        scale_c = scale.contiguous() if has_scale else x_s
        pos_c = position_ids.contiguous() if has_log_scale else x_s
        pos_rows = int(position_ids.shape[0]) if has_log_scale else 1

        out = torch.empty((batch_size, seq_len, num_heads, head_dim), device=x_s.device, dtype=x_s.dtype)
        norms = torch.empty((n_rows,), device=x_s.device, dtype=torch.float32)
        if n_rows > 0 and head_dim > 0:
            _l2_clip_fwd_kernel[(triton.cdiv(n_rows, rows_per_program),)](
                x_s,
                scale_c,
                pos_c,
                out,
                norms,
                n_rows,
                seq_len,
                num_heads,
                head_dim // stride_scale,
                x_tok_stride // stride_scale,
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

        save_out = (
            (not has_scale)
            and (not has_log_scale)
            and (float(threshold) > 0.0)
            and (batch_size * seq_len > _MSG_GATE_RECIPE_MIN_ROWS)
        )
        ctx.has_scale = has_scale
        ctx.has_log_scale = has_log_scale
        ctx.save_out = save_out
        ctx.threshold = float(threshold)
        ctx.log_alpha = float(log_alpha)
        ctx.log_n_floor = float(log_n_floor)
        ctx.block_d = block_d
        ctx.rows_per_program = rows_per_program
        ctx.exact_d = exact_d
        ctx.pos_rows = pos_rows
        if save_out:
            ctx.x_tok_stride = num_heads * head_dim
            ctx.stride_scale = 8 if (head_dim % 8 == 0 and out.data_ptr() % 16 == 0) else 1
            ctx.save_for_backward(out, None, None, norms)
        else:
            ctx.x_tok_stride = x_tok_stride
            ctx.stride_scale = stride_scale
            ctx.save_for_backward(x_s, scale_c if has_scale else None, pos_c if has_log_scale else None, norms)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_s, scale_c, pos_c, norms = ctx.saved_tensors
        dy = grad_out.contiguous()
        batch_size, seq_len, num_heads, head_dim = dy.shape
        n_rows = batch_size * seq_len * num_heads
        stride_scale = ctx.stride_scale if dy.data_ptr() % 16 == 0 else 1

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(dy)
            if n_rows > 0 and head_dim > 0:
                _l2_clip_bwd_dx_kernel[(triton.cdiv(n_rows, ctx.rows_per_program),)](
                    dy,
                    x_s,
                    scale_c if ctx.has_scale else dy,
                    pos_c if ctx.has_log_scale else dy,
                    norms,
                    dx,
                    n_rows,
                    seq_len,
                    num_heads,
                    head_dim // stride_scale,
                    ctx.x_tok_stride // stride_scale,
                    ctx.pos_rows,
                    ctx.threshold,
                    ctx.log_alpha,
                    ctx.log_n_floor,
                    ROWS=ctx.rows_per_program,
                    BLOCK_D=ctx.block_d,
                    HAS_SCALE=ctx.has_scale,
                    HAS_LOG_SCALE=ctx.has_log_scale,
                    STRIDE_SCALE=stride_scale,
                    EXACT_D=ctx.exact_d,
                    SAVE_OUT=ctx.save_out,
                )

        d_scale = None
        if ctx.has_scale and ctx.needs_input_grad[1]:
            g = dy.float()
            if ctx.has_log_scale:
                tau = 1.0 + ctx.log_alpha * torch.log(((pos_c + 1).float() / ctx.log_n_floor).clamp(min=1.0))
                g = g * tau[..., None, None]
            v = x_s.float() * scale_c.float()
            r = norms.view(batch_size, seq_len, num_heads, 1)
            ratio = ctx.threshold / (r + 1e-6)
            clipped = ratio < 1.0
            dot = (g * v).sum(dim=-1, keepdim=True)
            denom = (r * (r + 1e-6)).clamp(min=1e-12)
            dv = torch.where(clipped, ratio * g - (ratio / denom) * dot * v, g)
            d_scale = (dv * x_s.float()).sum(dim=(0, 1)).to(scale_c.dtype)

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


@triton.jit(do_not_specialize=["width_units", "gate_stride_units"])
def _sigmoid_gate_mul_bwd_recompute_kernel(
    dout_ptr,
    attn_ptr,
    gate_ptr,
    d_attn_ptr,
    d_gate_ptr,
    gated_ptr,
    width_units,
    gate_stride_units,
    BLOCK: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
    STORE_GATED: tl.constexpr = True,
):
    """Single-pass sigmoid-gate backward that optionally recomputes ``gated = a * sigmoid(g)`` in registers so
    ``o_proj`` never saves ``gated [N, 3072]`` (``-6.0 KiB/tok`` across all 48 calls)."""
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
    if STORE_GATED:
        tl.store(gated_ptr + offs, a * s, mask=mask, eviction_policy="evict_first")


class _FusedSigmoidGateLoraLinear(torch.autograd.Function):
    """Wave 10 single-autograd ``o_proj(attn_output * sigmoid(gate_logits))`` dropping ``gated`` from saved
    activations (``-6.0 KiB/tok`` across all 48 calls) and recomputing it inside sigmoid-gate backward when
    ``lora_a`` needs a weight gradient. SAC-safe."""

    @staticmethod
    def forward(
        ctx,
        attn_output: torch.Tensor,
        gate_logits: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a_weight: torch.Tensor | None,
        lora_b_weight: torch.Tensor | None,
        scaling: float,
    ) -> torch.Tensor:
        from halo.models.families.inkling2_sac import SAC_MIN_CONTRACTION, is_sac_active  # noqa: PLC0415

        orig_shape = attn_output.shape
        width = orig_shape[-1]
        a_2d = attn_output.contiguous().view(-1, width)
        g_2d = _strided_rows(gate_logits)
        gated = torch.empty_like(a_2d)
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
                gated,
                width // stride_scale,
                gate_stride // stride_scale,
                BLOCK=block,
                STRIDE_SCALE=stride_scale,
            )

        base_2d = torch.mm(gated, base_weight.t())
        has_lora = lora_a_weight is not None and lora_b_weight is not None
        h_a = None
        if has_lora:
            assert lora_a_weight is not None and lora_b_weight is not None
            a_in = gated if gated.dtype == lora_a_weight.dtype else gated.to(lora_a_weight.dtype)
            h_a = torch.mm(a_in, lora_a_weight.t())
            h_a_b = h_a if h_a.dtype == base_2d.dtype else h_a.to(base_2d.dtype)
            b_w = lora_b_weight if lora_b_weight.dtype == base_2d.dtype else lora_b_weight.to(base_2d.dtype)
            sac_cached = is_sac_active() and width >= SAC_MIN_CONTRACTION
            if sac_cached:
                out_2d = torch.addmm(base_2d, h_a_b, b_w.t(), beta=1.0, alpha=float(scaling))
            else:
                out_2d = base_2d.addmm_(h_a_b, b_w.t(), beta=1.0, alpha=float(scaling))
        else:
            out_2d = base_2d

        ctx.scaling = float(scaling)
        ctx.has_lora = has_lora
        ctx.shapes = (orig_shape, gate_logits.shape)
        ctx.stride_scale = stride_scale
        ctx.block = block
        ctx.save_for_backward(a_2d, g_2d, base_weight, lora_a_weight, lora_b_weight, h_a)
        return out_2d.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, g_2d, base_w, lora_a, lora_b, h_a = ctx.saved_tensors
        n_rows, width = a_2d.shape
        g_out = grad_out.contiguous().view(n_rows, grad_out.shape[-1])
        scaling = ctx.scaling

        d_gated = torch.mm(g_out, base_w)
        d_h_a = None
        d_b = None
        if ctx.has_lora:
            b_g = lora_b if lora_b.dtype == g_out.dtype else lora_b.to(g_out.dtype)
            d_h_a = torch.mm(g_out, b_g).mul_(scaling)
            d_gated.addmm_(
                d_h_a if d_h_a.dtype == d_gated.dtype else d_h_a.to(d_gated.dtype),
                lora_a if lora_a.dtype == d_gated.dtype else lora_a.to(d_gated.dtype),
                beta=1.0,
                alpha=1.0,
            )
            if ctx.needs_input_grad[4]:
                g_b = g_out if g_out.dtype == lora_b.dtype else g_out.to(lora_b.dtype)
                h_b = h_a if h_a.dtype == lora_b.dtype else h_a.to(lora_b.dtype)
                d_b = torch.mm(g_b.t(), h_b).mul_(scaling)

        need_da = bool(ctx.has_lora and ctx.needs_input_grad[3])
        d_attn = torch.empty_like(a_2d)
        d_gate = torch.empty((n_rows, width), device=g_2d.device, dtype=g_2d.dtype)
        gated_rec = torch.empty_like(a_2d) if need_da else d_attn
        gate_stride = g_2d.stride(0)
        stride_scale = ctx.stride_scale if d_gated.data_ptr() % 16 == 0 else 1
        if n_rows > 0 and width > 0:
            grid = (n_rows, triton.cdiv(width, ctx.block))
            _sigmoid_gate_mul_bwd_recompute_kernel[grid](
                d_gated,
                a_2d,
                g_2d,
                d_attn,
                d_gate,
                gated_rec,
                width // stride_scale,
                gate_stride // stride_scale,
                BLOCK=ctx.block,
                STRIDE_SCALE=stride_scale,
                STORE_GATED=need_da,
            )

        d_a = None
        if need_da and d_h_a is not None:
            d_h_a_a = d_h_a if d_h_a.dtype == lora_a.dtype else d_h_a.to(lora_a.dtype)
            x_a = gated_rec if gated_rec.dtype == lora_a.dtype else gated_rec.to(lora_a.dtype)
            d_a = torch.mm(d_h_a_a.t(), x_a)

        attn_shape, gate_shape = ctx.shapes
        return (
            d_attn.view(attn_shape) if ctx.needs_input_grad[0] else None,
            d_gate.view(gate_shape) if ctx.needs_input_grad[1] else None,
            None,
            d_a,
            d_b,
            None,
        )


@triton.jit(do_not_specialize=["seq_len", "heads", "width_units", "gate_stride_units"])
def _sink_sigmoid_gate_mul_fwd_kernel(
    raw_out_ptr,
    share_ptr,
    gate_ptr,
    gated_ptr,
    seq_len,
    heads,
    width_units,
    gate_stride_units,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_S: tl.constexpr,
    EXACT_D: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Fused ``((raw_out[b,h,s,d] * share[b,h,s]).to(bf16) * sigmoid(gate[b,s,h*D+d])).to(bf16)`` in one pass,
    eliminating ``_SinkScaledTransposed``'s ``[B,S,H,D]`` allocation and saved ``a_2d`` copy (``-6.0 KiB/tok``)."""
    s0 = tl.program_id(0).to(tl.int64) * TILE_S
    bh = tl.program_id(1).to(tl.int64)
    b = bh // heads
    h = bh - b * heads
    s_offs = s0 + tl.arange(0, TILE_S).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    s_mask = s_offs < seq_len
    d_mask = True if EXACT_D else (d_offs < HEAD_DIM)
    mask = s_mask[:, None] if EXACT_D else (s_mask[:, None] & d_mask[None, :])

    width = width_units * STRIDE_SCALE
    gate_stride = gate_stride_units * STRIDE_SCALE
    raw_offs = (bh * seq_len + s_offs[:, None]) * HEAD_DIM + d_offs[None, :]
    raw = tl.load(raw_out_ptr + raw_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    sh = tl.load(share_ptr + bh * seq_len + s_offs, mask=s_mask, other=0.0).to(tl.float32)
    a = (raw * sh[:, None]).to(gated_ptr.dtype.element_ty).to(tl.float32)

    tok = b * seq_len + s_offs[:, None]
    col = h * HEAD_DIM + d_offs[None, :]
    g = tl.load(gate_ptr + tok * gate_stride + col, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    gated = a * tl.sigmoid(g)
    tl.store(gated_ptr + tok * width + col, gated, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["seq_len", "heads", "width_units", "gate_stride_units"])
def _sink_sigmoid_gate_mul_bwd_recompute_kernel(
    d_gated_ptr,
    raw_out_ptr,
    share_ptr,
    gate_ptr,
    d_raw_ptr,
    d_share_ptr,
    d_gate_ptr,
    gated_ptr,
    seq_len,
    heads,
    width_units,
    gate_stride_units,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_S: tl.constexpr,
    EXACT_D: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
    STORE_GATED: tl.constexpr = True,
    NEED_D_RAW: tl.constexpr = True,
    NEED_D_SHARE: tl.constexpr = True,
):
    """Single-pass fused backward for ``_FusedSinkSigmoidGateLoraLinear``: writes ``d_raw_out [B,H,S,D]``,
    ``d_share [B,H,S]``, ``d_gate [N,H*D]`` and optional recomputed ``gated`` with zero atomics and 128-bit ``v4.b32``."""
    s0 = tl.program_id(0).to(tl.int64) * TILE_S
    bh = tl.program_id(1).to(tl.int64)
    b = bh // heads
    h = bh - b * heads
    s_offs = s0 + tl.arange(0, TILE_S).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    s_mask = s_offs < seq_len
    d_mask = True if EXACT_D else (d_offs < HEAD_DIM)
    mask = s_mask[:, None] if EXACT_D else (s_mask[:, None] & d_mask[None, :])

    width = width_units * STRIDE_SCALE
    gate_stride = gate_stride_units * STRIDE_SCALE
    tok = b * seq_len + s_offs[:, None]
    col = h * HEAD_DIM + d_offs[None, :]
    raw_offs = (bh * seq_len + s_offs[:, None]) * HEAD_DIM + d_offs[None, :]

    dg = tl.load(d_gated_ptr + tok * width + col, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    raw = tl.load(raw_out_ptr + raw_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    sh = tl.load(share_ptr + bh * seq_len + s_offs, mask=s_mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + tok * gate_stride + col, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    a = (raw * sh[:, None]).to(d_gated_ptr.dtype.element_ty).to(tl.float32)
    sig = tl.sigmoid(g)
    d_a = (dg * sig).to(d_gated_ptr.dtype.element_ty).to(tl.float32)

    if NEED_D_RAW:
        tl.store(d_raw_ptr + raw_offs, d_a * sh[:, None], mask=mask, eviction_policy="evict_first")
    if NEED_D_SHARE:
        prod = d_a * raw if EXACT_D else tl.where(mask, d_a * raw, 0.0)
        tl.store(d_share_ptr + bh * seq_len + s_offs, tl.sum(prod, axis=1), mask=s_mask)
    tl.store(d_gate_ptr + tok * width + col, dg * a * sig * (1.0 - sig), mask=mask, eviction_policy="evict_first")
    if STORE_GATED:
        tl.store(gated_ptr + tok * width + col, a * sig, mask=mask, eviction_policy="evict_first")


class _FusedSinkSigmoidGateLoraLinear(torch.autograd.Function):
    """Wave 11 single-autograd ``o_proj(((raw_out * sink_share).T) * sigmoid(gate_logits))`` sharing ``raw_out``
    with attention (zero ``_SinkScaledTransposed`` allocation/copy, ``-6.0 KiB/tok`` per non-split call)."""

    @staticmethod
    def forward(
        ctx,
        raw_out: torch.Tensor,
        sink_share: torch.Tensor,
        gate_logits: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a_weight: torch.Tensor | None,
        lora_b_weight: torch.Tensor | None,
        scaling: float,
    ) -> torch.Tensor:
        from halo.models.families.inkling2_sac import SAC_MIN_CONTRACTION, is_sac_active  # noqa: PLC0415

        raw_c = raw_out.contiguous()
        share_c = sink_share.contiguous()
        batch, heads, seq_len, head_dim = raw_c.shape
        width = heads * head_dim
        n_rows = batch * seq_len
        g_2d = _strided_rows(gate_logits)
        gate_stride = g_2d.stride(0)
        gated = torch.empty((n_rows, width), device=raw_c.device, dtype=raw_c.dtype)

        block_d = triton.next_power_of_2(head_dim)
        tile_s = max(1, min(8, 1024 // block_d))
        stride_scale = (
            8
            if (
                width % 8 == 0
                and head_dim % 8 == 0
                and gate_stride % 8 == 0
                and raw_c.data_ptr() % 16 == 0
                and g_2d.data_ptr() % 16 == 0
            )
            else 1
        )
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(seq_len, tile_s), batch * heads)
            _sink_sigmoid_gate_mul_fwd_kernel[grid](
                raw_c,
                share_c,
                g_2d,
                gated,
                seq_len,
                heads,
                width // stride_scale,
                gate_stride // stride_scale,
                HEAD_DIM=head_dim,
                BLOCK_D=block_d,
                TILE_S=tile_s,
                EXACT_D=(head_dim == block_d),
                STRIDE_SCALE=stride_scale,
                num_warps=4,
            )

        base_2d = torch.mm(gated, base_weight.t())
        has_lora = lora_a_weight is not None and lora_b_weight is not None
        h_a = None
        if has_lora:
            assert lora_a_weight is not None and lora_b_weight is not None
            a_in = gated if gated.dtype == lora_a_weight.dtype else gated.to(lora_a_weight.dtype)
            h_a = torch.mm(a_in, lora_a_weight.t())
            h_a_b = h_a if h_a.dtype == base_2d.dtype else h_a.to(base_2d.dtype)
            b_w = lora_b_weight if lora_b_weight.dtype == base_2d.dtype else lora_b_weight.to(base_2d.dtype)
            sac_cached = is_sac_active() and width >= SAC_MIN_CONTRACTION
            if sac_cached:
                out_2d = torch.addmm(base_2d, h_a_b, b_w.t(), beta=1.0, alpha=float(scaling))
            else:
                out_2d = base_2d.addmm_(h_a_b, b_w.t(), beta=1.0, alpha=float(scaling))
        else:
            out_2d = base_2d

        ctx.scaling = float(scaling)
        ctx.has_lora = has_lora
        ctx.gate_shape = gate_logits.shape
        ctx.block_d = block_d
        ctx.tile_s = tile_s
        ctx.stride_scale = stride_scale
        ctx.save_for_backward(raw_c, share_c, g_2d, base_weight, lora_a_weight, lora_b_weight, h_a)
        return out_2d.view(batch, seq_len, base_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        raw_c, share_c, g_2d, base_w, lora_a, lora_b, h_a = ctx.saved_tensors
        batch, heads, seq_len, head_dim = raw_c.shape
        width = heads * head_dim
        n_rows = batch * seq_len
        g_out = grad_out.contiguous().view(n_rows, grad_out.shape[-1])
        scaling = ctx.scaling

        d_gated = torch.mm(g_out, base_w)
        d_h_a = None
        d_b = None
        if ctx.has_lora:
            b_g = lora_b if lora_b.dtype == g_out.dtype else lora_b.to(g_out.dtype)
            d_h_a = torch.mm(g_out, b_g).mul_(scaling)
            d_gated.addmm_(
                d_h_a if d_h_a.dtype == d_gated.dtype else d_h_a.to(d_gated.dtype),
                lora_a if lora_a.dtype == d_gated.dtype else lora_a.to(d_gated.dtype),
                beta=1.0,
                alpha=1.0,
            )
            if ctx.needs_input_grad[5]:
                g_b = g_out if g_out.dtype == lora_b.dtype else g_out.to(lora_b.dtype)
                h_b = h_a if h_a.dtype == lora_b.dtype else h_a.to(lora_b.dtype)
                d_b = torch.mm(g_b.t(), h_b).mul_(scaling)

        need_da = bool(ctx.has_lora and ctx.needs_input_grad[4])
        need_d_raw = bool(ctx.needs_input_grad[0])
        need_d_share = bool(ctx.needs_input_grad[1])
        d_raw = torch.empty_like(raw_c) if need_d_raw else raw_c
        d_share = torch.empty_like(share_c) if need_d_share else share_c
        d_gate = torch.empty((n_rows, width), device=g_2d.device, dtype=g_2d.dtype)
        gated_rec = torch.empty((n_rows, width), device=raw_c.device, dtype=raw_c.dtype) if need_da else d_gate
        gate_stride = g_2d.stride(0)
        stride_scale = ctx.stride_scale if d_gated.data_ptr() % 16 == 0 else 1
        if n_rows > 0 and width > 0:
            grid = (triton.cdiv(seq_len, ctx.tile_s), batch * heads)
            _sink_sigmoid_gate_mul_bwd_recompute_kernel[grid](
                d_gated,
                raw_c,
                share_c,
                g_2d,
                d_raw,
                d_share,
                d_gate,
                gated_rec,
                seq_len,
                heads,
                width // stride_scale,
                gate_stride // stride_scale,
                HEAD_DIM=head_dim,
                BLOCK_D=ctx.block_d,
                TILE_S=ctx.tile_s,
                EXACT_D=(head_dim == ctx.block_d),
                STRIDE_SCALE=stride_scale,
                STORE_GATED=need_da,
                NEED_D_RAW=need_d_raw,
                NEED_D_SHARE=need_d_share,
                num_warps=4,
            )

        d_a = None
        if need_da and d_h_a is not None:
            d_h_a_a = d_h_a if d_h_a.dtype == lora_a.dtype else d_h_a.to(lora_a.dtype)
            x_a = gated_rec if gated_rec.dtype == lora_a.dtype else gated_rec.to(lora_a.dtype)
            d_a = torch.mm(d_h_a_a.t(), x_a)

        return (
            d_raw if need_d_raw else None,
            d_share if need_d_share else None,
            d_gate.view(ctx.gate_shape),
            None,
            d_a,
            d_b,
            None,
        )


@triton.jit
def _logaddexp(a, b):
    """Exact IEEE ``log(exp(a) + exp(b))`` handling ``-inf`` safely with zero NaN intermediates."""
    hi = tl.maximum(a, b)
    lo = tl.minimum(a, b)
    diff = tl.where(hi == float("-inf"), 0.0, lo - hi)
    return tl.where(hi == float("-inf"), float("-inf"), hi + tl.log(1.0 + tl.exp(diff)))


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "heads",
        "extent",
        "far_seq_len",
        "sinks_stride_b",
        "sinks_stride_h",
        "sinks_stride_s",
    ]
)
def _split_merge_fwd_kernel(
    near_out_ptr,
    near_lse_ptr,
    far_out_ptr,
    far_lse_ptr,
    sinks_ptr,
    out_ptr,
    lse_ptr,
    sink_share_ptr,
    seq_len,
    heads,
    extent,
    far_seq_len,
    sinks_stride_b,
    sinks_stride_h,
    sinks_stride_s,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_S: tl.constexpr,
    EXACT_D: tl.constexpr,
):
    """Single-pass fused ``_SplitMerge`` forward merging near ``[B,H,S,D]``, far FA3 ``[B,S-E,H,D]``, and sinks
    into ``out [B,S,H,D]``, ``lse [B,H,S]``, and ``sink_share [B,H,S]`` with zero fp32 intermediate sweeps."""
    s0 = tl.program_id(0).to(tl.int64) * TILE_S
    bh = tl.program_id(1).to(tl.int64)
    b = bh // heads
    h = bh - b * heads
    s_offs = s0 + tl.arange(0, TILE_S).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    s_mask = s_offs < seq_len
    d_mask = True if EXACT_D else (d_offs < HEAD_DIM)
    mask = s_mask[:, None] if EXACT_D else (s_mask[:, None] & d_mask[None, :])

    lse_offs = bh * seq_len + s_offs
    nl = tl.load(near_lse_ptr + lse_offs, mask=s_mask, other=float("-inf")).to(tl.float32)
    sk_offs = b * sinks_stride_b + h * sinks_stride_h + s_offs * sinks_stride_s
    sk = tl.load(sinks_ptr + sk_offs, mask=s_mask, other=float("-inf")).to(tl.float32)
    lse_ns = _logaddexp(nl, sk)

    far_mask_s = s_mask & (s_offs >= extent)
    far_s = tl.where(far_mask_s, s_offs - extent, 0)
    fl = tl.load(far_lse_ptr + bh * far_seq_len + far_s, mask=far_mask_s, other=float("-inf")).to(tl.float32)
    lse_val = tl.where(far_mask_s, _logaddexp(lse_ns, fl), lse_ns)

    w_near = tl.where(s_mask, tl.exp(nl - lse_val), 0.0)
    w_far = tl.where(far_mask_s, tl.exp(fl - lse_val), 0.0)
    s_share = tl.where(s_mask, tl.exp(sk - lse_val), 0.0)

    tl.store(lse_ptr + lse_offs, lse_val, mask=s_mask)
    tl.store(sink_share_ptr + lse_offs, s_share, mask=s_mask)

    near_offs = (bh * seq_len + s_offs[:, None]) * HEAD_DIM + d_offs[None, :]
    near_v = tl.load(near_out_ptr + near_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    merged = near_v * w_near[:, None]

    if s0 + TILE_S > extent:
        far_mask = far_mask_s[:, None] if EXACT_D else (far_mask_s[:, None] & d_mask[None, :])
        far_offs = ((b * far_seq_len + far_s[:, None]) * heads + h) * HEAD_DIM + d_offs[None, :]
        far_v = tl.load(far_out_ptr + far_offs, mask=far_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        merged = merged + far_v * w_far[:, None]

    out_offs = ((b * seq_len + s_offs[:, None]) * heads + h) * HEAD_DIM + d_offs[None, :]
    tl.store(out_ptr + out_offs, merged, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["seq_len", "heads"])
def _split_merge_bwd_kernel(
    grad_ptr,
    out_ptr,
    near_out_ptr,
    near_lse_ptr,
    lse_ptr,
    sink_share_ptr,
    grad_near_out_ptr,
    grad_near_lse_ptr,
    grad_sinks_ptr,
    seq_len,
    heads,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_S: tl.constexpr,
    EXACT_D: tl.constexpr,
):
    """Single-pass fused ``_SplitMerge`` backward computing ``grad_near_out``, ``grad_near_lse``, and ``grad_sinks``
    in fp32 registers with zero intermediate fp32 allocations and 128-bit ``v4.b32`` streaming access."""
    s0 = tl.program_id(0).to(tl.int64) * TILE_S
    bh = tl.program_id(1).to(tl.int64)
    b = bh // heads
    h = bh - b * heads
    s_offs = s0 + tl.arange(0, TILE_S).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    s_mask = s_offs < seq_len
    d_mask = True if EXACT_D else (d_offs < HEAD_DIM)
    mask = s_mask[:, None] if EXACT_D else (s_mask[:, None] & d_mask[None, :])

    lse_offs = bh * seq_len + s_offs
    nl = tl.load(near_lse_ptr + lse_offs, mask=s_mask, other=0.0).to(tl.float32)
    lv = tl.load(lse_ptr + lse_offs, mask=s_mask, other=0.0).to(tl.float32)
    sh = tl.load(sink_share_ptr + lse_offs, mask=s_mask, other=0.0).to(tl.float32)
    nw = tl.where(s_mask, tl.exp(nl - lv), 0.0)

    bshd_offs = ((b * seq_len + s_offs[:, None]) * heads + h) * HEAD_DIM + d_offs[None, :]
    bhsd_offs = (bh * seq_len + s_offs[:, None]) * HEAD_DIM + d_offs[None, :]
    g = tl.load(grad_ptr + bshd_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    o = tl.load(out_ptr + bshd_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    no = tl.load(near_out_ptr + bhsd_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    tl.store(grad_near_out_ptr + bhsd_offs, g * nw[:, None], mask=mask, eviction_policy="evict_first")

    go = g * o if EXACT_D else tl.where(mask, g * o, 0.0)
    gno = g * no if EXACT_D else tl.where(mask, g * no, 0.0)
    dot = tl.sum(go, axis=1)
    near_dot = tl.sum(gno, axis=1)
    tl.store(grad_near_lse_ptr + lse_offs, nw * (near_dot - dot), mask=s_mask)
    tl.store(grad_sinks_ptr + lse_offs, -sh * dot, mask=s_mask)


def fused_split_merge_fwd(
    near_out: torch.Tensor,
    near_lse: torch.Tensor,
    far_out: torch.Tensor,
    far_lse: torch.Tensor,
    sinks: torch.Tensor,
    extent: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass CUDA Triton merge for ``_SplitMerge.forward`` (exact fp32 math, zero fp32 intermediate sweeps)."""
    near_c = near_out.contiguous()
    near_lse_c = near_lse.contiguous()
    far_c = far_out.contiguous()
    far_lse_c = far_lse.contiguous()
    sinks_3d = sinks.squeeze(-1)
    batch, heads, seq_len, head_dim = near_c.shape
    far_seq_len = far_c.shape[1]
    out = torch.empty((batch, seq_len, heads, head_dim), device=near_c.device, dtype=near_c.dtype)
    lse = torch.empty((batch, heads, seq_len), device=near_c.device, dtype=torch.float32)
    sink_share = torch.empty((batch, heads, seq_len), device=near_c.device, dtype=torch.float32)
    if batch and heads and seq_len and head_dim:
        block_d = triton.next_power_of_2(head_dim)
        tile_s = max(1, min(8, 1024 // block_d))
        grid = (triton.cdiv(seq_len, tile_s), batch * heads)
        _split_merge_fwd_kernel[grid](
            near_c,
            near_lse_c,
            far_c,
            far_lse_c,
            sinks_3d,
            out,
            lse,
            sink_share,
            seq_len,
            heads,
            extent,
            far_seq_len,
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            TILE_S=tile_s,
            EXACT_D=(head_dim == block_d),
            num_warps=4,
        )
    return out, lse, sink_share


def fused_split_merge_bwd(
    grad: torch.Tensor,
    out: torch.Tensor,
    near_out: torch.Tensor,
    near_lse: torch.Tensor,
    lse: torch.Tensor,
    sink_share: torch.Tensor,
    sinks_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass CUDA Triton backward for ``_SplitMerge.backward`` (exact fp32 math, zero fp32 intermediate sweeps)."""
    grad_c = grad.contiguous()
    out_c = out.contiguous()
    near_c = near_out.contiguous()
    near_lse_c = near_lse.contiguous()
    lse_c = lse.contiguous()
    share_c = sink_share.contiguous()
    batch, heads, seq_len, head_dim = near_c.shape
    grad_near_out = torch.empty_like(near_c)
    grad_near_lse = torch.empty((batch, heads, seq_len), device=near_c.device, dtype=torch.float32)
    grad_sinks = torch.empty((batch, heads, seq_len), device=near_c.device, dtype=sinks_dtype)
    if batch and heads and seq_len and head_dim:
        block_d = triton.next_power_of_2(head_dim)
        tile_s = max(1, min(8, 1024 // block_d))
        grid = (triton.cdiv(seq_len, tile_s), batch * heads)
        _split_merge_bwd_kernel[grid](
            grad_c,
            out_c,
            near_c,
            near_lse_c,
            lse_c,
            share_c,
            grad_near_out,
            grad_near_lse,
            grad_sinks,
            seq_len,
            heads,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            TILE_S=tile_s,
            EXACT_D=(head_dim == block_d),
            num_warps=4,
        )
    return grad_near_out, grad_near_lse, grad_sinks.unsqueeze(-1)


def fused_sink_sigmoid_gate_lora_linear(
    raw_out: torch.Tensor,
    sink_share: torch.Tensor,
    gate_logits: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a_weight: torch.Tensor | None,
    lora_b_weight: torch.Tensor | None,
    scaling: float,
) -> torch.Tensor:
    """Fused ``o_proj(((raw_out * sink_share).T) * sigmoid(gate_logits))`` sharing ``raw_out`` with attention."""
    return _FusedSinkSigmoidGateLoraLinear.apply(
        raw_out, sink_share, gate_logits, base_weight, lora_a_weight, lora_b_weight, float(scaling)
    )


def fused_sigmoid_gate_lora_linear(
    attn_output: torch.Tensor,
    gate_logits: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a_weight: torch.Tensor | None,
    lora_b_weight: torch.Tensor | None,
    scaling: float,
) -> torch.Tensor:
    """Fused ``o_proj(attn_output * sigmoid(gate_logits))`` dropping the ``[N, 3072]`` gated activation save."""
    return _FusedSigmoidGateLoraLinear.apply(
        attn_output, gate_logits, base_weight, lora_a_weight, lora_b_weight, scaling
    )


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


@triton.jit(
    do_not_specialize=[
        "total_w_units",
        "w0_u",
        "w1_u",
        "w2_u",
        "w3_u",
        "w4_u",
        "w5_u",
        "o1_u",
        "o2_u",
        "o3_u",
        "o4_u",
        "o5_u",
        "b1",
        "b2",
        "b3",
        "b4",
        "b5",
    ]
)
def _pack_last_dim_kernel(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    out_ptr,
    total_w_units,
    w0_u,
    w1_u,
    w2_u,
    w3_u,
    w4_u,
    w5_u,
    o1_u,
    o2_u,
    o3_u,
    o4_u,
    o5_u,
    b1,
    b2,
    b3,
    b4,
    b5,
    BLOCK: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
    NUM_SLICES: tl.constexpr = 6,
):
    """Pack 4 or 6 contiguous ``[N, w_i]`` tensors into ``[N, sum(w_i)]`` in one 128-bit ``v4.b32`` launch."""
    row = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1)
    total_w = total_w_units * STRIDE_SCALE
    out_row = out_ptr + row * total_w
    if pid_b < b1:
        w = w0_u * STRIDE_SCALE
        cols = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < w
        val = tl.load(p0 + row * w + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(out_row + cols, val, mask=mask, eviction_policy="evict_first")
    elif pid_b < b2:
        w = w1_u * STRIDE_SCALE
        off = o1_u * STRIDE_SCALE
        cols = (pid_b - b1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < w
        val = tl.load(p1 + row * w + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(out_row + off + cols, val, mask=mask, eviction_policy="evict_first")
    elif pid_b < b3:
        w = w2_u * STRIDE_SCALE
        off = o2_u * STRIDE_SCALE
        cols = (pid_b - b2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < w
        val = tl.load(p2 + row * w + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(out_row + off + cols, val, mask=mask, eviction_policy="evict_first")
    elif NUM_SLICES == 4 or pid_b < b4:
        w = w3_u * STRIDE_SCALE
        off = o3_u * STRIDE_SCALE
        cols = (pid_b - b3).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < w
        val = tl.load(p3 + row * w + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(out_row + off + cols, val, mask=mask, eviction_policy="evict_first")
    elif pid_b < b5:
        w = w4_u * STRIDE_SCALE
        off = o4_u * STRIDE_SCALE
        cols = (pid_b - b4).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < w
        val = tl.load(p4 + row * w + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(out_row + off + cols, val, mask=mask, eviction_policy="evict_first")
    else:
        w = w5_u * STRIDE_SCALE
        off = o5_u * STRIDE_SCALE
        cols = (pid_b - b5).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < w
        val = tl.load(p5 + row * w + cols, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(out_row + off + cols, val, mask=mask, eviction_policy="evict_first")


def _pack_last_dim_fast(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Fast 128-bit ``v4.b32`` concatenation along dim -1 for 4 or 6 contiguous 2D CUDA tensors, else ``torch.cat``."""
    num = len(tensors)
    if num not in (4, 6):
        return torch.cat(tensors, dim=-1)
    n_rows = tensors[0].shape[0]
    dtype = tensors[0].dtype
    widths = [t.shape[1] for t in tensors]
    if not (
        tensors[0].is_cuda
        and n_rows > 0
        and all(
            t.dtype == dtype and t.is_contiguous() and w > 0 and w % 8 == 0 and t.data_ptr() % 16 == 0
            for t, w in zip(tensors, widths, strict=True)
        )
    ):
        return torch.cat(tensors, dim=-1)

    total_w = sum(widths)
    out = torch.empty((n_rows, total_w), device=tensors[0].device, dtype=dtype)
    block = _GATE_BLOCK
    offs = [0]
    for w in widths[:-1]:
        offs.append(offs[-1] + w)
    blks = [triton.cdiv(w, block) for w in widths]
    b_pref = [0]
    for b in blks:
        b_pref.append(b_pref[-1] + b)
    total_blks = b_pref[-1]

    p = tensors + [tensors[0]] * (6 - num)
    wu = [w // 8 for w in widths] + [0] * (6 - num)
    ou = [o // 8 for o in offs] + [0] * (6 - num)
    bp = b_pref + [total_blks] * (7 - len(b_pref))
    _pack_last_dim_kernel[(n_rows, total_blks)](
        p[0], p[1], p[2], p[3], p[4], p[5], out,
        total_w // 8,
        wu[0], wu[1], wu[2], wu[3], wu[4], wu[5],
        ou[1], ou[2], ou[3], ou[4], ou[5],
        bp[1], bp[2], bp[3], bp[4], bp[5],
        BLOCK=block, STRIDE_SCALE=8, NUM_SLICES=num, num_warps=4,
    )  # fmt: skip
    return out


class _FusedLoraLinear(torch.autograd.Function):
    """Zero-copy ``F.linear(x, base_w) + scaling * F.linear(F.linear(x, lora_a), lora_b)`` using in-place ``addmm_``.
    SAC-safe: when selective checkpointing is active with ``x.shape[-1] >= SAC_MIN_CONTRACTION`` (so SAC caches
    ``base_2d`` and forbids mutating it), uses out-of-place ``torch.addmm`` while keeping fused ``d_x.addmm_`` bwd."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a_weight: torch.Tensor,
        lora_b_weight: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        from halo.models.families.inkling2_sac import SAC_MIN_CONTRACTION, is_sac_active  # noqa: PLC0415

        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        base_2d = torch.mm(x_2d, base_weight.t())
        a_in = x_2d if x_2d.dtype == lora_a_weight.dtype else x_2d.to(lora_a_weight.dtype)
        h_a = torch.mm(a_in, lora_a_weight.t())

        h_a_b = h_a if h_a.dtype == base_2d.dtype else h_a.to(base_2d.dtype)
        b_w = lora_b_weight if lora_b_weight.dtype == base_2d.dtype else lora_b_weight.to(base_2d.dtype)
        sac_cached = is_sac_active() and x_2d.shape[-1] >= SAC_MIN_CONTRACTION
        if sac_cached:
            out_2d = torch.addmm(base_2d, h_a_b, b_w.t(), beta=1.0, alpha=float(scaling))
        else:
            out_2d = base_2d.addmm_(h_a_b, b_w.t(), beta=1.0, alpha=float(scaling))

        ctx.scaling = float(scaling)
        ctx.orig_shape = orig_shape
        ctx.save_for_backward(x_2d, base_weight, lora_a_weight, lora_b_weight, h_a)
        return out_2d.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, base_w, lora_a, lora_b, h_a = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        scaling = ctx.scaling

        d_x = torch.mm(g_2d, base_w) if ctx.needs_input_grad[0] else None
        b_g = lora_b if lora_b.dtype == g_2d.dtype else lora_b.to(g_2d.dtype)
        d_h_a = torch.mm(g_2d, b_g).mul_(scaling)
        if d_x is not None:
            d_x.addmm_(
                d_h_a if d_h_a.dtype == d_x.dtype else d_h_a.to(d_x.dtype),
                lora_a if lora_a.dtype == d_x.dtype else lora_a.to(d_x.dtype),
                beta=1.0,
                alpha=1.0,
            )
            d_x = d_x.view(ctx.orig_shape)
        d_a = None
        if ctx.needs_input_grad[2]:
            d_h_a_a = d_h_a if d_h_a.dtype == lora_a.dtype else d_h_a.to(lora_a.dtype)
            x_a = x_2d if x_2d.dtype == lora_a.dtype else x_2d.to(lora_a.dtype)
            d_a = torch.mm(d_h_a_a.t(), x_a)
        d_b = None
        if ctx.needs_input_grad[3]:
            g_b = g_2d if g_2d.dtype == lora_b.dtype else g_2d.to(lora_b.dtype)
            h_b = h_a if h_a.dtype == lora_b.dtype else h_a.to(lora_b.dtype)
            d_b = torch.mm(g_b.t(), h_b).mul_(scaling)
        return d_x, None, d_a, d_b, None


def fused_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Zero-copy frozen-base + LoRA linear using in-place ``addmm_`` forward and fused ``d_x.addmm_`` backward."""
    return _FusedLoraLinear.apply(x, base_weight, lora_a_weight, lora_b_weight, scaling)


class _FusedPackedBaseWithLora(torch.autograd.Function):
    """Zero-copy packed frozen base GEMM + packed LoRA-A GEMM + in-place column-slice LoRA-B ``addmm_``, with a
    128-bit ``v4.b32`` Triton backward gradient packer replacing PyTorch's ``SplitWithSizesBackward0``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_base_w: torch.Tensor,
        sizes: tuple[int, ...],
        lora_indices: tuple[int, ...],
        scalings: tuple[float, ...],
        *lora_ab: torch.Tensor,
    ):
        from halo.models.families.inkling2_sac import SAC_MIN_CONTRACTION, is_sac_active  # noqa: PLC0415

        n_lora = len(lora_indices)
        lora_a_list = lora_ab[:n_lora]
        lora_b_list = lora_ab[n_lora:]

        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        packed_2d = torch.mm(x_2d, packed_base_w.t())

        packed_a = torch.cat(lora_a_list, dim=0)
        a_in = x_2d if x_2d.dtype == packed_a.dtype else x_2d.to(packed_a.dtype)
        h_a_all = torch.mm(a_in, packed_a.t())

        offsets = [0]
        for sz in sizes:
            offsets.append(offsets[-1] + sz)
        ranks = [w.shape[0] for w in lora_a_list]
        r_offs = [0]
        for r in ranks:
            r_offs.append(r_offs[-1] + r)

        sac_cached = is_sac_active() and x_2d.shape[-1] >= SAC_MIN_CONTRACTION
        lead = orig_shape[:-1]
        if not sac_cached:
            for slot, idx in enumerate(lora_indices):
                c0, c1 = offsets[idx], offsets[idx + 1]
                r0, r1 = r_offs[slot], r_offs[slot + 1]
                h_a_i = h_a_all[:, r0:r1]
                if h_a_i.dtype != packed_2d.dtype:
                    h_a_i = h_a_i.to(packed_2d.dtype)
                b_w = lora_b_list[slot]
                if b_w.dtype != packed_2d.dtype:
                    b_w = b_w.to(packed_2d.dtype)
                packed_2d[:, c0:c1].addmm_(h_a_i, b_w.t(), beta=1.0, alpha=float(scalings[slot]))
            outputs = packed_2d.view(*lead, offsets[-1]).split(sizes, dim=-1)
        else:
            out_list = list(packed_2d.view(*lead, offsets[-1]).split(sizes, dim=-1))
            for slot, idx in enumerate(lora_indices):
                c0, c1 = offsets[idx], offsets[idx + 1]
                r0, r1 = r_offs[slot], r_offs[slot + 1]
                h_a_i = h_a_all[:, r0:r1]
                if h_a_i.dtype != packed_2d.dtype:
                    h_a_i = h_a_i.to(packed_2d.dtype)
                b_w = lora_b_list[slot]
                if b_w.dtype != packed_2d.dtype:
                    b_w = b_w.to(packed_2d.dtype)
                out_list[idx] = torch.addmm(
                    packed_2d[:, c0:c1], h_a_i, b_w.t(), beta=1.0, alpha=float(scalings[slot])
                ).view(*lead, sizes[idx])
            outputs = tuple(out_list)

        ctx.orig_shape = orig_shape
        ctx.sizes = sizes
        ctx.lora_indices = lora_indices
        ctx.scalings = scalings
        ctx.ranks = tuple(ranks)
        ctx.save_for_backward(x_2d, packed_base_w, packed_a, h_a_all, *lora_b_list)
        return outputs

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        x_2d, packed_base_w, packed_a, h_a_all, *lora_b_list = ctx.saved_tensors
        n_rows = x_2d.shape[0]
        sizes = ctx.sizes
        lora_indices = ctx.lora_indices
        scalings = ctx.scalings
        ranks = ctx.ranks
        n_lora = len(lora_indices)

        g_list: list[torch.Tensor] = []
        for g, sz in zip(grad_outs, sizes, strict=True):
            if g is None:
                g_list.append(torch.zeros((n_rows, sz), device=x_2d.device, dtype=packed_base_w.dtype))
            else:
                g_list.append(g.contiguous().view(n_rows, sz))

        d_x = None
        if ctx.needs_input_grad[0]:
            d_packed = _pack_last_dim_fast(g_list)
            d_x = torch.mm(d_packed, packed_base_w)

        r_offs = [0]
        for r in ranks:
            r_offs.append(r_offs[-1] + r)

        d_h_a_list: list[torch.Tensor] = []
        d_b_grads: list[torch.Tensor | None] = [None] * n_lora
        any_d_a = any(ctx.needs_input_grad[5 + slot] for slot in range(n_lora))
        need_d_h_a = (d_x is not None) or any_d_a

        for slot, idx in enumerate(lora_indices):
            g_i = g_list[idx]
            b_w = lora_b_list[slot]
            sc = float(scalings[slot])
            if need_d_h_a:
                b_g = b_w if b_w.dtype == g_i.dtype else b_w.to(g_i.dtype)
                d_h_a_list.append(torch.mm(g_i, b_g).mul_(sc))
            if ctx.needs_input_grad[5 + n_lora + slot]:
                r0, r1 = r_offs[slot], r_offs[slot + 1]
                g_b = g_i if g_i.dtype == b_w.dtype else g_i.to(b_w.dtype)
                h_i = h_a_all[:, r0:r1]
                if h_i.dtype != b_w.dtype:
                    h_i = h_i.to(b_w.dtype)
                d_b_grads[slot] = torch.mm(g_b.t(), h_i).mul_(sc)

        d_a_grads: list[torch.Tensor | None] = [None] * n_lora
        if need_d_h_a and d_h_a_list:
            d_h_a_all = torch.cat(d_h_a_list, dim=-1)
            if d_x is not None:
                d_x.addmm_(
                    d_h_a_all if d_h_a_all.dtype == d_x.dtype else d_h_a_all.to(d_x.dtype),
                    packed_a if packed_a.dtype == d_x.dtype else packed_a.to(d_x.dtype),
                    beta=1.0,
                    alpha=1.0,
                )
            if any_d_a:
                d_h_a_a = d_h_a_all if d_h_a_all.dtype == packed_a.dtype else d_h_a_all.to(packed_a.dtype)
                x_a = x_2d if x_2d.dtype == packed_a.dtype else x_2d.to(packed_a.dtype)
                d_a_all = torch.mm(d_h_a_a.t(), x_a)
                for slot, d_a_i in enumerate(d_a_all.split(ranks, dim=0)):
                    if ctx.needs_input_grad[5 + slot]:
                        d_a_grads[slot] = d_a_i

        if d_x is not None:
            d_x = d_x.view(ctx.orig_shape)
        return (d_x, None, None, None, None, *d_a_grads, *d_b_grads)


def fused_packed_base_with_lora(
    x: torch.Tensor,
    packed_base_w: torch.Tensor,
    sizes: tuple[int, ...],
    lora_indices: tuple[int, ...],
    scalings: tuple[float, ...],
    lora_a_list: list[torch.Tensor],
    lora_b_list: list[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Zero-copy packed frozen base + in-place LoRA ``addmm_`` with fast 128-bit ``v4.b32`` backward packing."""
    return _FusedPackedBaseWithLora.apply(x, packed_base_w, sizes, lora_indices, scalings, *lora_a_list, *lora_b_list)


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
# Wave 8 (W8-3): BF16-input IEEE-FP32 Router GEMM + Fused TopK-Renorm + Sparse Frozen-Weight Backward
# ---------------------------------------------------------------------------

_ROUTER_MAX_EXPERTS = 256
_ROUTER_MAX_TOPK = 16


@triton.jit(do_not_specialize=["n_rows", "num_experts", "hidden_units"])
def _bf16_router_logits_fwd_kernel(
    x_ptr,
    w_ptr,
    logits_ptr,
    n_rows,
    num_experts,
    hidden_units,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Exact IEEE-FP32 ``x @ w.T`` reading ``x`` directly in bf16/fp16 (zero ``[N, H]`` fp32 copy)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    hidden = hidden_units * STRIDE_SCALE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_mask = offs_m < n_rows
    n_mask = offs_n < num_experts

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, hidden, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < hidden
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * hidden + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[:, None] * hidden + offs_k[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(x_tile, tl.trans(w_tile), acc, input_precision="ieee")

    tl.store(
        logits_ptr + offs_m[:, None] * num_experts + offs_n[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
        eviction_policy="evict_first",
    )


@triton.jit(do_not_specialize=["num_experts", "routed_scaling_factor"])
def _fused_sigmoid_bias_topk_renorm_fwd_kernel(
    logits_ptr,
    bias_ptr,
    indices_ptr,
    weights_ptr,
    picked_s_ptr,
    num_experts,
    routed_scaling_factor,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    """Fused ``sigmoid(logits) + bias -> topk -> renorm * scale`` in one register pass (exact lowest-index tie break),
    storing compact ``picked_s [N, TOP_K]`` so backward never saves the full ``[N, E]`` logits matrix."""
    row = tl.program_id(0).to(tl.int64)
    e_offs = tl.arange(0, E_PAD)
    e_mask = e_offs < num_experts
    z = tl.load(logits_ptr + row * num_experts + e_offs, mask=e_mask, other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    b = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(z)
    sb = tl.where(e_mask, s + b, float("-inf"))

    k_offs = tl.arange(0, K_PAD)
    picked_s = tl.zeros((K_PAD,), dtype=tl.float32)
    picked_idx = tl.zeros((K_PAD,), dtype=tl.int64)
    for k in tl.static_range(TOP_K):
        idx = tl.argmax(sb, axis=0)
        pick = e_offs == idx
        s_val = tl.sum(tl.where(pick, s, 0.0), axis=0)
        sb = tl.where(pick, float("-inf"), sb)
        k_pick = k_offs == k
        picked_s = tl.where(k_pick, s_val, picked_s)
        picked_idx = tl.where(k_pick, idx.to(tl.int64), picked_idx)

    k_mask = k_offs < TOP_K
    denom = tl.sum(tl.where(k_mask, picked_s, 0.0), axis=0) + NORM_EPS
    w = tl.div_rn(picked_s, denom) * routed_scaling_factor
    tl.store(indices_ptr + row * TOP_K + k_offs, picked_idx, mask=k_mask)
    tl.store(weights_ptr + row * TOP_K + k_offs, w, mask=k_mask)
    tl.store(picked_s_ptr + row * TOP_K + k_offs, picked_s, mask=k_mask)


@triton.jit(do_not_specialize=["hidden_units", "routed_scaling_factor"])
def _sparse_router_bwd_dx_kernel(
    d_weights_ptr,
    picked_s_ptr,
    indices_ptr,
    w_ptr,
    dx_ptr,
    hidden_units,
    routed_scaling_factor,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NORM_EPS: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Sparse router backward for frozen weights reading compact contiguous ``picked_s [N, TOP_K]`` (16x smaller
    activation save and zero indirect logit gather / sigmoid recompute)."""
    row = tl.program_id(0).to(tl.int64)
    hidden = hidden_units * STRIDE_SCALE
    cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden

    k = tl.arange(0, K_PAD).to(tl.int64)
    k_mask = k < TOP_K
    idx = tl.load(indices_ptr + row * TOP_K + k, mask=k_mask, other=0).to(tl.int64)
    s = tl.where(k_mask, tl.load(picked_s_ptr + row * TOP_K + k, mask=k_mask, other=0.0).to(tl.float32), 0.0)
    dw = tl.load(d_weights_ptr + row * TOP_K + k, mask=k_mask, other=0.0).to(tl.float32)

    denom = tl.sum(s, axis=0) + NORM_EPS
    inv_denom = tl.div_rn(1.0, denom)
    dot = tl.sum(dw * s, axis=0)
    ds = (routed_scaling_factor * inv_denom) * (dw - dot * inv_denom)
    dz = tl.where(k_mask, ds * s * (1.0 - s), 0.0)

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for j in tl.static_range(TOP_K):
        j_mask = k == j
        idx_j = tl.sum(tl.where(j_mask, idx, 0), axis=0)
        dz_j = tl.sum(tl.where(j_mask, dz, 0.0), axis=0)
        w_row = tl.load(w_ptr + idx_j * hidden + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += dz_j * w_row

    tl.store(
        dx_ptr + row * hidden + cols,
        acc.to(dx_ptr.dtype.element_ty),
        mask=col_mask,
        eviction_policy="evict_first",
    )


@triton.jit(do_not_specialize=["num_experts", "routed_scaling_factor"])
def _sigmoid_topk_renorm_bwd_from_s_kernel(
    d_weights_ptr,
    picked_s_ptr,
    indices_ptr,
    d_logits_ptr,
    num_experts,
    routed_scaling_factor,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    NORM_EPS: tl.constexpr,
):
    """Scatter dense ``d_logits`` from compact ``picked_s [N, TOP_K]`` when router weight or aux-loss needs grad."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, K_PAD).to(tl.int64)
    k_mask = k < TOP_K
    idx = tl.load(indices_ptr + row * TOP_K + k, mask=k_mask, other=0).to(tl.int64)
    s = tl.where(k_mask, tl.load(picked_s_ptr + row * TOP_K + k, mask=k_mask, other=0.0).to(tl.float32), 0.0)
    dw = tl.load(d_weights_ptr + row * TOP_K + k, mask=k_mask, other=0.0).to(tl.float32)

    denom = tl.sum(s, axis=0) + NORM_EPS
    inv_denom = tl.div_rn(1.0, denom)
    dot = tl.sum(dw * s, axis=0)
    ds = (routed_scaling_factor * inv_denom) * (dw - dot * inv_denom)
    dz = ds * s * (1.0 - s)
    tl.store(d_logits_ptr + row * num_experts + idx, dz, mask=k_mask)


class _FusedBf16Router(torch.autograd.Function):
    """BF16-input exact IEEE-FP32 router GEMM + fused sigmoid-bias-topk-renorm + sparse frozen-weight backward."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ):
        orig_shape = hidden_states.shape
        hidden_dim = orig_shape[-1]
        x_2d = hidden_states.contiguous().view(-1, hidden_dim)
        w_c = weight.contiguous()
        b_c = bias.contiguous()
        n_rows = x_2d.shape[0]
        num_experts = w_c.shape[0]
        k_pad = triton.next_power_of_2(top_k)
        e_pad = triton.next_power_of_2(num_experts)
        stride_scale = 8 if (hidden_dim % 8 == 0 and x_2d.data_ptr() % 16 == 0 and w_c.data_ptr() % 16 == 0) else 1

        logits = torch.empty((n_rows, num_experts), device=x_2d.device, dtype=torch.float32)
        indices = torch.empty((n_rows, top_k), device=x_2d.device, dtype=torch.int64)
        weights = torch.empty((n_rows, top_k), device=x_2d.device, dtype=torch.float32)
        picked_s = torch.empty((n_rows, top_k), device=x_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden_dim > 0:
            grid_gemm = (triton.cdiv(n_rows, 32), triton.cdiv(num_experts, 64))
            _bf16_router_logits_fwd_kernel[grid_gemm](
                x_2d, w_c, logits, n_rows, num_experts, hidden_dim // stride_scale,
                BLOCK_M=32, BLOCK_N=64, BLOCK_K=32, STRIDE_SCALE=stride_scale, num_warps=4,
            )  # fmt: skip
            _fused_sigmoid_bias_topk_renorm_fwd_kernel[(n_rows,)](
                logits, b_c, indices, weights, picked_s, num_experts, float(routed_scaling_factor),
                TOP_K=top_k, K_PAD=k_pad, E_PAD=e_pad, NORM_EPS=_TOPK_WEIGHT_NORM_EPS, num_warps=4,
            )  # fmt: skip

        ctx.orig_shape = orig_shape
        ctx.in_dtype = x_2d.dtype
        ctx.top_k = top_k
        ctx.k_pad = k_pad
        ctx.num_experts = num_experts
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.mark_non_differentiable(indices)
        ctx.save_for_backward(
            x_2d if ctx.needs_input_grad[1] else None,
            w_c,
            picked_s,
            indices,
        )
        return logits, weights, indices

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor | None, grad_weights: torch.Tensor | None, _grad_indices):
        x_2d, w_c, picked_s, indices = ctx.saved_tensors
        n_rows = picked_s.shape[0]
        num_experts = ctx.num_experts
        hidden_dim = w_c.shape[1]
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])

        # Fast sparse path when router weight is frozen and aux-loss grad_logits is absent (Inkling-2-Mini LoRA).
        if need_dx and not need_dw and grad_logits is None and grad_weights is not None:
            dw = grad_weights.contiguous()
            dx = torch.empty((n_rows, hidden_dim), device=w_c.device, dtype=ctx.in_dtype)
            if n_rows > 0 and hidden_dim > 0:
                stride_scale = 8 if (hidden_dim % 8 == 0 and w_c.data_ptr() % 16 == 0) else 1
                block_h = _MSG_GATE_BLOCK if hidden_dim >= _MSG_GATE_BLOCK else _ELEM_BLOCK
                grid = (n_rows, triton.cdiv(hidden_dim, block_h))
                _sparse_router_bwd_dx_kernel[grid](
                    dw, picked_s, indices, w_c, dx, hidden_dim // stride_scale,
                    ctx.routed_scaling_factor,
                    TOP_K=ctx.top_k, K_PAD=ctx.k_pad, BLOCK_H=block_h,
                    NORM_EPS=_TOPK_WEIGHT_NORM_EPS, STRIDE_SCALE=stride_scale, num_warps=4,
                )  # fmt: skip
            return dx.view(ctx.orig_shape), None, None, None, None

        d_logits = (
            grad_logits.contiguous().float()
            if grad_logits is not None
            else torch.zeros((n_rows, num_experts), device=picked_s.device, dtype=torch.float32)
        )
        if grad_weights is not None and n_rows > 0:
            dw = grad_weights.contiguous()
            d_logits_w = torch.zeros((n_rows, num_experts), device=picked_s.device, dtype=torch.float32)
            _sigmoid_topk_renorm_bwd_from_s_kernel[(n_rows,)](
                dw, picked_s, indices, d_logits_w, num_experts, ctx.routed_scaling_factor,
                TOP_K=ctx.top_k, K_PAD=ctx.k_pad, NORM_EPS=_TOPK_WEIGHT_NORM_EPS,
            )  # fmt: skip
            d_logits = d_logits + d_logits_w if grad_logits is not None else d_logits_w

        d_x = torch.mm(d_logits, w_c.float()).to(ctx.in_dtype).view(ctx.orig_shape) if need_dx else None
        d_w = torch.mm(d_logits.t(), x_2d.float()).to(w_c.dtype) if need_dw else None
        return d_x, d_w, None, None, None


def fused_bf16_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused BF16-input exact IEEE-FP32 router GEMM + sigmoid-bias-topk-renorm + sparse frozen-weight backward."""
    return _FusedBf16Router.apply(hidden_states, weight, bias, top_k, routed_scaling_factor)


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
