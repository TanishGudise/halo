"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU, the clamped
SwiGLU family and Inkling 2's softcapped SwiGLU. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in
place and returns its gradient as one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family
_SOFTCAPPED_SWIGLU = 3  # Inkling 2: softcap(gate) * sigmoid(gate) * softcap(up), the caps in alpha and limit

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)
# Past both of Inkling 2's caps (4 on the gate, 25 on up), at them and inside, both signs; every gate against every up.
_SOFTCAPPED_PROBE_INPUT = (-90.0, -30.0, -25.0, -9.0, -4.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 4.0, 9.0, 25.0, 30.0, 90.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def softcapped_swiglu_mul_eager(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """Inkling 2 and Inkling-2-Mini: in fp32, ``cap * tanh(x / cap)`` on the gate's linear factor and on ``up``, the
    sigmoid on the raw gate, cast back to the input dtype."""
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    capped_gate = torch.tanh(gate / gate_cap) * gate_cap
    capped_up = torch.tanh(up / up_cap) * up_cap
    return (capped_gate * torch.sigmoid(gate) * capped_up).to(input_dtype)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4, Qwen/GLM, and Inkling 2 (width 1152 = 9 * 128, zero masked tail lanes) expert widths so every
    CTA processes 1024 elements across 4 warps (8 bf16/thread = 128-bit ``v4.b32`` streaming loads and stores)."""
    if width <= 1024:
        block_m, rows, tile_r = 1024, 4, 1
    elif width % 512 != 0 and width % 128 == 0:
        block_m, rows, tile_r = 128, 8, 8
    else:
        block_m, rows, tile_r = 512, 8, 2
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {
        "BLOCK_M": block_m,
        "ROWS": rows,
        "TILE_R": tile_r,
        "EXACT_W": width % block_m == 0,
        "num_warps": 4,
    }


def _glu_stride_scale(width: int, *tensors_and_strides) -> int:
    """Return ``8`` when width, all row strides, and all tensor pointers are 16-byte aligned for bf16/fp16 ``v4.b32``."""
    if width % 8 != 0:
        return 1
    for item in tensors_and_strides:
        if isinstance(item, torch.Tensor):
            if item.element_size() not in (2, 4) or item.data_ptr() % 16 != 0:
                return 1
        elif int(item) % 8 != 0:
            return 1
    return 8


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


@triton.jit
def _softcapped_swiglu_terms(gate, up, gate_cap, up_cap):
    """The capped gate, its sigmoid, the capped up and the two tanh their derivatives reuse."""
    tanh_gate = tanh(gate / gate_cap)
    tanh_up = tanh(up / up_cap)
    return tanh_gate * gate_cap, tl.sigmoid(gate), tanh_up * up_cap, tanh_gate, tanh_up


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width_units,
    stride_gate_units,
    stride_up_units,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    TILE_R: tl.constexpr = 1,
    EXACT_W: tl.constexpr = False,
    STRIDE_SCALE: tl.constexpr = 1,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    width = width_units * STRIDE_SCALE
    stride_gate = stride_gate_units * STRIDE_SCALE
    stride_up = stride_up_units * STRIDE_SCALE
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = True if EXACT_W else (cols < width)
    r_offs = tl.arange(0, TILE_R).to(tl.int64)
    for r0 in tl.static_range(0, ROWS, TILE_R):
        rows = row0 + r0 + r_offs
        row_mask = rows < n_rows
        mask = row_mask[:, None] if EXACT_W else (row_mask[:, None] & col_mask[None, :])
        gate = tl.load(
            gate_ptr + rows[:, None] * stride_gate + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        up = tl.load(
            up_ptr + rows[:, None] * stride_up + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        elif ACTIVATION == 3:
            capped_gate, sigmoid, capped_up, _, _ = _softcapped_swiglu_terms(gate, up, alpha, limit)
            out = capped_gate * sigmoid * capped_up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + rows[:, None] * width + cols[None, :], out, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width_units,
    stride_gate_units,
    stride_up_units,
    stride_dgate_units,
    stride_dup_units,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    TILE_R: tl.constexpr = 1,
    EXACT_W: tl.constexpr = False,
    STRIDE_SCALE: tl.constexpr = 1,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    width = width_units * STRIDE_SCALE
    stride_gate = stride_gate_units * STRIDE_SCALE
    stride_up = stride_up_units * STRIDE_SCALE
    stride_dgate = stride_dgate_units * STRIDE_SCALE
    stride_dup = stride_dup_units * STRIDE_SCALE
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = True if EXACT_W else (cols < width)
    r_offs = tl.arange(0, TILE_R).to(tl.int64)
    for r0 in tl.static_range(0, ROWS, TILE_R):
        rows = row0 + r0 + r_offs
        row_mask = rows < n_rows
        mask = row_mask[:, None] if EXACT_W else (row_mask[:, None] & col_mask[None, :])
        gate = tl.load(
            gate_ptr + rows[:, None] * stride_gate + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        up = tl.load(
            up_ptr + rows[:, None] * stride_up + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        dout = tl.load(
            dout_ptr + rows[:, None] * width + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        elif ACTIVATION == 3:
            capped_gate, sigmoid, capped_up, tanh_gate, tanh_up = _softcapped_swiglu_terms(gate, up, alpha, limit)
            dgate = (
                dout * capped_up * ((1.0 - tanh_gate * tanh_gate) * sigmoid + capped_gate * sigmoid * (1.0 - sigmoid))
            )
            dup = dout * capped_gate * sigmoid * (1.0 - tanh_up * tanh_up)
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        tl.store(
            dgate_ptr + rows[:, None] * stride_dgate + cols[None, :], dgate, mask=mask, eviction_policy="evict_first"
        )
        tl.store(dup_ptr + rows[:, None] * stride_dup + cols[None, :], dup, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_weighted_dot_kernel(
    gate_ptr,
    up_ptr,
    u_ptr,
    weights_ptr,
    dgate_ptr,
    dup_ptr,
    dw_ptr,
    n_rows,
    width_units,
    stride_gate_units,
    stride_up_units,
    stride_dgate_units,
    stride_dup_units,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_R: tl.constexpr,
    EXACT_W: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    """Fused adjoint backward for frozen-expert ``GLU -> down_proj -> MoEWeightedUnpermute``:
    reads ``u = g_perm @ W_down^T`` once, scales ``dout = w * u`` for ``(dgate, dup)`` and simultaneously
    accumulates exact fp32 ``dw[r] = <u[r], act(gate[r], up[r])> = <g_perm[r], expert_out[r]>`` with zero atomics."""
    row0 = tl.program_id(0).to(tl.int64) * TILE_R
    rows = row0 + tl.arange(0, TILE_R).to(tl.int64)
    row_mask = rows < n_rows
    width = width_units * STRIDE_SCALE
    stride_gate = stride_gate_units * STRIDE_SCALE
    stride_up = stride_up_units * STRIDE_SCALE
    stride_dgate = stride_dgate_units * STRIDE_SCALE
    stride_dup = stride_dup_units * STRIDE_SCALE

    w = tl.load(weights_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    dot_acc = tl.zeros((TILE_R, BLOCK_M), dtype=tl.float32)
    c_offs = tl.arange(0, BLOCK_M)
    for c0 in range(0, width, BLOCK_M):
        cols = c0 + c_offs
        col_mask = True if EXACT_W else (cols < width)
        mask = row_mask[:, None] if EXACT_W else (row_mask[:, None] & col_mask[None, :])
        gate = tl.load(
            gate_ptr + rows[:, None] * stride_gate + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        up = tl.load(
            up_ptr + rows[:, None] * stride_up + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        u = tl.load(
            u_ptr + rows[:, None] * width + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        dout = u * w[:, None]
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            act_val = activated * up
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            act_val = activated * up
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        elif ACTIVATION == 3:
            capped_gate, sigmoid, capped_up, tanh_gate, tanh_up = _softcapped_swiglu_terms(gate, up, alpha, limit)
            act_val = capped_gate * sigmoid * capped_up
            dgate = (
                dout * capped_up * ((1.0 - tanh_gate * tanh_gate) * sigmoid + capped_gate * sigmoid * (1.0 - sigmoid))
            )
            dup = dout * capped_gate * sigmoid * (1.0 - tanh_up * tanh_up)
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            act_val = activated * up_g
            dglu = s + gate_a * alpha * s * (1.0 - s)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        if COMPUTE_DW:
            if EXACT_W:
                dot_acc += u * act_val
            else:
                dot_acc += tl.where(col_mask[None, :], u * act_val, 0.0)
        tl.store(
            dgate_ptr + rows[:, None] * stride_dgate + cols[None, :], dgate, mask=mask, eviction_policy="evict_first"
        )
        tl.store(dup_ptr + rows[:, None] * stride_dup + cols[None, :], dup, mask=mask, eviction_policy="evict_first")

    if COMPUTE_DW:
        tl.store(dw_ptr + rows, tl.sum(dot_acc, axis=1), mask=row_mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _kernel_args(combine: GluCombine) -> dict:
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
    }


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid, tile = _glu_launch(n_rows, width)
    stride_scale = _glu_stride_scale(width, gate, up, out, gate.stride(0), up.stride(0))
    _glu_fwd_kernel[grid](
        gate,
        up,
        out,
        n_rows,
        width // stride_scale,
        gate.stride(0) // stride_scale,
        up.stride(0) // stride_scale,
        STRIDE_SCALE=stride_scale,
        **_kernel_args(combine),
        **tile,
    )
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
) -> None:
    n_rows, width = gate.shape
    grid, tile = _glu_launch(n_rows, width)
    grad_2d = grad_out.contiguous().view(n_rows, width)
    stride_scale = _glu_stride_scale(
        width,
        gate,
        up,
        grad_2d,
        dgate,
        dup,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
    )
    _glu_bwd_kernel[grid](
        gate,
        up,
        grad_2d,
        dgate,
        dup,
        n_rows,
        width // stride_scale,
        gate.stride(0) // stride_scale,
        up.stride(0) // stride_scale,
        dgate.stride(0) // stride_scale,
        dup.stride(0) // stride_scale,
        STRIDE_SCALE=stride_scale,
        **_kernel_args(combine),
        **tile,
    )


def _glu_backward_weighted_dot(
    gate: torch.Tensor,
    up: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
    *,
    compute_dw: bool,
) -> torch.Tensor | None:
    """Fused adjoint GLU backward + exact fp32 ``dw[r] = <u[r], act(gate[r], up[r])>``."""
    n_rows, width = gate.shape
    dw = torch.empty(n_rows if compute_dw else 0, device=gate.device, dtype=torch.float32) if compute_dw else None
    if n_rows == 0 or width == 0:
        if dw is not None:
            dw.zero_()
        return dw
    u_2d = u.contiguous().view(n_rows, width)
    w_c = weights.contiguous().view(n_rows)
    block_m = 128
    tile_r = 4
    stride_scale = _glu_stride_scale(
        width,
        gate,
        up,
        u_2d,
        dgate,
        dup,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
    )
    _glu_bwd_weighted_dot_kernel[(triton.cdiv(n_rows, tile_r),)](
        gate,
        up,
        u_2d,
        w_c,
        dgate,
        dup,
        dw if dw is not None else w_c,
        n_rows,
        width // stride_scale,
        gate.stride(0) // stride_scale,
        up.stride(0) // stride_scale,
        dgate.stride(0) // stride_scale,
        dup.stride(0) // stride_scale,
        COMPUTE_DW=compute_dw,
        BLOCK_M=block_m,
        TILE_R=tile_r,
        EXACT_W=(width % block_m == 0),
        STRIDE_SCALE=stride_scale,
        num_warps=2,
        **_kernel_args(combine),
    )
    return dw


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @classmethod
    def softcapped_swiglu(cls, gate_cap: float, up_cap: float) -> GluCombine:
        """Inkling 2's: the gate's cap rides in ``alpha`` and up's in ``limit``."""
        return cls(_SOFTCAPPED_SWIGLU, alpha=float(gate_cap), limit=float(up_cap))

    @property
    def name(self) -> str:
        if self.activation == _SOFTCAPPED_SWIGLU:
            return "softcapped_swiglu"
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.activation == _SOFTCAPPED_SWIGLU:
            return softcapped_swiglu_mul_eager(gate, up, self.alpha, self.limit)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager


def resolve_softcapped_swiglu_mul(act_fn: object) -> GluCombine:
    """The fused combine computing ``act_fn(gate, up)``, a softcapped SwiGLU read at its own caps
    (``act_fn.gate_softcap.softcap`` and ``act_fn.up_softcap.softcap``). Raises ``TypeError`` where ``act_fn`` lacks
    them or does not compute :func:`softcapped_swiglu_mul_eager` at them bit for bit over the probe, as the kernel
    would then compute another function."""
    try:
        caps = (float(act_fn.gate_softcap.softcap), float(act_fn.up_softcap.softcap))
    except AttributeError as error:
        raise TypeError(
            f"{type(act_fn).__name__} names no gate_softcap.softcap and up_softcap.softcap, so the softcapped SwiGLU "
            "kernel has no caps to run at; the experts' activation is not Inkling 2's."
        ) from error
    values = torch.tensor(_SOFTCAPPED_PROBE_INPUT, dtype=torch.float32, device="cpu")
    gate, up = values.repeat_interleave(values.numel()), values.repeat(values.numel())
    expected = softcapped_swiglu_mul_eager(gate, up, *caps)
    with torch.no_grad():
        out = act_fn(gate, up)
    if not (isinstance(out, torch.Tensor) and out.dtype == expected.dtype and torch.equal(out, expected)):
        raise TypeError(
            f"{type(act_fn).__name__}(gate, up) is not the softcapped SwiGLU at caps {caps} over the probe, so the "
            "fused kernel would compute another function; the experts' activation changed upstream."
        )
    return GluCombine.softcapped_swiglu(*caps)
