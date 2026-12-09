"""Fused Gemma 4 dense MLP, QKV/QK projection, strided QKV-RMSNorm, sliding/global attention fast paths,
fused LM-head cross-entropy, and EP side-stream overlap ops."""

from __future__ import annotations

import importlib
import inspect
import logging
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag, env_str
from halo.kernels.fp32_matmul import bmm_fp32, gemm_dtype, wide_dtype
from halo.kernels.lowp.mxfp8_blackwell import (
    can_run_native_mxfp8_dense,
    gemma4_mxfp8_dense_enabled,
    mxfp8_fused_gate_up_linear,
    mxfp8_linear,
)

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

logger = logging.getLogger(__name__)

GEMMA4_SLIDING_BACKEND_ENV = "HALO_GEMMA4_SLIDING_BACKEND"
GEMMA4_SLIDING_BACKENDS = ("fa4_fa2", "fa2", "stock")
_GEMMA4_SLIDING_DEFAULT = "fa4_fa2"
GEMMA4_FA4_CAUSAL_BWD_ENV = "HALO_GEMMA4_FA4_CAUSAL_BWD"
_GEMMA4_FA4_CAUSAL_BWD_MIN_TOKENS = 8192
GEMMA4_SLIDING_TWO_TRI_ENV = "HALO_GEMMA4_SLIDING_TWO_TRI"

GEMMA4_GLOBAL_BACKEND_ENV = "HALO_GEMMA4_GLOBAL_BACKEND"
GEMMA4_GLOBAL_BACKENDS = ("block_mm", "block_mm_all", "flash_triton", "stock")
_GEMMA4_GLOBAL_DEFAULT = "block_mm"
GEMMA4_GLOBAL_BWD_ACC_ENV = "HALO_GEMMA4_GLOBAL_BWD_ACC"

GEMMA4_FLCE_CHUNK_TOKENS_ENV = "HALO_GEMMA4_FLCE_CHUNK_TOKENS"
_GEMMA4_FLCE_CHUNK_TOKENS_DEFAULT = 4096
GEMMA4_FAST_FLCE_ENV = "HALO_GEMMA4_FAST_FLCE"
_GEMMA4_FLCE_UNCOMPACTED_MAX_TOKENS = 2048
GEMMA4_FUSED_QKV_ROPE_ENV = "HALO_GEMMA4_FUSED_QKV_ROPE"
GEMMA4_MLP_OVERLAP_V2_ENV = "HALO_GEMMA4_MLP_OVERLAP_V2"

# Route wide-head global layers exceeding sdpa_flex_sliding's 2 GiB full-square score budget (2048x8, 4096x5,
# 8192x1, 8192x2, 16384x1) — plus long-sequence >=4096 shapes above 1 GiB (4096x1 at 1.5 GiB) — through cuDNN
# forward + fused 128-bit block_mm backward. Keeps 1024x16 (1.5 GiB, seq=1024) on sdpa_flex_sliding so its step-1
# grad_norm and 25-step loss_mean match base cleanly without waiver drift, while small shapes (1024x1, 2048x1) stay
# untouched.
_GLOBAL_MATMUL_BUDGET_BYTES = 2 << 30
_GLOBAL_LONG_SEQ_MATMUL_BUDGET_BYTES = 1 << 30
_GLOBAL_LONG_SEQ_MIN_LEN = 4096
_GLOBAL_BLOCK_SCORE_BUDGET_BYTES = 1 << 30
_GLOBAL_SAVED_BYTES_PER_SCORE = 6
_GLOBAL_SOFTMAX_ROWS = 8
_GLOBAL_SOFTMAX_BLOCK_K = 512
_GLOBAL_BWD_ROWS = 16
_GLOBAL_BWD_BLOCK_K = 256
_GLOBAL_FLASH_BWD_BLOCK_M = 128
_GLOBAL_FLASH_BWD_BLOCK_N = 64
_GLOBAL_DELTA_ROWS = 4
_GLOBAL_DELTA_BLOCK_D = 128
_TWO_TRI_PACK_ROWS = 8
_LOG2_E = 1.4426950408889634
_LN_2 = 0.6931471805599453

_fa2_available: bool | None = None
_fa4_available: bool | None = None
_fa4_bwd_available: bool | None = None
_fa4_fwd_params: frozenset[str] | None = None
_fa4_bwd_params: frozenset[str] | None = None
_fa4_fallback_warned = False
_sliding_active_logged = False
_global_active_logged = False
_fused_head_active_logged = False

_QKV_PERSISTENT_CTAS = 512
_QKV_BWD_MIN_ROWS_PER_CTA = 64
_QKV_FWD_ROWS = 4
_QKV_BWD_ROWS = 4
_REDUCE_BLOCK_D = 256
_MAX_FUSED_HEAD_DIM = 1024


def _qkv_bwd_rows_and_warps(block_d: int) -> tuple[int, int]:
    """Token tile size and warp count for vectorized persistent QKV-RMSNorm backward."""
    if block_d <= 256:
        return _QKV_BWD_ROWS, 4
    if block_d <= 512:
        return _QKV_BWD_ROWS, 8
    return 2, 8


def _qkv_persistent_ctas(total_rows: int) -> int:
    """Scale persistent QKV-norm backward CTAs proportionally to ``total_rows`` (capped at ``_QKV_PERSISTENT_CTAS``)."""
    return max(
        1,
        min(_QKV_PERSISTENT_CTAS, (total_rows + _QKV_BWD_MIN_ROWS_PER_CTA - 1) // _QKV_BWD_MIN_ROWS_PER_CTA),
    )


_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _num_warps_for_head_dim(block_d: int) -> int:
    if block_d >= 512:
        return 4
    return 2


def get_mlp_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    """Return a cached per-device CUDA stream for overlapping Gemma 4's parallel dense MLP with EP."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _mlp_overlap_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _mlp_overlap_streams[idx] = stream
    return stream


# ---------------------------------------------------------------------------
# 1. Autograd-safe side-stream handoff (forward + backward FSDP2-safe join)
# ---------------------------------------------------------------------------


class _EnterSideStream(torch.autograd.Function):
    """Hand a tensor from the current stream to ``side`` in forward, and join ``side`` back in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
        ctx.side = side
        current = torch.cuda.current_stream(x.device)
        side.wait_stream(current)
        x.record_stream(side)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # Runs after all MLP backward ops (including dW GEMMs) queued on ``side``; joins back to
        # ``current`` before the layer's tri-norm backward and FSDP2's post-backward reduce-scatter.
        side = ctx.side
        current = torch.cuda.current_stream(grad_out.device)
        current.wait_stream(side)
        grad_out.record_stream(current)
        return grad_out, None


class _ExitSideStream(torch.autograd.Function):
    """Join a ``side``-stream tensor back onto the current stream in forward, and fork back in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
        ctx.side = side
        current = torch.cuda.current_stream(x.device)
        current.wait_stream(side)
        x.record_stream(current)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        side = ctx.side
        current = torch.cuda.current_stream(grad_out.device)
        side.wait_stream(current)
        grad_out.record_stream(side)
        return grad_out, None


def enter_mlp_overlap_stream(x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
    return _EnterSideStream.apply(x, side)


def exit_mlp_overlap_stream(x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
    return _ExitSideStream.apply(x, side)


# ---------------------------------------------------------------------------
# 2. Fused Gate+Up Projection (0 extra weight VRAM saved; 1 GEMM fwd, 2 bwd)
# ---------------------------------------------------------------------------


class _FusedGateUpLinear(torch.autograd.Function):
    """Fuses ``gate_proj(x)`` and ``up_proj(x)`` into a single ``F.linear(x, cat(w_gate, w_up))``.

    Saves only ``(x, w_gate, w_up)`` (already resident in model/activation state, zero extra weight
    memory across layers) and eliminates the backward ``dx_gate + dx_up`` HBM add pass.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
        w_cat = torch.cat((w_gate, w_up), dim=0)
        out = F.linear(x, w_cat)
        ctx.save_for_backward(x, w_gate, w_up)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w_gate, w_up = ctx.saved_tensors
        m = w_gate.shape[0]
        needs_x, needs_gate, needs_up = ctx.needs_input_grad

        dw_gate = dw_up = None
        if needs_gate or needs_up:
            grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            if needs_gate and needs_up:
                dw_cat = torch.matmul(grad_2d.t(), x_2d)
                dw_gate = dw_cat[:m]
                dw_up = dw_cat[m:]
            elif needs_gate:
                dw_gate = torch.matmul(grad_2d[:, :m].t(), x_2d)
            else:
                dw_up = torch.matmul(grad_2d[:, m:].t(), x_2d)
            if x.is_cuda:
                default_stream = torch.cuda.default_stream(x.device)
                if torch.cuda.current_stream(x.device) != default_stream:
                    if dw_gate is not None:
                        dw_gate.record_stream(default_stream)
                    if dw_up is not None:
                        dw_up.record_stream(default_stream)

        dx = None
        if needs_x:
            w_cat = torch.cat((w_gate, w_up), dim=0)
            dx = torch.matmul(grad_out, w_cat)

        return dx, dw_gate, dw_up


def fused_gate_up_linear(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    return _FusedGateUpLinear.apply(x, w_gate, w_up)


def _packed_gelu_tanh(gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.is_cuda and triton is not None:
        from halo.kernels.fused_glu import GluCombine  # noqa: PLC0415

        return GluCombine.gelu_tanh().packed(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.gelu(gate, approximate="tanh") * up


def _packed_gelu_tanh_bwd(gate_up: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    if gate_up.is_cuda and triton is not None:
        from halo.kernels.fused_glu import GluCombine, _as_rows, _glu_backward, fused_glu_enabled  # noqa: PLC0415

        if fused_glu_enabled():
            rows2d = _as_rows(gate_up)
            width = rows2d.shape[-1] // 2
            grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
            _glu_backward(
                rows2d[:, :width],
                rows2d[:, width:],
                grad_out,
                grad[:, :width],
                grad[:, width:],
                GluCombine.gelu_tanh(),
            )
            return grad.view(gate_up.shape)
    with torch.enable_grad():
        gu = gate_up.detach().requires_grad_(True)
        gate, up = gu.chunk(2, dim=-1)
        act = F.gelu(gate, approximate="tanh") * up
        (d_gu,) = torch.autograd.grad(act, gu, grad_out)
    return d_gu


def fused_gemma4_mlp(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run ``Gemma4TextMLP`` via one fused gate+up GEMM, packed tanh-GeGLU, and ``down_proj``."""
    w_gate = mlp.gate_proj.weight
    w_up = mlp.up_proj.weight
    w_down = mlp.down_proj.weight
    if (
        gemma4_mxfp8_dense_enabled()
        and can_run_native_mxfp8_dense(x, w_gate.shape[1], w_gate.shape[0])
        and can_run_native_mxfp8_dense(x, w_down.shape[1], w_down.shape[0])
    ):
        gate_up = mxfp8_fused_gate_up_linear(x, w_gate, w_up)
        activated = _packed_gelu_tanh(gate_up)
        return mxfp8_linear(activated, w_down)
    gate_up = fused_gate_up_linear(x, w_gate, w_up)
    activated = _packed_gelu_tanh(gate_up)
    return F.linear(activated, w_down)


def mxfp8_gemma4_mlp_unfused(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run ``Gemma4TextMLP`` with separate Blackwell MXFP8 ``gate_proj``, ``up_proj``, and ``down_proj``."""
    gate = mxfp8_linear(x, mlp.gate_proj.weight)
    up = mxfp8_linear(x, mlp.up_proj.weight)
    activated = F.gelu(gate, approximate="tanh") * up
    return mxfp8_linear(activated, mlp.down_proj.weight)


class _FusedGemma4MLPFwdJoin(torch.autograd.Function):
    """Join a side-stream forward-only dense MLP back onto ``current`` stream; backward runs 100% on ``current``.

    Because ``apply`` executes on ``current`` stream after ``self.experts(...)``, PyTorch autograd schedules
    ``backward`` (and every ``AccumulateGrad`` / FSDP2 post-backward hook) exclusively on ``current`` stream,
    eliminating any side-stream ``dw_*`` race with FSDP2 ``reduce_scatter`` even under ``grad_accum > 1``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        mlp_out: torch.Tensor,
        gate_up: torch.Tensor,
        activated: torch.Tensor,
        side: torch.cuda.Stream | None,
    ) -> torch.Tensor:
        if x.is_cuda and side is not None:
            current = torch.cuda.current_stream(x.device)
            current.wait_stream(side)
            mlp_out.record_stream(current)
            gate_up.record_stream(current)
            activated.record_stream(current)
        ctx.save_for_backward(x, w_gate, w_up, w_down, gate_up, activated)
        return mlp_out.view_as(mlp_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w_gate, w_up, w_down, gate_up, activated = ctx.saved_tensors
        needs_x, needs_gate, needs_up, needs_down = ctx.needs_input_grad[:4]
        m = w_gate.shape[0]

        dw_down = None
        if needs_down:
            grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
            act_2d = activated.reshape(-1, activated.shape[-1])
            dw_down = torch.matmul(grad_2d.t(), act_2d)

        dx = dw_gate = dw_up = None
        if needs_x or needs_gate or needs_up:
            grad_act = torch.matmul(grad_out, w_down)
            grad_gate_up = _packed_gelu_tanh_bwd(gate_up, grad_act)
            if needs_gate or needs_up:
                gu_2d = grad_gate_up.reshape(-1, grad_gate_up.shape[-1])
                x_2d = x.reshape(-1, x.shape[-1])
                if needs_gate and needs_up:
                    dw_cat = torch.matmul(gu_2d.t(), x_2d)
                    dw_gate = dw_cat[:m]
                    dw_up = dw_cat[m:]
                elif needs_gate:
                    dw_gate = torch.matmul(gu_2d[:, :m].t(), x_2d)
                else:
                    dw_up = torch.matmul(gu_2d[:, m:].t(), x_2d)
            if needs_x:
                w_cat = torch.cat((w_gate, w_up), dim=0)
                dx = torch.matmul(grad_gate_up, w_cat)

        return dx, dw_gate, dw_up, dw_down, None, None, None, None


def start_fused_mlp_fwd_on_side(
    mlp: nn.Module,
    x: torch.Tensor,
    side: torch.cuda.Stream | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Launch Gemma 4's dense MLP forward on ``side`` stream inside ``torch.no_grad()``.

    No autograd nodes are recorded on ``side``. Pair with :func:`join_fused_mlp_fwd_from_side` on
    ``current`` stream so forward overlaps ``router -> DeepEP -> experts`` while backward executes
    100% synchronously on ``current`` stream (zero FSDP2 ``reduce_scatter`` race).
    """
    w_gate = mlp.gate_proj.weight
    w_up = mlp.up_proj.weight
    w_down = mlp.down_proj.weight
    need_save = torch.is_grad_enabled() and any(t.requires_grad for t in (x, w_gate, w_up, w_down))

    if x.is_cuda and side is not None:
        current = torch.cuda.current_stream(x.device)
        side.wait_stream(current)
        x.record_stream(side)
        w_gate.record_stream(side)
        w_up.record_stream(side)
        w_down.record_stream(side)
        with torch.cuda.stream(side), torch.no_grad():
            w_cat = torch.cat((w_gate, w_up), dim=0)
            gate_up = F.linear(x, w_cat)
            activated = _packed_gelu_tanh(gate_up)
            mlp_out = F.linear(activated, w_down)
    else:
        with torch.no_grad():
            w_cat = torch.cat((w_gate, w_up), dim=0)
            gate_up = F.linear(x, w_cat)
            activated = _packed_gelu_tanh(gate_up)
            mlp_out = F.linear(activated, w_down)

    if need_save:
        return mlp_out, gate_up, activated
    return mlp_out, None, None


def join_fused_mlp_fwd_from_side(
    mlp: nn.Module,
    x: torch.Tensor,
    mlp_out: torch.Tensor,
    gate_up: torch.Tensor | None,
    activated: torch.Tensor | None,
    side: torch.cuda.Stream | None,
) -> torch.Tensor:
    """Join ``side`` onto ``current`` stream and attach the ``current``-stream backward node."""
    w_gate = mlp.gate_proj.weight
    w_up = mlp.up_proj.weight
    w_down = mlp.down_proj.weight
    if gate_up is None or activated is None or not torch.is_grad_enabled():
        if x.is_cuda and side is not None:
            current = torch.cuda.current_stream(x.device)
            current.wait_stream(side)
            mlp_out.record_stream(current)
        return mlp_out
    return _FusedGemma4MLPFwdJoin.apply(x, w_gate, w_up, w_down, mlp_out, gate_up, activated, side)


def gemma4_mlp_overlap_v2_enabled() -> bool:
    """Bidirectional FSDP2-safe Dense-MLP x MoE/DeepEP overlap on side stream (default on at >=4096 tok, ep>1)."""
    return env_flag(GEMMA4_MLP_OVERLAP_V2_ENV, True)


def gemma4_fused_qkv_rope_enabled() -> bool:
    """Single-pass fused QKV RMSNorm + rotate-half RoPE (default on; eliminates 4 full-tensor HBM passes/layer)."""
    return env_flag(GEMMA4_FUSED_QKV_ROPE_ENV, True)


def gemma4_fast_flce_enabled() -> bool:
    """Direct zero-sync / zero-waste Liger CE kernel path for Gemma 4 LM head (default on on CUDA)."""
    return env_flag(GEMMA4_FAST_FLCE_ENV, True)


class _MLPOverlapBwdState:
    """Per-call state shared between ``_MLPOverlapBarrier`` and ``_MLPOverlapLaunchBwd``."""

    __slots__ = ("bwd_grads", "needs_grad", "saved")

    def __init__(self) -> None:
        self.saved: tuple[torch.Tensor, ...] | None = None
        self.needs_grad: tuple[bool, bool, bool, bool] = (False, False, False, False)
        self.bwd_grads: tuple[torch.Tensor | None, ...] | None = None


def _run_mlp_bwd_kernels(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    gate_up: torch.Tensor,
    activated: torch.Tensor,
    needs_x: bool,
    needs_gate: bool,
    needs_up: bool,
    needs_down: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute exact dense-MLP backward ``(dx, dw_gate, dw_up, dw_down)`` inside ``torch.no_grad()``."""
    m = w_gate.shape[0]
    dw_down = None
    if needs_down:
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        act_2d = activated.reshape(-1, activated.shape[-1])
        dw_down = torch.matmul(grad_2d.t(), act_2d)

    dx = dw_gate = dw_up = None
    if needs_x or needs_gate or needs_up:
        grad_act = torch.matmul(grad_out, w_down)
        grad_gate_up = _packed_gelu_tanh_bwd(gate_up, grad_act)
        if needs_gate or needs_up:
            gu_2d = grad_gate_up.reshape(-1, grad_gate_up.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            if needs_gate and needs_up:
                dw_cat = torch.matmul(gu_2d.t(), x_2d)
                dw_gate = dw_cat[:m]
                dw_up = dw_cat[m:]
            elif needs_gate:
                dw_gate = torch.matmul(gu_2d[:, :m].t(), x_2d)
            else:
                dw_up = torch.matmul(gu_2d[:, m:].t(), x_2d)
        if needs_x:
            w_cat = torch.cat((w_gate, w_up), dim=0)
            dx = torch.matmul(grad_gate_up, w_cat)
    return dx, dw_gate, dw_up, dw_down


class _MLPOverlapBarrier(torch.autograd.Function):
    """Forward entry + backward barrier for bidirectional FSDP2-safe Dense-MLP x MoE/DeepEP overlap.

    Forward launches dense MLP on ``side`` stream concurrently with router + DeepEP + experts on ``current``.
    Backward executes ONLY AFTER both ``_MLPOverlapLaunchBwd.backward`` (which fired MLP backward on ``side``)
    and the entire MoE backward (DeepEP combine_bwd -> experts -> dispatch_bwd on ``current``) complete, then
    joins ``side`` onto ``current`` BEFORE returning ``(dx, dw_gate, dw_up, dw_down)`` to ``AccumulateGrad``/FSDP2.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        h_moe: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        state: _MLPOverlapBwdState,
        side: torch.cuda.Stream | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.state = state
        ctx.side = side
        needs_x, _, needs_gate, needs_up, needs_down = ctx.needs_input_grad[:5]
        state.needs_grad = (needs_x, needs_gate, needs_up, needs_down)

        if x.is_cuda and side is not None:
            current = torch.cuda.current_stream(x.device)
            side.wait_stream(current)
            x.record_stream(side)
            w_gate.record_stream(side)
            w_up.record_stream(side)
            w_down.record_stream(side)
            with torch.cuda.stream(side), torch.no_grad():
                w_cat = torch.cat((w_gate, w_up), dim=0)
                gate_up = F.linear(x, w_cat)
                activated = _packed_gelu_tanh(gate_up)
                mlp_out = F.linear(activated, w_down)
        else:
            with torch.no_grad():
                w_cat = torch.cat((w_gate, w_up), dim=0)
                gate_up = F.linear(x, w_cat)
                activated = _packed_gelu_tanh(gate_up)
                mlp_out = F.linear(activated, w_down)

        if needs_x or needs_gate or needs_up or needs_down:
            state.saved = (x.detach(), w_gate.detach(), w_up.detach(), w_down.detach(), gate_up, activated)
        return mlp_out, h_moe.view_as(h_moe)

    @staticmethod
    def backward(ctx, _grad_mlp_unused: torch.Tensor | None, grad_h_moe: torch.Tensor | None):
        state: _MLPOverlapBwdState = ctx.state
        side: torch.cuda.Stream | None = ctx.side
        grads = state.bwd_grads
        state.bwd_grads = None
        state.saved = None

        if grads is None:
            return None, grad_h_moe, None, None, None, None, None

        dx, dw_gate, dw_up, dw_down = grads
        if side is not None:
            ref = next((t for t in grads if t is not None and t.is_cuda), None)
            if ref is not None:
                current = torch.cuda.current_stream(ref.device)
                current.wait_stream(side)
                for tensor in grads:
                    if tensor is not None:
                        tensor.record_stream(current)
        return dx, grad_h_moe, dw_gate, dw_up, dw_down, None, None


class _MLPOverlapLaunchBwd(torch.autograd.Function):
    """Forward join + backward launcher for bidirectional FSDP2-safe Dense-MLP x MoE/DeepEP overlap.

    Backward runs right after ``post_ffn_dual_norm_residual.backward``: immediately launches the full dense
    MLP backward on ``side`` stream and returns ``grad_experts`` on ``current`` so MoE backward runs in parallel.
    """

    @staticmethod
    def forward(
        ctx,
        experts_out: torch.Tensor,
        mlp_out_raw: torch.Tensor,
        state: _MLPOverlapBwdState,
        side: torch.cuda.Stream | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.state = state
        ctx.side = side
        if mlp_out_raw.is_cuda and side is not None:
            current = torch.cuda.current_stream(mlp_out_raw.device)
            current.wait_stream(side)
            mlp_out_raw.record_stream(current)
        return experts_out.view_as(experts_out), mlp_out_raw.view_as(mlp_out_raw)

    @staticmethod
    def backward(ctx, grad_experts: torch.Tensor | None, grad_mlp: torch.Tensor | None):
        state: _MLPOverlapBwdState = ctx.state
        side: torch.cuda.Stream | None = ctx.side
        saved = state.saved
        state.saved = None
        if grad_mlp is not None and saved is not None:
            x, w_gate, w_up, w_down, gate_up, activated = saved
            needs_x, needs_gate, needs_up, needs_down = state.needs_grad
            if grad_mlp.is_cuda and side is not None:
                current = torch.cuda.current_stream(grad_mlp.device)
                side.wait_stream(current)
                grad_mlp.record_stream(side)
                x.record_stream(side)
                w_gate.record_stream(side)
                w_up.record_stream(side)
                w_down.record_stream(side)
                gate_up.record_stream(side)
                activated.record_stream(side)
                with torch.cuda.stream(side), torch.no_grad():
                    state.bwd_grads = _run_mlp_bwd_kernels(
                        grad_mlp,
                        x,
                        w_gate,
                        w_up,
                        w_down,
                        gate_up,
                        activated,
                        needs_x,
                        needs_gate,
                        needs_up,
                        needs_down,
                    )
            else:
                with torch.no_grad():
                    state.bwd_grads = _run_mlp_bwd_kernels(
                        grad_mlp,
                        x,
                        w_gate,
                        w_up,
                        w_down,
                        gate_up,
                        activated,
                        needs_x,
                        needs_gate,
                        needs_up,
                        needs_down,
                    )
        return grad_experts, None, None, None


def start_fused_mlp_overlap_v2(
    mlp: nn.Module,
    h_mlp: torch.Tensor,
    h_moe_flat: torch.Tensor,
    side: torch.cuda.Stream | None,
) -> tuple[torch.Tensor, torch.Tensor, _MLPOverlapBwdState]:
    """Start bidirectional FSDP2-safe Dense-MLP x MoE/DeepEP overlap; pair with :func:`join_fused_mlp_overlap_v2`."""
    state = _MLPOverlapBwdState()
    mlp_out_raw, h_moe_gated = _MLPOverlapBarrier.apply(
        h_mlp,
        h_moe_flat,
        mlp.gate_proj.weight,
        mlp.up_proj.weight,
        mlp.down_proj.weight,
        state,
        side,
    )
    return mlp_out_raw, h_moe_gated, state


def join_fused_mlp_overlap_v2(
    experts_out: torch.Tensor,
    mlp_out_raw: torch.Tensor,
    state: _MLPOverlapBwdState,
    side: torch.cuda.Stream | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Join side-stream MLP forward and install the backward launcher that overlaps MLP bwd with DeepEP/MoE bwd."""
    return _MLPOverlapLaunchBwd.apply(experts_out, mlp_out_raw, state, side)


# ---------------------------------------------------------------------------
# 3. Fused QKV / QK Linear Projection (0 extra weight VRAM saved)
# ---------------------------------------------------------------------------


class _FusedQKVLinear(torch.autograd.Function):
    """Fuses ``q_proj``, ``k_proj``, and optional ``v_proj`` into a single ``F.linear`` GEMM.

    Saves only ``(x, w_q, w_k, w_v)`` (zero extra weight VRAM) and eliminates two backward
    ``dx_q + dx_k + dx_v`` HBM add passes (18.4 GB/step on Gemma 4 26B at 16k).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor | None,
    ) -> torch.Tensor:
        w_cat = torch.cat((w_q, w_k), dim=0) if w_v is None else torch.cat((w_q, w_k, w_v), dim=0)
        out = F.linear(x, w_cat)
        if w_v is None:
            ctx.has_v = False
            ctx.save_for_backward(x, w_q, w_k)
        else:
            ctx.has_v = True
            ctx.save_for_backward(x, w_q, w_k, w_v)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_v:
            x, w_q, w_k, w_v = ctx.saved_tensors
        else:
            x, w_q, w_k = ctx.saved_tensors
            w_v = None
        dq_dim = w_q.shape[0]
        dk_dim = w_k.shape[0]
        needs_x, needs_q, needs_k, needs_v = ctx.needs_input_grad
        needs_v = needs_v and ctx.has_v

        dw_q = dw_k = dw_v = None
        if needs_q or needs_k or needs_v:
            grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            if (needs_q and needs_k) and (not ctx.has_v or needs_v):
                dw_cat = torch.matmul(grad_2d.t(), x_2d)
                dw_q = dw_cat[:dq_dim]
                dw_k = dw_cat[dq_dim : dq_dim + dk_dim]
                if ctx.has_v:
                    dw_v = dw_cat[dq_dim + dk_dim :]
            else:
                if needs_q:
                    dw_q = torch.matmul(grad_2d[:, :dq_dim].t(), x_2d)
                if needs_k:
                    dw_k = torch.matmul(grad_2d[:, dq_dim : dq_dim + dk_dim].t(), x_2d)
                if needs_v:
                    dw_v = torch.matmul(grad_2d[:, dq_dim + dk_dim :].t(), x_2d)

        dx = None
        if needs_x:
            w_cat = torch.cat((w_q, w_k), dim=0) if w_v is None else torch.cat((w_q, w_k, w_v), dim=0)
            dx = torch.matmul(grad_out, w_cat)

        return dx, dw_q, dw_k, dw_v


def fused_qkv_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor | None = None,
) -> torch.Tensor:
    return _FusedQKVLinear.apply(x, w_q, w_k, w_v)


# ---------------------------------------------------------------------------
# 4. Fused Strided QKV / QK(k_eq_v) RMSNorm (Triton CUDA + exact CPU fallback)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit(do_not_specialize=["n_tok", "eps"])
    def _qkv_rms_norm_fwd_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        rstd_ptr,
        n_tok,
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        D: tl.constexpr,
        K_EQ_V: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """One program per ``(ROWS-token tile, head)`` across Q, K, and (when not ``K_EQ_V``) V.

        Loads ``qw``/``kw`` once per tile, reads directly from packed ``qkv`` with zero split copy,
        and writes contiguous ``[N_tok, H, D]`` outputs. Under ``K_EQ_V``, K head programs emit both
        ``k_out`` (weighted) and ``v_out`` (weightless) from a single shared ``rstd``.
        """
        toks = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        h_global = tl.program_id(1)
        cols = tl.arange(0, BLOCK_D)
        tok_mask = toks < n_tok
        col_mask = cols < D
        mask = tok_mask[:, None] & col_mask[None, :]

        total_h = H_Q + H_KV if K_EQ_V else H_Q + 2 * H_KV
        src_off = (toks[:, None] * total_h + h_global) * D + cols[None, :]
        x = tl.load(qkv_ptr + src_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        var = tl.div_rn(tl.sum(x * x, axis=1), D * 1.0)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
        tl.store(rstd_ptr + toks * total_h + h_global, rstd, mask=tok_mask)

        normed = x * rstd[:, None]
        if h_global < H_Q:
            w = tl.load(qw_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            out_off = (toks[:, None] * H_Q + h_global) * D + cols[None, :]
            tl.store(q_out_ptr + out_off, normed * w[None, :], mask=mask)
        elif h_global < H_Q + H_KV:
            kh = h_global - H_Q
            w = tl.load(kw_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            out_off = (toks[:, None] * H_KV + kh) * D + cols[None, :]
            tl.store(k_out_ptr + out_off, normed * w[None, :], mask=mask)
            if K_EQ_V:
                tl.store(v_out_ptr + out_off, normed, mask=mask)
        else:
            vh = h_global - (H_Q + H_KV)
            out_off = (toks[:, None] * H_KV + vh) * D + cols[None, :]
            tl.store(v_out_ptr + out_off, normed, mask=mask)

    @triton.jit(do_not_specialize=["n_tok", "seq_len", "num_ctas"])
    def _qkv_rms_norm_bwd_persistent_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        rstd_ptr,
        dq_out_ptr,
        dk_out_ptr,
        dv_out_ptr,
        dqkv_ptr,
        partial_dqw_ptr,
        partial_dkw_ptr,
        n_tok,
        seq_len,
        dq_sb,
        dq_ss,
        dq_sh,
        dk_sb,
        dk_ss,
        dk_sh,
        dv_sb,
        dv_ss,
        dv_sh,
        num_ctas,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        TOTAL_H: tl.constexpr,
        D: tl.constexpr,
        K_EQ_V: tl.constexpr,
        NEEDS_QW: tl.constexpr,
        NEEDS_KW: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Vectorized persistent backward processing ``ROWS`` tokens of the same head per iteration, writing
        directly into packed ``dqkv`` with zero-copy strided reads of ``dq_out`` / ``dk_out`` / ``dv_out``."""
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D
        row_offs = tl.arange(0, ROWS)
        inv_d = 1.0 / D
        n_tok_tiles = (n_tok + ROWS - 1) // ROWS
        total_tiles = n_tok_tiles * TOTAL_H

        qw = tl.load(qw_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        kw = tl.load(kw_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        if NEEDS_QW:
            dqw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if NEEDS_KW:
            dkw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        tile_idx = pid
        while tile_idx < total_tiles:
            tok_tile = tile_idx // TOTAL_H
            h_global = tile_idx - tok_tile * TOTAL_H
            toks = tok_tile * ROWS + row_offs
            tok_mask = toks < n_tok
            mask = tok_mask[:, None] & col_mask[None, :]
            b = toks // seq_len
            s = toks - b * seq_len
            row_ids = toks * TOTAL_H + h_global
            qkv_offs = row_ids[:, None] * D + cols[None, :]

            x = tl.load(qkv_ptr + qkv_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + row_ids, mask=tok_mask, other=0.0).to(tl.float32)

            if h_global < H_Q:
                dy_offs = b[:, None] * dq_sb + s[:, None] * dq_ss + h_global * dq_sh + cols[None, :]
                dy = tl.load(dq_out_ptr + dy_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if NEEDS_QW:
                    dqw_acc += tl.sum(dy * (x * rstd[:, None]), axis=0)
                g = dy * qw[None, :]
            elif h_global < H_Q + H_KV:
                kh = h_global - H_Q
                dk_offs = b[:, None] * dk_sb + s[:, None] * dk_ss + kh * dk_sh + cols[None, :]
                dy_k = tl.load(dk_out_ptr + dk_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if NEEDS_KW:
                    dkw_acc += tl.sum(dy_k * (x * rstd[:, None]), axis=0)
                g = dy_k * kw[None, :]
                if K_EQ_V:
                    dv_offs = b[:, None] * dv_sb + s[:, None] * dv_ss + kh * dv_sh + cols[None, :]
                    dy_v = tl.load(dv_out_ptr + dv_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    g = g + dy_v
            else:
                vh = h_global - (H_Q + H_KV)
                dv_offs = b[:, None] * dv_sb + s[:, None] * dv_ss + vh * dv_sh + cols[None, :]
                g = tl.load(dv_out_ptr + dv_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            c = tl.sum(g * x, axis=1) * inv_d
            dx = rstd[:, None] * (g - x * (rstd[:, None] * rstd[:, None] * c[:, None]))
            tl.store(dqkv_ptr + qkv_offs, dx, mask=mask)
            tile_idx += num_ctas

        pid_off = pid.to(tl.int64) * D + cols
        if NEEDS_QW:
            tl.store(partial_dqw_ptr + pid_off, dqw_acc, mask=col_mask)
        if NEEDS_KW:
            tl.store(partial_dkw_ptr + pid_off, dkw_acc, mask=col_mask)

    @triton.jit(do_not_specialize=["n_tok", "seq_len", "stride_cb_vec", "stride_cs_vec", "eps"])
    def _qkv_rms_norm_rope_fwd_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        rstd_ptr,
        n_tok,
        seq_len,
        stride_cb_vec,
        stride_cs_vec,
        eps,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        K_EQ_V: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        ROWS: tl.constexpr,
        COS_STRIDE_SCALE: tl.constexpr,
    ):
        """Single-pass packed QKV RMSNorm + bit-exact rotate-half RoPE on Q/K (V unrotated, zero intermediate HBM)."""
        toks = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        h_global = tl.program_id(1)
        d = tl.arange(0, BLOCK_HALF)
        tok_mask = toks < n_tok
        d_mask = d < HALF
        mask = tok_mask[:, None] & d_mask[None, :]
        io_dtype = q_out_ptr.dtype.element_ty

        total_h = H_Q + H_KV if K_EQ_V else H_Q + 2 * H_KV
        src_off = (toks[:, None] * total_h + h_global) * D + d[None, :]
        x_lo = tl.load(qkv_ptr + src_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        x_hi = tl.load(qkv_ptr + src_off + HALF, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        var = tl.div_rn(tl.sum(x_lo * x_lo + x_hi * x_hi, axis=1), D * 1.0)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
        tl.store(rstd_ptr + toks * total_h + h_global, rstd, mask=tok_mask)

        norm_lo = x_lo * rstd[:, None]
        norm_hi = x_hi * rstd[:, None]
        if h_global < H_Q:
            w_lo = tl.load(qw_ptr + d, mask=d_mask, other=0.0).to(tl.float32)
            w_hi = tl.load(qw_ptr + HALF + d, mask=d_mask, other=0.0).to(tl.float32)
            a = (norm_lo * w_lo[None, :]).to(io_dtype).to(tl.float32)
            b_val = (norm_hi * w_hi[None, :]).to(io_dtype).to(tl.float32)
            b_idx = toks // seq_len
            pos = toks - b_idx * seq_len
            c_off = (b_idx[:, None] * stride_cb_vec + pos[:, None] * stride_cs_vec) * COS_STRIDE_SCALE + d[None, :]
            c1 = tl.load(cos_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + c_off + HALF, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + c_off + HALF, mask=mask, other=0.0).to(tl.float32)
            lo = (a * c1).to(io_dtype).to(tl.float32) - (b_val * s1).to(io_dtype).to(tl.float32)
            hi = (b_val * c2).to(io_dtype).to(tl.float32) + (a * s2).to(io_dtype).to(tl.float32)
            out_off = (toks[:, None] * H_Q + h_global) * D + d[None, :]
            tl.store(q_out_ptr + out_off, lo.to(io_dtype), mask=mask)
            tl.store(q_out_ptr + out_off + HALF, hi.to(io_dtype), mask=mask)
        elif h_global < H_Q + H_KV:
            kh = h_global - H_Q
            w_lo = tl.load(kw_ptr + d, mask=d_mask, other=0.0).to(tl.float32)
            w_hi = tl.load(kw_ptr + HALF + d, mask=d_mask, other=0.0).to(tl.float32)
            a = (norm_lo * w_lo[None, :]).to(io_dtype).to(tl.float32)
            b_val = (norm_hi * w_hi[None, :]).to(io_dtype).to(tl.float32)
            b_idx = toks // seq_len
            pos = toks - b_idx * seq_len
            c_off = (b_idx[:, None] * stride_cb_vec + pos[:, None] * stride_cs_vec) * COS_STRIDE_SCALE + d[None, :]
            c1 = tl.load(cos_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + c_off + HALF, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + c_off + HALF, mask=mask, other=0.0).to(tl.float32)
            lo = (a * c1).to(io_dtype).to(tl.float32) - (b_val * s1).to(io_dtype).to(tl.float32)
            hi = (b_val * c2).to(io_dtype).to(tl.float32) + (a * s2).to(io_dtype).to(tl.float32)
            out_off = (toks[:, None] * H_KV + kh) * D + d[None, :]
            tl.store(k_out_ptr + out_off, lo.to(io_dtype), mask=mask)
            tl.store(k_out_ptr + out_off + HALF, hi.to(io_dtype), mask=mask)
            if K_EQ_V:
                tl.store(v_out_ptr + out_off, norm_lo.to(io_dtype), mask=mask)
                tl.store(v_out_ptr + out_off + HALF, norm_hi.to(io_dtype), mask=mask)
        else:
            vh = h_global - (H_Q + H_KV)
            out_off = (toks[:, None] * H_KV + vh) * D + d[None, :]
            tl.store(v_out_ptr + out_off, norm_lo.to(io_dtype), mask=mask)
            tl.store(v_out_ptr + out_off + HALF, norm_hi.to(io_dtype), mask=mask)

    @triton.jit(do_not_specialize=["n_tok", "seq_len", "stride_cb_vec", "stride_cs_vec", "num_ctas"])
    def _qkv_rms_norm_rope_bwd_persistent_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        rstd_ptr,
        dq_out_ptr,
        dk_out_ptr,
        dv_out_ptr,
        dqkv_ptr,
        partial_dqw_ptr,
        partial_dkw_ptr,
        n_tok,
        seq_len,
        stride_cb_vec,
        stride_cs_vec,
        dq_sb,
        dq_ss,
        dq_sh,
        dk_sb,
        dk_ss,
        dk_sh,
        dv_sb,
        dv_ss,
        dv_sh,
        num_ctas,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        TOTAL_H: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        K_EQ_V: tl.constexpr,
        NEEDS_QW: tl.constexpr,
        NEEDS_KW: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        ROWS: tl.constexpr,
        COS_STRIDE_SCALE: tl.constexpr,
    ):
        """Persistent fused backward: in-register inverse rotate-half RoPE + QKV RMSNorm bwd into packed ``dqkv``."""
        pid = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, BLOCK_HALF)
        d_mask = d < HALF
        row_offs = tl.arange(0, ROWS)
        inv_d = 1.0 / D
        n_tok_tiles = (n_tok + ROWS - 1) // ROWS
        total_tiles = n_tok_tiles * TOTAL_H
        io_dtype = dqkv_ptr.dtype.element_ty

        qw_lo = tl.load(qw_ptr + d, mask=d_mask, other=0.0).to(tl.float32)
        qw_hi = tl.load(qw_ptr + HALF + d, mask=d_mask, other=0.0).to(tl.float32)
        kw_lo = tl.load(kw_ptr + d, mask=d_mask, other=0.0).to(tl.float32)
        kw_hi = tl.load(kw_ptr + HALF + d, mask=d_mask, other=0.0).to(tl.float32)
        if NEEDS_QW:
            dqw_lo_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
            dqw_hi_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        if NEEDS_KW:
            dkw_lo_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
            dkw_hi_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

        tile_idx = pid
        while tile_idx < total_tiles:
            tok_tile = tile_idx // TOTAL_H
            h_global = tile_idx - tok_tile * TOTAL_H
            toks = tok_tile * ROWS + row_offs
            tok_mask = toks < n_tok
            mask = tok_mask[:, None] & d_mask[None, :]
            b = toks // seq_len
            s = toks - b * seq_len
            row_ids = toks * TOTAL_H + h_global
            qkv_offs = row_ids[:, None] * D + d[None, :]

            x_lo = tl.load(qkv_ptr + qkv_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x_hi = tl.load(qkv_ptr + qkv_offs + HALF, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            rstd = tl.load(rstd_ptr + row_ids, mask=tok_mask, other=0.0).to(tl.float32)

            if h_global < H_Q:
                dy_offs = b[:, None] * dq_sb + s[:, None] * dq_ss + h_global * dq_sh + d[None, :]
                g_lo = tl.load(dq_out_ptr + dy_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                g_hi = tl.load(dq_out_ptr + dy_offs + HALF, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                c_off = (b[:, None] * stride_cb_vec + s[:, None] * stride_cs_vec) * COS_STRIDE_SCALE + d[None, :]
                c1 = tl.load(cos_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
                c2 = tl.load(cos_ptr + c_off + HALF, mask=mask, other=0.0).to(tl.float32)
                s1 = tl.load(sin_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(sin_ptr + c_off + HALF, mask=mask, other=0.0).to(tl.float32)
                dy_lo = (
                    ((g_lo * c1).to(io_dtype).to(tl.float32) + (g_hi * s2).to(io_dtype).to(tl.float32))
                    .to(io_dtype)
                    .to(tl.float32)
                )
                dy_hi = (
                    ((g_hi * c2).to(io_dtype).to(tl.float32) - (g_lo * s1).to(io_dtype).to(tl.float32))
                    .to(io_dtype)
                    .to(tl.float32)
                )
                if NEEDS_QW:
                    dqw_lo_acc += tl.sum(dy_lo * (x_lo * rstd[:, None]), axis=0)
                    dqw_hi_acc += tl.sum(dy_hi * (x_hi * rstd[:, None]), axis=0)
                gg_lo = dy_lo * qw_lo[None, :]
                gg_hi = dy_hi * qw_hi[None, :]
            elif h_global < H_Q + H_KV:
                kh = h_global - H_Q
                dk_offs = b[:, None] * dk_sb + s[:, None] * dk_ss + kh * dk_sh + d[None, :]
                gk_lo = tl.load(dk_out_ptr + dk_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                gk_hi = tl.load(dk_out_ptr + dk_offs + HALF, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                c_off = (b[:, None] * stride_cb_vec + s[:, None] * stride_cs_vec) * COS_STRIDE_SCALE + d[None, :]
                c1 = tl.load(cos_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
                c2 = tl.load(cos_ptr + c_off + HALF, mask=mask, other=0.0).to(tl.float32)
                s1 = tl.load(sin_ptr + c_off, mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(sin_ptr + c_off + HALF, mask=mask, other=0.0).to(tl.float32)
                dyk_lo = (
                    ((gk_lo * c1).to(io_dtype).to(tl.float32) + (gk_hi * s2).to(io_dtype).to(tl.float32))
                    .to(io_dtype)
                    .to(tl.float32)
                )
                dyk_hi = (
                    ((gk_hi * c2).to(io_dtype).to(tl.float32) - (gk_lo * s1).to(io_dtype).to(tl.float32))
                    .to(io_dtype)
                    .to(tl.float32)
                )
                if NEEDS_KW:
                    dkw_lo_acc += tl.sum(dyk_lo * (x_lo * rstd[:, None]), axis=0)
                    dkw_hi_acc += tl.sum(dyk_hi * (x_hi * rstd[:, None]), axis=0)
                gg_lo = dyk_lo * kw_lo[None, :]
                gg_hi = dyk_hi * kw_hi[None, :]
                if K_EQ_V:
                    dv_offs = b[:, None] * dv_sb + s[:, None] * dv_ss + kh * dv_sh + d[None, :]
                    gg_lo = gg_lo + tl.load(
                        dv_out_ptr + dv_offs, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    gg_hi = gg_hi + tl.load(
                        dv_out_ptr + dv_offs + HALF, mask=mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
            else:
                vh = h_global - (H_Q + H_KV)
                dv_offs = b[:, None] * dv_sb + s[:, None] * dv_ss + vh * dv_sh + d[None, :]
                gg_lo = tl.load(dv_out_ptr + dv_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                gg_hi = tl.load(dv_out_ptr + dv_offs + HALF, mask=mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )

            c = tl.sum(gg_lo * x_lo + gg_hi * x_hi, axis=1) * inv_d
            rstd2_c = rstd[:, None] * rstd[:, None] * c[:, None]
            dx_lo = rstd[:, None] * (gg_lo - x_lo * rstd2_c)
            dx_hi = rstd[:, None] * (gg_hi - x_hi * rstd2_c)
            tl.store(dqkv_ptr + qkv_offs, dx_lo.to(io_dtype), mask=mask)
            tl.store(dqkv_ptr + qkv_offs + HALF, dx_hi.to(io_dtype), mask=mask)
            tile_idx += num_ctas

        pid_off = pid.to(tl.int64) * D + d
        if NEEDS_QW:
            tl.store(partial_dqw_ptr + pid_off, dqw_lo_acc, mask=d_mask)
            tl.store(partial_dqw_ptr + pid_off + HALF, dqw_hi_acc, mask=d_mask)
        if NEEDS_KW:
            tl.store(partial_dkw_ptr + pid_off, dkw_lo_acc, mask=d_mask)
            tl.store(partial_dkw_ptr + pid_off + HALF, dkw_hi_acc, mask=d_mask)

    @triton.jit
    def _reduce_qkv_dw_kernel(partial_ptr, out_ptr, num_ctas, D: tl.constexpr, BLOCK_D: tl.constexpr):
        cols = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
        col_mask = cols < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        cta = 0
        while cta < num_ctas:
            acc += tl.load(partial_ptr + cta * D + cols, mask=col_mask, other=0.0)
            cta += 1
        tl.store(out_ptr + cols, acc, mask=col_mask)

    _LOG2_E_CONST = tl.constexpr(_LOG2_E)
    _LN_2_CONST = tl.constexpr(_LN_2)

    @triton.jit(do_not_specialize=["n_rows", "kv_len", "row0", "qk_scale"])
    def _global_attn_fwd_softmax_kernel(
        scores_ptr,
        probs_ptr,
        lse_ptr,
        stride_sn,
        stride_sm,
        stride_pn,
        stride_pm,
        stride_ln,
        n_rows,
        kv_len,
        row0,
        qk_scale,
        G: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """2D-tiled fused causal mask + online base-2 logsumexp + bf16/fp16 probs write."""
        n = tl.program_id(1).to(tl.int64)
        pid_r = tl.program_id(0)
        r0_i = pid_r * ROWS
        r0 = pid_r.to(tl.int64) * ROWS
        rows = r0 + tl.arange(0, ROWS)
        row_ok = rows < n_rows
        row_mask_2d = tl.broadcast_to(row_ok[:, None], (ROWS, BLOCK_K))
        q_pos = (row0 + rows) // G
        max_row = r0_i + ROWS - 1
        max_row = max_row if max_row < n_rows - 1 else n_rows - 1
        max_q_pos = (row0 + max_row) // G
        s_row_base = n * stride_sn + rows[:, None] * stride_sm
        p_row_base = n * stride_pn + rows[:, None] * stride_pm

        m_i = tl.full([ROWS], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([ROWS], dtype=tl.float32)
        k0 = 0
        while k0 < kv_len:
            if k0 <= max_q_pos:
                cols = k0 + tl.arange(0, BLOCK_K)
                if k0 + BLOCK_K <= kv_len:
                    causal_ok = cols[None, :] <= q_pos[:, None]
                    valid = row_mask_2d & causal_ok
                    s = tl.load(scores_ptr + s_row_base + cols[None, :], mask=row_mask_2d, other=-float("inf")).to(
                        tl.float32
                    )
                else:
                    valid = row_ok[:, None] & (cols[None, :] < kv_len) & (cols[None, :] <= q_pos[:, None])
                    s = tl.load(scores_ptr + s_row_base + cols[None, :], mask=valid, other=-float("inf")).to(
                        tl.float32
                    )
                x = tl.where(valid, s * qk_scale, -float("inf"))
                m_new = tl.maximum(m_i, tl.max(x, axis=1))
                m_diff = tl.where(m_new > -float("inf"), m_i - m_new, 0.0)
                l_i = l_i * tl.math.exp2(m_diff) + tl.sum(
                    tl.where(valid, tl.math.exp2(x - m_new[:, None]), 0.0), axis=1
                )
                m_i = m_new
            k0 += BLOCK_K

        lse2 = m_i + tl.math.log2(l_i)
        tl.store(lse_ptr + n * stride_ln + row0 + rows, lse2 * _LN_2_CONST, mask=row_ok)

        zeros = tl.zeros((ROWS, BLOCK_K), dtype=probs_ptr.dtype.element_ty)
        k0 = 0
        while k0 < kv_len:
            cols = k0 + tl.arange(0, BLOCK_K)
            if k0 + BLOCK_K <= kv_len:
                if k0 <= max_q_pos:
                    valid = row_mask_2d & (cols[None, :] <= q_pos[:, None])
                    s = tl.load(
                        scores_ptr + s_row_base + cols[None, :],
                        mask=row_mask_2d,
                        other=-float("inf"),
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    p = tl.where(
                        valid, tl.math.exp2(tl.where(valid, s, -float("inf")) * qk_scale - lse2[:, None]), 0.0
                    )
                    tl.store(
                        probs_ptr + p_row_base + cols[None, :], p.to(probs_ptr.dtype.element_ty), mask=row_mask_2d
                    )
                else:
                    tl.store(probs_ptr + p_row_base + cols[None, :], zeros, mask=row_mask_2d)
            else:
                in_kv = row_ok[:, None] & (cols[None, :] < kv_len)
                if k0 <= max_q_pos:
                    valid = in_kv & (cols[None, :] <= q_pos[:, None])
                    s = tl.load(
                        scores_ptr + s_row_base + cols[None, :],
                        mask=valid,
                        other=-float("inf"),
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    p = tl.where(valid, tl.math.exp2(s * qk_scale - lse2[:, None]), 0.0)
                    tl.store(probs_ptr + p_row_base + cols[None, :], p.to(probs_ptr.dtype.element_ty), mask=in_kv)
                else:
                    tl.store(probs_ptr + p_row_base + cols[None, :], zeros, mask=in_kv)
            k0 += BLOCK_K

    @triton.jit(do_not_specialize=["n_tok", "seq_len"])
    def _global_attn_bwd_delta_kernel(
        do_ptr,
        o_ptr,
        delta_ptr,
        do_sb,
        do_ss,
        do_sh,
        o_sb,
        o_ss,
        o_sh,
        n_tok,
        seq_len,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused ``delta[b*H_kv + kh, s, g] = sum_d(dO * O)`` directly from ``[B, S, H, D]`` without fp32 copies."""
        tok = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        h = tl.program_id(1).to(tl.int64)
        tok_ok = tok < n_tok
        b = tok // seq_len
        s = tok - b * seq_len
        kh = h // G
        g = h - kh * G
        do_row = b * do_sb + s * do_ss + h * do_sh
        o_row = b * o_sb + s * o_ss + h * o_sh

        acc = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = tok_ok[:, None] & (cols[None, :] < D)
            do_v = tl.load(
                do_ptr + do_row[:, None] + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            o_v = tl.load(
                o_ptr + o_row[:, None] + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            acc += tl.sum(do_v * o_v, axis=1)

        dst = ((b * H_KV + kh) * seq_len + s) * G + g
        tl.store(delta_ptr + dst, acc, mask=tok_ok)

    @triton.jit(
        do_not_specialize=[
            "do_sb_u",
            "do_ss_u",
            "do_sh_u",
            "o_sb_u",
            "o_ss_u",
            "o_sh_u",
            "q_sb_u",
            "q_ss_u",
            "q_sh_u",
            "n_tok",
            "seq_len",
        ]
    )
    def _global_attn_bwd_delta_pack_kernel(
        do_ptr,
        o_ptr,
        q_ptr,
        delta_ptr,
        do_bk_ptr,
        q_bk_ptr,
        do_sb_u,
        do_ss_u,
        do_sh_u,
        o_sb_u,
        o_ss_u,
        o_sh_u,
        q_sb_u,
        q_ss_u,
        q_sh_u,
        n_tok,
        seq_len,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        STRIDE_SCALE: tl.constexpr,
    ):
        """Fused 128-bit ``delta = sum(dO*O)`` + contiguous ``[BK, S, G, D]`` pack of ``dO`` and ``Q``."""
        tok = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        h = tl.program_id(1).to(tl.int64)
        tok_ok = tok < n_tok
        b = tok // seq_len
        s = tok - b * seq_len
        kh = h // G
        g = h - kh * G
        do_row = (b * do_sb_u + s * do_ss_u + h * do_sh_u) * STRIDE_SCALE
        o_row = (b * o_sb_u + s * o_ss_u + h * o_sh_u) * STRIDE_SCALE
        q_row = (b * q_sb_u + s * q_ss_u + h * q_sh_u) * STRIDE_SCALE
        dst_idx = ((b * H_KV + kh) * seq_len + s) * G + g
        dst_row = dst_idx * D

        acc = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            if D % BLOCK_D == 0:  # noqa: SIM108
                mask = tok_ok[:, None]
            else:
                mask = tok_ok[:, None] & (cols[None, :] < D)
            do_raw = tl.load(
                do_ptr + do_row[:, None] + cols[None, :],
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            o_raw = tl.load(
                o_ptr + o_row[:, None] + cols[None, :],
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            q_raw = tl.load(
                q_ptr + q_row[:, None] + cols[None, :],
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            tl.store(do_bk_ptr + dst_row[:, None] + cols[None, :], do_raw, mask=mask)
            tl.store(q_bk_ptr + dst_row[:, None] + cols[None, :], q_raw, mask=mask)
            acc += tl.sum(do_raw.to(tl.float32) * o_raw.to(tl.float32), axis=1)

        tl.store(delta_ptr + dst_idx, acc, mask=tok_ok)

    @triton.jit(do_not_specialize=["n_tok", "seq_len"])
    def _global_attn_bwd_unpack_dq_kernel(
        dq_bk_ptr,
        dq_ptr,
        n_tok,
        seq_len,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """128-bit ``v4.b32`` unpack of ``dq_bk [BK, S, G, D]`` to contiguous ``dq [B, S, H_Q, D]``."""
        tok = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        h = tl.program_id(1).to(tl.int64)
        tok_ok = tok < n_tok
        b = tok // seq_len
        s = tok - b * seq_len
        kh = h // G
        g = h - kh * G
        src_row = (((b * H_KV + kh) * seq_len + s) * G + g) * D
        dst_row = (tok * H_Q + h) * D

        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            if D % BLOCK_D == 0:  # noqa: SIM108
                mask = tok_ok[:, None]
            else:
                mask = tok_ok[:, None] & (cols[None, :] < D)
            val = tl.load(
                dq_bk_ptr + src_row[:, None] + cols[None, :],
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            tl.store(dq_ptr + dst_row[:, None] + cols[None, :], val, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "kv_len", "row0", "qk_scale", "scale"])
    def _global_attn_bwd_p_ds_kernel(
        scores_ptr,
        dp_ptr,
        lse_ptr,
        delta_ptr,
        p_ptr,
        ds_ptr,
        stride_sn,
        stride_sm,
        stride_ln,
        n_rows,
        kv_len,
        row0,
        qk_scale,
        scale,
        G: tl.constexpr,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
    ):
        """2D-tiled single-pass ``P = exp2(S*scale*log2(e) - LSE*log2(e))`` and ``dS = P * (dP - D) * scale``."""
        n = tl.program_id(2).to(tl.int64)
        pid_r = tl.program_id(0)
        pid_k = tl.program_id(1)
        r0_i = pid_r * ROWS
        k0_i = pid_k * COLS
        r0 = pid_r.to(tl.int64) * ROWS
        k0 = pid_k.to(tl.int64) * COLS
        rows = r0 + tl.arange(0, ROWS)
        cols = k0 + tl.arange(0, COLS)
        row_ok = rows < n_rows
        in_tile = row_ok[:, None] & (cols[None, :] < kv_len)
        max_row = r0_i + ROWS - 1
        max_row = max_row if max_row < n_rows - 1 else n_rows - 1
        min_q_pos = (row0 + r0_i) // G
        max_q_pos = (row0 + max_row) // G
        row_ptrs = n * stride_sn + rows[:, None] * stride_sm
        base = row_ptrs + cols[None, :]

        if k0_i > max_q_pos:
            zeros = tl.zeros((ROWS, COLS), dtype=p_ptr.dtype.element_ty)
            if k0_i + COLS <= kv_len:
                row_mask_2d = tl.broadcast_to(row_ok[:, None], (ROWS, COLS))
                tl.store(p_ptr + base, zeros, mask=row_mask_2d)
                tl.store(ds_ptr + base, zeros, mask=row_mask_2d)
            else:
                tl.store(p_ptr + base, zeros, mask=in_tile)
                tl.store(ds_ptr + base, zeros, mask=in_tile)
        elif (k0_i + COLS - 1 <= min_q_pos) and (k0_i + COLS <= kv_len):
            # Strictly below the causal diagonal and full-width (~94% of tiles at S=16384):
            # row-only mask enables 128-bit v4.b32 LDG.128/STG.128 with zero causal mask or division.
            row_mask_2d = tl.broadcast_to(row_ok[:, None], (ROWS, COLS))
            lse2 = (
                tl.load(lse_ptr + n * stride_ln + row0 + rows, mask=row_ok, other=0.0).to(tl.float32) * _LOG2_E_CONST
            )
            delta = tl.load(delta_ptr + n * stride_ln + row0 + rows, mask=row_ok, other=0.0).to(tl.float32)
            s = tl.load(scores_ptr + base, mask=row_mask_2d, other=-float("inf"), eviction_policy="evict_first").to(
                tl.float32
            )
            dp = tl.load(dp_ptr + base, mask=row_mask_2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p = tl.math.exp2(s * qk_scale - lse2[:, None])
            ds = p * (dp - delta[:, None]) * scale
            tl.store(p_ptr + base, p.to(p_ptr.dtype.element_ty), mask=row_mask_2d)
            tl.store(ds_ptr + base, ds.to(ds_ptr.dtype.element_ty), mask=row_mask_2d)
        elif k0_i + COLS <= kv_len:
            # Diagonal full-width tile: row-only mask still emits 128-bit v4.b32 loads/stores; mask invalid scores in regs.
            row_mask_2d = tl.broadcast_to(row_ok[:, None], (ROWS, COLS))
            q_pos = (row0 + rows) // G
            causal_ok = cols[None, :] <= q_pos[:, None]
            lse2 = (
                tl.load(lse_ptr + n * stride_ln + row0 + rows, mask=row_ok, other=0.0).to(tl.float32) * _LOG2_E_CONST
            )
            delta = tl.load(delta_ptr + n * stride_ln + row0 + rows, mask=row_ok, other=0.0).to(tl.float32)
            s = tl.load(scores_ptr + base, mask=row_mask_2d, other=-float("inf"), eviction_policy="evict_first").to(
                tl.float32
            )
            dp = tl.load(dp_ptr + base, mask=row_mask_2d, other=0.0, eviction_policy="evict_first").to(tl.float32)
            s_masked = tl.where(causal_ok, s, -float("inf"))
            p = tl.where(causal_ok, tl.math.exp2(s_masked * qk_scale - lse2[:, None]), 0.0)
            ds = tl.where(causal_ok, p * (dp - delta[:, None]) * scale, 0.0)
            tl.store(p_ptr + base, p.to(p_ptr.dtype.element_ty), mask=row_mask_2d)
            tl.store(ds_ptr + base, ds.to(ds_ptr.dtype.element_ty), mask=row_mask_2d)
        else:
            q_pos = (row0 + rows) // G
            valid = in_tile & (cols[None, :] <= q_pos[:, None])
            lse2 = (
                tl.load(lse_ptr + n * stride_ln + row0 + rows, mask=row_ok, other=0.0).to(tl.float32) * _LOG2_E_CONST
            )
            delta = tl.load(delta_ptr + n * stride_ln + row0 + rows, mask=row_ok, other=0.0).to(tl.float32)
            s = tl.load(scores_ptr + base, mask=valid, other=-float("inf"), eviction_policy="evict_first").to(
                tl.float32
            )
            dp = tl.load(dp_ptr + base, mask=valid, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p = tl.where(valid, tl.math.exp2(s * qk_scale - lse2[:, None]), 0.0)
            ds = p * (dp - delta[:, None]) * scale
            tl.store(p_ptr + base, p.to(p_ptr.dtype.element_ty), mask=in_tile)
            tl.store(ds_ptr + base, ds.to(ds_ptr.dtype.element_ty), mask=in_tile)

    @triton.jit(do_not_specialize=["seq_len", "qk_scale", "scale"])
    def _global_attn_flash_bwd_dkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        seq_len,
        qk_scale,
        scale,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_CHUNK: tl.constexpr,
    ):
        """Fused wide-head causal Flash-Backward ``dK``+``dV`` (256 cols/CTA via ``pid_d`` so cubin stays <=255 regs)."""
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2)
        b = pid_bh // H_Q
        hq = pid_bh - b * H_Q
        kh = hq // G

        n0 = pid_n * BLOCK_N
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_mask = offs_n < seq_len
        kv_base = (b * seq_len + offs_n[:, None]) * H_KV + kh
        dkv_base = (b * seq_len + offs_n[:, None]) * H_Q + hq
        head_off = (b * H_Q + hq) * seq_len

        d0 = tl.arange(0, D_CHUNK)
        d_base = pid_d * (2 * D_CHUNK)
        da = d_base + d0
        db = d_base + D_CHUNK + d0

        dk0 = tl.zeros((BLOCK_N, D_CHUNK), dtype=tl.float32)
        dk1 = tl.zeros((BLOCK_N, D_CHUNK), dtype=tl.float32)
        dv0 = tl.zeros((BLOCK_N, D_CHUNK), dtype=tl.float32)
        dv1 = tl.zeros((BLOCK_N, D_CHUNK), dtype=tl.float32)

        m0 = n0
        while m0 < seq_len:
            offs_m = m0 + tl.arange(0, BLOCK_M)
            m_mask = offs_m < seq_len
            q_base = (b * seq_len + offs_m[:, None]) * H_Q + hq

            s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            dc = 0
            while dc < D:
                offs_d = dc + d0
                q_c = tl.load(q_ptr + q_base * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
                k_c = tl.load(k_ptr + kv_base * D + offs_d[None, :], mask=n_mask[:, None], other=0.0)
                s = tl.dot(q_c, tl.trans(k_c), acc=s)
                do_c = tl.load(do_ptr + q_base * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
                v_c = tl.load(v_ptr + kv_base * D + offs_d[None, :], mask=n_mask[:, None], other=0.0)
                dp = tl.dot(do_c, tl.trans(v_c), acc=dp)
                dc += D_CHUNK

            lse2 = tl.load(lse_ptr + head_off + offs_m, mask=m_mask, other=0.0).to(tl.float32) * _LOG2_E_CONST
            di = tl.load(delta_ptr + head_off + offs_m, mask=m_mask, other=0.0).to(tl.float32)

            valid = m_mask[:, None] & n_mask[None, :]
            if m0 < n0 + BLOCK_N:
                valid = valid & (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(valid, tl.math.exp2(s * qk_scale - lse2[:, None]), 0.0)
            ds = p * (dp - di[:, None]) * scale

            p_t = tl.trans(p.to(q_ptr.dtype.element_ty))
            ds_t = tl.trans(ds.to(q_ptr.dtype.element_ty))

            dv0 = tl.dot(p_t, tl.load(do_ptr + q_base * D + da[None, :], mask=m_mask[:, None], other=0.0), acc=dv0)
            dv1 = tl.dot(p_t, tl.load(do_ptr + q_base * D + db[None, :], mask=m_mask[:, None], other=0.0), acc=dv1)
            dk0 = tl.dot(ds_t, tl.load(q_ptr + q_base * D + da[None, :], mask=m_mask[:, None], other=0.0), acc=dk0)
            dk1 = tl.dot(ds_t, tl.load(q_ptr + q_base * D + db[None, :], mask=m_mask[:, None], other=0.0), acc=dk1)
            m0 += BLOCK_M

        tl.store(dk_ptr + dkv_base * D + da[None, :], dk0, mask=n_mask[:, None])
        tl.store(dk_ptr + dkv_base * D + db[None, :], dk1, mask=n_mask[:, None])
        tl.store(dv_ptr + dkv_base * D + da[None, :], dv0, mask=n_mask[:, None])
        tl.store(dv_ptr + dkv_base * D + db[None, :], dv1, mask=n_mask[:, None])

    @triton.jit(do_not_specialize=["seq_len", "qk_scale", "scale"])
    def _global_attn_flash_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        seq_len,
        qk_scale,
        scale,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_CHUNK: tl.constexpr,
    ):
        """Fused wide-head causal Flash-Backward ``dQ`` (256 cols/CTA via ``pid_d``, heaviest-first wave order)."""
        pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        pid_d = tl.program_id(2)
        b = pid_bh // H_Q
        hq = pid_bh - b * H_Q
        kh = hq // G

        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_m < seq_len
        q_base = (b * seq_len + offs_m[:, None]) * H_Q + hq
        head_off = (b * H_Q + hq) * seq_len

        d0 = tl.arange(0, D_CHUNK)
        d_base = pid_d * (2 * D_CHUNK)
        da = d_base + d0
        db = d_base + D_CHUNK + d0

        lse2 = tl.load(lse_ptr + head_off + offs_m, mask=m_mask, other=0.0).to(tl.float32) * _LOG2_E_CONST
        di = tl.load(delta_ptr + head_off + offs_m, mask=m_mask, other=0.0).to(tl.float32)

        dq0 = tl.zeros((BLOCK_M, D_CHUNK), dtype=tl.float32)
        dq1 = tl.zeros((BLOCK_M, D_CHUNK), dtype=tl.float32)

        n_end = tl.minimum(m0 + BLOCK_M, seq_len)
        n0 = 0
        while n0 < n_end:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_mask = offs_n < seq_len
            kv_base = (b * seq_len + offs_n[:, None]) * H_KV + kh

            s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            dp = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            dc = 0
            while dc < D:
                offs_d = dc + d0
                q_c = tl.load(q_ptr + q_base * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
                k_c = tl.load(k_ptr + kv_base * D + offs_d[None, :], mask=n_mask[:, None], other=0.0)
                s = tl.dot(q_c, tl.trans(k_c), acc=s)
                do_c = tl.load(do_ptr + q_base * D + offs_d[None, :], mask=m_mask[:, None], other=0.0)
                v_c = tl.load(v_ptr + kv_base * D + offs_d[None, :], mask=n_mask[:, None], other=0.0)
                dp = tl.dot(do_c, tl.trans(v_c), acc=dp)
                dc += D_CHUNK

            valid = m_mask[:, None] & n_mask[None, :]
            if n0 + BLOCK_N > m0:
                valid = valid & (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(valid, tl.math.exp2(s * qk_scale - lse2[:, None]), 0.0)
            ds = (p * (dp - di[:, None]) * scale).to(q_ptr.dtype.element_ty)

            dq0 = tl.dot(ds, tl.load(k_ptr + kv_base * D + da[None, :], mask=n_mask[:, None], other=0.0), acc=dq0)
            dq1 = tl.dot(ds, tl.load(k_ptr + kv_base * D + db[None, :], mask=n_mask[:, None], other=0.0), acc=dq1)
            n0 += BLOCK_N

        tl.store(dq_ptr + q_base * D + da[None, :], dq0.to(dq_ptr.dtype.element_ty), mask=m_mask[:, None])
        tl.store(dq_ptr + q_base * D + db[None, :], dq1.to(dq_ptr.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit(do_not_specialize=["seq_pad", "n_pairs", "n_tiles_w", "W"])
    def _pack_cross_tri_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        do_ptr,
        lse_ptr,
        q_cross_ptr,
        k_cross_ptr,
        v_cross_ptr,
        o_cross_ptr,
        do_cross_ptr,
        lse_cross_ptr,
        seq_pad,
        n_pairs,
        n_tiles_w,
        W,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        D: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Coalesced single-pass pack + sequence-flip + 1-row pad for cross-block sliding backward triangles."""
        pid0 = tl.program_id(0).to(tl.int64)
        cross_idx = pid0 // n_tiles_w
        tile_t = pid0 - cross_idx * n_tiles_w
        h = tl.program_id(1).to(tl.int64)
        b = cross_idx // n_pairs
        c = cross_idx - b * n_pairs

        t_out = tile_t * ROWS + tl.arange(0, ROWS)
        in_w = t_out < W
        is_real = t_out < (W - 1)
        cols = tl.arange(0, BLOCK_D)
        col_ok = cols < D
        dst_mask = in_w[:, None] & col_ok[None, :]
        real_mask = is_real[:, None] & col_ok[None, :]

        src_q_t = (c + 1) * W + (W - 2) - t_out
        src_q_off = ((b * seq_pad + src_q_t[:, None]) * H_Q + h) * D + cols[None, :]
        dst_q_off = ((cross_idx * W + t_out[:, None]) * H_Q + h) * D + cols[None, :]

        q_val = tl.load(q_ptr + src_q_off, mask=real_mask, other=0.0, eviction_policy="evict_first")
        tl.store(q_cross_ptr + dst_q_off, q_val, mask=dst_mask)
        o_val = tl.load(o_ptr + src_q_off, mask=real_mask, other=0.0, eviction_policy="evict_first")
        tl.store(o_cross_ptr + dst_q_off, o_val, mask=dst_mask)
        do_val = tl.load(do_ptr + src_q_off, mask=real_mask, other=0.0, eviction_policy="evict_first")
        tl.store(do_cross_ptr + dst_q_off, do_val, mask=dst_mask)
        lse_val = tl.load(lse_ptr + (b * H_Q + h) * seq_pad + src_q_t, mask=is_real, other=64.0)
        tl.store(lse_cross_ptr + (cross_idx * H_Q + h) * W + t_out, lse_val, mask=in_w)

        if h < H_KV:
            src_kv_t = c * W + (W - 1) - t_out
            src_kv_off = ((b * seq_pad + src_kv_t[:, None]) * H_KV + h) * D + cols[None, :]
            dst_kv_off = ((cross_idx * W + t_out[:, None]) * H_KV + h) * D + cols[None, :]
            k_val = tl.load(k_ptr + src_kv_off, mask=real_mask, other=0.0, eviction_policy="evict_first")
            tl.store(k_cross_ptr + dst_kv_off, k_val, mask=dst_mask)
            v_val = tl.load(v_ptr + src_kv_off, mask=real_mask, other=0.0, eviction_policy="evict_first")
            tl.store(v_cross_ptr + dst_kv_off, v_val, mask=dst_mask)

    @triton.jit(do_not_specialize=["seq_pad", "n_pairs", "n_tiles_r", "W"])
    def _add_cross_tri_grads_kernel(
        dq_cross_ptr,
        dk_cross_ptr,
        dv_cross_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        seq_pad,
        n_pairs,
        n_tiles_r,
        W,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        D: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Race-free coalesced flip-add of cross-block ``(dQ, dK, dV)`` into diagonal output buffers."""
        pid0 = tl.program_id(0).to(tl.int64)
        cross_idx = pid0 // n_tiles_r
        tile_t = pid0 - cross_idx * n_tiles_r
        h = tl.program_id(1).to(tl.int64)
        b = cross_idx // n_pairs
        c = cross_idx - b * n_pairs

        t_in = tile_t * ROWS + tl.arange(0, ROWS)
        is_real = t_in < (W - 1)
        cols = tl.arange(0, BLOCK_D)
        mask = is_real[:, None] & (cols[None, :] < D)

        src_q_off = ((cross_idx * W + t_in[:, None]) * H_Q + h) * D + cols[None, :]
        dst_q_t = (c + 1) * W + (W - 2) - t_in
        dst_q_off = ((b * seq_pad + dst_q_t[:, None]) * H_Q + h) * D + cols[None, :]
        cur_dq = tl.load(dq_ptr + dst_q_off, mask=mask, other=0.0).to(tl.float32)
        add_dq = tl.load(dq_cross_ptr + src_q_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(dq_ptr + dst_q_off, (cur_dq + add_dq).to(dq_ptr.dtype.element_ty), mask=mask)

        if h < H_KV:
            src_kv_off = ((cross_idx * W + t_in[:, None]) * H_KV + h) * D + cols[None, :]
            dst_kv_t = c * W + (W - 1) - t_in
            dst_kv_off = ((b * seq_pad + dst_kv_t[:, None]) * H_KV + h) * D + cols[None, :]
            cur_dk = tl.load(dk_ptr + dst_kv_off, mask=mask, other=0.0).to(tl.float32)
            add_dk = tl.load(dk_cross_ptr + src_kv_off, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            tl.store(dk_ptr + dst_kv_off, (cur_dk + add_dk).to(dk_ptr.dtype.element_ty), mask=mask)
            cur_dv = tl.load(dv_ptr + dst_kv_off, mask=mask, other=0.0).to(tl.float32)
            add_dv = tl.load(dv_cross_ptr + src_kv_off, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            tl.store(dv_ptr + dst_kv_off, (cur_dv + add_dv).to(dv_ptr.dtype.element_ty), mask=mask)


def _as_4d_last_contig(t: torch.Tensor, batch: int, seq: int, heads: int, head_dim: int) -> torch.Tensor:
    """Keep arbitrary ``(B, S, H, D)`` strides with zero copy when trailing stride is 1."""
    if t.stride(-1) != 1:
        t = t.contiguous()
    if t.ndim != 4:
        t = t.contiguous().view(batch, seq, heads, head_dim)
    return t


def _qkv_rms_norm_eager(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    h_q: int,
    h_kv: int,
    head_dim: int,
    eps: float,
    k_eq_v: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lead = qkv.shape[:-1]
    q_end = h_q * head_dim
    k_end = q_end + h_kv * head_dim
    q_in = qkv[..., :q_end].reshape(*lead, h_q, head_dim)
    k_in = qkv[..., q_end:k_end].reshape(*lead, h_kv, head_dim)
    v_in = k_in if k_eq_v else qkv[..., k_end:].reshape(*lead, h_kv, head_dim)

    def _norm(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        if w is not None:
            y = y * w.float()
        return y.to(x.dtype)

    return _norm(q_in, q_w), _norm(k_in, k_w), _norm(v_in, None)


class _FusedQKVRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        h_q: int,
        h_kv: int,
        head_dim: int,
        eps: float,
        k_eq_v: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = qkv.shape[:-1]
        qkv_c = qkv.contiguous()
        q_w_c = q_w.contiguous()
        k_w_c = k_w.contiguous()

        if len(lead) == 2:
            batch, seq = lead
        else:
            batch, seq = 1, qkv_c.numel() // qkv_c.shape[-1]
        n_tok = batch * seq
        total_h = h_q + h_kv if k_eq_v else h_q + 2 * h_kv

        q_out = torch.empty((*lead, h_q, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        k_out = torch.empty((*lead, h_kv, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        v_out = torch.empty((*lead, h_kv, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        rstd = torch.empty((n_tok, total_h), device=qkv_c.device, dtype=torch.float32)

        block_d = _next_pow2(head_dim)
        _qkv_rms_norm_fwd_kernel[(triton.cdiv(n_tok, _QKV_FWD_ROWS), total_h)](
            qkv_c,
            q_w_c,
            k_w_c,
            q_out,
            k_out,
            v_out,
            rstd,
            n_tok,
            eps,
            H_Q=h_q,
            H_KV=h_kv,
            D=head_dim,
            K_EQ_V=k_eq_v,
            BLOCK_D=block_d,
            ROWS=_QKV_FWD_ROWS,
            num_warps=_num_warps_for_head_dim(block_d),
        )
        ctx.save_for_backward(qkv_c, q_w_c, k_w_c, rstd)
        ctx.meta = (batch, seq, h_q, h_kv, head_dim, k_eq_v, q_w.dtype, k_w.dtype)
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor, dv_out: torch.Tensor):
        qkv_c, q_w_c, k_w_c, rstd = ctx.saved_tensors
        batch, seq, h_q, h_kv, head_dim, k_eq_v, qw_dtype, kw_dtype = ctx.meta
        n_tok = batch * seq
        total_h = h_q + h_kv if k_eq_v else h_q + 2 * h_kv

        dq_4d = _as_4d_last_contig(dq_out, batch, seq, h_q, head_dim)
        dk_4d = _as_4d_last_contig(dk_out, batch, seq, h_kv, head_dim)
        dv_4d = _as_4d_last_contig(dv_out, batch, seq, h_kv, head_dim)

        needs_qw = ctx.needs_input_grad[1]
        needs_kw = ctx.needs_input_grad[2]

        dqkv = torch.empty_like(qkv_c)
        total_rows = n_tok * total_h
        block_d = _next_pow2(head_dim)
        bwd_rows, bwd_warps = _qkv_bwd_rows_and_warps(block_d)
        total_tiles = triton.cdiv(n_tok, bwd_rows) * total_h
        num_ctas = max(1, min(_qkv_persistent_ctas(total_rows), total_tiles))

        partial_dqw = (
            torch.empty((num_ctas, head_dim), device=qkv_c.device, dtype=torch.float32) if needs_qw else q_w_c
        )
        partial_dkw = (
            torch.empty((num_ctas, head_dim), device=qkv_c.device, dtype=torch.float32) if needs_kw else k_w_c
        )

        _qkv_rms_norm_bwd_persistent_kernel[(num_ctas,)](
            qkv_c,
            q_w_c,
            k_w_c,
            rstd,
            dq_4d,
            dk_4d,
            dv_4d,
            dqkv,
            partial_dqw,
            partial_dkw,
            n_tok,
            seq,
            dq_4d.stride(0),
            dq_4d.stride(1),
            dq_4d.stride(2),
            dk_4d.stride(0),
            dk_4d.stride(1),
            dk_4d.stride(2),
            dv_4d.stride(0),
            dv_4d.stride(1),
            dv_4d.stride(2),
            num_ctas,
            H_Q=h_q,
            H_KV=h_kv,
            TOTAL_H=total_h,
            D=head_dim,
            K_EQ_V=k_eq_v,
            NEEDS_QW=needs_qw,
            NEEDS_KW=needs_kw,
            BLOCK_D=block_d,
            ROWS=bwd_rows,
            num_warps=bwd_warps,
        )

        dqw = dkw = None
        if needs_qw:
            dqw = torch.empty((head_dim,), device=qkv_c.device, dtype=qw_dtype)
            _reduce_qkv_dw_kernel[(triton.cdiv(head_dim, _REDUCE_BLOCK_D),)](
                partial_dqw, dqw, num_ctas, D=head_dim, BLOCK_D=_REDUCE_BLOCK_D, num_warps=4
            )
        if needs_kw:
            dkw = torch.empty((head_dim,), device=qkv_c.device, dtype=kw_dtype)
            _reduce_qkv_dw_kernel[(triton.cdiv(head_dim, _REDUCE_BLOCK_D),)](
                partial_dkw, dkw, num_ctas, D=head_dim, BLOCK_D=_REDUCE_BLOCK_D, num_warps=4
            )

        return dqkv, dqw, dkw, None, None, None, None, None


class _FusedQKVRMSNormRoPE(torch.autograd.Function):
    """Single-pass packed QKV RMSNorm + bit-exact rotate-half RoPE (eliminates 4 full-tensor HBM passes/layer)."""

    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        h_q: int,
        h_kv: int,
        head_dim: int,
        eps: float,
        k_eq_v: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq = qkv.shape[0], qkv.shape[1]
        qkv_c = qkv.contiguous()
        q_w_c = q_w.contiguous()
        k_w_c = k_w.contiguous()
        n_tok = batch * seq
        total_h = h_q + h_kv if k_eq_v else h_q + 2 * h_kv
        half = head_dim // 2
        block_half = _next_pow2(half)
        stride_cb = cos.stride(0) if cos.shape[0] > 1 else 0
        stride_cs = cos.stride(1)
        cos_scale = 8 if (stride_cb % 8 == 0 and stride_cs % 8 == 0) else 1
        stride_cb_vec = stride_cb // cos_scale
        stride_cs_vec = stride_cs // cos_scale

        q_out = torch.empty((batch, seq, h_q, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        k_out = torch.empty((batch, seq, h_kv, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        v_out = torch.empty((batch, seq, h_kv, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        rstd = torch.empty((n_tok, total_h), device=qkv_c.device, dtype=torch.float32)

        fwd_warps = 2 if block_half <= 128 else 4
        _qkv_rms_norm_rope_fwd_kernel[(triton.cdiv(n_tok, _QKV_FWD_ROWS), total_h)](
            qkv_c,
            q_w_c,
            k_w_c,
            cos,
            sin,
            q_out,
            k_out,
            v_out,
            rstd,
            n_tok,
            seq,
            stride_cb_vec,
            stride_cs_vec,
            eps,
            H_Q=h_q,
            H_KV=h_kv,
            D=head_dim,
            HALF=half,
            K_EQ_V=k_eq_v,
            BLOCK_HALF=block_half,
            ROWS=_QKV_FWD_ROWS,
            COS_STRIDE_SCALE=cos_scale,
            num_warps=fwd_warps,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(qkv_c, q_w_c, k_w_c, cos, sin, rstd)
        ctx.meta = (
            batch,
            seq,
            h_q,
            h_kv,
            head_dim,
            k_eq_v,
            q_w.dtype,
            k_w.dtype,
            stride_cb_vec,
            stride_cs_vec,
            cos_scale,
        )
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor, dv_out: torch.Tensor):
        qkv_c, q_w_c, k_w_c, cos, sin, rstd = ctx.saved_tensors
        batch, seq, h_q, h_kv, head_dim, k_eq_v, qw_dtype, kw_dtype, stride_cb_vec, stride_cs_vec, cos_scale = ctx.meta
        n_tok = batch * seq
        total_h = h_q + h_kv if k_eq_v else h_q + 2 * h_kv
        half = head_dim // 2
        block_half = _next_pow2(half)

        dq_4d = _as_4d_last_contig(dq_out, batch, seq, h_q, head_dim)
        dk_4d = _as_4d_last_contig(dk_out, batch, seq, h_kv, head_dim)
        dv_4d = _as_4d_last_contig(dv_out, batch, seq, h_kv, head_dim)

        needs_qw = ctx.needs_input_grad[1]
        needs_kw = ctx.needs_input_grad[2]

        dqkv = torch.empty_like(qkv_c)
        total_rows = n_tok * total_h
        bwd_rows = _QKV_BWD_ROWS if block_half <= 256 else 2
        bwd_warps = 2 if block_half <= 128 else 4
        total_tiles = triton.cdiv(n_tok, bwd_rows) * total_h
        num_ctas = max(1, min(_qkv_persistent_ctas(total_rows), total_tiles))

        partial_dqw = (
            torch.empty((num_ctas, head_dim), device=qkv_c.device, dtype=torch.float32) if needs_qw else q_w_c
        )
        partial_dkw = (
            torch.empty((num_ctas, head_dim), device=qkv_c.device, dtype=torch.float32) if needs_kw else k_w_c
        )

        _qkv_rms_norm_rope_bwd_persistent_kernel[(num_ctas,)](
            qkv_c,
            q_w_c,
            k_w_c,
            cos,
            sin,
            rstd,
            dq_4d,
            dk_4d,
            dv_4d,
            dqkv,
            partial_dqw,
            partial_dkw,
            n_tok,
            seq,
            stride_cb_vec,
            stride_cs_vec,
            dq_4d.stride(0),
            dq_4d.stride(1),
            dq_4d.stride(2),
            dk_4d.stride(0),
            dk_4d.stride(1),
            dk_4d.stride(2),
            dv_4d.stride(0),
            dv_4d.stride(1),
            dv_4d.stride(2),
            num_ctas,
            H_Q=h_q,
            H_KV=h_kv,
            TOTAL_H=total_h,
            D=head_dim,
            HALF=half,
            K_EQ_V=k_eq_v,
            NEEDS_QW=needs_qw,
            NEEDS_KW=needs_kw,
            BLOCK_HALF=block_half,
            ROWS=bwd_rows,
            COS_STRIDE_SCALE=cos_scale,
            num_warps=bwd_warps,
            enable_fp_fusion=False,
        )

        dqw = dkw = None
        if needs_qw:
            dqw = torch.empty((head_dim,), device=qkv_c.device, dtype=qw_dtype)
            _reduce_qkv_dw_kernel[(triton.cdiv(head_dim, _REDUCE_BLOCK_D),)](
                partial_dqw, dqw, num_ctas, D=head_dim, BLOCK_D=_REDUCE_BLOCK_D, num_warps=4
            )
        if needs_kw:
            dkw = torch.empty((head_dim,), device=qkv_c.device, dtype=kw_dtype)
            _reduce_qkv_dw_kernel[(triton.cdiv(head_dim, _REDUCE_BLOCK_D),)](
                partial_dkw, dkw, num_ctas, D=head_dim, BLOCK_D=_REDUCE_BLOCK_D, num_warps=4
            )

        return dqkv, dqw, dkw, None, None, None, None, None, None, None


def can_fuse_qkv_rms_norm_rope(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int) -> bool:
    """True when ``fused_qkv_rms_norm_rope`` can fuse RMSNorm + rotate-half RoPE bit-for-bit."""
    if not (gemma4_fused_qkv_rope_enabled() and _use_triton(qkv)):
        return False
    if qkv.ndim != 3 or head_dim % 2 != 0 or qkv.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    batch, seq = qkv.shape[0], qkv.shape[1]
    for table in (cos, sin):
        if (
            table.dtype != qkv.dtype
            or table.device != qkv.device
            or table.requires_grad
            or table.dim() != 3
            or table.shape[0] not in (1, batch)
            or tuple(table.shape[1:]) != (seq, head_dim)
            or table.stride(-1) != 1
        ):
            return False
    return cos.stride() == sin.stride()


def fused_qkv_rms_norm_rope(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    h_q: int,
    h_kv: int,
    head_dim: int,
    eps: float,
    *,
    k_eq_v: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass packed QKV RMSNorm + bit-exact rotate-half RoPE on Q/K (falls back cleanly off CUDA)."""
    if can_fuse_qkv_rms_norm_rope(qkv, cos, sin, head_dim):
        return _FusedQKVRMSNormRoPE.apply(qkv, q_w, k_w, cos, sin, h_q, h_kv, head_dim, float(eps), bool(k_eq_v))
    from halo.kernels.rotate_half_rotary import rotate_half_rotary_eager  # noqa: PLC0415

    q, k, v = _qkv_rms_norm_eager(qkv, q_w, k_w, h_q, h_kv, head_dim, float(eps), bool(k_eq_v))
    return (
        rotate_half_rotary_eager(q, cos, sin, unsqueeze_dim=2),
        rotate_half_rotary_eager(k, cos, sin, unsqueeze_dim=2),
        v,
    )


def gemma4_sliding_backend() -> str:
    """Resolved ``HALO_GEMMA4_SLIDING_BACKEND`` (``fa4_fa2``, ``fa2``, or ``stock``); default ``fa4_fa2``."""
    raw = os.environ.get(GEMMA4_SLIDING_BACKEND_ENV, "").strip().lower()
    if not raw:
        return _GEMMA4_SLIDING_DEFAULT
    if raw not in GEMMA4_SLIDING_BACKENDS:
        raise ValueError(f"{GEMMA4_SLIDING_BACKEND_ENV}={raw!r} is not one of {GEMMA4_SLIDING_BACKENDS}")
    return raw


def gemma4_global_backend() -> str:
    """Resolved ``HALO_GEMMA4_GLOBAL_BACKEND`` (``block_mm``, ``flash_triton``, or ``stock``); default ``block_mm``."""
    raw = os.environ.get(GEMMA4_GLOBAL_BACKEND_ENV, "").strip().lower()
    if not raw:
        return _GEMMA4_GLOBAL_DEFAULT
    if raw not in GEMMA4_GLOBAL_BACKENDS:
        raise ValueError(f"{GEMMA4_GLOBAL_BACKEND_ENV}={raw!r} is not one of {GEMMA4_GLOBAL_BACKENDS}")
    return raw


def gemma4_flce_chunk_tokens() -> int:
    """Target supervised-token chunk size for Gemma 4's fused LM-head CE (default ``2048``, <=1.07 GiB logits)."""
    raw = os.environ.get(GEMMA4_FLCE_CHUNK_TOKENS_ENV, "").strip()
    if not raw:
        return _GEMMA4_FLCE_CHUNK_TOKENS_DEFAULT
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"{GEMMA4_FLCE_CHUNK_TOKENS_ENV}={raw!r} must be a positive integer") from exc
    if val < 1:
        raise ValueError(f"{GEMMA4_FLCE_CHUNK_TOKENS_ENV}={val} must be >= 1")
    return val


def _has_fa2() -> bool:
    global _fa2_available
    if _fa2_available is None:
        try:
            import flash_attn  # noqa: F401, PLC0415
            import flash_attn.flash_attn_interface  # noqa: F401, PLC0415

            _fa2_available = True
        except Exception:
            _fa2_available = False
    return _fa2_available


def _has_fa4() -> bool:
    global _fa4_available
    if _fa4_available is None:
        try:
            import flash_attn.cute.interface  # noqa: F401, PLC0415

            _fa4_available = True
        except Exception:
            _fa4_available = False
    return _fa4_available


def _has_fa4_bwd() -> bool:
    global _fa4_bwd_available
    if _fa4_bwd_available is None:
        try:
            from flash_attn.cute import interface as cute_iface  # noqa: PLC0415

            _fa4_bwd_available = getattr(cute_iface, "_flash_attn_bwd", None) is not None
        except Exception:
            _fa4_bwd_available = False
    return _fa4_bwd_available


def _align_lse_for_fa2(lse: torch.Tensor, batch: int, seq: int, heads: int) -> torch.Tensor:
    """Ensure ``softmax_lse`` is contiguous fp32 ``[B, H, S]`` as required by FA2 and FA4 backward."""
    lse_f = lse.float()
    if lse_f.ndim == 3 and lse_f.shape == (batch, seq, heads) and seq != heads:
        lse_f = lse_f.transpose(1, 2)
    return lse_f.contiguous()


def gemma4_fa4_causal_bwd_mode() -> str:
    """FA4 pure-causal backward mode when ``S <= window``: ``auto`` (default: ``B*S >= 8192``), ``on``, or ``off``."""
    raw = (env_str(GEMMA4_FA4_CAUSAL_BWD_ENV) or "auto").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    logger.warning(f"Ignoring invalid {GEMMA4_FA4_CAUSAL_BWD_ENV}={raw!r}; using 'auto'.")
    return "auto"


def _use_triton(tensor: torch.Tensor) -> bool:
    return triton is not None and (tensor.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def gemma4_sliding_two_tri_enabled() -> bool:
    """Zero-copy diagonal + fused-cross FA4 two-triangle sliding backward (default on; set 0 for FA2 fallback)."""
    return env_flag(GEMMA4_SLIDING_TWO_TRI_ENV, True)


def gemma4_global_bwd_acc_mode() -> str:
    """Global ``D=512`` backward ``dK``/``dV`` accumulation mode: ``baddbmm`` (default) or ``bmm_add``."""
    raw = (env_str(GEMMA4_GLOBAL_BWD_ACC_ENV) or "baddbmm").strip().lower()
    if raw in ("", "baddbmm"):
        return "baddbmm"
    if raw == "bmm_add":
        return "bmm_add"
    logger.warning(f"Ignoring invalid {GEMMA4_GLOBAL_BWD_ACC_ENV}={raw!r}; using 'baddbmm'.")
    return "baddbmm"


def gemma4_use_fa4_causal_bwd(batch: int, seq: int, window: int, deterministic: bool = False) -> bool:
    """Whether ``fa4_fa2`` dispatches ``S <= window`` backward to FA4's SM100 2-CTA pure-causal kernel.

    Under ``auto`` (default), enables FA4 causal backward on high-token batches (e.g. ``1024x16``, where FA4 bwd saves
    ~27 ms/step) while keeping host-bound small batches (e.g. ``1024x1``) on C++ FA2 backward without CuTeDSL overhead.
    """
    if deterministic or seq > window or not _has_fa4_bwd():
        return False
    mode = gemma4_fa4_causal_bwd_mode()
    if mode == "on":
        return True
    if mode == "off":
        return False
    return int(batch) * int(seq) >= _GEMMA4_FA4_CAUSAL_BWD_MIN_TOKENS


def gemma4_use_fa4_two_tri_bwd(batch: int, seq: int, window: int, deterministic: bool = False) -> bool:
    """Whether ``fa4_fa2`` dispatches ``S > window`` backward to zero-copy diagonal + fused Triton cross FA4."""
    del batch
    return (
        gemma4_sliding_two_tri_enabled()
        and not deterministic
        and int(seq) > int(window)
        and int(window) > 1
        and _has_fa4_bwd()
    )


def has_fast_sliding_backend(batch: int, seq: int, window: int, *, deterministic: bool = False) -> bool:
    """True when ``gemma4_sliding_attention`` has a live CUDA backend (FA4/FA2) for pure-causal ``D=256`` layers."""
    backend = gemma4_sliding_backend()
    if backend == "stock":
        return False
    if backend == "fa4_fa2":
        pure_causal = gemma4_use_fa4_causal_bwd(batch, seq, window, deterministic=deterministic)
        two_tri = False if pure_causal else gemma4_use_fa4_two_tri_bwd(batch, seq, window, deterministic=deterministic)
        if _has_fa4() and (pure_causal or two_tri or _has_fa2()):
            return True
        return _has_fa2()
    if backend == "fa2":
        return _has_fa2()
    return False


def _fa4_sliding_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, window: int, scale: float, use_pure_causal: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run FA4 CuTe SM100 forward on ``[B, S, H, D]`` and return ``(out, lse_bhs)``."""
    global _fa4_fwd_params
    from flash_attn.cute import interface as cute_iface  # noqa: PLC0415

    fn = getattr(cute_iface, "_flash_attn_fwd", None) or cute_iface.flash_attn_func
    params = _fa4_fwd_params
    if params is None:
        params = frozenset(inspect.signature(fn).parameters)
        _fa4_fwd_params = params
    pure_causal = use_pure_causal and q.shape[1] <= window
    kwargs: dict[str, Any] = {"softmax_scale": float(scale), "causal": True}
    if not pure_causal:
        if "window_size" in params:
            kwargs["window_size"] = (window - 1, 0)
        elif "window_size_left" in params:
            kwargs["window_size_left"] = window - 1
            kwargs["window_size_right"] = 0
    if "return_lse" in params:
        kwargs["return_lse"] = True
    elif "return_softmax_lse" in params:
        kwargs["return_softmax_lse"] = True
    res = fn(q, k, v, **kwargs)
    if not isinstance(res, tuple) or len(res) < 2:
        raise RuntimeError("FA4 forward did not return (out, softmax_lse)")
    out, lse = res[0], res[1]
    return out, _align_lse_for_fa2(lse, q.shape[0], q.shape[1], q.shape[2])


def _fa4_causal_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse_bhs: torch.Tensor,
    *,
    scale: float,
    deterministic: bool = False,
    dq: torch.Tensor | None = None,
    dk: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run FA4 CuTe native SM100 2-CTA pure-causal backward (valid whenever ``S <= window``)."""
    global _fa4_bwd_params
    from flash_attn.cute import interface as cute_iface  # noqa: PLC0415

    bwd_fn = cute_iface._flash_attn_bwd
    params = _fa4_bwd_params
    if params is None:
        params = frozenset(inspect.signature(bwd_fn).parameters)
        _fa4_bwd_params = params
    dq_buf = torch.empty_like(q) if dq is None else dq
    dk_buf = torch.empty_like(k) if dk is None else dk
    dv_buf = torch.empty_like(v) if dv is None else dv
    dout_c = dout.contiguous()
    lse_c = _align_lse_for_fa2(lse_bhs, q.shape[0], q.shape[1], q.shape[2])

    kwargs: dict[str, Any] = {"softmax_scale": float(scale), "causal": True}
    if "dq" in params:
        kwargs["dq"] = dq_buf
    if "dk" in params:
        kwargs["dk"] = dk_buf
    if "dv" in params:
        kwargs["dv"] = dv_buf
    if "deterministic" in params:
        kwargs["deterministic"] = bool(deterministic)

    res = bwd_fn(q, k, v, out, dout_c, lse_c, **kwargs)
    if isinstance(res, tuple) and len(res) >= 3 and all(isinstance(t, torch.Tensor) for t in res[:3]):
        return res[0], res[1], res[2]
    return dq_buf, dk_buf, dv_buf


def _pack_cross_tri_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse_bhs: torch.Tensor,
    *,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack all ``B*(N-1)`` reversed cross-block sliding triangles into contiguous ``[B*(N-1), W, H, D]`` buffers."""
    batch, seq_pad, h_q, head_dim = q.shape
    h_kv = k.shape[2]
    n_blk = seq_pad // window
    n_pairs = n_blk - 1
    n_cross = batch * n_pairs

    q_cross = torch.empty((n_cross, window, h_q, head_dim), device=q.device, dtype=q.dtype)
    k_cross = torch.empty((n_cross, window, h_kv, head_dim), device=k.device, dtype=k.dtype)
    v_cross = torch.empty((n_cross, window, h_kv, head_dim), device=v.device, dtype=v.dtype)
    o_cross = torch.empty((n_cross, window, h_q, head_dim), device=out.device, dtype=out.dtype)
    do_cross = torch.empty((n_cross, window, h_q, head_dim), device=dout.device, dtype=dout.dtype)
    lse_cross = torch.empty((n_cross, h_q, window), device=q.device, dtype=torch.float32)

    if _use_triton(q) and head_dim <= _MAX_FUSED_HEAD_DIM:
        block_d = _next_pow2(head_dim)
        n_tiles_w = triton.cdiv(window, _TWO_TRI_PACK_ROWS)
        _pack_cross_tri_bwd_kernel[(n_cross * n_tiles_w, h_q)](
            q,
            k,
            v,
            out,
            dout,
            lse_bhs,
            q_cross,
            k_cross,
            v_cross,
            o_cross,
            do_cross,
            lse_cross,
            seq_pad,
            n_pairs,
            n_tiles_w,
            window,
            H_Q=h_q,
            H_KV=h_kv,
            D=head_dim,
            ROWS=_TWO_TRI_PACK_ROWS,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return q_cross, k_cross, v_cross, o_cross, do_cross, lse_cross

    q_blk = q.view(batch, n_blk, window, h_q, head_dim)
    k_blk = k.view(batch, n_blk, window, h_kv, head_dim)
    v_blk = v.view(batch, n_blk, window, h_kv, head_dim)
    o_blk = out.view(batch, n_blk, window, h_q, head_dim)
    do_blk = dout.view(batch, n_blk, window, h_q, head_dim)
    l_blk = lse_bhs.view(batch, h_q, n_blk, window).transpose(1, 2)

    q_cross[:, :-1] = q_blk[:, 1:, :-1].flip(2).reshape(n_cross, window - 1, h_q, head_dim)
    q_cross[:, -1] = 0
    o_cross[:, :-1] = o_blk[:, 1:, :-1].flip(2).reshape(n_cross, window - 1, h_q, head_dim)
    o_cross[:, -1] = 0
    do_cross[:, :-1] = do_blk[:, 1:, :-1].flip(2).reshape(n_cross, window - 1, h_q, head_dim)
    do_cross[:, -1] = 0
    k_cross[:, :-1] = k_blk[:, :-1, 1:].flip(2).reshape(n_cross, window - 1, h_kv, head_dim)
    k_cross[:, -1] = 0
    v_cross[:, :-1] = v_blk[:, :-1, 1:].flip(2).reshape(n_cross, window - 1, h_kv, head_dim)
    v_cross[:, -1] = 0
    lse_cross[:, :, :-1] = l_blk[:, 1:, :, :-1].flip(3).reshape(n_cross, h_q, window - 1)
    lse_cross[:, :, -1] = 64.0
    return q_cross, k_cross, v_cross, o_cross, do_cross, lse_cross


def _add_cross_tri_grads(
    dq_cross: torch.Tensor,
    dk_cross: torch.Tensor,
    dv_cross: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    *,
    window: int,
) -> None:
    """In-place race-free flip-add of cross-block gradients ``(dq_cross, dk_cross, dv_cross)`` into ``(dq, dk, dv)``."""
    batch, seq_pad, h_q, head_dim = dq.shape
    h_kv = dk.shape[2]
    n_blk = seq_pad // window
    n_pairs = n_blk - 1
    n_cross = batch * n_pairs
    real_len = window - 1
    if real_len <= 0 or n_cross <= 0:
        return

    if _use_triton(dq) and head_dim <= _MAX_FUSED_HEAD_DIM:
        block_d = _next_pow2(head_dim)
        n_tiles_r = triton.cdiv(real_len, _TWO_TRI_PACK_ROWS)
        _add_cross_tri_grads_kernel[(n_cross * n_tiles_r, h_q)](
            dq_cross.contiguous(),
            dk_cross.contiguous(),
            dv_cross.contiguous(),
            dq,
            dk,
            dv,
            seq_pad,
            n_pairs,
            n_tiles_r,
            window,
            H_Q=h_q,
            H_KV=h_kv,
            D=head_dim,
            ROWS=_TWO_TRI_PACK_ROWS,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return

    dq_v = dq.view(batch, n_blk, window, h_q, head_dim)
    dk_v = dk.view(batch, n_blk, window, h_kv, head_dim)
    dv_v = dv.view(batch, n_blk, window, h_kv, head_dim)
    dq_c = dq_cross.view(batch, n_pairs, window, h_q, head_dim)[:, :, :-1].flip(2)
    dk_c = dk_cross.view(batch, n_pairs, window, h_kv, head_dim)[:, :, :-1].flip(2)
    dv_c = dv_cross.view(batch, n_pairs, window, h_kv, head_dim)[:, :, :-1].flip(2)
    dq_v[:, 1:, :-1] = (dq_v[:, 1:, :-1].float() + dq_c.float()).to(dq.dtype)
    dk_v[:, :-1, 1:] = (dk_v[:, :-1, 1:].float() + dk_c.float()).to(dk.dtype)
    dv_v[:, :-1, 1:] = (dv_v[:, :-1, 1:].float() + dv_c.float()).to(dv.dtype)


def _fa4_two_tri_sliding_bwd_with_fn(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse_bhs: torch.Tensor,
    *,
    window: int,
    scale: float,
    causal_bwd_fn: Any,
    pad_cross_even: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy diagonal + fused Triton cross two-triangle exact sliding-window backward.

    Splits ``S > W`` into two pure-causal calls of sequence length ``W`` (1.000x exact sliding-window FLOPs):
      1. Diagonal (``B*N`` blocks): zero-copy ``.view(B*N, W, H, D)`` writing directly into ``(dq, dk, dv)``.
      2. Cross (``B*(N-1)`` blocks): single fused Triton pack -> pure-causal backward -> single fused Triton flip-add.
    """
    batch, seq, h_q, head_dim = q.shape
    h_kv = k.shape[2]
    w = int(window)
    lse_c = _align_lse_for_fa2(lse_bhs, batch, seq, h_q)
    if seq <= w:
        return causal_bwd_fn(
            dout.contiguous(), q.contiguous(), k.contiguous(), v.contiguous(), out.contiguous(), lse_c
        )

    pad = (-seq) % w
    seq_pad = seq + pad
    n_blk = seq_pad // w

    if pad == 0:
        qp, kp, vp, op, dop, lp = (
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            out.contiguous(),
            dout.contiguous(),
            lse_c,
        )
    else:

        def _pad_4d(t: torch.Tensor) -> torch.Tensor:
            zeros = torch.zeros((batch, pad, t.shape[2], t.shape[3]), device=t.device, dtype=t.dtype)
            return torch.cat((t.contiguous(), zeros), dim=1)

        qp, kp, vp, op, dop = _pad_4d(q), _pad_4d(k), _pad_4d(v), _pad_4d(out), _pad_4d(dout)
        lp = torch.cat(
            (lse_c, torch.full((batch, h_q, pad), 64.0, device=lse_c.device, dtype=torch.float32)),
            dim=2,
        )

    n_same = batch * n_blk
    dq = torch.empty_like(qp)
    dk = torch.empty_like(kp)
    dv = torch.empty_like(vp)

    # Call 1: zero-copy diagonal views writing directly into output buffers.
    lse_diag = lp.view(batch, h_q, n_blk, w).permute(0, 2, 1, 3).contiguous().view(n_same, h_q, w)
    dq_d_in = dq.view(n_same, w, h_q, head_dim)
    dk_d_in = dk.view(n_same, w, h_kv, head_dim)
    dv_d_in = dv.view(n_same, w, h_kv, head_dim)
    dq_d, dk_d, dv_d = causal_bwd_fn(
        dop.view(n_same, w, h_q, head_dim),
        qp.view(n_same, w, h_q, head_dim),
        kp.view(n_same, w, h_kv, head_dim),
        vp.view(n_same, w, h_kv, head_dim),
        op.view(n_same, w, h_q, head_dim),
        lse_diag,
        dq=dq_d_in,
        dk=dk_d_in,
        dv=dv_d_in,
    )
    if dq_d.data_ptr() != dq.data_ptr():
        dq.copy_(dq_d.view_as(dq))
    if dk_d.data_ptr() != dk.data_ptr():
        dk.copy_(dk_d.view_as(dk))
    if dv_d.data_ptr() != dv.data_ptr():
        dv.copy_(dv_d.view_as(dv))

    # Call 2: fused Triton pack of B*(N-1) cross triangles -> pure-causal backward -> fused Triton flip-add.
    q_cross, k_cross, v_cross, o_cross, do_cross, lse_cross = _pack_cross_tri_bwd(qp, kp, vp, op, dop, lp, window=w)
    n_cross = q_cross.shape[0]
    padded_cross = bool(pad_cross_even and (n_cross % 2 == 1))
    if padded_cross:
        q_cross = F.pad(q_cross, (0, 0, 0, 0, 0, 0, 0, 1))
        k_cross = F.pad(k_cross, (0, 0, 0, 0, 0, 0, 0, 1))
        v_cross = F.pad(v_cross, (0, 0, 0, 0, 0, 0, 0, 1))
        o_cross = F.pad(o_cross, (0, 0, 0, 0, 0, 0, 0, 1))
        do_cross = F.pad(do_cross, (0, 0, 0, 0, 0, 0, 0, 1))
        lse_cross = F.pad(lse_cross, (0, 0, 0, 0, 0, 1), value=64.0)

    dq_cross, dk_cross, dv_cross = causal_bwd_fn(do_cross, q_cross, k_cross, v_cross, o_cross, lse_cross)
    if padded_cross:
        dq_cross, dk_cross, dv_cross = dq_cross[:n_cross], dk_cross[:n_cross], dv_cross[:n_cross]
    _add_cross_tri_grads(dq_cross, dk_cross, dv_cross, dq, dk, dv, window=w)

    if pad == 0:
        return dq, dk, dv
    return dq[:, :seq].contiguous(), dk[:, :seq].contiguous(), dv[:, :seq].contiguous()


def _fa4_two_tri_sliding_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse_bhs: torch.Tensor,
    *,
    window: int,
    scale: float,
    deterministic: bool = False,
    pad_cross_even: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch zero-copy diagonal + fused Triton cross sliding backward to FA4's SM100 2-CTA causal kernel."""

    def _call(
        do_t: torch.Tensor,
        q_t: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        o_t: torch.Tensor,
        l_t: torch.Tensor,
        *,
        dq: torch.Tensor | None = None,
        dk: torch.Tensor | None = None,
        dv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _fa4_causal_bwd(
            do_t,
            q_t,
            k_t,
            v_t,
            o_t,
            l_t,
            scale=scale,
            deterministic=deterministic,
            dq=dq,
            dk=dk,
            dv=dv,
        )

    return _fa4_two_tri_sliding_bwd_with_fn(
        dout,
        q,
        k,
        v,
        out,
        lse_bhs,
        window=window,
        scale=scale,
        causal_bwd_fn=_call,
        pad_cross_even=pad_cross_even,
    )


def _fa2_sliding_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse_bhs: torch.Tensor,
    *,
    window: int,
    scale: float,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``flash_attn::_flash_attn_backward`` with separate ``window_size_left`` / ``window_size_right`` args."""
    from flash_attn import flash_attn_interface as fa2_iface  # noqa: PLC0415

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dout_c = dout.contiguous()
    lse_c = _align_lse_for_fa2(lse_bhs, q.shape[0], q.shape[1], q.shape[2])
    bwd_fn = fa2_iface._flash_attn_backward
    try:
        # Matches flash-attn 2.7.4+ torch.ops.flash_attn._flash_attn_backward with separate
        # window_size_left / window_size_right integer arguments.
        bwd_fn(
            dout_c,
            q,
            k,
            v,
            out,
            lse_c,
            dq,
            dk,
            dv,
            0.0,
            float(scale),
            True,
            window - 1,
            0,
            0.0,
            None,
            deterministic,
            None,
        )
    except TypeError:
        bwd_fn(
            dout_c,
            q,
            k,
            v,
            out,
            lse_c,
            dq,
            dk,
            dv,
            0.0,
            float(scale),
            True,
            (window - 1, 0),
            0.0,
            None,
            deterministic,
            None,
        )
    return dq, dk, dv


class _FA4FwdFA2BwdSliding(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        window: int,
        scale: float,
        deterministic: bool,
    ) -> torch.Tensor:
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        use_fa4_causal = gemma4_use_fa4_causal_bwd(qc.shape[0], qc.shape[1], window, deterministic=deterministic)
        use_fa4_two_tri = (
            False
            if use_fa4_causal
            else gemma4_use_fa4_two_tri_bwd(qc.shape[0], qc.shape[1], window, deterministic=deterministic)
        )
        out, lse_bhs = _fa4_sliding_fwd(qc, kc, vc, window=window, scale=scale, use_pure_causal=use_fa4_causal)
        ctx.save_for_backward(qc, kc, vc, out, lse_bhs)
        ctx.window = window
        ctx.scale = scale
        ctx.deterministic = deterministic
        ctx.use_fa4_causal = use_fa4_causal
        ctx.use_fa4_two_tri = use_fa4_two_tri
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        qc, kc, vc, out, lse_bhs = ctx.saved_tensors
        if ctx.use_fa4_causal:
            dq, dk, dv = _fa4_causal_bwd(
                grad_out,
                qc,
                kc,
                vc,
                out,
                lse_bhs,
                scale=ctx.scale,
                deterministic=ctx.deterministic,
            )
        elif ctx.use_fa4_two_tri:
            dq, dk, dv = _fa4_two_tri_sliding_bwd(
                grad_out,
                qc,
                kc,
                vc,
                out,
                lse_bhs,
                window=ctx.window,
                scale=ctx.scale,
                deterministic=ctx.deterministic,
            )
        else:
            dq, dk, dv = _fa2_sliding_bwd(
                grad_out,
                qc,
                kc,
                vc,
                out,
                lse_bhs,
                window=ctx.window,
                scale=ctx.scale,
                deterministic=ctx.deterministic,
            )
        return dq, dk, dv, None, None, None


def _log_sliding_active_once(backend: str, q: torch.Tensor, k: torch.Tensor, window: int, bwd_mode: str = "") -> None:
    """Emit a single per-rank INFO line the first time the Gemma 4 sliding fast path executes."""
    global _sliding_active_logged
    if not _sliding_active_logged:
        _sliding_active_logged = True
        extra = f" bwd={bwd_mode}" if bwd_mode else ""
        logger.info(
            f"[gemma4] sliding fast path active: backend={backend}{extra} "
            f"q={tuple(q.shape)} kv={tuple(k.shape)} window={int(window)} dtype={q.dtype}"
        )


def gemma4_sliding_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    window: int,
    scale: float,
    deterministic: bool = False,
) -> torch.Tensor | None:
    """Causal sliding-window attention on native ``[B, S, H, D]`` tensors via ``fa4_fa2`` or ``fa2``.

    When ``S <= window`` and ``HALO_GEMMA4_FA4_CAUSAL_BWD`` selects FA4 causal backward (``auto`` at ``B*S >= 8192``),
    or when ``S > window`` and ``HALO_GEMMA4_SLIDING_TWO_TRI=1``, backward dispatches to FA4's SM100 2-CTA pure-causal
    kernel; otherwise backward runs C++ FA2 sliding. Returns ``None`` when ``HALO_GEMMA4_SLIDING_BACKEND=stock``.
    """
    global _fa4_fallback_warned
    backend = gemma4_sliding_backend()
    if backend == "stock":
        return None
    if backend == "fa4_fa2":
        pure_causal_bwd = gemma4_use_fa4_causal_bwd(q.shape[0], q.shape[1], int(window), deterministic=deterministic)
        two_tri_bwd = (
            False
            if pure_causal_bwd
            else gemma4_use_fa4_two_tri_bwd(q.shape[0], q.shape[1], int(window), deterministic=deterministic)
        )
        if _has_fa4() and (pure_causal_bwd or two_tri_bwd or _has_fa2()):
            bwd_mode = "fa4_causal" if pure_causal_bwd else ("fa4_two_tri" if two_tri_bwd else "fa2_sliding")
            _log_sliding_active_once("fa4_fa2", q, k, window, bwd_mode=bwd_mode)
            return _FA4FwdFA2BwdSliding.apply(q, k, v, int(window), float(scale), bool(deterministic))
        if not _fa4_fallback_warned:
            _fa4_fallback_warned = True
            logger.warning(
                "HALO_GEMMA4_SLIDING_BACKEND=fa4_fa2 requested but flash_attn.cute/flash_attn unavailable; "
                "falling back to 'fa2'."
            )
        backend = "fa2"
    if backend == "fa2" and _has_fa2():
        from flash_attn import flash_attn_func  # noqa: PLC0415

        _log_sliding_active_once("fa2", q, k, window)
        return flash_attn_func(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            dropout_p=0.0,
            softmax_scale=float(scale),
            causal=True,
            window_size=(int(window) - 1, 0),
            deterministic=bool(deterministic),
        )
    return None


def _global_block_q(bk: int, group: int, seq: int, budget_bytes: int = _GLOBAL_BLOCK_SCORE_BUDGET_BYTES) -> int:
    """Choose a power-of-2 query block size ``BQ`` in ``[128, 1024]`` capping chunk fp32 scores to ``budget_bytes``
    and keeping ``BQ <= max(256, seq // 4)`` so causal upper-triangle waste stays <= 12.5% of the full square."""
    denom = max(1, bk * group * seq * 4)
    raw = max(128, budget_bytes // denom)
    # Round down to power of 2 in [128, 1024], and cap at seq // 4 (min 256) to skip >= 37.5% causal waste.
    bq = 1 << (raw.bit_length() - 1)
    causal_cap = max(256, 1 << (max(1, seq // 4).bit_length() - 1))
    bq = max(128, min(1024, causal_cap, bq))
    return min(seq, bq)


def _global_attn_exceeds_matmul_budget(batch: int, heads: int, seq: int) -> bool:
    """True when full-square saved scores exceed ``_GLOBAL_MATMUL_BUDGET_BYTES`` (2 GiB: 2048x8, 4096x5, 8192x1,
    8192x2, 16384x1), or exceed 1 GiB at ``seq >= 4096`` (4096x1). Leaves ``1024x16`` on ``sdpa_flex_sliding``."""
    score_bytes = batch * heads * seq * seq * _GLOBAL_SAVED_BYTES_PER_SCORE
    if score_bytes > _GLOBAL_MATMUL_BUDGET_BYTES:
        return True
    return seq >= _GLOBAL_LONG_SEQ_MIN_LEN and score_bytes > _GLOBAL_LONG_SEQ_MATMUL_BUDGET_BYTES


_CUDNN_WIDE_MODULE = "halo.kernels." + "cudnn_wide_attention"


def _try_cudnn_causal_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run cuDNN's fused wide-head causal forward when the optional cuDNN wide-attention module is present."""
    try:
        mod = importlib.import_module(_CUDNN_WIDE_MODULE)
    except ImportError:
        return None
    cudnn_causal_forward = getattr(mod, "cudnn_causal_forward", None)
    if cudnn_causal_forward is None:
        return None
    q_t, k_t, v_t = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if q_t.stride(-1) != 1:
        q_t = q_t.contiguous()
    if k_t.stride(-1) != 1:
        k_t = k_t.contiguous()
    if v_t.stride(-1) != 1:
        v_t = v_t.contiguous()
    return cudnn_causal_forward(q_t, k_t, v_t, float(scale))


def _compute_global_bwd_delta(grad_out: torch.Tensor, out: torch.Tensor, *, h_kv: int, group: int) -> torch.Tensor:
    """Compute ``delta[b*h_kv + kh, s, g] = sum_d(dO * O)`` in fp32 without materializing a full fp32 copy."""
    batch, seq, h_q, head_dim = out.shape
    bk = batch * h_kv
    do_4d = _as_4d_last_contig(grad_out, batch, seq, h_q, head_dim)
    o_4d = _as_4d_last_contig(out, batch, seq, h_q, head_dim)
    if _use_triton(out):
        delta = torch.empty((bk, seq, group), device=out.device, dtype=torch.float32)
        n_tok = batch * seq
        _global_attn_bwd_delta_kernel[(triton.cdiv(n_tok, _GLOBAL_DELTA_ROWS), h_q)](
            do_4d,
            o_4d,
            delta,
            do_4d.stride(0),
            do_4d.stride(1),
            do_4d.stride(2),
            o_4d.stride(0),
            o_4d.stride(1),
            o_4d.stride(2),
            n_tok,
            seq,
            H_KV=h_kv,
            G=group,
            D=head_dim,
            ROWS=_GLOBAL_DELTA_ROWS,
            BLOCK_D=_GLOBAL_DELTA_BLOCK_D,
            num_warps=4,
        )
        return delta
    return (
        (do_4d.float() * o_4d.float())
        .sum(dim=-1)
        .view(batch, seq, h_kv, group)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(bk, seq, group)
    )


def _compute_global_bwd_delta_and_pack(
    grad_out: torch.Tensor,
    out: torch.Tensor,
    q: torch.Tensor,
    *,
    h_kv: int,
    group: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``delta [BK, S, G]`` and pack ``(do_bk, q_bk) [BK, S, G, D]`` in one 128-bit Triton pass."""
    batch, seq, h_q, head_dim = out.shape
    bk = batch * h_kv
    do_4d = _as_4d_last_contig(grad_out, batch, seq, h_q, head_dim)
    o_4d = _as_4d_last_contig(out, batch, seq, h_q, head_dim)
    q_4d = _as_4d_last_contig(q, batch, seq, h_q, head_dim)
    if _use_triton(out):
        strides = (
            do_4d.stride(0),
            do_4d.stride(1),
            do_4d.stride(2),
            o_4d.stride(0),
            o_4d.stride(1),
            o_4d.stride(2),
            q_4d.stride(0),
            q_4d.stride(1),
            q_4d.stride(2),
        )
        stride_scale = 8 if (head_dim % 8 == 0 and all(st % 8 == 0 for st in strides)) else 1
        delta = torch.empty((bk, seq, group), device=out.device, dtype=torch.float32)
        do_bk = torch.empty((bk, seq, group, head_dim), device=out.device, dtype=do_4d.dtype)
        q_bk = torch.empty((bk, seq, group, head_dim), device=out.device, dtype=q_4d.dtype)
        n_tok = batch * seq
        block_d = min(256, _next_pow2(head_dim))
        warps = 4 if block_d >= 256 else 2
        _global_attn_bwd_delta_pack_kernel[(triton.cdiv(n_tok, _GLOBAL_DELTA_ROWS), h_q)](
            do_4d,
            o_4d,
            q_4d,
            delta,
            do_bk,
            q_bk,
            do_4d.stride(0) // stride_scale,
            do_4d.stride(1) // stride_scale,
            do_4d.stride(2) // stride_scale,
            o_4d.stride(0) // stride_scale,
            o_4d.stride(1) // stride_scale,
            o_4d.stride(2) // stride_scale,
            q_4d.stride(0) // stride_scale,
            q_4d.stride(1) // stride_scale,
            q_4d.stride(2) // stride_scale,
            n_tok,
            seq,
            H_KV=h_kv,
            G=group,
            D=head_dim,
            ROWS=_GLOBAL_DELTA_ROWS,
            BLOCK_D=block_d,
            STRIDE_SCALE=stride_scale,
            num_warps=warps,
        )
        return delta, do_bk, q_bk

    delta = _compute_global_bwd_delta(do_4d, o_4d, h_kv=h_kv, group=group)
    q_bk = (
        q_4d.contiguous()
        .view(batch, seq, h_kv, group, head_dim)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view(bk, seq, group, head_dim)
    )
    do_bk = (
        do_4d.contiguous()
        .view(batch, seq, h_kv, group, head_dim)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .view(bk, seq, group, head_dim)
    )
    return delta, do_bk, q_bk


def _unpack_global_bwd_dq(
    dq_bk: torch.Tensor,
    *,
    batch: int,
    seq: int,
    h_q: int,
    h_kv: int,
    group: int,
    head_dim: int,
) -> torch.Tensor:
    """Unpack ``dq_bk [BK, S, G, D]`` to contiguous ``dq [B, S, H_Q, D]`` via 128-bit Triton kernel."""
    if _use_triton(dq_bk):
        dq = torch.empty((batch, seq, h_q, head_dim), device=dq_bk.device, dtype=dq_bk.dtype)
        n_tok = batch * seq
        block_d = min(256, _next_pow2(head_dim))
        warps = 4 if block_d >= 256 else 2
        _global_attn_bwd_unpack_dq_kernel[(triton.cdiv(n_tok, _GLOBAL_DELTA_ROWS), h_q)](
            dq_bk.contiguous(),
            dq,
            n_tok,
            seq,
            H_Q=h_q,
            H_KV=h_kv,
            G=group,
            D=head_dim,
            ROWS=_GLOBAL_DELTA_ROWS,
            BLOCK_D=block_d,
            num_warps=warps,
        )
        return dq
    return dq_bk.view(batch, h_kv, seq, group, head_dim).permute(0, 2, 1, 3, 4).reshape(batch, seq, h_q, head_dim)


def _log_global_active_once(
    q: torch.Tensor, k: torch.Tensor, bq: int, fwd_mode: str, backend: str = "block_mm"
) -> None:
    """Emit a single per-rank INFO line the first time Gemma 4's causal-block global attention runs."""
    global _global_active_logged
    if not _global_active_logged:
        _global_active_logged = True
        logger.info(
            f"[gemma4] global fast path active: backend={backend} fwd={fwd_mode} "
            f"q={tuple(q.shape)} kv={tuple(k.shape)} bq={bq} dtype={q.dtype}"
        )


def _can_use_flash_triton_bwd(q: torch.Tensor, head_dim: int) -> bool:
    """True when ``flash_triton`` wide-head causal Flash-Backward kernels can handle ``(q, head_dim)``."""
    if not _use_triton(q) or q.dtype not in (torch.bfloat16, torch.float16):
        return False
    if head_dim < 64 or head_dim % 4 != 0:
        return False
    d_chunk = head_dim // 4
    return d_chunk >= 16 and (d_chunk & (d_chunk - 1)) == 0


def _global_attn_flash_triton_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse_bhs: torch.Tensor,
    *,
    scale: float,
    needs_q: bool,
    needs_k: bool,
    needs_v: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Zero-score-HBM wide-head causal Flash-Backward via native Blackwell ``tcgen05`` Triton kernels."""
    batch, seq, h_q, head_dim = q.shape
    h_kv = k.shape[2]
    group = h_q // h_kv
    d_chunk = head_dim // 4

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    do_c = grad_out.contiguous()
    lse_c = lse_bhs.contiguous()

    delta_bkg = _compute_global_bwd_delta(do_c, out, h_kv=h_kv, group=group)
    delta_bhs = delta_bkg.view(batch, h_kv, seq, group).permute(0, 1, 3, 2).reshape(batch, h_q, seq).contiguous()

    # Keep one CUDA specialization (128x64, 8 warps, 2 stages) across all S; use smaller tiles on CPU interpreter.
    if q_c.is_cuda:
        block_m, block_n, warps, stages = _GLOBAL_FLASH_BWD_BLOCK_M, _GLOBAL_FLASH_BWD_BLOCK_N, 8, 2
    else:
        block_m, block_n, warps, stages = 32, 32, 4, 1
    qk_scale = float(scale) * _LOG2_E

    dk = dv = dq = None
    if needs_k or needs_v:
        dk_hq = torch.empty((batch, seq, h_q, head_dim), device=q_c.device, dtype=torch.float32)
        dv_hq = torch.empty((batch, seq, h_q, head_dim), device=q_c.device, dtype=torch.float32)
        _global_attn_flash_bwd_dkv_kernel[(triton.cdiv(seq, block_n), batch * h_q, 2)](
            q_c,
            k_c,
            v_c,
            do_c,
            lse_c,
            delta_bhs,
            dk_hq,
            dv_hq,
            seq,
            qk_scale,
            float(scale),
            H_Q=h_q,
            H_KV=h_kv,
            G=group,
            D=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            D_CHUNK=d_chunk,
            num_warps=warps,
            num_stages=stages,
        )
        if needs_k:
            dk = (
                dk_hq.view(batch, seq, h_kv, group, head_dim).sum(dim=3).to(k_c.dtype)
                if group > 1
                else dk_hq.to(k_c.dtype)
            )
        if needs_v:
            dv = (
                dv_hq.view(batch, seq, h_kv, group, head_dim).sum(dim=3).to(v_c.dtype)
                if group > 1
                else dv_hq.to(v_c.dtype)
            )
        del dk_hq, dv_hq

    if needs_q:
        dq = torch.empty_like(q_c)
        _global_attn_flash_bwd_dq_kernel[(triton.cdiv(seq, block_m), batch * h_q, 2)](
            q_c,
            k_c,
            v_c,
            do_c,
            lse_c,
            delta_bhs,
            dq,
            seq,
            qk_scale,
            float(scale),
            H_Q=h_q,
            H_KV=h_kv,
            G=group,
            D=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            D_CHUNK=d_chunk,
            num_warps=warps,
            num_stages=stages,
        )

    return dq, dk, dv


class _CausalBlockGlobalAttn(torch.autograd.Function):
    """Wide-head (``D=512``) GQA causal attention: ``cudnn_causal_forward`` (or block cuBLAS+Triton fallback)
    paired with either single-pass query-blocked Tensor-Core backward (``block_mm``) or zero-score-HBM
    Blackwell ``tcgen05`` Triton Flash-Backward (``flash_triton``)."""

    @staticmethod
    def forward(
        ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, use_flash_bwd: bool = False
    ) -> torch.Tensor:
        batch, seq, h_q, head_dim = q.shape
        h_kv = k.shape[2]
        group = h_q // h_kv
        bk = batch * h_kv
        bq = _global_block_q(bk, group, seq)
        backend_tag = "flash_triton" if (use_flash_bwd and _can_use_flash_triton_bwd(q, head_dim)) else "block_mm"

        cudnn_res = _try_cudnn_causal_forward(q, k, v, scale)
        if cudnn_res is not None:
            out, lse_bhs = cudnn_res
            _log_global_active_once(q, k, bq, "cudnn", backend=backend_tag)
        else:
            _log_global_active_once(q, k, bq, "block_mm", backend=backend_tag)
            use_triton = _use_triton(q)
            q_bk = (
                q.contiguous()
                .view(batch, seq, h_kv, group, head_dim)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                .view(bk, seq, group, head_dim)
            )
            k_bk = k.permute(0, 2, 1, 3).reshape(bk, seq, head_dim).contiguous()
            v_bk = v.permute(0, 2, 1, 3).reshape(bk, seq, head_dim).contiguous()

            out_bk = torch.empty_like(q_bk)
            lse_bkg = torch.empty((bk, seq, group), device=q.device, dtype=torch.float32)
            qk_scale = float(scale) * _LOG2_E

            for q0 in range(0, seq, bq):
                q1 = min(q0 + bq, seq)
                ql = q1 - q0
                n_rows = ql * group
                q_c = q_bk[:, q0:q1].view(bk, n_rows, head_dim)
                k_s = k_bk[:, :q1, :]
                v_s = v_bk[:, :q1, :]

                scores = bmm_fp32(q_c, k_s.transpose(1, 2))  # [BK, ql*G, q1] fp32
                if use_triton:
                    probs = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
                    _global_attn_fwd_softmax_kernel[(triton.cdiv(n_rows, _GLOBAL_SOFTMAX_ROWS), bk)](
                        scores,
                        probs,
                        lse_bkg,
                        scores.stride(0),
                        scores.stride(1),
                        probs.stride(0),
                        probs.stride(1),
                        seq * group,
                        n_rows,
                        q1,
                        q0 * group,
                        qk_scale,
                        G=group,
                        ROWS=_GLOBAL_SOFTMAX_ROWS,
                        BLOCK_K=_GLOBAL_SOFTMAX_BLOCK_K,
                        num_warps=4,
                    )
                else:
                    if scale != 1.0:
                        scores = scores * scale
                    s4 = scores.view(bk, ql, group, q1)
                    q_pos = torch.arange(q0, q1, device=q.device)[:, None]
                    k_pos = torch.arange(q1, device=q.device)[None, :]
                    s4 = s4.masked_fill((k_pos > q_pos)[None, :, None, :], float("-inf"))
                    lse_c = torch.logsumexp(s4, dim=-1)
                    lse_bkg[:, q0:q1, :] = lse_c
                    probs = torch.exp(s4 - lse_c.unsqueeze(-1)).to(q.dtype).view(bk, n_rows, q1)
                del scores
                torch.bmm(probs, v_s, out=out_bk[:, q0:q1].view(bk, n_rows, head_dim))
                del probs

            out = (
                out_bk.view(batch, h_kv, seq, group, head_dim)
                .permute(0, 2, 1, 3, 4)
                .reshape(batch, seq, h_q, head_dim)
            )
            lse_bhs = lse_bkg.view(batch, h_kv, seq, group).permute(0, 1, 3, 2).reshape(batch, h_q, seq).contiguous()

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(q, k, v, out, lse_bhs)
            ctx.meta = (batch, seq, h_q, h_kv, group, head_dim, bq, float(scale), backend_tag == "flash_triton")
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse_bhs = ctx.saved_tensors
        batch, seq, h_q, h_kv, group, head_dim, bq, scale, use_flash_bwd = ctx.meta
        bk = batch * h_kv
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        if use_flash_bwd:
            dq, dk, dv = _global_attn_flash_triton_bwd(
                grad_out,
                q,
                k,
                v,
                out,
                lse_bhs,
                scale=scale,
                needs_q=needs_q,
                needs_k=needs_k,
                needs_v=needs_v,
            )
            return dq, dk, dv, None, None
        use_triton = _use_triton(q)

        delta, do_bk, q_bk = _compute_global_bwd_delta_and_pack(
            grad_out, out, q, h_kv=h_kv, group=group
        )  # [BK, S, G] fp32, [BK, S, G, D]
        lse_bkg = (
            lse_bhs.view(batch, h_kv, group, seq).permute(0, 1, 3, 2).contiguous().view(bk, seq, group)
        )  # [BK, S, G] fp32

        k_bk = k.permute(0, 2, 1, 3).reshape(bk, seq, head_dim).contiguous()
        v_bk = v.permute(0, 2, 1, 3).reshape(bk, seq, head_dim).contiguous()

        dq_bk = torch.empty_like(q_bk) if needs_q else None
        cuda_half = gemm_dtype(q_bk) != torch.float32
        single_chunk_half = bq >= seq and cuda_half
        dk_f32 = (
            torch.empty((bk, seq, head_dim), device=q_bk.device, dtype=k_bk.dtype)
            if (needs_k and single_chunk_half)
            else (torch.zeros((bk, seq, head_dim), device=q_bk.device, dtype=torch.float32) if needs_k else None)
        )
        dv_f32 = (
            torch.empty((bk, seq, head_dim), device=q_bk.device, dtype=v_bk.dtype)
            if (needs_v and single_chunk_half)
            else (torch.zeros((bk, seq, head_dim), device=q_bk.device, dtype=torch.float32) if needs_v else None)
        )
        qk_scale = scale * _LOG2_E
        stride_ln = seq * group
        wide = wide_dtype(q_bk.dtype)
        use_bmm_add = gemma4_global_bwd_acc_mode() == "bmm_add"
        acc_buf = (
            torch.empty((bk, seq, head_dim), device=q_bk.device, dtype=wide)
            if (use_bmm_add and not single_chunk_half and (dk_f32 is not None or dv_f32 is not None))
            else None
        )

        # Pre-allocate flat reusable scratch buffers sized to the largest chunk so the loop triggers zero
        # caching-allocator churn (same peak VRAM as the final q1 == seq chunk).
        max_chunk_elems = bk * min(bq, seq) * group * seq
        scores_buf = torch.empty((max_chunk_elems,), device=q_bk.device, dtype=wide) if cuda_half else None
        dp_buf = torch.empty((max_chunk_elems,), device=q_bk.device, dtype=wide) if cuda_half else None
        p_buf = torch.empty((max_chunk_elems,), device=q_bk.device, dtype=q_bk.dtype) if use_triton else None
        ds_buf = torch.empty((max_chunk_elems,), device=q_bk.device, dtype=q_bk.dtype) if use_triton else None

        for q0 in range(0, seq, bq):
            q1 = min(q0 + bq, seq)
            ql = q1 - q0
            n_rows = ql * group
            chunk_elems = bk * n_rows * q1
            q_c = q_bk[:, q0:q1].view(bk, n_rows, head_dim)
            do_c = do_bk[:, q0:q1].view(bk, n_rows, head_dim)
            k_s = k_bk[:, :q1, :]
            v_s = v_bk[:, :q1, :]

            if scores_buf is not None and dp_buf is not None:
                scores = scores_buf[:chunk_elems].view(bk, n_rows, q1)
                dp = dp_buf[:chunk_elems].view(bk, n_rows, q1)
                torch.bmm(q_c, k_s.transpose(1, 2), out_dtype=wide, out=scores)
                torch.bmm(do_c, v_s.transpose(1, 2), out_dtype=wide, out=dp)
            else:
                scores = bmm_fp32(q_c, k_s.transpose(1, 2))  # [BK, ql*G, q1] fp32
                dp = bmm_fp32(do_c, v_s.transpose(1, 2))  # [BK, ql*G, q1] fp32

            if use_triton and p_buf is not None and ds_buf is not None:
                p_bf16 = p_buf[:chunk_elems].view(bk, n_rows, q1)
                ds_bf16 = ds_buf[:chunk_elems].view(bk, n_rows, q1)
                _global_attn_bwd_p_ds_kernel[
                    (triton.cdiv(n_rows, _GLOBAL_BWD_ROWS), triton.cdiv(q1, _GLOBAL_BWD_BLOCK_K), bk)
                ](
                    scores,
                    dp,
                    lse_bkg,
                    delta,
                    p_bf16,
                    ds_bf16,
                    scores.stride(0),
                    scores.stride(1),
                    stride_ln,
                    n_rows,
                    q1,
                    q0 * group,
                    qk_scale,
                    scale,
                    G=group,
                    ROWS=_GLOBAL_BWD_ROWS,
                    COLS=_GLOBAL_BWD_BLOCK_K,
                    num_warps=8,
                )
            else:
                s4 = scores.view(bk, ql, group, q1)
                dp4 = dp.view(bk, ql, group, q1)
                q_pos = torch.arange(q0, q1, device=q_bk.device)[:, None]
                k_pos = torch.arange(q1, device=q_bk.device)[None, :]
                valid = (k_pos <= q_pos)[None, :, None, :]
                p4 = torch.where(valid, torch.exp(s4 * scale - lse_bkg[:, q0:q1, :].unsqueeze(-1)), 0.0)
                ds4 = p4 * (dp4 - delta[:, q0:q1, :].unsqueeze(-1)) * scale
                p_bf16 = p4.to(q_bk.dtype).view(bk, n_rows, q1)
                ds_bf16 = ds4.to(q_bk.dtype).view(bk, n_rows, q1)

            if dv_f32 is not None:
                if single_chunk_half:
                    torch.bmm(p_bf16.transpose(1, 2), do_c, out=dv_f32)
                elif acc_buf is not None:
                    dv_chunk = acc_buf[:, :q1, :]
                    if cuda_half:
                        torch.bmm(p_bf16.transpose(1, 2), do_c, out_dtype=wide, out=dv_chunk)
                    else:
                        dv_chunk.copy_(bmm_fp32(p_bf16.transpose(1, 2), do_c))
                    dv_f32[:, :q1, :].add_(dv_chunk)
                elif q0 == 0 and cuda_half:
                    torch.bmm(p_bf16.transpose(1, 2), do_c, out_dtype=wide, out=dv_f32[:, :q1, :])
                else:
                    bmm_fp32(p_bf16.transpose(1, 2), do_c, out=dv_f32[:, :q1, :])
            if dq_bk is not None:
                torch.bmm(ds_bf16, k_s, out=dq_bk[:, q0:q1].view(bk, n_rows, head_dim))
            if dk_f32 is not None:
                if single_chunk_half:
                    torch.bmm(ds_bf16.transpose(1, 2), q_c, out=dk_f32)
                elif acc_buf is not None:
                    dk_chunk = acc_buf[:, :q1, :]
                    if cuda_half:
                        torch.bmm(ds_bf16.transpose(1, 2), q_c, out_dtype=wide, out=dk_chunk)
                    else:
                        dk_chunk.copy_(bmm_fp32(ds_bf16.transpose(1, 2), q_c))
                    dk_f32[:, :q1, :].add_(dk_chunk)
                elif q0 == 0 and cuda_half:
                    torch.bmm(ds_bf16.transpose(1, 2), q_c, out_dtype=wide, out=dk_f32[:, :q1, :])
                else:
                    bmm_fp32(ds_bf16.transpose(1, 2), q_c, out=dk_f32[:, :q1, :])

        del scores_buf, dp_buf, p_buf, ds_buf, acc_buf

        dq = (
            _unpack_global_bwd_dq(dq_bk, batch=batch, seq=seq, h_q=h_q, h_kv=h_kv, group=group, head_dim=head_dim)
            if dq_bk is not None
            else None
        )
        dk = (
            (dk_f32 if dk_f32.dtype == k_bk.dtype else dk_f32.to(k_bk.dtype))
            .view(batch, h_kv, seq, head_dim)
            .permute(0, 2, 1, 3)
            if dk_f32 is not None
            else None
        )
        dv = (
            (dv_f32 if dv_f32.dtype == v_bk.dtype else dv_f32.to(v_bk.dtype))
            .view(batch, h_kv, seq, head_dim)
            .permute(0, 2, 1, 3)
            if dv_f32 is not None
            else None
        )
        return dq, dk, dv, None, None


def gemma4_global_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    force: bool = False,
) -> torch.Tensor | None:
    """Pure-causal ``cudnn_causal_forward`` + fast backward for Gemma 4 ``D=512`` global layers.

    With ``HALO_GEMMA4_GLOBAL_BACKEND=block_mm`` (default), runs single-pass query-blocked Tensor-Core backward;
    ``flash_triton`` opts into zero-score-HBM Blackwell ``tcgen05`` Triton Flash-Backward; ``stock`` disables.
    Activates across all sequence lengths exceeding ``sdpa_flex_sliding``'s 2 GiB matmul budget.
    """
    backend = gemma4_global_backend()
    if backend == "stock":
        return None
    batch, seq, h_q, _ = q.shape
    h_kv = k.shape[2]
    if h_q % h_kv != 0 or seq == 0:
        return None
    if not force and not _global_attn_exceeds_matmul_budget(batch, h_q, seq):
        return None
    return _CausalBlockGlobalAttn.apply(q, k, v, float(scale), backend == "flash_triton")


def _gemma4_flce_chunk_mem_const(n_tokens: int, hidden_size: int, vocab_size: int, target_chunk: int) -> int:
    """Compute Liger's ``chunk_mem_const`` so ``fused_linear_cross_entropy`` targets ``min(n_tokens, target_chunk)``."""
    if n_tokens <= 0 or hidden_size <= 0 or vocab_size <= 0:
        return 1
    target = max(1, min(n_tokens, target_chunk))
    desired_chunks = (n_tokens + target - 1) // target
    return max(1, (vocab_size + hidden_size * desired_chunks - 1) // (hidden_size * desired_chunks))


def _log_fused_head_active_once(
    n_total: int,
    n_valid: int,
    vocab: int,
    chunk_mem_const: int,
    softcap: float | None,
    dtype: torch.dtype,
    *,
    mode: str = "liger_flce",
) -> None:
    """Emit a single per-rank INFO line the first time the Gemma 4 fused LM-head CE fast path executes."""
    global _fused_head_active_logged
    if not _fused_head_active_logged:
        _fused_head_active_logged = True
        logger.info(
            f"[gemma4] fused LM-head CE active: mode={mode} valid={n_valid}/{n_total} vocab={vocab} "
            f"softcap={softcap} chunk_mem_const={chunk_mem_const} target_chunk={gemma4_flce_chunk_tokens()} "
            f"dtype={dtype}"
        )


class _FusedGemma4LMHeadCE(torch.autograd.Function):
    """Direct zero-sync / zero-waste LM-head + softcap + CE invoking Liger's Triton CE kernel per chunk.

    Eliminates Liger FLCE's two per-step CUDA stream syncs (``target_mask.sum().item()`` and
    ``torch.equal(grad_output, 1.0)``), skips 11.8 GiB of fp32 ``grad_weight`` zero-fill/read/cast traffic when
    ``num_chunks == 1``, uses ``beta=0`` on chunk 0 when ``num_chunks > 1``, and scales gradients in backward with
    PyTorch's 128-bit vectorized ``mul_`` instead of Liger's 32-warp scalar ``element_mul_kernel``.
    """

    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int,
        softcap: float | None,
        return_token_accuracy: bool,
        target_chunk: int,
        compute_grad: bool,
        ce_kernel: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n_rows = h_in.shape[0]
        vocab_size = weight.shape[0]
        device = h_in.device
        # Inside Function.forward PyTorch disables autograd recording, so compute_grad is captured by the caller.
        need_input_grad = bool(compute_grad) and h_in.requires_grad
        need_weight_grad = bool(compute_grad) and weight.requires_grad
        has_gradients = need_input_grad or need_weight_grad

        chunk_size = min(n_rows, max(1, int(target_chunk)))
        num_chunks = (n_rows + chunk_size - 1) // chunk_size

        # liger_cross_entropy_kernel returns early on ignored rows without writing loss_ptr, so zero-init loss_1d.
        loss_1d = torch.zeros(n_rows, dtype=torch.float32, device=device)
        acc_1d = torch.zeros(n_rows, dtype=torch.float32, device=device) if return_token_accuracy else None
        grad_input = torch.empty_like(h_in) if need_input_grad else None

        grad_weight: torch.Tensor | None = None
        grad_weight_acc: torch.Tensor | None = None
        if need_weight_grad:
            if num_chunks == 1:
                # Single-chunk Tensor-Core GEMM accumulates K internally in fp32 and rounds once to weight.dtype.
                grad_weight = torch.empty_like(weight)
            else:
                grad_weight_acc = torch.empty_like(weight, dtype=torch.float32)

        use_fp32_out_dtype = (
            h_in.is_cuda
            and h_in.dtype in (torch.float16, torch.bfloat16)
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
        if ce_kernel is None:
            from liger_kernel.ops.cross_entropy import (  # noqa: PLC0415
                MAX_FUSED_SIZE,
                liger_cross_entropy_kernel,
            )

            ce_kernel_fn = liger_cross_entropy_kernel
            max_fused_size = int(MAX_FUSED_SIZE)
        else:
            ce_kernel_fn = ce_kernel
            max_fused_size = 32768

        block_size = min(max_fused_size, _next_pow2(vocab_size))
        ce_warps = 16 if getattr(torch.version, "hip", None) is not None else 32
        logits_storage = torch.empty((chunk_size, vocab_size), dtype=h_in.dtype, device=device)

        with torch.no_grad():
            for chunk_id in range(num_chunks):
                start = chunk_id * chunk_size
                end = min(start + chunk_size, n_rows)
                h_chunk = h_in[start:end]
                t_chunk = target[start:end]
                logits_chunk = logits_storage[: end - start]
                torch.mm(h_chunk, weight.t(), out=logits_chunk)

                loss_slice = loss_1d[start:end]
                acc_slice = acc_1d[start:end] if acc_1d is not None else None
                ce_kernel_fn[(end - start,)](
                    X_ptr=logits_chunk,
                    X_stride=logits_chunk.stride(-2),
                    Y_ptr=t_chunk,
                    Y_stride=t_chunk.stride(-1),
                    weight_ptr=None,
                    loss_ptr=loss_slice,
                    z_loss_ptr=None,
                    loss_stride=loss_slice.stride(-1),
                    token_accuracy_ptr=acc_slice,
                    token_accuracy_stride=acc_slice.stride(-1) if acc_slice is not None else 0,
                    predicted_tokens_ptr=None,
                    predicted_tokens_stride=0,
                    n_cols=vocab_size,
                    n_non_ignore=1,
                    sum_non_ignore_weight=1,
                    weight_sum=0.0,
                    ignore_index=ignore_index,
                    lse_square_scale=0.0,
                    label_smoothing=0.0,
                    reduction="sum",
                    softcap=softcap,
                    RETURN_Z_LOSS=False,
                    RETURN_TOKEN_ACCURACY=return_token_accuracy,
                    RETURN_PREDICTED_TOKENS=False,
                    HAS_WEIGHT=False,
                    HAS_SOFTCAPPING=softcap is not None,
                    HAS_GRADIENTS=has_gradients,
                    BLOCK_SIZE=block_size,
                    num_warps=ce_warps,
                )

                if grad_input is not None:
                    torch.mm(logits_chunk, weight, out=grad_input[start:end])
                if grad_weight is not None:
                    torch.mm(logits_chunk.t(), h_chunk, out=grad_weight)
                elif grad_weight_acc is not None:
                    grad_logits_t = logits_chunk.t()
                    if chunk_id == 0:
                        if use_fp32_out_dtype:
                            torch.mm(grad_logits_t, h_chunk, out_dtype=torch.float32, out=grad_weight_acc)
                        else:
                            grad_weight_acc.copy_(torch.mm(grad_logits_t, h_chunk).float())
                    elif use_fp32_out_dtype:
                        torch.addmm(
                            grad_weight_acc, grad_logits_t, h_chunk, out_dtype=torch.float32, out=grad_weight_acc
                        )
                    else:
                        grad_weight_acc.add_(torch.mm(grad_logits_t, h_chunk).float())

            del logits_storage
            if grad_weight_acc is not None:
                grad_weight = grad_weight_acc.to(weight.dtype)
                del grad_weight_acc

            loss_sum = loss_1d.sum()
            acc_sum = acc_1d.sum() if acc_1d is not None else None

        if acc_sum is not None:
            ctx.mark_non_differentiable(acc_sum)
        ctx.save_for_backward(grad_input, grad_weight)
        return loss_sum, acc_sum

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_input, grad_weight = ctx.saved_tensors
        if grad_input is not None:
            grad_input = grad_input.mul_(grad_output) if ctx.needs_input_grad[0] else None
        if grad_weight is not None:
            grad_weight = grad_weight.mul_(grad_output) if ctx.needs_input_grad[1] else None
        return grad_input, grad_weight, None, None, None, None, None, None, None


def _fast_gemma4_lm_head_ce(
    h_flat: torch.Tensor,
    lm_head_weight: torch.Tensor,
    shift_flat: torch.Tensor,
    *,
    softcap: float | None,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | None,
    return_token_accuracy: bool,
    ce_kernel: Any = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Zero-sync (``<=2048`` tokens or graph capture) / zero-waste chunked LM-head CE via Liger's CE kernel."""
    n_total = shift_flat.numel()
    if n_total == 0:
        loss = (h_flat[:1, :1].float().sum() * 0.0) + (lm_head_weight[:1, :1].float().sum() * 0.0)
        acc = torch.zeros((), device=h_flat.device, dtype=torch.float32) if return_token_accuracy else None
        return loss, acc

    compute_grad = torch.is_grad_enabled()
    target_chunk = gemma4_flce_chunk_tokens()
    capturing = h_flat.is_cuda and torch.cuda.is_current_stream_capturing()
    if capturing or n_total <= _GEMMA4_FLCE_UNCOMPACTED_MAX_TOKENS:
        h_in = h_flat.contiguous()
        t_in = shift_flat.contiguous()
        _log_fused_head_active_once(
            n_total,
            n_total,
            lm_head_weight.shape[0],
            0,
            softcap,
            lm_head_weight.dtype,
            mode="fast_zero_sync",
        )
        loss_sum, acc_sum = _FusedGemma4LMHeadCE.apply(
            h_in,
            lm_head_weight,
            t_in,
            int(ignore_index),
            softcap,
            bool(return_token_accuracy),
            target_chunk,
            compute_grad,
            ce_kernel,
        )
        valid_count = (
            (t_in != ignore_index).sum(dtype=torch.float32).clamp(min=1.0)
            if (num_items_in_batch is None or return_token_accuracy)
            else None
        )
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(loss_sum.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
            )
        else:
            assert valid_count is not None
            denom = valid_count
        loss = loss_sum / denom
        token_accuracy = (
            (acc_sum / valid_count)
            if (return_token_accuracy and acc_sum is not None and valid_count is not None)
            else None
        )
        return loss, token_accuracy

    valid_idx = torch.nonzero(shift_flat != ignore_index, as_tuple=False).squeeze(-1)
    n_valid = valid_idx.numel()
    if n_valid == 0:
        loss = (h_flat[:1, :1].float().sum() * 0.0) + (lm_head_weight[:1, :1].float().sum() * 0.0)
        acc = torch.zeros((), device=h_flat.device, dtype=torch.float32) if return_token_accuracy else None
        return loss, acc

    if n_valid == n_total:
        h_in = h_flat.contiguous()
        t_in = shift_flat.contiguous()
    else:
        h_in = h_flat.index_select(0, valid_idx)
        t_in = shift_flat.index_select(0, valid_idx)

    _log_fused_head_active_once(
        n_total,
        n_valid,
        lm_head_weight.shape[0],
        0,
        softcap,
        lm_head_weight.dtype,
        mode="fast_compacted",
    )
    loss_sum, acc_sum = _FusedGemma4LMHeadCE.apply(
        h_in,
        lm_head_weight,
        t_in,
        int(ignore_index),
        softcap,
        bool(return_token_accuracy),
        target_chunk,
        compute_grad,
        ce_kernel,
    )
    if num_items_in_batch is not None:
        denom = num_items_in_batch.to(loss_sum.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
    else:
        denom = float(n_valid)
    loss = loss_sum / denom
    token_accuracy = (acc_sum / float(n_valid)) if (return_token_accuracy and acc_sum is not None) else None
    return loss, token_accuracy


_CAPTURE_CE_CHUNK_TOKENS = 1024


class _CaptureSafeChunkedLMHeadCE(torch.autograd.Function):
    """CUDA-graph-capturable chunked LM-head + softcap + CE (zero host syncs, <=3.2 GiB transient logits up to 4096 tok).

    Forward and backward process fixed ``chunk_size`` (default 1024) token slices so ``2048x1`` and ``4096x1``
    never materialize ``[4096, 262144]`` fp32 logits (~12.9 GiB), while matching upstream ``F.linear -> tanh softcap
    -> F.cross_entropy`` with exact fp32 weight-gradient accumulation.
    """

    @staticmethod
    def forward(
        ctx,
        h_flat: torch.Tensor,
        lm_head_weight: torch.Tensor,
        shift_flat: torch.Tensor,
        softcap: float | None,
        ignore_index: int,
        denom_override: torch.Tensor | None,
        return_token_accuracy: bool,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n_tokens = h_flat.shape[0]
        device = h_flat.device
        loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        correct_sum = torch.zeros((), dtype=torch.float32, device=device) if return_token_accuracy else None
        valid_count = (shift_flat != ignore_index).sum(dtype=torch.float32)
        if denom_override is not None:
            effective_denom = denom_override.to(device=device, dtype=torch.float32).reshape(())
        else:
            effective_denom = valid_count.clamp(min=1.0)

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = h_flat[start:end]
                t_c = shift_flat[start:end]
                logits = F.linear(h_c, lm_head_weight)
                if softcap is not None:
                    logits = torch.tanh(logits / softcap) * softcap
                loss_sum = loss_sum + F.cross_entropy(logits.float(), t_c, ignore_index=ignore_index, reduction="sum")
                if correct_sum is not None:
                    valid_c = t_c != ignore_index
                    correct_sum = correct_sum + ((logits.argmax(dim=-1) == t_c) & valid_c).sum(dtype=torch.float32)

        loss = loss_sum / effective_denom
        token_accuracy = correct_sum / valid_count.clamp(min=1.0) if correct_sum is not None else None
        ctx.save_for_backward(h_flat, lm_head_weight, shift_flat, effective_denom)
        ctx.softcap = softcap
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, grad_acc: torch.Tensor | None):
        h_flat, lm_head_weight, shift_flat, effective_denom = ctx.saved_tensors
        softcap = ctx.softcap
        ignore_index = ctx.ignore_index
        chunk_size = ctx.chunk_size
        n_tokens = h_flat.shape[0]
        w_dtype = lm_head_weight.dtype

        d_h = torch.empty_like(h_flat) if ctx.needs_input_grad[0] else None
        d_w = torch.zeros_like(lm_head_weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        inv_denom = grad_loss.to(torch.float32) / effective_denom

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_c = h_flat[start:end]
            t_c = shift_flat[start:end]
            logits_raw = F.linear(h_c, lm_head_weight)
            if softcap is not None:
                tanh_val = torch.tanh(logits_raw / softcap)
                logits_f32 = (tanh_val * softcap).float()
            else:
                tanh_val = None
                logits_f32 = logits_raw.float()
            probs = torch.softmax(logits_f32, dim=-1)
            valid_mask = t_c != ignore_index
            safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
            probs.scatter_add_(
                -1,
                safe_t.unsqueeze(-1),
                torch.where(valid_mask, -1.0, 0.0).to(torch.float32).unsqueeze(-1),
            )
            scale = (valid_mask.to(torch.float32) * inv_denom).unsqueeze(-1)
            d_logits = probs * scale
            if tanh_val is not None:
                d_logits = d_logits * (1.0 - tanh_val.float().square())
            d_logits_cast = d_logits.to(w_dtype)
            if d_h is not None:
                d_h[start:end] = torch.matmul(d_logits_cast, lm_head_weight)
            if d_w is not None:
                d_w.add_(torch.matmul(d_logits_cast.t(), h_c).float())

        d_w_out = d_w.to(w_dtype) if d_w is not None else None
        return d_h, d_w_out, None, None, None, None, None, None


def capture_safe_chunked_lm_head_ce(
    h_flat: torch.Tensor,
    lm_head_weight: torch.Tensor,
    shift_flat: torch.Tensor,
    *,
    softcap: float | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    return_token_accuracy: bool = False,
    chunk_size: int = _CAPTURE_CE_CHUNK_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked, zero-host-sync LM-head + softcap + CE for CUDA-graph capture (up to 4096 tokens/rank)."""
    denom_override = None
    if num_items_in_batch is not None:
        denom_override = (
            num_items_in_batch
            if torch.is_tensor(num_items_in_batch)
            else torch.tensor(float(num_items_in_batch), dtype=torch.float32, device=h_flat.device)
        )
    return _CaptureSafeChunkedLMHeadCE.apply(
        h_flat.contiguous(),
        lm_head_weight,
        shift_flat.contiguous(),
        softcap,
        int(ignore_index),
        denom_override,
        bool(return_token_accuracy),
        int(chunk_size),
    )


def fused_gemma4_lm_head_ce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    return_token_accuracy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused LM-head + softcap + CE with supervised-token compaction and tuned Liger ``chunk_mem_const``.

    On CUDA with ``HALO_GEMMA4_FAST_FLCE=1`` (default), invokes Liger's Triton CE kernel directly via
    ``_FusedGemma4LMHeadCE`` (zero stream syncs at ``<=2048`` tokens, single-chunk bf16 ``grad_weight``,
    ``beta=0`` chunk-0 fp32 accumulation, and vectorized ``mul_`` backward). Compacts out ``ignore_index``
    positions on larger batches so ``train_on_completions_only`` skips ~50% of ``[BT, H] @ [H, V]`` GEMM FLOPs.
    """
    hidden_size = lm_head_weight.shape[-1]
    vocab_size = lm_head_weight.shape[0]
    if shift_labels is None:
        assert labels is not None
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    shift_flat = shift_labels.reshape(-1).to(hidden_states.device)
    h_flat = hidden_states.reshape(-1, hidden_size)
    if h_flat.dtype != lm_head_weight.dtype:
        h_flat = h_flat.to(lm_head_weight.dtype)

    # Under CUDA-graph capture (the full-step graph, off by default) the capture-safe chunked CE; otherwise the
    # zero-sync fast path (HALO_GEMMA4_FAST_FLCE), then Liger.
    if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
        return capture_safe_chunked_lm_head_ce(
            h_flat,
            lm_head_weight,
            shift_flat,
            softcap=softcap,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
        )
    if hidden_states.is_cuda and gemma4_fast_flce_enabled():
        return _fast_gemma4_lm_head_ce(
            h_flat,
            lm_head_weight,
            shift_flat,
            softcap=softcap,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
        )

    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy  # noqa: PLC0415
    from liger_kernel.transformers.model.loss_utils import unpack_cross_entropy_result  # noqa: PLC0415

    valid_idx = torch.nonzero(shift_flat != ignore_index, as_tuple=False).squeeze(-1)
    n_total = shift_flat.numel()
    n_valid = valid_idx.numel()
    if n_valid == 0:
        # Keep autograd / FSDP2 parameter dependency live on both hidden_states and lm_head_weight.
        loss = (h_flat[:1, :1].float().sum() * 0.0) + (lm_head_weight[:1, :1].float().sum() * 0.0)
        acc = torch.zeros((), device=hidden_states.device, dtype=torch.float32) if return_token_accuracy else None
        return loss, acc

    if n_valid == n_total:
        h_valid = h_flat.contiguous()
        t_valid = shift_flat.contiguous()
    else:
        h_valid = h_flat.index_select(0, valid_idx)
        t_valid = shift_flat.index_select(0, valid_idx)

    chunk_mem_const = _gemma4_flce_chunk_mem_const(n_valid, hidden_size, vocab_size, gemma4_flce_chunk_tokens())
    _log_fused_head_active_once(n_total, n_valid, vocab_size, chunk_mem_const, softcap, lm_head_weight.dtype)
    reduction = "sum" if num_items_in_batch is not None else "mean"
    result = liger_fused_linear_cross_entropy(
        h_valid,
        lm_head_weight,
        t_valid,
        ignore_index=ignore_index,
        reduction=reduction,
        softcap=softcap,
        accum_dtype=torch.float32,
        return_token_accuracy=bool(return_token_accuracy),
        chunk_mem_const=chunk_mem_const,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    if num_items_in_batch is not None:
        denom = num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        loss = loss / denom
    return loss, token_accuracy


def fused_qkv_rms_norm(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    h_q: int,
    h_kv: int,
    head_dim: int,
    eps: float,
    *,
    k_eq_v: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused strided Q/K/V RMSNorm off a packed QKV projection (Triton on CUDA, exact PyTorch on CPU)."""
    if qkv.is_cuda and triton is not None and head_dim <= _MAX_FUSED_HEAD_DIM and qkv.numel() > 0:
        return _FusedQKVRMSNorm.apply(qkv, q_w, k_w, h_q, h_kv, head_dim, float(eps), bool(k_eq_v))
    return _qkv_rms_norm_eager(qkv, q_w, k_w, h_q, h_kv, head_dim, float(eps), bool(k_eq_v))
