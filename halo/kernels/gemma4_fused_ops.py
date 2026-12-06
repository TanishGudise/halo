"""Fused Gemma 4 dense MLP, QKV/QK projection, strided QKV-RMSNorm, and EP side-stream overlap ops.

Designed for zero conflict with ``halo/model_loading/liger/*``, ``sdpa_flex_sliding.py``, and
``rotate_half_rotary.py``:

1. ``fused_gate_up_linear`` / ``fused_gemma4_mlp``: combines ``gate_proj`` + ``up_proj`` into one
   cuBLAS GEMM (zero extra weight VRAM saved for backward), feeds packed tanh-GeGLU in place, and
   eliminates the ``dx_gate + dx_up`` HBM add pass (276 MB/layer = 8.3 GB/step at 16k).
2. ``fused_qkv_linear`` + ``fused_qkv_rms_norm``: combines ``q_proj`` + ``k_proj`` (+ ``v_proj`` on
   sliding layers) into one GEMM and runs a single strided Triton RMSNorm pass for Q/K/V directly
   off the packed QKV buffer (with shared ``rstd`` when ``k_eq_v=True`` on global layers, and
   zero-copy strided ``dv`` reads in backward).
3. ``enter_mlp_overlap_stream`` / ``exit_mlp_overlap_stream``: autograd-safe stream handoff so
   Gemma 4's parallel dense MLP runs concurrently with ``EPGemma4MoELayer``'s DeepEP all-to-all
   dispatch/combine in both forward and backward without racing FSDP2's post-backward hooks.
"""

from __future__ import annotations

import inspect
import logging
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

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

_fa2_available: bool | None = None
_fa4_available: bool | None = None
_fa4_fallback_warned = False
_sliding_active_logged = False

_QKV_PERSISTENT_CTAS = 512
_QKV_BWD_MIN_ROWS_PER_CTA = 64
_QKV_FWD_ROWS = 4
_REDUCE_BLOCK_D = 256
_MAX_FUSED_HEAD_DIM = 1024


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
    gate_up = fused_gate_up_linear(x, mlp.gate_proj.weight, mlp.up_proj.weight)
    activated = _packed_gelu_tanh(gate_up)
    return F.linear(activated, mlp.down_proj.weight)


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
        D: tl.constexpr,
        K_EQ_V: tl.constexpr,
        NEEDS_QW: tl.constexpr,
        NEEDS_KW: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-pass persistent backward writing directly into packed ``dqkv`` with zero-copy strided
        reads of ``dq_out`` / ``dk_out`` / ``dv_out`` (handles transposed ``dv`` without copying)."""
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        col_mask = cols < D
        inv_d = 1.0 / D
        total_h = H_Q + H_KV if K_EQ_V else H_Q + 2 * H_KV
        total_rows = n_tok * total_h

        qw = tl.load(qw_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        kw = tl.load(kw_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        if NEEDS_QW:
            dqw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if NEEDS_KW:
            dkw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for idx in range(pid, total_rows, num_ctas):
            tok = idx // total_h
            h_global = idx - tok * total_h
            b = tok // seq_len
            s = tok - b * seq_len

            qkv_off = idx * D + cols
            x = tl.load(qkv_ptr + qkv_off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + idx).to(tl.float32)

            if h_global < H_Q:
                dy_off = b * dq_sb + s * dq_ss + h_global * dq_sh + cols
                dy = tl.load(dq_out_ptr + dy_off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if NEEDS_QW:
                    dqw_acc += dy * (x * rstd)
                g = dy * qw
            elif h_global < H_Q + H_KV:
                kh = h_global - H_Q
                dk_off = b * dk_sb + s * dk_ss + kh * dk_sh + cols
                dy_k = tl.load(dk_out_ptr + dk_off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if NEEDS_KW:
                    dkw_acc += dy_k * (x * rstd)
                g = dy_k * kw
                if K_EQ_V:
                    dv_off = b * dv_sb + s * dv_ss + kh * dv_sh + cols
                    dy_v = tl.load(dv_out_ptr + dv_off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    g = g + dy_v
            else:
                vh = h_global - (H_Q + H_KV)
                dv_off = b * dv_sb + s * dv_ss + vh * dv_sh + cols
                g = tl.load(dv_out_ptr + dv_off, mask=col_mask, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )

            c = tl.sum(g * x, axis=0) * inv_d
            dx = rstd * (g - x * (rstd * rstd * c))
            tl.store(dqkv_ptr + qkv_off, dx, mask=col_mask)

        if NEEDS_QW:
            tl.store(partial_dqw_ptr + pid * D + cols, dqw_acc, mask=col_mask)
        if NEEDS_KW:
            tl.store(partial_dkw_ptr + pid * D + cols, dkw_acc, mask=col_mask)

    @triton.jit
    def _reduce_qkv_dw_kernel(partial_ptr, out_ptr, num_ctas, D: tl.constexpr, BLOCK_D: tl.constexpr):
        cols = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
        col_mask = cols < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for cta in range(0, num_ctas):
            acc += tl.load(partial_ptr + cta * D + cols, mask=col_mask, other=0.0)
        tl.store(out_ptr + cols, acc, mask=col_mask)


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
        num_ctas = _qkv_persistent_ctas(total_rows)
        block_d = _next_pow2(head_dim)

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
            D=head_dim,
            K_EQ_V=k_eq_v,
            NEEDS_QW=needs_qw,
            NEEDS_KW=needs_kw,
            BLOCK_D=block_d,
            num_warps=_num_warps_for_head_dim(block_d),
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


def gemma4_sliding_backend() -> str:
    """Resolved ``HALO_GEMMA4_SLIDING_BACKEND`` (``fa4_fa2``, ``fa2``, or ``stock``); default ``fa4_fa2``."""
    raw = os.environ.get(GEMMA4_SLIDING_BACKEND_ENV, "").strip().lower()
    if not raw:
        return _GEMMA4_SLIDING_DEFAULT
    if raw not in GEMMA4_SLIDING_BACKENDS:
        raise ValueError(f"{GEMMA4_SLIDING_BACKEND_ENV}={raw!r} is not one of {GEMMA4_SLIDING_BACKENDS}")
    return raw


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


def _align_lse_for_fa2(lse: torch.Tensor, batch: int, seq: int, heads: int) -> torch.Tensor:
    """Ensure ``softmax_lse`` is contiguous fp32 ``[B, H, S]`` as required by ``flash_attn::_flash_attn_backward``."""
    lse_f = lse.float()
    if lse_f.ndim == 3 and lse_f.shape == (batch, seq, heads) and seq != heads:
        lse_f = lse_f.transpose(1, 2)
    return lse_f.contiguous()


def _fa4_sliding_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, window: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run FA4 CuTe SM100 forward on ``[B, S, H, D]`` and return ``(out, lse_bhs)``."""
    from flash_attn.cute import interface as cute_iface  # noqa: PLC0415

    fn = getattr(cute_iface, "_flash_attn_fwd", None) or cute_iface.flash_attn_func
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {"softmax_scale": float(scale), "causal": True, "window_size": (window - 1, 0)}
    if "return_lse" in sig.parameters:
        kwargs["return_lse"] = True
    elif "return_softmax_lse" in sig.parameters:
        kwargs["return_softmax_lse"] = True
    if "window_size" not in sig.parameters and "window_size_left" in sig.parameters:
        kwargs.pop("window_size")
        kwargs["window_size_left"] = window - 1
        kwargs["window_size_right"] = 0
    res = fn(q, k, v, **kwargs)
    if not isinstance(res, tuple) or len(res) < 2:
        raise RuntimeError("FA4 forward did not return (out, softmax_lse)")
    out, lse = res[0], res[1]
    return out, _align_lse_for_fa2(lse, q.shape[0], q.shape[1], q.shape[2])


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
        out, lse_bhs = _fa4_sliding_fwd(qc, kc, vc, window=window, scale=scale)
        ctx.save_for_backward(qc, kc, vc, out, lse_bhs)
        ctx.window = window
        ctx.scale = scale
        ctx.deterministic = deterministic
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        qc, kc, vc, out, lse_bhs = ctx.saved_tensors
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


def _log_sliding_active_once(backend: str, q: torch.Tensor, k: torch.Tensor, window: int) -> None:
    """Emit a single per-rank INFO line the first time the Gemma 4 sliding fast path executes."""
    global _sliding_active_logged
    if not _sliding_active_logged:
        _sliding_active_logged = True
        logger.info(
            f"[gemma4] sliding fast path active: backend={backend} "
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

    Returns ``None`` when ``HALO_GEMMA4_SLIDING_BACKEND=stock`` or when FlashAttention is unavailable.
    """
    global _fa4_fallback_warned
    backend = gemma4_sliding_backend()
    if backend == "stock":
        return None
    if backend == "fa4_fa2":
        if _has_fa4() and _has_fa2():
            _log_sliding_active_once("fa4_fa2", q, k, window)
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
