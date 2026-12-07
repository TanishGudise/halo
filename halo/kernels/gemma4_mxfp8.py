"""Blackwell native MXFP8 (1x32 e4m3 + SWIZZLE_32_4_4 e8m0) dense linear and DeepGEMM MoE helpers for Gemma 4.

Provides fused single-pass Triton MXFP8 quantize + SWIZZLE_32_4_4 pack (normal and transposed) for PyTorch 2.11
``F.scaled_mm(BlockWise1x32, SWIZZLE_32_4_4)`` with zero ``torchao`` dependency, plus opt-in Gemma 4 MoE FP8 dispatch."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_int, env_str
from halo.kernels.lowp.deepgemm import deepgemm_available, deepgemm_grouped_gemm
from halo.kernels.lowp.spec import LowpSpec

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

logger = logging.getLogger(__name__)

GEMMA4_FP8_DENSE_ENV = "HALO_GEMMA4_FP8_DENSE"
GEMMA4_FP8_DENSE_MIN_TOKENS_ENV = "HALO_GEMMA4_FP8_DENSE_MIN_TOKENS"
GEMMA4_FP8_MOE_ENV = "HALO_GEMMA4_FP8_MOE"
GEMMA4_FP8_MOE_MIN_TOKENS_ENV = "HALO_GEMMA4_FP8_MOE_MIN_TOKENS"

_MXFP8_BLOCK = 32
_MXFP8_E4M3_MAX = 448.0
_MXFP8_AMAX_FLOOR = 1e-12
_DEEPGEMM_K_ALIGN = 128
_DEFAULT_DENSE_MIN_TOKENS = 1024
_DEFAULT_MOE_MIN_TOKENS = 8192

_fp8_dense_logged = False
_fp8_moe_logged = False


def gemma4_fp8_dense_mode() -> str:
    """Resolved ``HALO_GEMMA4_FP8_DENSE`` mode: ``off`` (default), ``full``, ``fwd_dgrad``, or ``mlp_only``."""
    raw = (env_str(GEMMA4_FP8_DENSE_ENV) or "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "full"):
        return "full"
    if raw in ("fwd_dgrad", "bf16_wgrad"):
        return "fwd_dgrad"
    if raw in ("mlp_only", "mlp"):
        return "mlp_only"
    raise ValueError(f"{GEMMA4_FP8_DENSE_ENV}={raw!r} must be off/0, full/1, fwd_dgrad, or mlp_only")


def gemma4_fp8_dense_min_tokens() -> int:
    """Minimum token rows for MXFP8 dense linears (default ``1024``)."""
    return max(1, env_int(GEMMA4_FP8_DENSE_MIN_TOKENS_ENV, _DEFAULT_DENSE_MIN_TOKENS))


def gemma4_fp8_moe_mode() -> str:
    """Resolved ``HALO_GEMMA4_FP8_MOE`` mode: ``off`` (default), ``fp8`` (fwd+bwd), or ``bf16_bwd``."""
    raw = (env_str(GEMMA4_FP8_MOE_ENV) or "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "fp8", "full"):
        return "fp8"
    if raw in ("bf16_bwd", "fwd_only"):
        return "bf16_bwd"
    raise ValueError(f"{GEMMA4_FP8_MOE_ENV}={raw!r} must be off/0, fp8/1, or bf16_bwd")


def gemma4_fp8_moe_min_tokens() -> int:
    """Minimum local routed rows (``T_sorted``) before Gemma 4 MoE switches to native DeepGEMM FP8 (default ``8192``)."""
    return max(1, env_int(GEMMA4_FP8_MOE_MIN_TOKENS_ENV, _DEFAULT_MOE_MIN_TOKENS))


def _round_up(n: int, multiple: int) -> int:
    return ((n + multiple - 1) // multiple) * multiple


def _use_triton(t: torch.Tensor) -> bool:
    return triton is not None and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _can_run_native_mxfp8(t: torch.Tensor) -> bool:
    """True on Blackwell (SM >= 10.0) CUDA tensors where ``F.scaled_mm(BlockWise1x32, SWIZZLE_32_4_4)`` runs."""
    if not t.is_cuda:
        return False
    major, _ = torch.cuda.get_device_capability(t.device)
    return major >= 10


def swizzle_32_4_4(scales_u8: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch ``SWIZZLE_32_4_4`` layout for ``[M, K_s]`` uint8 e8m0 scales -> ``[M_pad, K_s_pad]`` uint8."""
    m, ks = scales_u8.shape
    m_pad = _round_up(m, 128)
    ks_pad = _round_up(ks, 4)
    if m_pad != m or ks_pad != ks:
        # Biased exponent 127 = 2^0 = 1.0 (finite normal e8m0 for padded scale entries).
        padded = torch.full((m_pad, ks_pad), 127, dtype=torch.uint8, device=scales_u8.device)
        padded[:m, :ks] = scales_u8
    else:
        padded = scales_u8.contiguous()
    return padded.view(m_pad // 128, 4, 32, ks_pad // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(m_pad, ks_pad)


def unswizzle_32_4_4(swizzled_u8: torch.Tensor, m: int, ks: int) -> torch.Tensor:
    """Inverse of :func:`swizzle_32_4_4`, returning ``[m, ks]`` uint8 e8m0 scales."""
    m_pad = _round_up(m, 128)
    ks_pad = _round_up(ks, 4)
    return (
        swizzled_u8.view(m_pad // 128, ks_pad // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_pad, ks_pad)[:m, :ks]
    )


if triton is not None:

    @triton.jit
    def _mxfp8_ue8m0_exp_and_inv(amax, FLOOR: tl.constexpr, FMAX: tl.constexpr):
        """Exact IEEE ``ceil_to_pow2(max(amax, FLOOR) / FMAX)`` returning ``(biased_u8, inv_f32)``."""
        bits = tl.math.div_rn(tl.maximum(amax, FLOOR), FMAX).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        return exp.to(tl.uint8), inv

    @triton.jit(do_not_specialize=["m", "k", "m_pad", "n_bk", "stride_xm"])
    def _mxfp8_quant_swizzle_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        m,
        k,
        m_pad,
        n_bk,
        stride_xm,
        BLOCK_M: tl.constexpr,
        GROUPS_K: tl.constexpr,
        FLOOR: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        """Single-pass MXFP8 quantize + direct ``SWIZZLE_32_4_4`` e8m0 scale scatter over ``BLOCK_M x (32*GROUPS_K)``.

        Grid: ``(cdiv(m_pad, BLOCK_M), n_bk)`` where ``GROUPS_K = 4`` covers one ``128-element`` (4-scale) tile.
        Padded rows ``m..m_pad`` and padded scale columns write biased exponent ``127`` (``2^0 = 1.0``).
        """
        pid_m = tl.program_id(0)
        pid_bk = tl.program_id(1)
        r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        r64 = r.to(tl.int64)
        r_ok = r < m
        r_pad_ok = r < m_pad

        bm = r // 128
        r_in = r - bm * 128
        quad = r_in // 32
        lane = r_in - quad * 32
        s_base = (((bm.to(tl.int64) * n_bk + pid_bk) * 32 + lane) * 4 + quad) * 4

        ks_total = k // 32
        k_offs = tl.arange(0, 32)
        for g in tl.static_range(0, GROUPS_K):
            sc = pid_bk * GROUPS_K + g
            c = sc * 32 + k_offs
            mask = r_ok[:, None] & (c[None, :] < k)
            x = tl.load(x_ptr + r64[:, None] * stride_xm + c[None, :], mask=mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(x), axis=1)
            exp_u8, inv = _mxfp8_ue8m0_exp_and_inv(amax, FLOOR, FMAX)
            q = (x * inv[:, None]).to(tl.float8e4nv)
            tl.store(q_ptr + r64[:, None] * k + c[None, :], q, mask=mask)
            valid_sc = r_ok & (sc < ks_total)
            s_val = tl.where(valid_sc, exp_u8, tl.full((BLOCK_M,), 127, dtype=tl.uint8))
            tl.store(s_ptr + s_base + g, s_val, mask=r_pad_ok)

    @triton.jit(do_not_specialize=["m", "n", "n_pad", "n_bm", "stride_xm"])
    def _mxfp8_quant_transpose_swizzle_kernel(
        x_ptr,
        qt_ptr,
        st_ptr,
        m,
        n,
        n_pad,
        n_bm,
        stride_xm,
        BLOCK_N: tl.constexpr,
        GROUPS_M: tl.constexpr,
        FLOOR: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        """Fused transpose + MXFP8 quantize + ``SWIZZLE_32_4_4`` scatter: ``[M, N]`` -> ``[N, M]`` quantized along ``M``.

        Grid: ``(cdiv(n_pad, BLOCK_N), n_bm)`` where ``GROUPS_M = 4`` covers ``128`` rows of ``M`` (4 scale blocks).
        """
        pid_n = tl.program_id(0)
        pid_bm = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rn64 = rn.to(tl.int64)
        rn_ok = rn < n
        rn_pad_ok = rn < n_pad

        bn = rn // 128
        rn_in = rn - bn * 128
        quad = rn_in // 32
        lane = rn_in - quad * 32
        s_base = (((bn.to(tl.int64) * n_bm + pid_bm) * 32 + lane) * 4 + quad) * 4

        ms_total = m // 32
        m_offs = tl.arange(0, 32)
        for g in tl.static_range(0, GROUPS_M):
            sm = pid_bm * GROUPS_M + g
            rm = sm * 32 + m_offs
            rm64 = rm.to(tl.int64)
            # Load [32, BLOCK_N] coalesced along N, then transpose in registers to [BLOCK_N, 32].
            mask_in = (rm[:, None] < m) & rn_ok[None, :]
            tile = tl.load(x_ptr + rm64[:, None] * stride_xm + rn[None, :], mask=mask_in, other=0.0).to(tl.float32)
            xt = tl.trans(tile)  # [BLOCK_N, 32]
            amax = tl.max(tl.abs(xt), axis=1)
            exp_u8, inv = _mxfp8_ue8m0_exp_and_inv(amax, FLOOR, FMAX)
            qt = (xt * inv[:, None]).to(tl.float8e4nv)
            mask_out = rn_ok[:, None] & (rm[None, :] < m)
            tl.store(qt_ptr + rn64[:, None] * m + rm[None, :], qt, mask=mask_out)
            valid_sm = rn_ok & (sm < ms_total)
            s_val = tl.where(valid_sm, exp_u8, tl.full((BLOCK_N,), 127, dtype=tl.uint8))
            tl.store(st_ptr + s_base + g, s_val, mask=rn_pad_ok)


def _quantize_mxfp8_eager(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for MXFP8 quantize + ``SWIZZLE_32_4_4`` (CPU & fallback)."""
    m, k = x_2d.shape
    if k % _MXFP8_BLOCK != 0:
        raise ValueError(f"MXFP8 requires K divisible by {_MXFP8_BLOCK}, got K={k}")
    blocks = x_2d.float().reshape(m, k // _MXFP8_BLOCK, _MXFP8_BLOCK)
    amax = blocks.abs().amax(dim=-1).clamp_min(_MXFP8_AMAX_FLOOR)
    bits = (amax / _MXFP8_E4M3_MAX).view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp(1, 254)
    inv = ((254 - exp) << 23).view(torch.float32)
    q = (blocks * inv.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(m, k).contiguous()
    s_swizzled = swizzle_32_4_4(exp.to(torch.uint8))
    return q, s_swizzled.view(torch.float8_e8m0fnu)


def quantize_mxfp8_swizzled(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous 2D ``[M, K]`` tensor to ``(q_e4m3 [M, K], s_swizzled_e8m0 [M_pad, K_s_pad])``."""
    x_c = x_2d.contiguous()
    m, k = x_c.shape
    if k % _MXFP8_BLOCK != 0:
        raise ValueError(f"MXFP8 requires K divisible by {_MXFP8_BLOCK}, got K={k}")
    if _use_triton(x_c):
        m_pad = _round_up(m, 128)
        ks = k // _MXFP8_BLOCK
        ks_pad = _round_up(ks, 4)
        n_bk = ks_pad // 4
        q = torch.empty((m, k), device=x_c.device, dtype=torch.float8_e4m3fn)
        s_u8 = torch.empty((m_pad * ks_pad,), device=x_c.device, dtype=torch.uint8)
        block_m = 32
        _mxfp8_quant_swizzle_kernel[(triton.cdiv(m_pad, block_m), n_bk)](
            x_c,
            q,
            s_u8,
            m,
            k,
            m_pad,
            n_bk,
            x_c.stride(0),
            BLOCK_M=block_m,
            GROUPS_K=4,
            FLOOR=_MXFP8_AMAX_FLOOR,
            FMAX=_MXFP8_E4M3_MAX,
            num_warps=4,
        )
        return q, s_u8.view(m_pad, ks_pad).view(torch.float8_e8m0fnu)
    return _quantize_mxfp8_eager(x_c)


def quantize_mxfp8_transpose_swizzled(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused transpose + MXFP8 quantize: ``[M, N]`` -> ``(q_e4m3 [N, M], s_swizzled_e8m0 [N_pad, M_s_pad])``."""
    x_c = x_2d.contiguous()
    m, n = x_c.shape
    if m % _MXFP8_BLOCK != 0:
        raise ValueError(f"Transposed MXFP8 requires M divisible by {_MXFP8_BLOCK}, got M={m}")
    if _use_triton(x_c):
        n_pad = _round_up(n, 128)
        ms = m // _MXFP8_BLOCK
        ms_pad = _round_up(ms, 4)
        n_bm = ms_pad // 4
        qt = torch.empty((n, m), device=x_c.device, dtype=torch.float8_e4m3fn)
        st_u8 = torch.empty((n_pad * ms_pad,), device=x_c.device, dtype=torch.uint8)
        block_n = 32
        _mxfp8_quant_transpose_swizzle_kernel[(triton.cdiv(n_pad, block_n), n_bm)](
            x_c,
            qt,
            st_u8,
            m,
            n,
            n_pad,
            n_bm,
            x_c.stride(0),
            BLOCK_N=block_n,
            GROUPS_M=4,
            FLOOR=_MXFP8_AMAX_FLOOR,
            FMAX=_MXFP8_E4M3_MAX,
            num_warps=4,
        )
        return qt, st_u8.view(n_pad, ms_pad).view(torch.float8_e8m0fnu)
    return _quantize_mxfp8_eager(x_c.t().contiguous())


def _dequantize_mxfp8_swizzled(q: torch.Tensor, s_swizzled: torch.Tensor) -> torch.Tensor:
    """Exact fp32 dequantize of ``(q_e4m3 [M, K], s_swizzled_e8m0 [M_pad, K_s_pad])`` for CPU oracle & tests."""
    m, k = q.shape
    ks = k // _MXFP8_BLOCK
    exp_u8 = unswizzle_32_4_4(s_swizzled.view(torch.uint8), m, ks)
    scale_f32 = (exp_u8.to(torch.int32) << 23).view(torch.float32)
    return (q.float().reshape(m, ks, _MXFP8_BLOCK) * scale_f32.unsqueeze(-1)).reshape(m, k)


def _mxfp8_scaled_mm(
    qa: torch.Tensor,
    sa: torch.Tensor,
    qb_nk: torch.Tensor,
    sb: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute ``qa @ qb_nk.T`` via SM100+ ``F.scaled_mm(BlockWise1x32, SWIZZLE_32_4_4)`` or exact CPU oracle."""
    if _can_run_native_mxfp8(qa):
        return F.scaled_mm(
            qa,
            qb_nk.t(),
            scale_a=sa,
            scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=sb,
            scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            bias=bias,
            output_dtype=out_dtype,
        )
    out = _dequantize_mxfp8_swizzled(qa, sa) @ _dequantize_mxfp8_swizzled(qb_nk, sb).t()
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


class _MXFP8LinearFn(torch.autograd.Function):
    """Native Blackwell MXFP8 dense linear: MXFP8 fwd + MXFP8 dgrad + MXFP8 (or BF16) wgrad."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        wgrad_bf16: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        x_2d = x.reshape(-1, k).contiguous()
        w_c = weight.contiguous()
        qa, sa = quantize_mxfp8_swizzled(x_2d)
        qb, sb = quantize_mxfp8_swizzled(w_c)
        out_2d = _mxfp8_scaled_mm(qa, sa, qb, sb, bias=bias, out_dtype=x.dtype)
        ctx.save_for_backward(x_2d, w_c)
        ctx.has_bias = bias is not None
        ctx.wgrad_bf16 = bool(wgrad_bf16)
        ctx.orig_shape = orig_shape
        ctx.out_dtype = x.dtype
        return out_2d.reshape(*orig_shape, w_c.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_c = ctx.saved_tensors
        m, k = x_2d.shape
        n = w_c.shape[0]
        dy_2d = grad_out.reshape(m, n).contiguous()
        needs_x, needs_w, needs_b = ctx.needs_input_grad[:3]

        dx = dw = db = None
        if needs_x:
            if n % _MXFP8_BLOCK == 0:
                q_dy, s_dy = quantize_mxfp8_swizzled(dy_2d)
                q_wt, s_wt = quantize_mxfp8_transpose_swizzled(w_c)  # [K, N]
                dx_2d = _mxfp8_scaled_mm(q_dy, s_dy, q_wt, s_wt, out_dtype=x_2d.dtype)
            else:
                dx_2d = torch.matmul(dy_2d, w_c)
            dx = dx_2d.reshape(*ctx.orig_shape, k)
        if needs_w:
            if not ctx.wgrad_bf16 and m % _MXFP8_BLOCK == 0:
                q_dyt, s_dyt = quantize_mxfp8_transpose_swizzled(dy_2d)  # [N, M]
                q_xt, s_xt = quantize_mxfp8_transpose_swizzled(x_2d)  # [K, M]
                dw = _mxfp8_scaled_mm(q_dyt, s_dyt, q_xt, s_xt, out_dtype=w_c.dtype)
            else:
                dw = torch.matmul(dy_2d.t(), x_2d).to(w_c.dtype)
        if needs_b and ctx.has_bias:
            db = dy_2d.float().sum(dim=0).to(grad_out.dtype)
        return dx, dw, db, None


def _log_fp8_dense_once(mode: str, shape_x: tuple[int, ...], shape_w: tuple[int, ...], native: bool) -> None:
    global _fp8_dense_logged
    if not _fp8_dense_logged:
        _fp8_dense_logged = True
        logger.info(
            f"[gemma4] MXFP8 dense linear active: mode={mode} native={native} "
            f"x={shape_x} w={shape_w} min_tokens={gemma4_fp8_dense_min_tokens()}"
        )


def mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    wgrad_bf16: bool = False,
    force: bool = False,
) -> torch.Tensor:
    """MXFP8 ``F.linear`` replacement when shapes are 32-aligned and ``M >= min_tokens`` (else exact ``F.linear``)."""
    mode = "fwd_dgrad" if wgrad_bf16 else "full"
    n, k = weight.shape
    m = x.numel() // k if k > 0 else 0
    if not force:
        if m < gemma4_fp8_dense_min_tokens() or k % _MXFP8_BLOCK != 0 or n % _MXFP8_BLOCK != 0:
            return F.linear(x, weight, bias)
        if x.is_cuda and not _can_run_native_mxfp8(x):
            return F.linear(x, weight, bias)
    elif k % _MXFP8_BLOCK != 0 or n % _MXFP8_BLOCK != 0:
        return F.linear(x, weight, bias)
    _log_fp8_dense_once(mode, tuple(x.shape), tuple(weight.shape), _can_run_native_mxfp8(x))
    return _MXFP8LinearFn.apply(x, weight, bias, bool(wgrad_bf16))


def maybe_gemma4_mxfp8_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    *,
    is_attention: bool = False,
) -> torch.Tensor:
    """Call ``linear`` through MXFP8 when ``HALO_GEMMA4_FP8_DENSE`` is enabled and eligible, else ``linear(x)``."""
    mode = gemma4_fp8_dense_mode()
    if mode == "off" or (is_attention and mode == "mlp_only") or type(linear) is not nn.Linear:
        return linear(x)
    if getattr(linear, "_forward_pre_hooks", None) or getattr(linear, "_forward_hooks", None):
        return linear(x)
    if type(linear.weight) not in (nn.Parameter, torch.Tensor):
        return linear(x)
    return mxfp8_linear(x, linear.weight, linear.bias, wgrad_bf16=(mode == "fwd_dgrad"))


def _log_fp8_moe_once(mode: str, shape_x: tuple[int, ...], shape_w: tuple[int, ...]) -> None:
    global _fp8_moe_logged
    if not _fp8_moe_logged:
        _fp8_moe_logged = True
        logger.info(
            f"[gemma4] native DeepGEMM FP8 MoE active: mode={mode} x={shape_x} w={shape_w} "
            f"min_tokens={gemma4_fp8_moe_min_tokens()}"
        )


def gemma4_try_fp8_moe_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor | None,
    weight_cacheable: bool = True,
) -> torch.Tensor | None:
    """Opt-in native Blackwell DeepGEMM FP8 grouped GEMM for Gemma 4 experts (pads ``K=704 -> 768`` cleanly).

    Returns ``None`` when ``HALO_GEMMA4_FP8_MOE`` is off, ``deep_gemm`` is unavailable, or ``T < min_tokens``.
    """
    mode = gemma4_fp8_moe_mode()
    if mode == "off" or offs is None or not mat_a.is_cuda or not deepgemm_available():
        return None
    if mat_a.shape[0] < gemma4_fp8_moe_min_tokens():
        return None
    if not _can_run_native_mxfp8(mat_a):
        return None

    lowp = LowpSpec(
        precision="fp8",
        backend="native",
        backward_precision="fp8" if mode == "fp8" else "bf16",
        apply_dense_mlp=False,
        apply_moe_experts=True,
    )
    _log_fp8_moe_once(mode, tuple(mat_a.shape), tuple(mat_b.shape))
    k = mat_a.shape[1]
    k_pad = _round_up(k, _DEEPGEMM_K_ALIGN)
    if k_pad == k:
        return deepgemm_grouped_gemm(mat_a, mat_b, offs=offs, lowp=lowp, weight_cacheable=weight_cacheable)
    # Gemma 4 down_proj has K=704 (5.5 * 128); zero-pad contraction to 768 so DeepGEMM 128x128 blocks stay aligned.
    pad_k = k_pad - k
    a_pad = F.pad(mat_a, (0, pad_k))
    b_pad = F.pad(mat_b, (0, 0, 0, pad_k))
    return deepgemm_grouped_gemm(a_pad, b_pad, offs=offs, lowp=lowp, weight_cacheable=False)


def gemma4_mxfp8_kernels_for_ptx_audit() -> tuple[Any, ...]:
    """Return all Triton kernels in this module for offline SM100/SM103 PTX compilation audits."""
    if triton is None:
        return ()
    return (_mxfp8_quant_swizzle_kernel, _mxfp8_quant_transpose_swizzle_kernel)
