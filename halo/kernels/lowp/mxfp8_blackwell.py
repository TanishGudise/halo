"""Blackwell SM100/SM103 native MXFP8 (1x32 E4M3 + E8M0, SWIZZLE_32_4_4) linear and MoE grouped GEMM kernels,
with fused Triton quantize+swizzle passes and CPU-exact 1x32 simulation for $0 local parity validation."""

from __future__ import annotations

import functools
import importlib
import logging
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_grads
from halo.kernels.lowp.quantization import WeightVersionCache

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

logger = logging.getLogger(__name__)

GEMMA4_MXFP8_MOE_ENV = "HALO_GEMMA4_MXFP8_MOE"
GEMMA4_MXFP8_DENSE_ENV = "HALO_GEMMA4_MXFP8_DENSE"

MXFP8_BLOCK_SIZE = 32
MXFP8_E4M3_MAX = 448.0
MXFP8_E8M0_BIAS = 127
MXFP8_E8M0_NAN = 255
# SWIZZLE_32_4_4 packs 128 rows x 4 scale columns (= 128 elements along K) into each contiguous 512-byte tile.
MXFP8_SWIZZLE_ROW_TILE = 128
MXFP8_SWIZZLE_COL_TILE = 4
MXFP8_SWIZZLE_TILE_BYTES = MXFP8_SWIZZLE_ROW_TILE * MXFP8_SWIZZLE_COL_TILE
# Per-expert row alignment matches SWIZZLE_32_4_4's 128-row tile so every group starts cleanly on a tile boundary.
MXFP8_GROUP_M_ALIGN = 128
# PyTorch 2.11's F.scaled_grouped_mm CUTLASS launcher caps groups per call at 32; larger expert banks chunk cleanly.
MXFP8_MAX_SCALED_GROUPS = 32

_QUANT_WARPS = 4
_WGRAD_2D2D_UNSUPPORTED = False
_moe_active_logged = False
_dense_active_logged = False

_moe_fwd_weight_cache = WeightVersionCache()
_moe_dgrad_weight_cache = WeightVersionCache()


def gemma4_mxfp8_moe_enabled() -> bool:
    """Whether ``HALO_GEMMA4_MXFP8_MOE`` enables Blackwell MXFP8 grouped GEMM on Gemma 4 routed experts."""
    return env_flag(GEMMA4_MXFP8_MOE_ENV, False)


def gemma4_mxfp8_dense_enabled() -> bool:
    """Whether ``HALO_GEMMA4_MXFP8_DENSE`` enables Blackwell MXFP8 on Gemma 4 dense MLP and Q/O projections."""
    return env_flag(GEMMA4_MXFP8_DENSE_ENV, False)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(a: int, multiple: int) -> int:
    return _ceil_div(a, multiple) * multiple


def _has_scaled_mm_mxfp8() -> bool:
    return (
        hasattr(F, "scaled_mm")
        and hasattr(F, "ScalingType")
        and hasattr(F.ScalingType, "BlockWise1x32")
        and hasattr(F, "SwizzleType")
        and hasattr(F.SwizzleType, "SWIZZLE_32_4_4")
        and hasattr(torch, "float8_e8m0fnu")
    )


def _has_scaled_grouped_mm_mxfp8() -> bool:
    return _has_scaled_mm_mxfp8() and hasattr(F, "scaled_grouped_mm")


@functools.lru_cache(maxsize=8)
def _is_blackwell_device(device_index: int) -> bool:
    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(device_index)
    return major >= 10


def can_run_native_mxfp8_dense(x: torch.Tensor, k: int, n: int) -> bool:
    """True when ``x`` sits on an SM100+ CUDA device with MXFP8 ``F.scaled_mm`` and 32-aligned dims."""
    if not (x.is_cuda and triton is not None and _has_scaled_mm_mxfp8()):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if k <= 0 or n <= 0 or (k % MXFP8_BLOCK_SIZE) != 0 or (n % MXFP8_BLOCK_SIZE) != 0:
        return False
    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    return _is_blackwell_device(idx)


def can_run_native_mxfp8_moe(x: torch.Tensor, k: int, n: int) -> bool:
    """True when ``x`` sits on an SM100+ CUDA device with MXFP8 ``F.scaled_grouped_mm`` and 32-aligned dims."""
    if not (x.is_cuda and triton is not None and _has_scaled_grouped_mm_mxfp8()):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if k <= 0 or n <= 0 or (k % MXFP8_BLOCK_SIZE) != 0 or (n % MXFP8_BLOCK_SIZE) != 0:
        return False
    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    return _is_blackwell_device(idx)


def audit_blackwell_mxfp8_capabilities() -> dict[str, Any]:
    """Inspect installed PyTorch, torchao, DeepGEMM, cuDNN, and TE MXFP8 primitives in this container."""
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "triton_version": getattr(triton, "__version__", None) if triton is not None else None,
        "has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
        "has_float8_e8m0fnu": hasattr(torch, "float8_e8m0fnu"),
        "has_scaled_mm": _has_scaled_mm_mxfp8(),
        "has_scaled_grouped_mm": _has_scaled_grouped_mm_mxfp8(),
        "has_aten_scaled_grouped_mm": hasattr(torch, "_scaled_grouped_mm"),
        "alignment": {
            "block_size": MXFP8_BLOCK_SIZE,
            "swizzle_row_tile": MXFP8_SWIZZLE_ROW_TILE,
            "swizzle_col_tile": MXFP8_SWIZZLE_COL_TILE,
            "group_m_align": MXFP8_GROUP_M_ALIGN,
            "max_scaled_groups_per_call": MXFP8_MAX_SCALED_GROUPS,
        },
    }
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        info["cuda_capability"] = f"sm_{cap[0]}{cap[1]}"
        info["device_name"] = torch.cuda.get_device_name(0)
        info["is_blackwell"] = cap[0] >= 10

    for pkg_name, probe_attr in (
        ("torchao", "prototype.moe_training._to_mxfp8_then_scaled_grouped_mm"),
        ("deep_gemm", "m_grouped_fp8_gemm_nn_contiguous"),
        ("cudnn", "pygraph"),
        ("cutlass", "cute"),
        ("transformer_engine", None),
    ):
        try:
            mod = importlib.import_module(pkg_name)
            pkg_info: dict[str, Any] = {"installed": True, "version": getattr(mod, "__version__", "unknown")}
            if probe_attr is not None:
                parts = probe_attr.split(".")
                cur: Any = mod
                ok = True
                for i, part in enumerate(parts):
                    if hasattr(cur, part):
                        cur = getattr(cur, part)
                    else:
                        try:
                            cur = importlib.import_module(f"{pkg_name}.{'.'.join(parts[: i + 1])}")
                        except Exception:
                            ok = False
                            break
                pkg_info["has_probe"] = ok
            if pkg_name == "cudnn":
                pkg_info["has_block_scaled_moe_kernel"] = hasattr(mod, "BlockScaledMoEGroupedGemmQuantKernel")
            info[pkg_name] = pkg_info
        except ImportError:
            info[pkg_name] = {"installed": False}
    return info


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch reference MXFP8 1x32 quantization & SWIZZLE_32_4_4 layout
# ---------------------------------------------------------------------------


def _e8m0_scale_and_inv_ref(amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference bit-exact UE8M0 biased exponent ``uint8`` and normal fp32 inverse ``2^-e``."""
    q = amax.float() / MXFP8_E4M3_MAX
    bits = q.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp(1, 253)
    is_nan = amax.isnan()
    biased = torch.where(is_nan, torch.full_like(exp, MXFP8_E8M0_NAN), exp).to(torch.uint8)
    inv = ((254 - exp) << 23).view(torch.float32)
    return biased, inv


def to_blocked_swizzle_32_4_4(scales_2d: torch.Tensor) -> torch.Tensor:
    """Rearrange ``[rows, k_blocks]`` uint8/e8m0 scales into Blackwell ``SWIZZLE_32_4_4`` flat layout.

    Matches ``torch/testing/_internal/common_quantized.py:to_blocked`` and cuBLASLt's 128x4 scale tile:
    tile ``(rb, cb)`` holds 512 bytes indexed by ``r32 * 16 + r4 * 4 + c4``.
    """
    rows, cols = scales_2d.shape
    n_row_blocks = _ceil_div(rows, MXFP8_SWIZZLE_ROW_TILE)
    n_col_blocks = _ceil_div(cols, MXFP8_SWIZZLE_COL_TILE)
    padded_rows = n_row_blocks * MXFP8_SWIZZLE_ROW_TILE
    padded_cols = n_col_blocks * MXFP8_SWIZZLE_COL_TILE

    raw = scales_2d.view(torch.uint8)
    if (rows, cols) != (padded_rows, padded_cols):
        padded = raw.new_zeros((padded_rows, padded_cols))
        padded[:rows, :cols] = raw
    else:
        padded = raw.contiguous()

    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    return rearranged.reshape(-1).contiguous().view(scales_2d.dtype)


def mxfp8_quantize_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2-D ``x [M, K]`` (``K % 32 == 0``) to ``(float8_e4m3fn [M, K], uint8 [M, K//32])``."""
    m, k = x.shape
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 requires K divisible by {MXFP8_BLOCK_SIZE}, got K={k}")
    blocks = x.float().reshape(m, k // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=-1)
    biased, inv = _e8m0_scale_and_inv_ref(amax)
    q = (blocks * inv.unsqueeze(-1)).clamp(-MXFP8_E4M3_MAX, MXFP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.reshape(m, k), biased


def mxfp8_dequantize_ref(q: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize ``(float8_e4m3fn [..., K], uint8 [..., K//32])`` to fp32."""
    lead = q.shape[:-1]
    k = q.shape[-1]
    raw_u8 = scales_u8.view(torch.uint8)
    scale_f32 = (raw_u8.to(torch.int32) << 23).view(torch.float32)
    scale_f32 = torch.where(raw_u8 == MXFP8_E8M0_NAN, torch.full_like(scale_f32, float("nan")), scale_f32)
    elems = q.float().reshape(*lead, k // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE)
    return (elems * scale_f32.unsqueeze(-1)).reshape(*lead, k)


def mxfp8_roundtrip_2d(x: torch.Tensor) -> torch.Tensor:
    """Simulated 1x32 MXFP8 quantize->dequantize of 2-D ``[M, K]`` along K (zero-padding K to 32 if needed)."""
    m, k = x.shape
    k_pad = _align_up(k, MXFP8_BLOCK_SIZE)
    work = F.pad(x, (0, k_pad - k)) if k_pad != k else x
    q, s = mxfp8_quantize_ref(work)
    dq = mxfp8_dequantize_ref(q, s)
    return dq[:, :k] if k_pad != k else dq


# ---------------------------------------------------------------------------
# 2. Fused Triton MXFP8 Quantize + SWIZZLE_32_4_4 Kernels (SM100/SM103, 0-spill)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _e8m0_scale_and_inv(amax, FMAX: tl.constexpr):
        """Exact UE8M0 biased exponent uint8 and normal fp32 inverse ``2^-e`` with zero approximate ops."""
        q = tl.math.div_rn(amax, FMAX)
        bits = q.to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exp = tl.minimum(tl.maximum(exp, 1), 253)
        biased = tl.where(amax != amax, 255, exp).to(tl.uint8)
        inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        return biased, inv

    @triton.jit(do_not_specialize=["m"])
    def _mxfp8_quant_rowwise_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        m,
        k,
        stride_xm,
        n_col_blocks,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        """Quantize 2-D ``[M, K]`` along K and store ``SWIZZLE_32_4_4`` E8M0 scales in one coalesced pass."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        rb = pid_m // 4
        r4 = pid_m % 4
        r32 = tl.arange(0, BLOCK_M)
        row = (pid_m * BLOCK_M + r32).to(tl.int64)
        col = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        row_mask = row < m
        col_mask = col < k
        x = tl.load(
            x_ptr + row[:, None] * stride_xm + col[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0
        )
        x_blk = tl.reshape(x.to(tl.float32), (BLOCK_M, BLOCK_K // GROUP, GROUP))
        biased, inv = _e8m0_scale_and_inv(tl.max(tl.abs(x_blk), axis=2), FMAX)
        q_blk = tl.minimum(tl.maximum(x_blk * inv[:, :, None], -FMAX), FMAX).to(tl.float8e4nv)
        q = tl.reshape(q_blk, (BLOCK_M, BLOCK_K))
        tl.store(q_ptr + row[:, None] * k + col[None, :], q, mask=row_mask[:, None] & col_mask[None, :])

        c4 = tl.arange(0, BLOCK_K // GROUP)
        k_blocks = k // GROUP
        c_global = pid_k * (BLOCK_K // GROUP) + c4
        valid_s = row_mask[:, None] & (c_global < k_blocks)[None, :]
        s_val = tl.where(valid_s, biased, tl.zeros_like(biased))
        tile_idx = rb.to(tl.int64) * n_col_blocks + pid_k.to(tl.int64)
        s_offs = tile_idx * 512 + r32[:, None] * 16 + r4 * 4 + c4[None, :]
        tl.store(s_ptr + s_offs, s_val)

    @triton.jit(do_not_specialize=["r", "r_pad"])
    def _mxfp8_quant_colwise_transpose_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        r,
        c,
        r_pad,
        stride_xr,
        n_col_blocks,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
        GROUP: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        """Read ``[R, C]``, transpose to ``[C, R_pad]`` quantized along ``R`` (1x32), and emit ``SWIZZLE_32_4_4``."""
        pid_c = tl.program_id(0)
        pid_r = tl.program_id(1)
        rb = pid_c // 4
        r4 = pid_c % 4
        c32 = tl.arange(0, BLOCK_C)
        col = (pid_c * BLOCK_C + c32).to(tl.int64)
        row = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        row_mask = row < r
        col_mask = col < c
        x = tl.load(
            x_ptr + row[:, None] * stride_xr + col[None, :], mask=row_mask[:, None] & col_mask[None, :], other=0.0
        )
        xt = tl.trans(x.to(tl.float32))
        x_blk = tl.reshape(xt, (BLOCK_C, BLOCK_R // GROUP, GROUP))
        biased, inv = _e8m0_scale_and_inv(tl.max(tl.abs(x_blk), axis=2), FMAX)
        q_blk = tl.minimum(tl.maximum(x_blk * inv[:, :, None], -FMAX), FMAX).to(tl.float8e4nv)
        q = tl.reshape(q_blk, (BLOCK_C, BLOCK_R))
        r_out = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        tl.store(q_ptr + col[:, None] * r_pad + r_out[None, :], q, mask=col_mask[:, None] & (r_out < r_pad)[None, :])

        c4 = tl.arange(0, BLOCK_R // GROUP)
        r_blocks = r_pad // GROUP
        s_col = pid_r * (BLOCK_R // GROUP) + c4
        valid_s = col_mask[:, None] & (s_col < r_blocks)[None, :]
        s_val = tl.where(valid_s, biased, tl.zeros_like(biased))
        tile_idx = rb.to(tl.int64) * n_col_blocks + pid_r.to(tl.int64)
        s_offs = tile_idx * 512 + c32[:, None] * 16 + r4 * 4 + c4[None, :]
        tl.store(s_ptr + s_offs, s_val)

    @triton.jit(do_not_specialize=["rows"])
    def _mxfp8_quant_grouped_rows_kernel(
        x_ptr,
        src_ptr,
        q_ptr,
        s_ptr,
        rows,
        k,
        stride_xm,
        n_col_blocks,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        """Gather-pad ``x[src[r]]`` into 128-aligned ``[rows, K]`` E4M3 + ``SWIZZLE_32_4_4`` E8M0 scales."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        rb = pid_m // 4
        r4 = pid_m % 4
        r32 = tl.arange(0, BLOCK_M)
        row = (pid_m * BLOCK_M + r32).to(tl.int64)
        col = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        row_mask = row < rows
        col_mask = col < k
        src = tl.load(src_ptr + row, mask=row_mask, other=-1).to(tl.int64)
        x = tl.load(
            x_ptr + src[:, None] * stride_xm + col[None, :],
            mask=(src >= 0)[:, None] & col_mask[None, :],
            other=0.0,
        )
        x_blk = tl.reshape(x.to(tl.float32), (BLOCK_M, BLOCK_K // GROUP, GROUP))
        biased, inv = _e8m0_scale_and_inv(tl.max(tl.abs(x_blk), axis=2), FMAX)
        q_blk = tl.minimum(tl.maximum(x_blk * inv[:, :, None], -FMAX), FMAX).to(tl.float8e4nv)
        q = tl.reshape(q_blk, (BLOCK_M, BLOCK_K))
        tl.store(q_ptr + row[:, None] * k + col[None, :], q, mask=row_mask[:, None] & col_mask[None, :])

        c4 = tl.arange(0, BLOCK_K // GROUP)
        k_blocks = k // GROUP
        c_global = pid_k * (BLOCK_K // GROUP) + c4
        valid_s = row_mask[:, None] & (c_global < k_blocks)[None, :]
        s_val = tl.where(valid_s, biased, tl.zeros_like(biased))
        tile_idx = rb.to(tl.int64) * n_col_blocks + pid_k.to(tl.int64)
        s_offs = tile_idx * 512 + r32[:, None] * 16 + r4 * 4 + c4[None, :]
        tl.store(s_ptr + s_offs, s_val)

    @triton.jit
    def _mxfp8_quant_3d_weight_kn_to_nk_kernel(
        w_ptr,
        q_ptr,
        s_ptr,
        k,
        n,
        stride_e,
        stride_k,
        stride_n,
        n_row_blocks,
        n_col_blocks,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        """Quantize 3-D expert bank ``[E, K, N]`` into ``[E, N, K]`` E4M3 + per-expert ``SWIZZLE_32_4_4``."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        e = tl.program_id(2).to(tl.int64)
        rb = pid_n // 4
        r4 = pid_n % 4
        n32 = tl.arange(0, BLOCK_N)
        rn = (pid_n * BLOCK_N + n32).to(tl.int64)
        rk = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        k_mask = rk < k
        n_mask = rn < n
        w = tl.load(
            w_ptr + e * stride_e + rk[:, None] * stride_k + rn[None, :] * stride_n,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        wt = tl.trans(w.to(tl.float32))
        w_blk = tl.reshape(wt, (BLOCK_N, BLOCK_K // GROUP, GROUP))
        biased, inv = _e8m0_scale_and_inv(tl.max(tl.abs(w_blk), axis=2), FMAX)
        q_blk = tl.minimum(tl.maximum(w_blk * inv[:, :, None], -FMAX), FMAX).to(tl.float8e4nv)
        q = tl.reshape(q_blk, (BLOCK_N, BLOCK_K))
        tl.store(q_ptr + (e * n + rn)[:, None] * k + rk[None, :], q, mask=n_mask[:, None] & k_mask[None, :])

        c4 = tl.arange(0, BLOCK_K // GROUP)
        k_blocks = k // GROUP
        c_global = pid_k * (BLOCK_K // GROUP) + c4
        valid_s = n_mask[:, None] & (c_global < k_blocks)[None, :]
        s_val = tl.where(valid_s, biased, tl.zeros_like(biased))
        expert_s_stride = n_row_blocks.to(tl.int64) * n_col_blocks * 512
        tile_idx = rb.to(tl.int64) * n_col_blocks + pid_k.to(tl.int64)
        s_offs = e * expert_s_stride + tile_idx * 512 + n32[:, None] * 16 + r4 * 4 + c4[None, :]
        tl.store(s_ptr + s_offs, s_val)

    @triton.jit
    def _mxfp8_quant_3d_weight_kn_kernel(
        w_ptr,
        q_ptr,
        s_ptr,
        k,
        n,
        stride_e,
        stride_k,
        stride_n,
        n_row_blocks,
        n_col_blocks,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUP: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        """Quantize 3-D expert bank ``[E, K, N]`` along ``N`` into ``[E, K, N]`` E4M3 + per-expert ``SWIZZLE_32_4_4``."""
        pid_k = tl.program_id(0)
        pid_n = tl.program_id(1)
        e = tl.program_id(2).to(tl.int64)
        rb = pid_k // 4
        r4 = pid_k % 4
        k32 = tl.arange(0, BLOCK_K)
        rk = (pid_k * BLOCK_K + k32).to(tl.int64)
        rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        k_mask = rk < k
        n_mask = rn < n
        w = tl.load(
            w_ptr + e * stride_e + rk[:, None] * stride_k + rn[None, :] * stride_n,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        w_blk = tl.reshape(w.to(tl.float32), (BLOCK_K, BLOCK_N // GROUP, GROUP))
        biased, inv = _e8m0_scale_and_inv(tl.max(tl.abs(w_blk), axis=2), FMAX)
        q_blk = tl.minimum(tl.maximum(w_blk * inv[:, :, None], -FMAX), FMAX).to(tl.float8e4nv)
        q = tl.reshape(q_blk, (BLOCK_K, BLOCK_N))
        tl.store(q_ptr + (e * k + rk)[:, None] * n + rn[None, :], q, mask=k_mask[:, None] & n_mask[None, :])

        c4 = tl.arange(0, BLOCK_N // GROUP)
        n_blocks = n // GROUP
        c_global = pid_n * (BLOCK_N // GROUP) + c4
        valid_s = k_mask[:, None] & (c_global < n_blocks)[None, :]
        s_val = tl.where(valid_s, biased, tl.zeros_like(biased))
        expert_s_stride = n_row_blocks.to(tl.int64) * n_col_blocks * 512
        tile_idx = rb.to(tl.int64) * n_col_blocks + pid_n.to(tl.int64)
        s_offs = e * expert_s_stride + tile_idx * 512 + k32[:, None] * 16 + r4 * 4 + c4[None, :]
        tl.store(s_ptr + s_offs, s_val)

    @triton.jit(do_not_specialize=["m_chunk"])
    def _mxfp8_quant_grouped_wgrad_kernel(
        x_ptr,
        src_ptr,
        seg_local_cb_ptr,
        seg_group_cb_ptr,
        seg_scale_base_ptr,
        q_ptr,
        s_ptr,
        c,
        m_chunk,
        stride_xm,
        BLOCK_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        GROUP: tl.constexpr,
        FMAX: tl.constexpr,
    ):
        """Gather-transpose ``[T, C] -> [C, M_chunk]`` quantized along 128-aligned M with per-group ``SWIZZLE_32_4_4``."""
        pid_c = tl.program_id(0)
        seg = tl.program_id(1)
        rb = pid_c // 4
        r4 = pid_c % 4
        c32 = tl.arange(0, BLOCK_C)
        col = (pid_c * BLOCK_C + c32).to(tl.int64)
        row = (seg * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        col_mask = col < c
        src = tl.load(src_ptr + row).to(tl.int64)
        x = tl.load(
            x_ptr + src[:, None] * stride_xm + col[None, :],
            mask=(src >= 0)[:, None] & col_mask[None, :],
            other=0.0,
        )
        xt = tl.trans(x.to(tl.float32))
        x_blk = tl.reshape(xt, (BLOCK_C, BLOCK_M // GROUP, GROUP))
        biased, inv = _e8m0_scale_and_inv(tl.max(tl.abs(x_blk), axis=2), FMAX)
        q_blk = tl.minimum(tl.maximum(x_blk * inv[:, :, None], -FMAX), FMAX).to(tl.float8e4nv)
        q = tl.reshape(q_blk, (BLOCK_C, BLOCK_M))
        tl.store(q_ptr + col[:, None] * m_chunk + row[None, :], q, mask=col_mask[:, None])

        c4 = tl.arange(0, BLOCK_M // GROUP)
        s_val = tl.where(col_mask[:, None], biased, tl.zeros_like(biased))
        local_cb = tl.load(seg_local_cb_ptr + seg).to(tl.int64)
        group_cb = tl.load(seg_group_cb_ptr + seg).to(tl.int64)
        scale_base = tl.load(seg_scale_base_ptr + seg).to(tl.int64)
        tile_idx = rb.to(tl.int64) * group_cb + local_cb
        s_offs = scale_base + tile_idx * 512 + c32[:, None] * 16 + r4 * 4 + c4[None, :]
        tl.store(s_ptr + s_offs, s_val)


# ---------------------------------------------------------------------------
# 3. Quantization Launchers
# ---------------------------------------------------------------------------


def quantize_mxfp8_rowwise_swizzled(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2-D ``x [M, K]`` (``K % 32 == 0``) to ``(float8_e4m3fn [M, K], float8_e8m0fnu swizzled)``."""
    x = x.contiguous()
    m, k = x.shape
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 rowwise quant requires K % 32 == 0, got K={k}")
    n_row_blocks = _ceil_div(m, MXFP8_SWIZZLE_ROW_TILE)
    n_col_blocks = _ceil_div(k // MXFP8_BLOCK_SIZE, MXFP8_SWIZZLE_COL_TILE)
    q = x.new_empty((m, k), dtype=torch.float8_e4m3fn)
    scales_u8 = x.new_empty((n_row_blocks * n_col_blocks * MXFP8_SWIZZLE_TILE_BYTES,), dtype=torch.uint8)
    if m == 0:
        return q, scales_u8.view(torch.float8_e8m0fnu)
    grid = (n_row_blocks * 4, n_col_blocks)
    _mxfp8_quant_rowwise_kernel[grid](
        x,
        q,
        scales_u8,
        m,
        k,
        x.stride(0),
        n_col_blocks,
        BLOCK_M=32,
        BLOCK_K=128,
        GROUP=MXFP8_BLOCK_SIZE,
        FMAX=MXFP8_E4M3_MAX,
        num_warps=_QUANT_WARPS,
    )
    return q, scales_u8.view(torch.float8_e8m0fnu)


def quantize_mxfp8_colwise_transpose_swizzled(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2-D ``x [R, C]`` along ``R`` into transposed ``(float8_e4m3fn [C, R_pad], float8_e8m0fnu swizzled)``."""
    x = x.contiguous()
    r, c = x.shape
    r_pad = _align_up(r, MXFP8_BLOCK_SIZE)
    n_row_blocks = _ceil_div(c, MXFP8_SWIZZLE_ROW_TILE)
    n_col_blocks = _ceil_div(r_pad // MXFP8_BLOCK_SIZE, MXFP8_SWIZZLE_COL_TILE)
    q = x.new_empty((c, r_pad), dtype=torch.float8_e4m3fn)
    scales_u8 = x.new_empty((n_row_blocks * n_col_blocks * MXFP8_SWIZZLE_TILE_BYTES,), dtype=torch.uint8)
    if c == 0 or r == 0:
        return q, scales_u8.view(torch.float8_e8m0fnu)
    grid = (n_row_blocks * 4, n_col_blocks)
    _mxfp8_quant_colwise_transpose_kernel[grid](
        x,
        q,
        scales_u8,
        r,
        c,
        r_pad,
        x.stride(0),
        n_col_blocks,
        BLOCK_R=128,
        BLOCK_C=32,
        GROUP=MXFP8_BLOCK_SIZE,
        FMAX=MXFP8_E4M3_MAX,
        num_warps=_QUANT_WARPS,
    )
    return q, scales_u8.view(torch.float8_e8m0fnu)


def quantize_mxfp8_grouped_rows_swizzled(x: torch.Tensor, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather-pad ``x [T, K]`` via 128-aligned ``src [M_pad]`` into ``(e4m3 [M_pad, K], e8m0 [M_pad, KB_pad])``."""
    x = x.contiguous()
    rows = src.numel()
    k = x.shape[1]
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 grouped row quant requires K % 32 == 0, got K={k}")
    n_row_blocks = _ceil_div(rows, MXFP8_SWIZZLE_ROW_TILE)
    n_col_blocks = _ceil_div(k // MXFP8_BLOCK_SIZE, MXFP8_SWIZZLE_COL_TILE)
    q = x.new_empty((rows, k), dtype=torch.float8_e4m3fn)
    scales_u8 = x.new_empty((n_row_blocks * n_col_blocks * MXFP8_SWIZZLE_TILE_BYTES,), dtype=torch.uint8)
    if rows > 0:
        grid = (n_row_blocks * 4, n_col_blocks)
        _mxfp8_quant_grouped_rows_kernel[grid](
            x,
            src,
            q,
            scales_u8,
            rows,
            k,
            x.stride(0),
            n_col_blocks,
            BLOCK_M=32,
            BLOCK_K=128,
            GROUP=MXFP8_BLOCK_SIZE,
            FMAX=MXFP8_E4M3_MAX,
            num_warps=_QUANT_WARPS,
        )
    kb_pad = n_col_blocks * MXFP8_SWIZZLE_COL_TILE
    return q, scales_u8.view(n_row_blocks * MXFP8_SWIZZLE_ROW_TILE, kb_pad).view(torch.float8_e8m0fnu)


def quantize_mxfp8_expert_weight_fwd(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``w [E, K, N]`` along ``K`` to ``([E, N, K] e4m3, [E, N_pad, KB_pad] swizzled e8m0)``."""
    e, k, n = w.shape
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 expert forward weight quant requires K % 32 == 0, got K={k}")
    n_row_blocks = _ceil_div(n, MXFP8_SWIZZLE_ROW_TILE)
    n_col_blocks = _ceil_div(k // MXFP8_BLOCK_SIZE, MXFP8_SWIZZLE_COL_TILE)
    q = w.new_empty((e, n, k), dtype=torch.float8_e4m3fn)
    scales_u8 = w.new_empty((e, n_row_blocks * n_col_blocks * MXFP8_SWIZZLE_TILE_BYTES), dtype=torch.uint8)
    if e > 0:
        grid = (n_row_blocks * 4, n_col_blocks, e)
        _mxfp8_quant_3d_weight_kn_to_nk_kernel[grid](
            w,
            q,
            scales_u8,
            k,
            n,
            *w.stride(),
            n_row_blocks,
            n_col_blocks,
            BLOCK_K=128,
            BLOCK_N=32,
            GROUP=MXFP8_BLOCK_SIZE,
            FMAX=MXFP8_E4M3_MAX,
            num_warps=_QUANT_WARPS,
        )
    n_pad = n_row_blocks * MXFP8_SWIZZLE_ROW_TILE
    kb_pad = n_col_blocks * MXFP8_SWIZZLE_COL_TILE
    return q, scales_u8.view(e, n_pad, kb_pad).view(torch.float8_e8m0fnu)


def quantize_mxfp8_expert_weight_dgrad(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``w [E, K, N]`` along ``N`` to ``([E, K, N] e4m3, [E, K_pad, NB_pad] swizzled e8m0)``."""
    e, k, n = w.shape
    if n % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 expert dgrad weight quant requires N % 32 == 0, got N={n}")
    n_row_blocks = _ceil_div(k, MXFP8_SWIZZLE_ROW_TILE)
    n_col_blocks = _ceil_div(n // MXFP8_BLOCK_SIZE, MXFP8_SWIZZLE_COL_TILE)
    q = w.new_empty((e, k, n), dtype=torch.float8_e4m3fn)
    scales_u8 = w.new_empty((e, n_row_blocks * n_col_blocks * MXFP8_SWIZZLE_TILE_BYTES), dtype=torch.uint8)
    if e > 0:
        grid = (n_row_blocks * 4, n_col_blocks, e)
        _mxfp8_quant_3d_weight_kn_kernel[grid](
            w,
            q,
            scales_u8,
            k,
            n,
            *w.stride(),
            n_row_blocks,
            n_col_blocks,
            BLOCK_K=32,
            BLOCK_N=128,
            GROUP=MXFP8_BLOCK_SIZE,
            FMAX=MXFP8_E4M3_MAX,
            num_warps=_QUANT_WARPS,
        )
    k_pad = n_row_blocks * MXFP8_SWIZZLE_ROW_TILE
    nb_pad = n_col_blocks * MXFP8_SWIZZLE_COL_TILE
    return q, scales_u8.view(e, k_pad, nb_pad).view(torch.float8_e8m0fnu)


# ---------------------------------------------------------------------------
# 4. Dense MXFP8 Linear & Fused Gate+Up (forward, dX, dW in MXFP8)
# ---------------------------------------------------------------------------


def _scaled_mm_mxfp8(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_q_t: torch.Tensor,
    b_s: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return F.scaled_mm(
        a_q,
        b_q_t,
        scale_a=a_s,
        scale_recipe_a=F.ScalingType.BlockWise1x32,
        scale_b=b_s,
        scale_recipe_b=F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=out_dtype,
    )


class _MXFP8LinearFn(torch.autograd.Function):
    """Native Blackwell SM100/SM103 MXFP8 linear (forward, dX, dW) with exact CPU simulation fallback."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        use_native: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        x_2d = x.reshape(-1, k)
        out_dtype = x.dtype
        if use_native:
            a_q, a_s = quantize_mxfp8_rowwise_swizzled(x_2d)
            b_q, b_s = quantize_mxfp8_rowwise_swizzled(weight)
            out_2d = _scaled_mm_mxfp8(a_q, a_s, b_q.t(), b_s, out_dtype)
        else:
            a_dq = mxfp8_roundtrip_2d(x_2d)
            b_dq = mxfp8_roundtrip_2d(weight)
            out_2d = torch.matmul(a_dq, b_dq.t()).to(out_dtype)
        if bias is not None:
            out_2d = out_2d + bias.to(out_dtype)
        ctx.orig_shape = orig_shape
        ctx.use_native = use_native
        ctx.has_bias = bias is not None
        ctx.save_for_backward(x_2d, weight)
        return out_2d.reshape(*orig_shape, weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        needs_x, needs_w, needs_b = ctx.needs_input_grad[:3]
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        use_native = ctx.use_native

        dx = dw = db = None
        if needs_x:
            if use_native:
                g_q, g_s = quantize_mxfp8_rowwise_swizzled(grad_2d)
                wt_q, wt_s = quantize_mxfp8_colwise_transpose_swizzled(weight)
                dx_2d = _scaled_mm_mxfp8(g_q, g_s, wt_q.t(), wt_s, x_2d.dtype)
            else:
                g_dq = mxfp8_roundtrip_2d(grad_2d)
                wt_dq = mxfp8_roundtrip_2d(weight.t().contiguous())
                dx_2d = torch.matmul(g_dq, wt_dq.t()).to(x_2d.dtype)
            dx = dx_2d.reshape(*ctx.orig_shape, x_2d.shape[1])

        if needs_w:
            if use_native:
                gt_q, gt_s = quantize_mxfp8_colwise_transpose_swizzled(grad_2d)
                xt_q, xt_s = quantize_mxfp8_colwise_transpose_swizzled(x_2d)
                dw = _scaled_mm_mxfp8(gt_q, gt_s, xt_q.t(), xt_s, weight.dtype)
            else:
                gt_dq = mxfp8_roundtrip_2d(grad_2d.t().contiguous())
                xt_dq = mxfp8_roundtrip_2d(x_2d.t().contiguous())
                dw = torch.matmul(gt_dq, xt_dq.t()).to(weight.dtype)

        if needs_b and ctx.has_bias:
            db = grad_2d.sum(dim=0)

        return dx, dw, db, None


class _MXFP8FusedGateUpFn(torch.autograd.Function):
    """Fused ``gate_proj + up_proj`` MXFP8 linear: quantizes ``x`` once in forward and ``grad_out`` once in backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        use_native: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        x_2d = x.reshape(-1, k)
        w_cat = torch.cat((w_gate, w_up), dim=0)
        if use_native:
            a_q, a_s = quantize_mxfp8_rowwise_swizzled(x_2d)
            b_q, b_s = quantize_mxfp8_rowwise_swizzled(w_cat)
            out_2d = _scaled_mm_mxfp8(a_q, a_s, b_q.t(), b_s, x.dtype)
        else:
            a_dq = mxfp8_roundtrip_2d(x_2d)
            b_dq = mxfp8_roundtrip_2d(w_cat)
            out_2d = torch.matmul(a_dq, b_dq.t()).to(x.dtype)
        ctx.orig_shape = orig_shape
        ctx.use_native = use_native
        ctx.save_for_backward(x_2d, w_gate, w_up)
        return out_2d.reshape(*orig_shape, w_cat.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_gate, w_up = ctx.saved_tensors
        m_out = w_gate.shape[0]
        needs_x, needs_gate, needs_up = ctx.needs_input_grad[:3]
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        use_native = ctx.use_native

        dw_gate = dw_up = dx = None
        if needs_gate or needs_up:
            if use_native:
                xt_q, xt_s = quantize_mxfp8_colwise_transpose_swizzled(x_2d)
                if needs_gate and needs_up:
                    gt_q, gt_s = quantize_mxfp8_colwise_transpose_swizzled(grad_2d)
                    dw_cat = _scaled_mm_mxfp8(gt_q, gt_s, xt_q.t(), xt_s, w_gate.dtype)
                    dw_gate, dw_up = dw_cat[:m_out], dw_cat[m_out:]
                elif needs_gate:
                    gt_q, gt_s = quantize_mxfp8_colwise_transpose_swizzled(grad_2d[:, :m_out])
                    dw_gate = _scaled_mm_mxfp8(gt_q, gt_s, xt_q.t(), xt_s, w_gate.dtype)
                else:
                    gt_q, gt_s = quantize_mxfp8_colwise_transpose_swizzled(grad_2d[:, m_out:])
                    dw_up = _scaled_mm_mxfp8(gt_q, gt_s, xt_q.t(), xt_s, w_up.dtype)
            else:
                xt_dq = mxfp8_roundtrip_2d(x_2d.t().contiguous())
                if needs_gate and needs_up:
                    gt_dq = mxfp8_roundtrip_2d(grad_2d.t().contiguous())
                    dw_cat = torch.matmul(gt_dq, xt_dq.t()).to(w_gate.dtype)
                    dw_gate, dw_up = dw_cat[:m_out], dw_cat[m_out:]
                elif needs_gate:
                    gt_dq = mxfp8_roundtrip_2d(grad_2d[:, :m_out].t().contiguous())
                    dw_gate = torch.matmul(gt_dq, xt_dq.t()).to(w_gate.dtype)
                else:
                    gt_dq = mxfp8_roundtrip_2d(grad_2d[:, m_out:].t().contiguous())
                    dw_up = torch.matmul(gt_dq, xt_dq.t()).to(w_up.dtype)

        if needs_x:
            w_cat = torch.cat((w_gate, w_up), dim=0)
            if use_native:
                g_q, g_s = quantize_mxfp8_rowwise_swizzled(grad_2d)
                wt_q, wt_s = quantize_mxfp8_colwise_transpose_swizzled(w_cat)
                dx_2d = _scaled_mm_mxfp8(g_q, g_s, wt_q.t(), wt_s, x_2d.dtype)
            else:
                g_dq = mxfp8_roundtrip_2d(grad_2d)
                wt_dq = mxfp8_roundtrip_2d(w_cat.t().contiguous())
                dx_2d = torch.matmul(g_dq, wt_dq.t()).to(x_2d.dtype)
            dx = dx_2d.reshape(*ctx.orig_shape, x_2d.shape[1])

        return dx, dw_gate, dw_up, None


def mxfp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    simulate: bool = False,
) -> torch.Tensor:
    """MXFP8 ``F.linear``: native Blackwell ``F.scaled_mm`` on SM100+, or exact 1x32 simulation when ``simulate=True``."""
    global _dense_active_logged
    k, n = weight.shape[1], weight.shape[0]
    use_native = (not simulate) and can_run_native_mxfp8_dense(x, k, n)
    if not use_native and not simulate and x.is_cuda:
        return F.linear(x, weight, bias)
    if use_native and not _dense_active_logged:
        _dense_active_logged = True
        logger.info("[gemma4] Blackwell native MXFP8 dense path active (F.scaled_mm BlockWise1x32 SWIZZLE_32_4_4)")
    return _MXFP8LinearFn.apply(x, weight, bias, use_native)


def mxfp8_fused_gate_up_linear(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    *,
    simulate: bool = False,
) -> torch.Tensor:
    """MXFP8 fused ``gate_proj + up_proj`` linear with single activation quantize+swizzle."""
    global _dense_active_logged
    k, n = w_gate.shape[1], w_gate.shape[0] * 2
    use_native = (not simulate) and can_run_native_mxfp8_dense(x, k, n)
    if not use_native and not simulate and x.is_cuda:
        w_cat = torch.cat((w_gate, w_up), dim=0)
        return F.linear(x, w_cat)
    if use_native and not _dense_active_logged:
        _dense_active_logged = True
        logger.info("[gemma4] Blackwell native MXFP8 dense path active (F.scaled_mm BlockWise1x32 SWIZZLE_32_4_4)")
    return _MXFP8FusedGateUpFn.apply(x, w_gate, w_up, use_native)


# ---------------------------------------------------------------------------
# 5. MoE Grouped MXFP8 GEMM (128-aligned groups, <=32-group chunking, Fwd/dX/dW)
# ---------------------------------------------------------------------------


class _MXFP8GroupLayout(NamedTuple):
    """Per-expert 128-row aligned layout shared by all projections of one MoE layer."""

    dst: torch.Tensor  # [T] int64: padded row of each original token
    src: torch.Tensor  # [M_pad] int32: original token index, -1 on padding
    offs_pad: torch.Tensor  # [E] int32: cumulative padded row ends (multiples of 128)
    segments: tuple[int, ...]  # host per-expert padded row counts (multiples of 128)
    rows: int


class _LayoutMemo:
    """Single-entry memo matching ``deepgemm._Memo`` so gate_up and down share one layout build."""

    def __init__(self) -> None:
        self._held: Any = None
        self._key: Any = None
        self._value: _MXFP8GroupLayout | None = None

    def get_or_build(
        self, offs: torch.Tensor, num_tokens: int, num_experts: int, recv_counts: tuple[int, ...] | None
    ) -> _MXFP8GroupLayout:
        if offs.is_inference():
            return _build_mxfp8_group_layout(offs, num_tokens, num_experts, recv_counts)
        key = (
            offs.device,
            offs.untyped_storage().data_ptr(),
            offs.storage_offset(),
            tuple(offs.shape),
            offs._version,
            num_tokens,
            num_experts,
            recv_counts,
        )
        if self._held is None or key != self._key:
            self._value = _build_mxfp8_group_layout(offs, num_tokens, num_experts, recv_counts)
            self._held, self._key = offs.detach(), key
        assert self._value is not None
        return self._value

    def clear(self) -> None:
        self._held = self._key = self._value = None


_layout_memo = _LayoutMemo()


def _build_mxfp8_group_layout(
    offs: torch.Tensor,
    num_tokens: int,
    num_experts: int,
    recv_counts: tuple[int, ...] | None = None,
) -> _MXFP8GroupLayout:
    """Build 128-row-aligned expert segments; uses host ``recv_counts`` when available for zero GPU->CPU sync."""
    if recv_counts is not None and len(recv_counts) == num_experts:
        counts_list = list(recv_counts)
        if sum(counts_list) != num_tokens:
            counts_list = None
    else:
        counts_list = None

    if counts_list is None:
        ends = offs.tolist()
        if len(ends) != num_experts or ends[0] < 0 or ends[-1] != num_tokens:
            raise ValueError(
                f"offs must be [{num_experts}] non-decreasing ends finishing at T={num_tokens}, got {ends}"
            )
        counts_list = [b - a for a, b in zip([0, *ends[:-1]], ends, strict=True)]

    segments = tuple(_align_up(c, MXFP8_GROUP_M_ALIGN) for c in counts_list)
    rows = sum(segments)
    device = offs.device
    counts_dev = torch.tensor(counts_list, device=device, dtype=torch.long)
    segs_dev = torch.tensor(segments, device=device, dtype=torch.long)
    offs_pad = segs_dev.cumsum(0).to(torch.int32)

    expert = torch.repeat_interleave(torch.arange(num_experts, device=device), counts_dev, output_size=num_tokens)
    shift = (segs_dev.cumsum(0) - segs_dev) - (counts_dev.cumsum(0) - counts_dev)
    dst = torch.arange(num_tokens, device=device, dtype=torch.long) + shift[expert]

    src = torch.full((rows,), -1, device=device, dtype=torch.int32)
    if num_tokens > 0:
        src[dst] = torch.arange(num_tokens, device=device, dtype=torch.int32)
    return _MXFP8GroupLayout(dst=dst, src=src, offs_pad=offs_pad, segments=segments, rows=rows)


def _get_cached_expert_weight(
    w: torch.Tensor,
    *,
    for_dgrad: bool,
    cacheable: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache = _moe_dgrad_weight_cache if for_dgrad else _moe_fwd_weight_cache
    can_cache = cacheable and w.is_leaf
    fingerprint = (w._version,)
    if can_cache:
        cached = cache.get(w, fingerprint)
        if cached is not None:
            return cached  # type: ignore[return-value]
    result = quantize_mxfp8_expert_weight_dgrad(w) if for_dgrad else quantize_mxfp8_expert_weight_fwd(w)
    if can_cache:
        cache.put(w, fingerprint, result)
    return result


def _scaled_grouped_mm_chunked_2d3d(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_q_col: torch.Tensor,
    b_s: torch.Tensor,
    layout: _MXFP8GroupLayout,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Run ``F.scaled_grouped_mm`` over <=32-group chunks; zero copy on padded rows and 128-aligned scale tiles."""
    num_experts = b_q_col.shape[0]
    n_out = b_q_col.shape[2]
    if layout.rows == 0:
        return a_q.new_empty((0, n_out), dtype=out_dtype)

    if num_experts <= MXFP8_MAX_SCALED_GROUPS:
        return F.scaled_grouped_mm(
            a_q,
            b_q_col,
            scale_a=a_s,
            scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=b_s.reshape(num_experts, -1),
            scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            offs=layout.offs_pad,
            output_dtype=out_dtype,
        )

    out = a_q.new_empty((layout.rows, n_out), dtype=out_dtype)
    row_start = 0
    for e_start in range(0, num_experts, MXFP8_MAX_SCALED_GROUPS):
        e_stop = min(e_start + MXFP8_MAX_SCALED_GROUPS, num_experts)
        chunk_rows = sum(layout.segments[e_start:e_stop])
        if chunk_rows == 0:
            continue
        row_stop = row_start + chunk_rows
        offs_chunk = layout.offs_pad[e_start:e_stop] - row_start
        out[row_start:row_stop] = F.scaled_grouped_mm(
            a_q[row_start:row_stop],
            b_q_col[e_start:e_stop],
            scale_a=a_s[row_start:row_stop],
            scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=b_s[e_start:e_stop].reshape(e_stop - e_start, -1),
            scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            offs=offs_chunk,
            output_dtype=out_dtype,
        )
        row_start = row_stop
    return out


def _build_chunk_wgrad_seg_meta(
    chunk_segments: tuple[int, ...],
    c_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-128-row-segment metadata for group-contiguous ``SWIZZLE_32_4_4`` in 2D x 2D MXFP8 wgrad."""
    n_row_blocks = _ceil_div(c_dim, MXFP8_SWIZZLE_ROW_TILE)
    local_cb: list[int] = []
    group_cb: list[int] = []
    scale_base: list[int] = []
    byte_cursor = 0
    for seg_rows in chunk_segments:
        g_cb = seg_rows // MXFP8_GROUP_M_ALIGN
        for idx in range(g_cb):
            local_cb.append(idx)
            group_cb.append(g_cb)
            scale_base.append(byte_cursor)
        byte_cursor += n_row_blocks * g_cb * MXFP8_SWIZZLE_TILE_BYTES
    return (
        torch.tensor(local_cb, device=device, dtype=torch.int32),
        torch.tensor(group_cb, device=device, dtype=torch.int32),
        torch.tensor(scale_base, device=device, dtype=torch.int64),
    )


def _quantize_chunk_wgrad(
    x: torch.Tensor,
    src_chunk: torch.Tensor,
    chunk_segments: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather-transpose ``x [T, C]`` over one <=32-expert chunk into ``([C, M_chunk] e4m3, swizzled e8m0)``."""
    x = x.contiguous()
    c = x.shape[1]
    m_chunk = src_chunk.numel()
    n_row_blocks = _ceil_div(c, MXFP8_SWIZZLE_ROW_TILE)
    num_segs = m_chunk // MXFP8_GROUP_M_ALIGN
    q = x.new_empty((c, m_chunk), dtype=torch.float8_e4m3fn)
    scales_u8 = x.new_empty((n_row_blocks * num_segs * MXFP8_SWIZZLE_TILE_BYTES,), dtype=torch.uint8)
    if m_chunk > 0 and c > 0:
        seg_local_cb, seg_group_cb, seg_scale_base = _build_chunk_wgrad_seg_meta(chunk_segments, c, x.device)
        grid = (n_row_blocks * 4, num_segs)
        _mxfp8_quant_grouped_wgrad_kernel[grid](
            x,
            src_chunk,
            seg_local_cb,
            seg_group_cb,
            seg_scale_base,
            q,
            scales_u8,
            c,
            m_chunk,
            x.stride(0),
            BLOCK_M=128,
            BLOCK_C=32,
            GROUP=MXFP8_BLOCK_SIZE,
            FMAX=MXFP8_E4M3_MAX,
            num_warps=_QUANT_WARPS,
        )
    c_pad = n_row_blocks * MXFP8_SWIZZLE_ROW_TILE
    return q, scales_u8.view(c_pad, m_chunk // MXFP8_BLOCK_SIZE).view(torch.float8_e8m0fnu)


def _scaled_grouped_mm_chunked_wgrad(
    x: torch.Tensor,
    grad_out: torch.Tensor,
    layout: _MXFP8GroupLayout,
    num_experts: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``dW [E, K, N]`` via 2D x 2D MXFP8 ``F.scaled_grouped_mm`` over <=32-expert chunks."""
    k, n = x.shape[1], grad_out.shape[1]
    dw = x.new_zeros((num_experts, k, n), dtype=out_dtype)
    if layout.rows == 0:
        return dw
    row_start = 0
    for e_start in range(0, num_experts, MXFP8_MAX_SCALED_GROUPS):
        e_stop = min(e_start + MXFP8_MAX_SCALED_GROUPS, num_experts)
        chunk_segs = layout.segments[e_start:e_stop]
        chunk_rows = sum(chunk_segs)
        if chunk_rows == 0:
            continue
        row_stop = row_start + chunk_rows
        src_chunk = layout.src[row_start:row_stop]
        offs_chunk = layout.offs_pad[e_start:e_stop] - row_start
        xa_q, xa_s = _quantize_chunk_wgrad(x, src_chunk, chunk_segs)
        gb_q, gb_s = _quantize_chunk_wgrad(grad_out, src_chunk, chunk_segs)
        dw[e_start:e_stop] = F.scaled_grouped_mm(
            xa_q,
            gb_q.t(),
            scale_a=xa_s,
            scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=gb_s,
            scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            offs=offs_chunk,
            output_dtype=out_dtype,
        )
        row_start = row_stop
    return dw


def _mxfp8_grouped_fwd_sim(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Exact 1x32 MXFP8 simulated grouped forward ``[T, K] x [E, K, N] -> [T, N]``."""
    e = w.shape[0]
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    out = x.new_empty((x.shape[0], w.shape[2]), dtype=x.dtype)
    for g in range(e):
        s, end = starts[g], ends[g]
        if end == s:
            continue
        xg = mxfp8_roundtrip_2d(x[s:end])
        wg = mxfp8_roundtrip_2d(w[g].t().contiguous())
        out[s:end] = torch.matmul(xg, wg.t()).to(x.dtype)
    return out


def _mxfp8_grouped_bwd_sim(
    x: torch.Tensor,
    w: torch.Tensor,
    grad_out: torch.Tensor,
    offs: torch.Tensor,
    needs_x: bool,
    needs_w: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Exact 1x32 MXFP8 simulated grouped backward (dX and dW)."""
    e = w.shape[0]
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    dx = x.new_zeros(x.shape) if needs_x else None
    dw = w.new_zeros(w.shape) if needs_w else None
    for g in range(e):
        s, end = starts[g], ends[g]
        if end == s:
            continue
        gg = grad_out[s:end]
        if needs_x and dx is not None:
            gg_dq = mxfp8_roundtrip_2d(gg)
            wg_dq = mxfp8_roundtrip_2d(w[g].contiguous())
            dx[s:end] = torch.matmul(gg_dq, wg_dq.t()).to(x.dtype)
        if needs_w and dw is not None:
            xg_t_dq = mxfp8_roundtrip_2d(x[s:end].t().contiguous())
            gg_t_dq = mxfp8_roundtrip_2d(gg.t().contiguous())
            dw[g] = torch.matmul(xg_t_dq, gg_t_dq.t()).to(w.dtype)
    return dx, dw


class _MXFP8GroupedMMFn(torch.autograd.Function):
    """Blackwell native MXFP8 grouped GEMM (fwd, dX, dW) with exact CPU simulation fallback."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        offs: torch.Tensor,
        weight_cacheable: bool,
        recv_counts: tuple[int, ...] | None,
        use_native: bool,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        if use_native:
            layout = _layout_memo.get_or_build(offs_i32, x.shape[0], w.shape[0], recv_counts)
            a_q, a_s = quantize_mxfp8_grouped_rows_swizzled(x, layout.src)
            w_q, w_s = _get_cached_expert_weight(w, for_dgrad=False, cacheable=weight_cacheable)
            out_pad = _scaled_grouped_mm_chunked_2d3d(a_q, a_s, w_q.transpose(-2, -1), w_s, layout, x.dtype)
            out = out_pad.index_select(0, layout.dst) if x.shape[0] > 0 else out_pad
            ctx.layout = layout
        else:
            out = _mxfp8_grouped_fwd_sim(x, w, offs_i32)
            ctx.layout = None
        ctx.weight_cacheable = weight_cacheable
        ctx.use_native = use_native
        ctx.save_for_backward(x, w, offs_i32)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        global _WGRAD_2D2D_UNSUPPORTED
        x, w, offs_i32 = ctx.saved_tensors
        needs_x, needs_w = ctx.needs_input_grad[:2]
        if not ctx.use_native:
            dx, dw = _mxfp8_grouped_bwd_sim(x, w, grad_out, offs_i32, needs_x, needs_w)
            return dx, dw, None, None, None, None

        layout: _MXFP8GroupLayout = ctx.layout
        dx = dw = None
        if any(s == 0 for s in grad_out.stride()):
            grad_out = grad_out.contiguous() if grad_out.numel() > 0 else torch.empty_like(grad_out)

        if needs_x:
            g_q, g_s = quantize_mxfp8_grouped_rows_swizzled(grad_out, layout.src)
            wd_q, wd_s = _get_cached_expert_weight(w, for_dgrad=True, cacheable=ctx.weight_cacheable)
            dx_pad = _scaled_grouped_mm_chunked_2d3d(g_q, g_s, wd_q.transpose(-2, -1), wd_s, layout, x.dtype)
            dx = dx_pad.index_select(0, layout.dst) if x.shape[0] > 0 else dx_pad

        if needs_w:
            if not _WGRAD_2D2D_UNSUPPORTED:
                try:
                    dw = _scaled_grouped_mm_chunked_wgrad(x, grad_out, layout, w.shape[0], w.dtype)
                except (RuntimeError, NotImplementedError) as exc:
                    _WGRAD_2D2D_UNSUPPORTED = True
                    logger.warning(
                        "[gemma4] F.scaled_grouped_mm 2D x 2D MXFP8 wgrad rejected (%s); "
                        "latching BF16 F.grouped_mm for MoE wgrad while keeping fwd + dX in native MXFP8.",
                        exc,
                    )
                    _, dw = grouped_mm_grads(
                        x.to(torch.bfloat16), w.to(torch.bfloat16), grad_out.to(torch.bfloat16), offs_i32, False, True
                    )
                    if dw is not None:
                        dw = dw.to(w.dtype)
            else:
                _, dw = grouped_mm_grads(
                    x.to(torch.bfloat16), w.to(torch.bfloat16), grad_out.to(torch.bfloat16), offs_i32, False, True
                )
                if dw is not None:
                    dw = dw.to(w.dtype)

        return dx, dw, None, None, None, None


def mxfp8_grouped_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
    weight_cacheable: bool = True,
    recv_counts: tuple[int, ...] | None = None,
    simulate: bool = False,
) -> torch.Tensor:
    """Blackwell native MXFP8 MoE grouped GEMM (``[T, K] x [E, K, N]``) with exact 1x32 CPU simulation."""
    global _moe_active_logged
    if offs is None:
        return grouped_mm(mat_a, mat_b, offs=offs)
    k, n = mat_b.shape[1], mat_b.shape[2]
    use_native = (not simulate) and can_run_native_mxfp8_moe(mat_a, k, n)
    if not use_native and not simulate and mat_a.is_cuda:
        return grouped_mm(mat_a, mat_b, offs=offs)
    if use_native and not _moe_active_logged:
        _moe_active_logged = True
        logger.info(
            "[gemma4] Blackwell native MXFP8 MoE path active (F.scaled_grouped_mm BlockWise1x32 SWIZZLE_32_4_4, "
            "chunk_size=%d)",
            MXFP8_MAX_SCALED_GROUPS,
        )
    return _MXFP8GroupedMMFn.apply(mat_a, mat_b, offs, weight_cacheable, recv_counts, use_native)
