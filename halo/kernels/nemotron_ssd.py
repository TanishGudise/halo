"""Hybrid Strict-IEEE cuBLAS SGEMM + Pure-Triton Mamba-2 SSD chunk scan (forward + backward) with native ``seq_idx``.

Replaces the eager fp32 ``torch.einsum`` chunk scan in ``halo/models/families/nemotron_h.py`` on CUDA.
Key properties:
- Zero ``[B, C, Q, Q, H]`` HBM materialization (only group-shared ``[B, C, G, Q, Q]`` transient ``CB``/``dCB``).
- Under strict IEEE-754 (``auto`` / ``ieee``), routes all 8 non-triangular FP32 contractions (80.6% of IEEE FLOPs)
  through zero-broadcast group-batched ``torch.bmm`` with ``allow_tf32=False`` (Hopper cuBLAS SGEMM ~52-58 TFLOPS
  vs ~11.5 TFLOPS scalar-emulated Triton ``ieee`` ``tl.dot``), while keeping the 3 triangular intra-chunk
  contractions in 0-spill Triton kernels and the 2 pure-BF16 ``C @ B^T`` contractions on lossless BF16 Tensor Cores.
- Full fp32 state accumulation and inter-chunk state passing in registers/SRAM.
- Native per-document ``seq_idx`` reset inside intra-chunk causal masks, chunk-state emissions, and inter-chunk
  state passing (no host-synced document splitting/padding/concatenation).
- Zero ``tl.atomic_add`` across the entire forward and backward (per-chunk partials reduced deterministically).
- Works identically on SM90 (H100/H200) and SM100/SM103 (B200/B300) with 0 register spills.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag, env_str

NEMOTRON_TRITON_SSD_ENV = "HALO_NEMOTRON_TRITON_SSD"
NEMOTRON_SSD_PRECISION_ENV = "HALO_NEMOTRON_SSD_PRECISION"
NEMOTRON_SSD_CACHE_FWD_ENV = "HALO_NEMOTRON_SSD_CACHE_FWD"

_VALID_SSD_PRECISIONS = frozenset({"auto", "tf32", "ieee", "bf16"})
# Cache forward SSD intermediates (m_decay, b_fp32, c_fp32, x_scaled) for backward on >=100 GiB GPUs (H200/B200/B300)
# when <= 320 MiB/layer (~5.0 GiB across 23 Mamba-2 layers at T=4096), eliminating 115 backward Triton launches/step
# bit-identically while staying bounded on burst steps and leaving 80 GiB H100/A100 lean.
_SSD_FWD_CACHE_MIN_VRAM_GIB = 100.0
_SSD_FWD_CACHE_MAX_BYTES = 320 * 1024 * 1024


def nemotron_triton_ssd_enabled() -> bool:
    """Whether Nemotron-H's Mamba-2 chunk scan runs the pure-Triton SSD kernels on CUDA."""
    return env_flag(NEMOTRON_TRITON_SSD_ENV, True)


def nemotron_ssd_cache_fwd_enabled() -> bool:
    """Whether hybrid strict-IEEE Triton SSD caches forward intermediates (``m_decay``, ``b_fp32``, ``c_fp32``,
    ``x_scaled``) for backward when within the per-layer HBM cap, eliminating 115 backward recompute kernels/step
    bit-identically."""
    return env_flag(NEMOTRON_SSD_CACHE_FWD_ENV, True)


def _should_cache_ssd_fwd(device: torch.device, total_bytes: int) -> bool:
    if not nemotron_ssd_cache_fwd_enabled() or total_bytes > _SSD_FWD_CACHE_MAX_BYTES:
        return False
    if device.type == "cuda" and torch.cuda.is_available():
        total_gib = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
        return total_gib >= _SSD_FWD_CACHE_MIN_VRAM_GIB
    return True


def nemotron_ssd_precision() -> str:
    """Matmul precision mode for Nemotron-H's Triton SSD scan: ``auto`` (strict IEEE-754 ``ieee`` for all 10
    FP32-operand contractions, lossless ``tf32`` for the 2 pure-BF16 contractions ``C@B^T`` and ``dout@x^T``),
    ``ieee``, ``tf32``, or ``bf16``."""
    raw = env_str(NEMOTRON_SSD_PRECISION_ENV, "auto").strip().lower()
    if raw not in _VALID_SSD_PRECISIONS:
        raise ValueError(f"{NEMOTRON_SSD_PRECISION_ENV} must be one of {sorted(_VALID_SSD_PRECISIONS)}, got {raw!r}.")
    return raw


def _resolve_dot_mode(input_dtype: torch.dtype, precision: str | None = None) -> tuple[str, str, bool]:
    """Return ``(bf16_dot_prec, fp32_dot_prec, use_bf16_dot)`` for ``tl.dot``.

    Under ``auto``, pure-BF16 contractions (7-bit mantissa) use ``tf32`` (10-bit mantissa, zero input truncation),
    while all FP32-intermediate contractions use strict IEEE-754 ``ieee`` (23-bit mantissa, zero precision lowering
    relative to Halo's ``HALO_FP32_MATMUL_PRECISION=highest`` baseline)."""
    mode = nemotron_ssd_precision() if precision is None else precision
    if mode == "auto":
        bf16_prec = "ieee" if input_dtype == torch.float32 else "tf32"
        return bf16_prec, "ieee", False
    if mode == "bf16":
        return "tf32", "tf32", True
    return mode, mode, False


def _ensure_inner_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    """Avoid copying strided ``torch.split(..., dim=-1)`` slices when their innermost stride is already 1."""
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _block_size(dim: int, cap: int = 64) -> int:
    """Power-of-2 tile size in ``[16, cap]`` suitable for ``tl.dot``."""
    return min(cap, max(16, triton.next_power_of_2(dim)))


def _strict_ieee_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Strict IEEE-754 FP32 batched GEMM unconditionally enforcing ``allow_tf32=False`` on CUDA.

    Fast-paths straight to ``torch.bmm`` with zero mutation when Halo's ``HALO_FP32_MATMUL_PRECISION=highest``
    default is already active, and temporarily enforces ``highest`` + ``allow_tf32=False`` otherwise.
    """
    if a.is_cuda and (torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest"):
        prev_prec = torch.get_float32_matmul_precision()
        prev_allow = torch.backends.cuda.matmul.allow_tf32
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return torch.bmm(a, b)
        finally:
            torch.set_float32_matmul_precision(prev_prec)
            torch.backends.cuda.matmul.allow_tf32 = prev_allow
    return torch.bmm(a, b)


# ---------------------------------------------------------------------------
# Forward kernels
# ---------------------------------------------------------------------------


@triton.jit
def _ssd_cumsum_fwd_kernel(
    dt_ptr,
    a_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    da_cs_ptr,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    seq_len,
    n_chunks,
    dt_min,
    dt_max,
    CHUNK_SIZE: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    """Per ``(b, c, h)``: compute ``dt_eff`` (softplus + clamp) and chunk-local ``cumsum(A[h] * dt_eff)``."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    a_val = tl.load(a_ptr + pid_h).to(tl.float32)
    bias_val = tl.load(dt_bias_ptr + pid_h).to(tl.float32) if HAS_DT_BIAS else 0.0

    offs_q = tl.arange(0, BLOCK_Q)
    q_mask = offs_q < CHUNK_SIZE
    t = pid_c * CHUNK_SIZE + offs_q
    t_mask = q_mask & (t < seq_len)

    dt_raw = tl.load(
        dt_ptr + pid_b * stride_dt_b + t * stride_dt_l + pid_h * stride_dt_h,
        mask=t_mask,
        other=0.0,
    ).to(tl.float32)
    dt_biased = dt_raw + bias_val
    dt_sp = tl.where(dt_biased > 20.0, dt_biased, tl.log(1.0 + tl.exp(dt_biased))) if DT_SOFTPLUS else dt_biased
    dt_eff = tl.minimum(tl.maximum(dt_sp, dt_min), dt_max)
    dt_eff = tl.where(t_mask, dt_eff, 0.0)

    da = dt_eff * a_val
    da_cs = tl.cumsum(da, axis=0)

    out_base = (pid_b * tl.num_programs(1) + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    tl.store(dt_out_ptr + out_base + offs_q, dt_eff, mask=q_mask)
    tl.store(da_cs_ptr + out_base + offs_q, da_cs, mask=q_mask)


@triton.jit
def _ssd_bmm_chunk_fwd_kernel(
    c_ptr,
    b_ptr,
    cb_ptr,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    seq_len,
    n_chunks,
    state_size,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, g, m_tile, k_tile)``: lower-triangular ``CB[b, c, g, m, k] = sum_n C[m, n] * B[k, n]``."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_mk = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    num_k_tiles = tl.cdiv(CHUNK_SIZE, BLOCK_K)
    pid_m = pid_mk // num_k_tiles
    pid_k = pid_mk - pid_m * num_k_tiles

    # Skip strictly upper-triangular tiles (every k > every m).
    if pid_k * BLOCK_K > (pid_m + 1) * BLOCK_M - 1:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    t_m = pid_c * CHUNK_SIZE + offs_m
    t_k = pid_c * CHUNK_SIZE + offs_k
    mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)
    mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    c_base = pid_b * stride_c_b + pid_g * stride_c_g
    b_base = pid_b * stride_b_b + pid_g * stride_b_g

    for n_start in range(0, state_size, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < state_size
        c_tile = tl.load(
            c_ptr + c_base + t_m[:, None] * stride_c_l + offs_n[None, :] * stride_c_n,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )
        b_tile = tl.load(
            b_ptr + b_base + t_k[:, None] * stride_b_l + offs_n[None, :] * stride_b_n,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc += tl.dot(c_tile.to(tl.bfloat16), tl.trans(b_tile.to(tl.bfloat16)), out_dtype=tl.float32)
        else:
            acc += tl.dot(
                c_tile.to(tl.float32),
                tl.trans(b_tile.to(tl.float32)),
                input_precision=INPUT_PRECISION,
                out_dtype=tl.float32,
            )

    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    tl.store(
        cb_ptr + cb_base + offs_m[:, None] * stride_cb_m + offs_k[None, :] * stride_cb_k,
        acc,
        mask=(offs_m[:, None] < CHUNK_SIZE) & (offs_k[None, :] < CHUNK_SIZE),
    )


@triton.jit
def _ssd_chunk_state_fwd_kernel(
    x_ptr,
    b_ptr,
    dt_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    states_ptr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_seq_b,
    stride_seq_l,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    seq_len,
    n_chunks,
    head_dim,
    state_size,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, h, p_tile, n_tile)``: chunk final state ``sum_k exp(dA_end - dA_k) * dt_k * x_k * B_k^T``."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_pn = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP

    num_n_tiles = tl.cdiv(state_size, BLOCK_N)
    pid_p = pid_pn // num_n_tiles
    pid_n = pid_pn - pid_p * num_n_tiles

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < head_dim
    mask_n = offs_n < state_size

    da_base = (pid_b * tl.num_programs(1) + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_end = tl.load(da_cs_ptr + da_base + CHUNK_SIZE - 1)

    if HAS_SEQ_IDX:
        last_t = tl.minimum((pid_c + 1) * CHUNK_SIZE - 1, seq_len - 1)
        last_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_t * stride_seq_l)
    else:
        last_seq = 0

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    b_base = pid_b * stride_b_b + pid_g * stride_b_g

    for k_start in range(0, CHUNK_SIZE, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        t_k = pid_c * CHUNK_SIZE + offs_k
        mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)

        dt_k = tl.load(dt_ptr + da_base + offs_k, mask=mask_k, other=0.0)
        da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-1)
            valid_k = mask_k & (seq_k == last_seq)
        else:
            valid_k = mask_k

        scale_k = tl.where(valid_k, tl.exp(tl.where(valid_k, da_end - da_k, -1e9)) * dt_k, 0.0)

        x_tile = tl.load(
            x_ptr + x_base + t_k[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
            mask=valid_k[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        x_scaled = x_tile * scale_k[:, None]

        b_tile = tl.load(
            b_ptr + b_base + t_k[:, None] * stride_b_l + offs_n[None, :] * stride_b_n,
            mask=valid_k[:, None] & mask_n[None, :],
            other=0.0,
        )

        if USE_BF16_DOT:
            acc += tl.dot(tl.trans(x_scaled.to(tl.bfloat16)), b_tile.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc += tl.dot(
                tl.trans(x_scaled),
                b_tile.to(tl.float32),
                input_precision=INPUT_PRECISION,
                out_dtype=tl.float32,
            )

    st_base = pid_b * stride_st_b + pid_c * stride_st_c + pid_h * stride_st_h
    tl.store(
        states_ptr + st_base + offs_p[:, None] * stride_st_p + offs_n[None, :] * stride_st_n,
        acc,
        mask=mask_p[:, None] & mask_n[None, :],
    )


@triton.jit
def _ssd_state_passing_fwd_kernel(
    states_ptr,
    da_cs_ptr,
    init_states_ptr,
    seq_idx_ptr,
    prev_states_ptr,
    final_states_ptr,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_init_b,
    stride_init_h,
    stride_seq_b,
    stride_seq_l,
    stride_final_b,
    stride_final_h,
    seq_len,
    n_chunks,
    n_heads,
    dim_pn,
    CHUNK_SIZE: tl.constexpr,
    HAS_INIT_STATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    RETURN_FINAL_STATE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Sequential fp32 inter-chunk state scan over ``c = 0..n_chunks-1`` with exact ``seq_idx`` document resets."""
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_b = pid_bh // n_heads
    pid_h = pid_bh - pid_b * n_heads

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim_pn

    if HAS_INIT_STATES:
        state = tl.load(
            init_states_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_D,), dtype=tl.float32)

    da_bh_base = (pid_b * n_heads + pid_h) * n_chunks * CHUNK_SIZE
    st_bh_base = pid_b * stride_st_b + pid_h * stride_st_h

    for c in range(n_chunks):
        if HAS_SEQ_IDX and c > 0:
            prev_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c * CHUNK_SIZE - 1) * stride_seq_l)
            cur_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c * CHUNK_SIZE) * stride_seq_l)
            state = tl.where(cur_seq == prev_seq, state, 0.0)

        tl.store(prev_states_ptr + st_bh_base + c * stride_st_c + offs_d, state, mask=mask_d)

        chunk_st = tl.load(states_ptr + st_bh_base + c * stride_st_c + offs_d, mask=mask_d, other=0.0)
        da_end = tl.load(da_cs_ptr + da_bh_base + c * CHUNK_SIZE + CHUNK_SIZE - 1)

        if HAS_SEQ_IDX:
            start_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c * CHUNK_SIZE) * stride_seq_l)
            end_t = tl.minimum((c + 1) * CHUNK_SIZE - 1, seq_len - 1)
            end_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + end_t * stride_seq_l)
            decay = tl.where(end_seq == start_seq, tl.exp(da_end), 0.0)
        else:
            decay = tl.exp(da_end)

        state = decay * state + chunk_st

    if RETURN_FINAL_STATE:
        tl.store(
            final_states_ptr + pid_b * stride_final_b + pid_h * stride_final_h + offs_d,
            state,
            mask=mask_d,
        )


@triton.jit
def _ssd_chunk_scan_fwd_kernel(
    x_ptr,
    cb_ptr,
    c_ptr,
    prev_states_ptr,
    dt_ptr,
    da_cs_ptr,
    d_ptr,
    seq_idx_ptr,
    out_ptr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    seq_len,
    n_chunks,
    head_dim,
    state_size,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, h, m_tile, p_tile)``: fused ``y_off + y_diag + D * x`` with zero ``[B, C, Q, Q, H]`` HBM."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_mp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP

    num_p_tiles = tl.cdiv(head_dim, BLOCK_P)
    pid_m = pid_mp // num_p_tiles
    pid_p = pid_mp - pid_m * num_p_tiles

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_m = pid_c * CHUNK_SIZE + offs_m
    mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)
    mask_p = offs_p < head_dim

    da_base = (pid_b * tl.num_programs(1) + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=mask_m, other=0.0)

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * CHUNK_SIZE) * stride_seq_l)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
        off_mask_m = mask_m & (seq_m == seq_start)
    else:
        seq_m = offs_m * 0
        off_mask_m = mask_m

    # 1. Off-chunk state contribution: exp(dA_m) * (C_m @ prev_state^T)
    acc_off = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
    c_base = pid_b * stride_c_b + pid_g * stride_c_g
    st_base = pid_b * stride_st_b + pid_c * stride_st_c + pid_h * stride_st_h
    for n_start in range(0, state_size, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < state_size
        c_tile = tl.load(
            c_ptr + c_base + t_m[:, None] * stride_c_l + offs_n[None, :] * stride_c_n,
            mask=off_mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )
        st_tile = tl.load(
            prev_states_ptr + st_base + offs_p[:, None] * stride_st_p + offs_n[None, :] * stride_st_n,
            mask=mask_p[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc_off += tl.dot(c_tile.to(tl.bfloat16), tl.trans(st_tile.to(tl.bfloat16)), out_dtype=tl.float32)
        else:
            acc_off += tl.dot(
                c_tile.to(tl.float32),
                tl.trans(st_tile),
                input_precision=INPUT_PRECISION,
                out_dtype=tl.float32,
            )

    off_scale = tl.where(off_mask_m, tl.exp(tl.where(off_mask_m, da_m, -1e9)), 0.0)
    acc = acc_off * off_scale[:, None]

    # 2. Intra-chunk causal diagonal contribution: sum_{k <= m} (CB * exp(dA_m - dA_k) * dt_k) @ x_k
    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    k_limit = tl.minimum((pid_m + 1) * BLOCK_M, CHUNK_SIZE)

    for k_start in range(0, k_limit, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        t_k = pid_c * CHUNK_SIZE + offs_k
        mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)

        cb_tile = tl.load(
            cb_ptr + cb_base + offs_m[:, None] * stride_cb_m + offs_k[None, :] * stride_cb_k,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)
        dt_k = tl.load(dt_ptr + da_base + offs_k, mask=mask_k, other=0.0)

        causal_mask = (offs_k[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_k[None, :]
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-2)
            causal_mask = causal_mask & (seq_m[:, None] == seq_k[None, :])

        decay = tl.where(causal_mask, tl.exp(tl.where(causal_mask, da_m[:, None] - da_k[None, :], -1e9)), 0.0)
        m_tile = cb_tile * decay * dt_k[None, :]

        x_tile = tl.load(
            x_ptr + x_base + t_k[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
            mask=mask_k[:, None] & mask_p[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc += tl.dot(m_tile.to(tl.bfloat16), x_tile.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc += tl.dot(m_tile, x_tile.to(tl.float32), input_precision=INPUT_PRECISION, out_dtype=tl.float32)

    # 3. Residual D * x
    d_val = tl.load(d_ptr + pid_h).to(tl.float32)
    x_m = tl.load(
        x_ptr + x_base + t_m[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
        mask=mask_m[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    acc += d_val * x_m

    o_base = pid_b * stride_o_b + pid_h * stride_o_h
    tl.store(
        out_ptr + o_base + t_m[:, None] * stride_o_l + offs_p[None, :] * stride_o_p,
        acc,
        mask=mask_m[:, None] & mask_p[None, :],
    )


# ---------------------------------------------------------------------------
# Backward kernels
# ---------------------------------------------------------------------------


@triton.jit
def _ssd_bwd_dprev_states_kernel(
    dout_ptr,
    c_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dprev_local_ptr,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_seq_b,
    stride_seq_l,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    seq_len,
    n_chunks,
    head_dim,
    state_size,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, h, p_tile, n_tile)``: ``dprev_local = sum_m mask_start[m] * exp(dA_m) * dout_m * C_m^T``."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_pn = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP

    num_n_tiles = tl.cdiv(state_size, BLOCK_N)
    pid_p = pid_pn // num_n_tiles
    pid_n = pid_pn - pid_p * num_n_tiles

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_p = offs_p < head_dim
    mask_n = offs_n < state_size

    da_base = (pid_b * tl.num_programs(1) + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * CHUNK_SIZE) * stride_seq_l) if HAS_SEQ_IDX else 0

    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    do_base = pid_b * stride_do_b + pid_h * stride_do_h
    c_base = pid_b * stride_c_b + pid_g * stride_c_g

    for m_start in range(0, CHUNK_SIZE, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        t_m = pid_c * CHUNK_SIZE + offs_m
        mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)

        if HAS_SEQ_IDX:
            seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
            valid_m = mask_m & (seq_m == seq_start)
        else:
            valid_m = mask_m

        da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=valid_m, other=0.0)
        scale_m = tl.where(valid_m, tl.exp(tl.where(valid_m, da_m, -1e9)), 0.0)

        do_tile = tl.load(
            dout_ptr + do_base + t_m[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
            mask=valid_m[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        do_scaled = do_tile * scale_m[:, None]

        c_tile = tl.load(
            c_ptr + c_base + t_m[:, None] * stride_c_l + offs_n[None, :] * stride_c_n,
            mask=valid_m[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc += tl.dot(tl.trans(do_scaled.to(tl.bfloat16)), c_tile.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc += tl.dot(
                tl.trans(do_scaled),
                c_tile.to(tl.float32),
                input_precision=INPUT_PRECISION,
                out_dtype=tl.float32,
            )

    st_base = pid_b * stride_st_b + pid_c * stride_st_c + pid_h * stride_st_h
    tl.store(
        dprev_local_ptr + st_base + offs_p[:, None] * stride_st_p + offs_n[None, :] * stride_st_n,
        acc,
        mask=mask_p[:, None] & mask_n[None, :],
    )


@triton.jit
def _ssd_state_passing_bwd_kernel(
    prev_states_ptr,
    dprev_local_ptr,
    da_cs_ptr,
    dfinal_states_ptr,
    seq_idx_ptr,
    dchunk_states_ptr,
    dda_end_partial_ptr,
    dinit_states_ptr,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_final_b,
    stride_final_h,
    stride_seq_b,
    stride_seq_l,
    stride_init_b,
    stride_init_h,
    seq_len,
    n_chunks,
    n_heads,
    dim_pn,
    n_d_tiles,
    CHUNK_SIZE: tl.constexpr,
    HAS_DFINAL_STATES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_DINIT_STATES: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Reverse fp32 state-passing scan over ``c = n_chunks-1 .. 0``. Writes ``dchunk_states`` and per-tile
    ``dda_end_partial`` (summed over ``d_tiles`` on host/PyTorch with zero atomics)."""
    pid_bh = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_b = pid_bh // n_heads
    pid_h = pid_bh - pid_b * n_heads

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim_pn

    if HAS_DFINAL_STATES:
        grad_out = tl.load(
            dfinal_states_ptr + pid_b * stride_final_b + pid_h * stride_final_h + offs_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    else:
        grad_out = tl.zeros((BLOCK_D,), dtype=tl.float32)

    da_bh_base = (pid_b * n_heads + pid_h) * n_chunks * CHUNK_SIZE
    st_bh_base = pid_b * stride_st_b + pid_h * stride_st_h

    for rev_c in range(n_chunks):
        c = n_chunks - 1 - rev_c
        tl.store(dchunk_states_ptr + st_bh_base + c * stride_st_c + offs_d, grad_out, mask=mask_d)

        prev_st = tl.load(prev_states_ptr + st_bh_base + c * stride_st_c + offs_d, mask=mask_d, other=0.0)
        dprev_loc = tl.load(dprev_local_ptr + st_bh_base + c * stride_st_c + offs_d, mask=mask_d, other=0.0)
        da_end = tl.load(da_cs_ptr + da_bh_base + c * CHUNK_SIZE + CHUNK_SIZE - 1)

        if HAS_SEQ_IDX:
            start_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c * CHUNK_SIZE) * stride_seq_l)
            end_t = tl.minimum((c + 1) * CHUNK_SIZE - 1, seq_len - 1)
            end_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + end_t * stride_seq_l)
            decay = tl.where(end_seq == start_seq, tl.exp(da_end), 0.0)
        else:
            decay = tl.exp(da_end)

        dda_tile = tl.sum(grad_out * prev_st * decay, axis=0)
        partial_idx = ((pid_b * n_chunks + c) * n_heads + pid_h) * n_d_tiles + pid_d
        tl.store(dda_end_partial_ptr + partial_idx, dda_tile)

        dprev_tot = dprev_loc + decay * grad_out
        if c > 0:
            if HAS_SEQ_IDX:
                prev_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c * CHUNK_SIZE - 1) * stride_seq_l)
                cur_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (c * CHUNK_SIZE) * stride_seq_l)
                grad_out = tl.where(cur_seq == prev_seq, dprev_tot, 0.0)
            else:
                grad_out = dprev_tot
        else:
            if HAS_DINIT_STATES:
                tl.store(
                    dinit_states_ptr + pid_b * stride_init_b + pid_h * stride_init_h + offs_d,
                    dprev_tot,
                    mask=mask_d,
                )


@triton.jit
def _ssd_bwd_dcb_kernel(
    dout_ptr,
    x_ptr,
    dt_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dcb_ptr,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_seq_b,
    stride_seq_l,
    stride_dcb_b,
    stride_dcb_c,
    stride_dcb_g,
    stride_dcb_m,
    stride_dcb_k,
    seq_len,
    n_chunks,
    n_heads,
    head_dim,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, g, m_tile, k_tile)``: lower-triangular ``dCB[b, c, g, m, k]`` summed over heads in group ``g``."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_mk = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    num_k_tiles = tl.cdiv(CHUNK_SIZE, BLOCK_K)
    pid_m = pid_mk // num_k_tiles
    pid_k = pid_mk - pid_m * num_k_tiles

    if pid_k * BLOCK_K > (pid_m + 1) * BLOCK_M - 1:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    t_m = pid_c * CHUNK_SIZE + offs_m
    t_k = pid_c * CHUNK_SIZE + offs_k
    mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)
    mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)

    causal_mask = (offs_k[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_k[None, :]
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-2)
        causal_mask = causal_mask & (seq_m[:, None] == seq_k[None, :])

    dcb_acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    for h_off in range(HEADS_PER_GROUP):
        h = pid_g * HEADS_PER_GROUP + h_off
        da_base = (pid_b * n_heads + h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
        da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=mask_m, other=0.0)
        da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)
        dt_k = tl.load(dt_ptr + da_base + offs_k, mask=mask_k, other=0.0)

        do_x = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        do_base = pid_b * stride_do_b + h * stride_do_h
        x_base = pid_b * stride_x_b + h * stride_x_h
        for p_start in range(0, head_dim, BLOCK_P):
            offs_p = p_start + tl.arange(0, BLOCK_P)
            mask_p = offs_p < head_dim
            do_tile = tl.load(
                dout_ptr + do_base + t_m[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
                mask=mask_m[:, None] & mask_p[None, :],
                other=0.0,
            )
            x_tile = tl.load(
                x_ptr + x_base + t_k[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
                mask=mask_k[:, None] & mask_p[None, :],
                other=0.0,
            )
            if USE_BF16_DOT:
                do_x += tl.dot(do_tile.to(tl.bfloat16), tl.trans(x_tile.to(tl.bfloat16)), out_dtype=tl.float32)
            else:
                do_x += tl.dot(
                    do_tile.to(tl.float32),
                    tl.trans(x_tile.to(tl.float32)),
                    input_precision=INPUT_PRECISION,
                    out_dtype=tl.float32,
                )

        decay = tl.where(causal_mask, tl.exp(tl.where(causal_mask, da_m[:, None] - da_k[None, :], -1e9)), 0.0)
        dcb_acc += do_x * decay * dt_k[None, :]

    dcb_base = pid_b * stride_dcb_b + pid_c * stride_dcb_c + pid_g * stride_dcb_g
    tl.store(
        dcb_ptr + dcb_base + offs_m[:, None] * stride_dcb_m + offs_k[None, :] * stride_dcb_k,
        dcb_acc,
        mask=(offs_m[:, None] < CHUNK_SIZE) & (offs_k[None, :] < CHUNK_SIZE),
    )


@triton.jit
def _ssd_bwd_dx_partials_kernel(
    x_ptr,
    dout_ptr,
    out_ptr,
    cb_ptr,
    b_ptr,
    dchunk_states_ptr,
    dt_ptr,
    da_cs_ptr,
    d_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_direct_ptr,
    dda_pos_ptr,
    dd_partial_ptr,
    dda_state_end_ptr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_dx_b,
    stride_dx_l,
    stride_dx_h,
    stride_dx_p,
    seq_len,
    n_chunks,
    n_heads,
    head_dim,
    state_size,
    n_p_tiles,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, h, k_tile, p_tile)``: computes ``dx[k, p]`` and per-p-tile reductions for ``ddt_direct``,
    ``dda_pos``, ``dD``, and ``dda_state_end`` (zero atomics)."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_kp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP

    pid_k = pid_kp // n_p_tiles
    pid_p = pid_kp - pid_k * n_p_tiles

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_k = pid_c * CHUNK_SIZE + offs_k
    mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)
    mask_p = offs_p < head_dim

    da_base = (pid_b * n_heads + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)
    dt_k = tl.load(dt_ptr + da_base + offs_k, mask=mask_k, other=0.0)
    da_end = tl.load(da_cs_ptr + da_base + CHUNK_SIZE - 1)

    if HAS_SEQ_IDX:
        last_t = tl.minimum((pid_c + 1) * CHUNK_SIZE - 1, seq_len - 1)
        last_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_t * stride_seq_l)
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-1)
        end_mask_k = mask_k & (seq_k == last_seq)
    else:
        seq_k = offs_k * 0
        end_mask_k = mask_k

    # 1. dx_no_dt starts with dx_state_no_dt = mask_end[k] * exp(dA_end - dA_k) * (B_k @ dchunk_states^T)
    dx_no_dt = tl.zeros((BLOCK_K, BLOCK_P), dtype=tl.float32)
    b_base = pid_b * stride_b_b + pid_g * stride_b_g
    st_base = pid_b * stride_st_b + pid_c * stride_st_c + pid_h * stride_st_h
    for n_start in range(0, state_size, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < state_size
        b_tile = tl.load(
            b_ptr + b_base + t_k[:, None] * stride_b_l + offs_n[None, :] * stride_b_n,
            mask=end_mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        dst_tile = tl.load(
            dchunk_states_ptr + st_base + offs_p[:, None] * stride_st_p + offs_n[None, :] * stride_st_n,
            mask=mask_p[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            dx_no_dt += tl.dot(b_tile.to(tl.bfloat16), tl.trans(dst_tile.to(tl.bfloat16)), out_dtype=tl.float32)
        else:
            dx_no_dt += tl.dot(
                b_tile.to(tl.float32),
                tl.trans(dst_tile),
                input_precision=INPUT_PRECISION,
                out_dtype=tl.float32,
            )

    end_scale = tl.where(end_mask_k, tl.exp(tl.where(end_mask_k, da_end - da_k, -1e9)), 0.0)
    dx_no_dt = dx_no_dt * end_scale[:, None]

    # Compute dda_state_end immediately while only dx_state_no_dt is in dx_no_dt (avoids a second [BK, BP] tile).
    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    x_k = tl.load(
        x_ptr + x_base + t_k[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    dda_st_part = tl.sum((dx_no_dt * dt_k[:, None]) * x_k)

    # 2. Accumulate dx_diag_no_dt[k, p] directly into dx_no_dt
    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    do_base = pid_b * stride_do_b + pid_h * stride_do_h
    m_start_tile = (pid_k * BLOCK_K // BLOCK_M) * BLOCK_M

    for m_start in range(m_start_tile, CHUNK_SIZE, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        t_m = pid_c * CHUNK_SIZE + offs_m
        mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)

        # Load CB^T as [BLOCK_K, BLOCK_M] directly by indexing (m, k) transposed.
        cb_t = tl.load(
            cb_ptr + cb_base + offs_m[None, :] * stride_cb_m + offs_k[:, None] * stride_cb_k,
            mask=mask_k[:, None] & mask_m[None, :],
            other=0.0,
        )
        da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=mask_m, other=0.0)

        causal_mask = (offs_k[:, None] <= offs_m[None, :]) & mask_k[:, None] & mask_m[None, :]
        if HAS_SEQ_IDX:
            seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-2)
            causal_mask = causal_mask & (seq_k[:, None] == seq_m[None, :])

        decay = tl.where(causal_mask, tl.exp(tl.where(causal_mask, da_m[None, :] - da_k[:, None], -1e9)), 0.0)
        w_km = cb_t * decay

        do_tile = tl.load(
            dout_ptr + do_base + t_m[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
            mask=mask_m[:, None] & mask_p[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            dx_no_dt += tl.dot(w_km.to(tl.bfloat16), do_tile.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            dx_no_dt += tl.dot(w_km, do_tile.to(tl.float32), input_precision=INPUT_PRECISION, out_dtype=tl.float32)

    # 3. Load dout_k, out_k, D_h and write dx + reductions
    d_val = tl.load(d_ptr + pid_h).to(tl.float32)
    o_base = pid_b * stride_o_b + pid_h * stride_o_h

    do_k = tl.load(
        dout_ptr + do_base + t_k[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    out_k = tl.load(
        out_ptr + o_base + t_k[:, None] * stride_o_l + offs_p[None, :] * stride_o_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)

    dx_k = d_val * do_k + dt_k[:, None] * dx_no_dt
    dx_base = pid_b * stride_dx_b + pid_h * stride_dx_h
    tl.store(
        dx_ptr + dx_base + t_k[:, None] * stride_dx_l + offs_p[None, :] * stride_dx_p,
        dx_k.to(dx_ptr.dtype.element_ty),
        mask=mask_k[:, None] & mask_p[None, :],
    )

    # Per-p-tile partial reductions along P (no atomics).
    ddt_dir_k = tl.sum(dx_no_dt * x_k, axis=1)
    dda_pos_k = tl.sum(do_k * (out_k - d_val * x_k), axis=1)
    dd_part = tl.sum(do_k * x_k)

    # Store [B, H, C, n_p_tiles, Q] partials for ddt_direct and dda_pos.
    q_part_base = ((pid_b * n_heads + pid_h) * n_chunks + pid_c) * n_p_tiles * CHUNK_SIZE + pid_p * CHUNK_SIZE
    tl.store(ddt_direct_ptr + q_part_base + offs_k, tl.where(mask_k, ddt_dir_k, 0.0), mask=offs_k < CHUNK_SIZE)
    tl.store(dda_pos_ptr + q_part_base + offs_k, tl.where(mask_k, dda_pos_k, 0.0), mask=offs_k < CHUNK_SIZE)

    # Store [B, C, H, n_k_tiles, n_p_tiles] partials for dD and dda_state_end.
    num_k_tiles = tl.cdiv(CHUNK_SIZE, BLOCK_K)
    kp_idx = (((pid_b * n_chunks + pid_c) * n_heads + pid_h) * num_k_tiles + pid_k) * n_p_tiles + pid_p
    tl.store(dd_partial_ptr + kp_idx, dd_part)
    tl.store(dda_state_end_ptr + kp_idx, dda_st_part)


@triton.jit
def _ssd_bwd_ddt_da_kernel(
    dt_raw_ptr,
    dt_eff_ptr,
    a_ptr,
    dt_bias_ptr,
    ddt_direct_ptr,
    dda_pos_ptr,
    dda_end_total_ptr,
    ddt_out_ptr,
    da_partial_ptr,
    ddt_bias_partial_ptr,
    stride_dt_b,
    stride_dt_l,
    stride_dt_h,
    stride_ddt_b,
    stride_ddt_l,
    stride_ddt_h,
    seq_len,
    n_chunks,
    n_heads,
    dt_min,
    dt_max,
    CHUNK_SIZE: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    """Per ``(b, c, h)``: combine ``ddA_cs``, reverse-cumsum into ``da``, compute ``ddt`` and per-chunk ``dA``/``ddt_bias``."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    a_val = tl.load(a_ptr + pid_h).to(tl.float32)
    bias_val = tl.load(dt_bias_ptr + pid_h).to(tl.float32) if HAS_DT_BIAS else 0.0

    offs_q = tl.arange(0, BLOCK_Q)
    q_mask = offs_q < CHUNK_SIZE
    t = pid_c * CHUNK_SIZE + offs_q
    t_mask = q_mask & (t < seq_len)

    bhc_base = ((pid_b * n_heads + pid_h) * n_chunks + pid_c) * CHUNK_SIZE
    dt_eff = tl.load(dt_eff_ptr + bhc_base + offs_q, mask=q_mask, other=0.0)
    ddt_dir = tl.load(ddt_direct_ptr + bhc_base + offs_q, mask=q_mask, other=0.0)
    dda_pos = tl.load(dda_pos_ptr + bhc_base + offs_q, mask=q_mask, other=0.0)
    dda_end = tl.load(dda_end_total_ptr + (pid_b * n_chunks + pid_c) * n_heads + pid_h)

    dda_cs = tl.where(t_mask, dda_pos - dt_eff * ddt_dir, 0.0)
    dda_cs = tl.where(offs_q == CHUNK_SIZE - 1, dda_cs + dda_end, dda_cs)

    # Reverse cumsum: da[q] = sum_{j=q..CHUNK_SIZE-1} dda_cs[j] = total - cumsum(dda_cs) + dda_cs
    total_dda = tl.sum(dda_cs, axis=0)
    da_grad = total_dda - tl.cumsum(dda_cs, axis=0) + dda_cs

    da_part = tl.sum(tl.where(t_mask, da_grad * dt_eff, 0.0), axis=0)
    ddt_eff = ddt_dir + da_grad * a_val

    dt_raw = tl.load(
        dt_raw_ptr + pid_b * stride_dt_b + t * stride_dt_l + pid_h * stride_dt_h,
        mask=t_mask,
        other=0.0,
    ).to(tl.float32)
    dt_biased = dt_raw + bias_val
    if DT_SOFTPLUS:
        dt_sp = tl.where(dt_biased > 20.0, dt_biased, tl.log(1.0 + tl.exp(dt_biased)))
        sp_grad = tl.sigmoid(dt_biased)
    else:
        dt_sp = dt_biased
        sp_grad = 1.0

    clamp_mask = (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_val = tl.where(t_mask & clamp_mask, ddt_eff * sp_grad, 0.0)

    tl.store(
        ddt_out_ptr + pid_b * stride_ddt_b + t * stride_ddt_l + pid_h * stride_ddt_h,
        ddt_val.to(ddt_out_ptr.dtype.element_ty),
        mask=t_mask,
    )
    bch_idx = (pid_b * n_chunks + pid_c) * n_heads + pid_h
    tl.store(da_partial_ptr + bch_idx, da_part)
    if HAS_DT_BIAS:
        tl.store(ddt_bias_partial_ptr + bch_idx, tl.sum(ddt_val, axis=0))


@triton.jit
def _ssd_bwd_dc_kernel(
    dcb_ptr,
    b_ptr,
    dout_ptr,
    prev_states_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dc_ptr,
    stride_dcb_b,
    stride_dcb_c,
    stride_dcb_g,
    stride_dcb_m,
    stride_dcb_k,
    stride_b_b,
    stride_b_l,
    stride_b_g,
    stride_b_n,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_dc_b,
    stride_dc_l,
    stride_dc_g,
    stride_dc_n,
    seq_len,
    n_chunks,
    n_heads,
    head_dim,
    state_size,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, g, q_tile, n_tile)``: computes ``dC[q, n]`` summing over heads in group ``g`` (zero atomics)."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_qn = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    num_n_tiles = tl.cdiv(state_size, BLOCK_N)
    pid_q = pid_qn // num_n_tiles
    pid_n = pid_qn - pid_q * num_n_tiles

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    t_q = pid_c * CHUNK_SIZE + offs_q
    mask_q = (offs_q < CHUNK_SIZE) & (t_q < seq_len)
    mask_n = offs_n < state_size

    dcb_base = pid_b * stride_dcb_b + pid_c * stride_dcb_c + pid_g * stride_dcb_g
    b_base = pid_b * stride_b_b + pid_g * stride_b_g
    dc_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)

    # 1. Diagonal dC[q, n] = sum_{k <= q} dCB[q, k] @ B[k, n]
    k_limit = tl.minimum((pid_q + 1) * BLOCK_Q, CHUNK_SIZE)
    for k_start in range(0, k_limit, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        t_k = pid_c * CHUNK_SIZE + offs_k
        mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)
        dcb_tile = tl.load(
            dcb_ptr + dcb_base + offs_q[:, None] * stride_dcb_m + offs_k[None, :] * stride_dcb_k,
            mask=(offs_k[None, :] <= offs_q[:, None]) & mask_q[:, None] & mask_k[None, :],
            other=0.0,
        )
        b_tile = tl.load(
            b_ptr + b_base + t_k[:, None] * stride_b_l + offs_n[None, :] * stride_b_n,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            dc_acc += tl.dot(dcb_tile.to(tl.bfloat16), b_tile.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            dc_acc += tl.dot(dcb_tile, b_tile.to(tl.float32), input_precision=INPUT_PRECISION, out_dtype=tl.float32)

    # 2. Off-chunk dC summed over heads in group g
    if HAS_SEQ_IDX:
        start_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * CHUNK_SIZE) * stride_seq_l)
        seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_q * stride_seq_l, mask=mask_q, other=-1)
        off_mask_q = mask_q & (seq_q == start_seq)
    else:
        off_mask_q = mask_q

    for h_off in range(HEADS_PER_GROUP):
        h = pid_g * HEADS_PER_GROUP + h_off
        da_base = (pid_b * n_heads + h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
        da_q = tl.load(da_cs_ptr + da_base + offs_q, mask=mask_q, other=0.0)
        off_scale = tl.where(off_mask_q, tl.exp(tl.where(off_mask_q, da_q, -1e9)), 0.0)

        do_base = pid_b * stride_do_b + h * stride_do_h
        st_base = pid_b * stride_st_b + pid_c * stride_st_c + h * stride_st_h
        for p_start in range(0, head_dim, BLOCK_P):
            offs_p = p_start + tl.arange(0, BLOCK_P)
            mask_p = offs_p < head_dim
            do_tile = tl.load(
                dout_ptr + do_base + t_q[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
                mask=off_mask_q[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            prev_st = tl.load(
                prev_states_ptr + st_base + offs_p[:, None] * stride_st_p + offs_n[None, :] * stride_st_n,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            do_scaled = do_tile * off_scale[:, None]
            if USE_BF16_DOT:
                dc_acc += tl.dot(do_scaled.to(tl.bfloat16), prev_st.to(tl.bfloat16), out_dtype=tl.float32)
            else:
                dc_acc += tl.dot(do_scaled, prev_st, input_precision=INPUT_PRECISION, out_dtype=tl.float32)

    dc_base = pid_b * stride_dc_b + pid_g * stride_dc_g
    tl.store(
        dc_ptr + dc_base + t_q[:, None] * stride_dc_l + offs_n[None, :] * stride_dc_n,
        dc_acc.to(dc_ptr.dtype.element_ty),
        mask=mask_q[:, None] & mask_n[None, :],
    )


@triton.jit
def _ssd_bwd_db_kernel(
    dcb_ptr,
    c_ptr,
    x_ptr,
    dchunk_states_ptr,
    dt_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    db_ptr,
    stride_dcb_b,
    stride_dcb_c,
    stride_dcb_g,
    stride_dcb_m,
    stride_dcb_k,
    stride_c_b,
    stride_c_l,
    stride_c_g,
    stride_c_n,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_st_b,
    stride_st_c,
    stride_st_h,
    stride_st_p,
    stride_st_n,
    stride_seq_b,
    stride_seq_l,
    stride_db_b,
    stride_db_l,
    stride_db_g,
    stride_db_n,
    seq_len,
    n_chunks,
    n_heads,
    head_dim,
    state_size,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, g, q_tile, n_tile)``: computes ``dB[q, n]`` summing over heads in group ``g`` (zero atomics)."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_qn = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    num_n_tiles = tl.cdiv(state_size, BLOCK_N)
    pid_q = pid_qn // num_n_tiles
    pid_n = pid_qn - pid_q * num_n_tiles

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    t_q = pid_c * CHUNK_SIZE + offs_q
    mask_q = (offs_q < CHUNK_SIZE) & (t_q < seq_len)
    mask_n = offs_n < state_size

    dcb_base = pid_b * stride_dcb_b + pid_c * stride_dcb_c + pid_g * stride_dcb_g
    c_base = pid_b * stride_c_b + pid_g * stride_c_g
    db_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)

    # 1. Diagonal dB[q, n] = sum_{m >= q} dCB[m, q] @ C[m, n]
    m_start_tile = (pid_q * BLOCK_Q // BLOCK_K) * BLOCK_K
    for m_start in range(m_start_tile, CHUNK_SIZE, BLOCK_K):
        offs_m = m_start + tl.arange(0, BLOCK_K)
        t_m = pid_c * CHUNK_SIZE + offs_m
        mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)
        dcb_t = tl.load(
            dcb_ptr + dcb_base + offs_m[None, :] * stride_dcb_m + offs_q[:, None] * stride_dcb_k,
            mask=(offs_q[:, None] <= offs_m[None, :]) & mask_q[:, None] & mask_m[None, :],
            other=0.0,
        )
        c_tile = tl.load(
            c_ptr + c_base + t_m[:, None] * stride_c_l + offs_n[None, :] * stride_c_n,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            db_acc += tl.dot(dcb_t.to(tl.bfloat16), c_tile.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            db_acc += tl.dot(dcb_t, c_tile.to(tl.float32), input_precision=INPUT_PRECISION, out_dtype=tl.float32)

    # 2. Chunk-state dB summed over heads in group g
    if HAS_SEQ_IDX:
        last_t = tl.minimum((pid_c + 1) * CHUNK_SIZE - 1, seq_len - 1)
        last_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_t * stride_seq_l)
        seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_q * stride_seq_l, mask=mask_q, other=-1)
        end_mask_q = mask_q & (seq_q == last_seq)
    else:
        end_mask_q = mask_q

    for h_off in range(HEADS_PER_GROUP):
        h = pid_g * HEADS_PER_GROUP + h_off
        da_base = (pid_b * n_heads + h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
        da_q = tl.load(da_cs_ptr + da_base + offs_q, mask=mask_q, other=0.0)
        da_end = tl.load(da_cs_ptr + da_base + CHUNK_SIZE - 1)
        dt_q = tl.load(dt_ptr + da_base + offs_q, mask=mask_q, other=0.0)
        end_scale = tl.where(end_mask_q, tl.exp(tl.where(end_mask_q, da_end - da_q, -1e9)) * dt_q, 0.0)

        x_base = pid_b * stride_x_b + h * stride_x_h
        st_base = pid_b * stride_st_b + pid_c * stride_st_c + h * stride_st_h
        for p_start in range(0, head_dim, BLOCK_P):
            offs_p = p_start + tl.arange(0, BLOCK_P)
            mask_p = offs_p < head_dim
            x_tile = tl.load(
                x_ptr + x_base + t_q[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
                mask=end_mask_q[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            dst_tile = tl.load(
                dchunk_states_ptr + st_base + offs_p[:, None] * stride_st_p + offs_n[None, :] * stride_st_n,
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            x_scaled = x_tile * end_scale[:, None]
            if USE_BF16_DOT:
                db_acc += tl.dot(x_scaled.to(tl.bfloat16), dst_tile.to(tl.bfloat16), out_dtype=tl.float32)
            else:
                db_acc += tl.dot(x_scaled, dst_tile, input_precision=INPUT_PRECISION, out_dtype=tl.float32)

    db_base = pid_b * stride_db_b + pid_g * stride_db_g
    tl.store(
        db_ptr + db_base + t_q[:, None] * stride_db_l + offs_n[None, :] * stride_db_n,
        db_acc.to(db_ptr.dtype.element_ty),
        mask=mask_q[:, None] & mask_n[None, :],
    )


# ---------------------------------------------------------------------------
# Wave-5 Hybrid Strict-IEEE cuBLAS SGEMM helper & triangular-only kernels
# ---------------------------------------------------------------------------


@triton.jit
def _ssd_pack_bc_fp32_kernel(
    src_ptr,
    dst_ptr,
    stride_s_b,
    stride_s_l,
    stride_s_g,
    stride_s_n,
    stride_d_b,
    stride_d_c,
    stride_d_g,
    stride_d_q,
    stride_d_n,
    seq_len,
    n_chunks,
    state_size,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Pack ``[B, L, G, N]`` (bf16/fp32, arbitrary outer strides) into zero-padded fp32 ``[B, C, G, Q, N]``."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_qn = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    num_n_tiles = tl.cdiv(state_size, BLOCK_N)
    pid_q = pid_qn // num_n_tiles
    pid_n = pid_qn - pid_q * num_n_tiles

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    t_q = pid_c * CHUNK_SIZE + offs_q
    mask_q = offs_q < CHUNK_SIZE
    mask_t = mask_q & (t_q < seq_len)
    mask_n = offs_n < state_size

    src_base = pid_b * stride_s_b + pid_g * stride_s_g
    val = tl.load(
        src_ptr + src_base + t_q[:, None] * stride_s_l + offs_n[None, :] * stride_s_n,
        mask=mask_t[:, None] & mask_n[None, :],
        other=0.0,
    ).to(tl.float32)

    dst_base = pid_b * stride_d_b + pid_c * stride_d_c + pid_g * stride_d_g
    tl.store(
        dst_ptr + dst_base + offs_q[:, None] * stride_d_q + offs_n[None, :] * stride_d_n,
        val,
        mask=mask_q[:, None] & mask_n[None, :],
    )


@triton.jit
def _ssd_add_unpack_bc_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_a_b,
    stride_a_c,
    stride_a_g,
    stride_a_q,
    stride_a_n,
    stride_b_b,
    stride_b_c,
    stride_b_g,
    stride_b_q,
    stride_b_n,
    stride_o_b,
    stride_o_l,
    stride_o_g,
    stride_o_n,
    seq_len,
    n_chunks,
    state_size,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused ``out[b, t, g, n] = (a + b)[b, c, g, q, n].to(out_dtype)`` for ``t < seq_len``."""
    pid_bc = tl.program_id(0)
    pid_g = tl.program_id(1)
    pid_qn = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    num_n_tiles = tl.cdiv(state_size, BLOCK_N)
    pid_q = pid_qn // num_n_tiles
    pid_n = pid_qn - pid_q * num_n_tiles

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    t_q = pid_c * CHUNK_SIZE + offs_q
    mask_t = (offs_q < CHUNK_SIZE) & (t_q < seq_len)
    mask_n = offs_n < state_size

    a_base = pid_b * stride_a_b + pid_c * stride_a_c + pid_g * stride_a_g
    b_base = pid_b * stride_b_b + pid_c * stride_b_c + pid_g * stride_b_g
    a_val = tl.load(
        a_ptr + a_base + offs_q[:, None] * stride_a_q + offs_n[None, :] * stride_a_n,
        mask=mask_t[:, None] & mask_n[None, :],
        other=0.0,
    )
    b_val = tl.load(
        b_ptr + b_base + offs_q[:, None] * stride_b_q + offs_n[None, :] * stride_b_n,
        mask=mask_t[:, None] & mask_n[None, :],
        other=0.0,
    )
    out_base = pid_b * stride_o_b + pid_g * stride_o_g
    tl.store(
        out_ptr + out_base + t_q[:, None] * stride_o_l + offs_n[None, :] * stride_o_n,
        (a_val + b_val).to(out_ptr.dtype.element_ty),
        mask=mask_t[:, None] & mask_n[None, :],
    )


@triton.jit
def _ssd_scale_pack_x_end_kernel(
    x_ptr,
    dt_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    out_ptr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_seq_b,
    stride_seq_l,
    stride_o_b,
    stride_o_c,
    stride_o_g,
    stride_o_q,
    stride_o_ho,
    stride_o_p,
    seq_len,
    n_chunks,
    head_dim,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Fused ``out[b, c, g, k, h_off, p] = valid_end * exp(dA_end - dA_k) * dt_k * x[b, cQ+k, h, p]`` (fp32)."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_qp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP
    h_off = pid_h - pid_g * HEADS_PER_GROUP

    num_p_tiles = tl.cdiv(head_dim, BLOCK_P)
    pid_q = pid_qp // num_p_tiles
    pid_p = pid_qp - pid_q * num_p_tiles

    offs_k = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_k = pid_c * CHUNK_SIZE + offs_k
    mask_q = offs_k < CHUNK_SIZE
    mask_k = mask_q & (t_k < seq_len)
    mask_p = offs_p < head_dim

    da_base = (pid_b * tl.num_programs(1) + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_end = tl.load(da_cs_ptr + da_base + CHUNK_SIZE - 1)
    da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)
    dt_k = tl.load(dt_ptr + da_base + offs_k, mask=mask_k, other=0.0)

    if HAS_SEQ_IDX:
        last_t = tl.minimum((pid_c + 1) * CHUNK_SIZE - 1, seq_len - 1)
        last_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_t * stride_seq_l)
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-1)
        valid_k = mask_k & (seq_k == last_seq)
    else:
        valid_k = mask_k

    scale_k = tl.where(valid_k, tl.exp(tl.where(valid_k, da_end - da_k, -1e9)) * dt_k, 0.0)
    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    x_tile = tl.load(
        x_ptr + x_base + t_k[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
        mask=valid_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    out_tile = tl.where(valid_k[:, None], x_tile * scale_k[:, None], 0.0)

    out_base = pid_b * stride_o_b + pid_c * stride_o_c + pid_g * stride_o_g + h_off * stride_o_ho
    tl.store(
        out_ptr + out_base + offs_k[:, None] * stride_o_q + offs_p[None, :] * stride_o_p,
        out_tile,
        mask=mask_q[:, None] & mask_p[None, :],
    )


@triton.jit
def _ssd_scale_pack_dout_start_kernel(
    dout_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    out_ptr,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_seq_b,
    stride_seq_l,
    stride_o_b,
    stride_o_c,
    stride_o_g,
    stride_o_q,
    stride_o_ho,
    stride_o_p,
    seq_len,
    n_chunks,
    head_dim,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Fused ``out[b, c, g, m, h_off, p] = valid_start * exp(dA_m) * dout[b, cQ+m, h, p]`` (fp32).

    Reused immediately for BOTH ``dprev_local`` and ``dC_off`` strict-IEEE batched GEMMs.
    """
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_qp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP
    h_off = pid_h - pid_g * HEADS_PER_GROUP

    num_p_tiles = tl.cdiv(head_dim, BLOCK_P)
    pid_q = pid_qp // num_p_tiles
    pid_p = pid_qp - pid_q * num_p_tiles

    offs_m = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_m = pid_c * CHUNK_SIZE + offs_m
    mask_q = offs_m < CHUNK_SIZE
    mask_m = mask_q & (t_m < seq_len)
    mask_p = offs_p < head_dim

    da_base = (pid_b * tl.num_programs(1) + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * CHUNK_SIZE) * stride_seq_l)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
        valid_m = mask_m & (seq_m == seq_start)
    else:
        valid_m = mask_m

    da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=valid_m, other=0.0)
    scale_m = tl.where(valid_m, tl.exp(tl.where(valid_m, da_m, -1e9)), 0.0)

    do_base = pid_b * stride_do_b + pid_h * stride_do_h
    do_tile = tl.load(
        dout_ptr + do_base + t_m[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
        mask=valid_m[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    out_tile = tl.where(valid_m[:, None], do_tile * scale_m[:, None], 0.0)

    out_base = pid_b * stride_o_b + pid_c * stride_o_c + pid_g * stride_o_g + h_off * stride_o_ho
    tl.store(
        out_ptr + out_base + offs_m[:, None] * stride_o_q + offs_p[None, :] * stride_o_p,
        out_tile,
        mask=mask_q[:, None] & mask_p[None, :],
    )


@triton.jit
def _ssd_chunk_scan_diag_fwd_kernel(
    x_ptr,
    cb_ptr,
    y_off_ptr,
    dt_ptr,
    da_cs_ptr,
    d_ptr,
    seq_idx_ptr,
    out_ptr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_y_b,
    stride_y_c,
    stride_y_g,
    stride_y_q,
    stride_y_ho,
    stride_y_p,
    stride_seq_b,
    stride_seq_l,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    seq_len,
    n_chunks,
    head_dim,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, h, m_tile, p_tile)``: triangular ``y_diag + exp(dA_m)*y_off_raw + D*x`` (zero ``[B,C,Q,Q,H]``)."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_mp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP
    h_off = pid_h - pid_g * HEADS_PER_GROUP

    num_p_tiles = tl.cdiv(head_dim, BLOCK_P)
    pid_m = pid_mp // num_p_tiles
    pid_p = pid_mp - pid_m * num_p_tiles

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_m = pid_c * CHUNK_SIZE + offs_m
    mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)
    mask_p = offs_p < head_dim

    da_base = (pid_b * tl.num_programs(1) + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=mask_m, other=0.0)

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * CHUNK_SIZE) * stride_seq_l)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
        off_mask_m = mask_m & (seq_m == seq_start)
    else:
        seq_m = offs_m * 0
        off_mask_m = mask_m

    # 1. Load precomputed cuBLAS SGEMM y_off_raw = C @ prev_states^T and scale by exp(dA_m)
    y_off_base = pid_b * stride_y_b + pid_c * stride_y_c + pid_g * stride_y_g + h_off * stride_y_ho
    y_off_tile = tl.load(
        y_off_ptr + y_off_base + offs_m[:, None] * stride_y_q + offs_p[None, :] * stride_y_p,
        mask=off_mask_m[:, None] & mask_p[None, :],
        other=0.0,
    )
    off_scale = tl.where(off_mask_m, tl.exp(tl.where(off_mask_m, da_m, -1e9)), 0.0)
    acc = tl.where(off_mask_m[:, None], y_off_tile * off_scale[:, None], 0.0)

    # 2. Intra-chunk causal diagonal contribution: sum_{k <= m} (CB * exp(dA_m - dA_k) * dt_k) @ x_k
    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    k_limit = tl.minimum((pid_m + 1) * BLOCK_M, CHUNK_SIZE)

    for k_start in range(0, k_limit, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        t_k = pid_c * CHUNK_SIZE + offs_k
        mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)

        cb_tile = tl.load(
            cb_ptr + cb_base + offs_m[:, None] * stride_cb_m + offs_k[None, :] * stride_cb_k,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)
        dt_k = tl.load(dt_ptr + da_base + offs_k, mask=mask_k, other=0.0)

        causal_mask = (offs_k[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_k[None, :]
        if HAS_SEQ_IDX:
            seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-2)
            causal_mask = causal_mask & (seq_m[:, None] == seq_k[None, :])

        decay = tl.where(causal_mask, tl.exp(tl.where(causal_mask, da_m[:, None] - da_k[None, :], -1e9)), 0.0)
        m_tile = cb_tile * decay * dt_k[None, :]

        x_tile = tl.load(
            x_ptr + x_base + t_k[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
            mask=mask_k[:, None] & mask_p[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc += tl.dot(m_tile.to(tl.bfloat16), x_tile.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc += tl.dot(m_tile, x_tile.to(tl.float32), input_precision=INPUT_PRECISION, out_dtype=tl.float32)

    # 3. Residual D * x
    d_val = tl.load(d_ptr + pid_h).to(tl.float32)
    x_m = tl.load(
        x_ptr + x_base + t_m[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
        mask=mask_m[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    acc += d_val * x_m

    o_base = pid_b * stride_o_b + pid_h * stride_o_h
    tl.store(
        out_ptr + o_base + t_m[:, None] * stride_o_l + offs_p[None, :] * stride_o_p,
        acc,
        mask=mask_m[:, None] & mask_p[None, :],
    )


@triton.jit
def _ssd_bwd_dx_diag_partials_kernel(
    x_ptr,
    dout_ptr,
    out_ptr,
    cb_ptr,
    dx_st_ptr,
    dt_ptr,
    da_cs_ptr,
    d_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_direct_ptr,
    dda_pos_ptr,
    dd_partial_ptr,
    dda_state_end_ptr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_ds_b,
    stride_ds_c,
    stride_ds_g,
    stride_ds_q,
    stride_ds_ho,
    stride_ds_p,
    stride_seq_b,
    stride_seq_l,
    stride_dx_b,
    stride_dx_l,
    stride_dx_h,
    stride_dx_p,
    seq_len,
    n_chunks,
    n_heads,
    head_dim,
    n_p_tiles,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Per ``(b, c, h, k_tile, p_tile)``: triangular ``dx_diag`` + precomputed cuBLAS ``dx_st`` + partial reductions."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_kp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP
    h_off = pid_h - pid_g * HEADS_PER_GROUP

    pid_k = pid_kp // n_p_tiles
    pid_p = pid_kp - pid_k * n_p_tiles

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_k = pid_c * CHUNK_SIZE + offs_k
    mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)
    mask_p = offs_p < head_dim

    da_base = (pid_b * n_heads + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)
    dt_k = tl.load(dt_ptr + da_base + offs_k, mask=mask_k, other=0.0)
    da_end = tl.load(da_cs_ptr + da_base + CHUNK_SIZE - 1)

    if HAS_SEQ_IDX:
        last_t = tl.minimum((pid_c + 1) * CHUNK_SIZE - 1, seq_len - 1)
        last_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_t * stride_seq_l)
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-1)
        end_mask_k = mask_k & (seq_k == last_seq)
    else:
        seq_k = offs_k * 0
        end_mask_k = mask_k

    # 1. Load precomputed cuBLAS SGEMM dx_st_raw = B @ dchunk_states^T and scale by exp(dA_end - dA_k)
    ds_base = pid_b * stride_ds_b + pid_c * stride_ds_c + pid_g * stride_ds_g + h_off * stride_ds_ho
    dx_st_tile = tl.load(
        dx_st_ptr + ds_base + offs_k[:, None] * stride_ds_q + offs_p[None, :] * stride_ds_p,
        mask=end_mask_k[:, None] & mask_p[None, :],
        other=0.0,
    )
    end_scale = tl.where(end_mask_k, tl.exp(tl.where(end_mask_k, da_end - da_k, -1e9)), 0.0)
    dx_no_dt = tl.where(end_mask_k[:, None], dx_st_tile * end_scale[:, None], 0.0)

    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    x_k = tl.load(
        x_ptr + x_base + t_k[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    dda_st_part = tl.sum((dx_no_dt * dt_k[:, None]) * x_k)

    # 2. Accumulate triangular dx_diag_no_dt[k, p] directly into dx_no_dt
    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    do_base = pid_b * stride_do_b + pid_h * stride_do_h
    m_start_tile = (pid_k * BLOCK_K // BLOCK_M) * BLOCK_M

    for m_start in range(m_start_tile, CHUNK_SIZE, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        t_m = pid_c * CHUNK_SIZE + offs_m
        mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)

        cb_t = tl.load(
            cb_ptr + cb_base + offs_m[None, :] * stride_cb_m + offs_k[:, None] * stride_cb_k,
            mask=mask_k[:, None] & mask_m[None, :],
            other=0.0,
        )
        da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=mask_m, other=0.0)

        causal_mask = (offs_k[:, None] <= offs_m[None, :]) & mask_k[:, None] & mask_m[None, :]
        if HAS_SEQ_IDX:
            seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-2)
            causal_mask = causal_mask & (seq_k[:, None] == seq_m[None, :])

        decay = tl.where(causal_mask, tl.exp(tl.where(causal_mask, da_m[None, :] - da_k[:, None], -1e9)), 0.0)
        w_km = cb_t * decay

        do_tile = tl.load(
            dout_ptr + do_base + t_m[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
            mask=mask_m[:, None] & mask_p[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            dx_no_dt += tl.dot(w_km.to(tl.bfloat16), do_tile.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            dx_no_dt += tl.dot(w_km, do_tile.to(tl.float32), input_precision=INPUT_PRECISION, out_dtype=tl.float32)

    # 3. Load dout_k, out_k, D_h and write dx + reductions
    d_val = tl.load(d_ptr + pid_h).to(tl.float32)
    o_base = pid_b * stride_o_b + pid_h * stride_o_h

    do_k = tl.load(
        dout_ptr + do_base + t_k[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    out_k = tl.load(
        out_ptr + o_base + t_k[:, None] * stride_o_l + offs_p[None, :] * stride_o_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)

    dx_k = d_val * do_k + dt_k[:, None] * dx_no_dt
    dx_base = pid_b * stride_dx_b + pid_h * stride_dx_h
    tl.store(
        dx_ptr + dx_base + t_k[:, None] * stride_dx_l + offs_p[None, :] * stride_dx_p,
        dx_k.to(dx_ptr.dtype.element_ty),
        mask=mask_k[:, None] & mask_p[None, :],
    )

    ddt_dir_k = tl.sum(dx_no_dt * x_k, axis=1)
    dda_pos_k = tl.sum(do_k * (out_k - d_val * x_k), axis=1)
    dd_part = tl.sum(do_k * x_k)

    q_part_base = ((pid_b * n_heads + pid_h) * n_chunks + pid_c) * n_p_tiles * CHUNK_SIZE + pid_p * CHUNK_SIZE
    tl.store(ddt_direct_ptr + q_part_base + offs_k, tl.where(mask_k, ddt_dir_k, 0.0), mask=offs_k < CHUNK_SIZE)
    tl.store(dda_pos_ptr + q_part_base + offs_k, tl.where(mask_k, dda_pos_k, 0.0), mask=offs_k < CHUNK_SIZE)

    num_k_tiles = tl.cdiv(CHUNK_SIZE, BLOCK_K)
    kp_idx = (((pid_b * n_chunks + pid_c) * n_heads + pid_h) * num_k_tiles + pid_k) * n_p_tiles + pid_p
    tl.store(dd_partial_ptr + kp_idx, dd_part)
    tl.store(dda_state_end_ptr + kp_idx, dda_st_part)


# ---------------------------------------------------------------------------
# Wave-7 Full-cuBLAS Strict-IEEE Diagonal SSD Helper Kernels (0 tl.dot, 0 spills)
# ---------------------------------------------------------------------------

# Transient m_decay[B, C, H, Q, Q] fp32 budget (512 MiB covers up to 16,384 tok at H=64, Q=128; freed immediately).
_DIAG_BMM_MAX_BYTES = 512 * 1024 * 1024


@triton.jit
def _ssd_build_m_decay_kernel(
    cb_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    m_decay_ptr,
    stride_cb_b,
    stride_cb_c,
    stride_cb_g,
    stride_cb_m,
    stride_cb_k,
    stride_seq_b,
    stride_seq_l,
    stride_m_b,
    stride_m_c,
    stride_m_h,
    stride_m_m,
    stride_m_k,
    seq_len,
    n_chunks,
    n_heads,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Build transient lower-triangular ``M[b, c, h, m, k] = causal ? CB[b, c, g, m, k] * exp(dA_m - dA_k) : 0``."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_mk = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP

    num_k_tiles = tl.cdiv(CHUNK_SIZE, BLOCK_K)
    pid_m = pid_mk // num_k_tiles
    pid_k = pid_mk - pid_m * num_k_tiles

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    in_chunk = (offs_m[:, None] < CHUNK_SIZE) & (offs_k[None, :] < CHUNK_SIZE)
    m_base = pid_b * stride_m_b + pid_c * stride_m_c + pid_h * stride_m_h
    m_ptrs = m_decay_ptr + m_base + offs_m[:, None] * stride_m_m + offs_k[None, :] * stride_m_k

    # Strictly upper-triangular tile -> zero store without reading CB or dA.
    if pid_k * BLOCK_K >= (pid_m + 1) * BLOCK_M:
        tl.store(m_ptrs, tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32), mask=in_chunk)
        return

    t_m = pid_c * CHUNK_SIZE + offs_m
    t_k = pid_c * CHUNK_SIZE + offs_k
    mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)
    mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)

    cb_base = pid_b * stride_cb_b + pid_c * stride_cb_c + pid_g * stride_cb_g
    cb_tile = tl.load(
        cb_ptr + cb_base + offs_m[:, None] * stride_cb_m + offs_k[None, :] * stride_cb_k,
        mask=mask_m[:, None] & mask_k[None, :],
        other=0.0,
    )
    da_base = (pid_b * n_heads + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=mask_m, other=0.0)
    da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)

    causal_mask = (offs_k[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_k[None, :]
    if HAS_SEQ_IDX:
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-2)
        causal_mask = causal_mask & (seq_m[:, None] == seq_k[None, :])

    decay = tl.where(causal_mask, tl.exp(tl.where(causal_mask, da_m[:, None] - da_k[None, :], -1e9)), 0.0)
    m_val = tl.where(causal_mask, cb_tile * decay, 0.0)
    tl.store(m_ptrs, m_val, mask=in_chunk)


@triton.jit
def _ssd_pack_xdt_fp32_kernel(
    src_ptr,
    dt_ptr,
    dst_ptr,
    stride_s_b,
    stride_s_l,
    stride_s_h,
    stride_s_p,
    stride_d_b,
    stride_d_c,
    stride_d_h,
    stride_d_q,
    stride_d_p,
    seq_len,
    n_chunks,
    n_heads,
    head_dim,
    CHUNK_SIZE: tl.constexpr,
    USE_DT: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Pack ``[B, L, H, P]`` -> zero-padded fp32 ``[B, C, H, Q, P]``, optionally scaling by ``dt_eff``."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_qp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks

    num_p_tiles = tl.cdiv(head_dim, BLOCK_P)
    pid_q = pid_qp // num_p_tiles
    pid_p = pid_qp - pid_q * num_p_tiles

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_q = pid_c * CHUNK_SIZE + offs_q
    mask_q = (offs_q < CHUNK_SIZE) & (t_q < seq_len)
    mask_p = offs_p < head_dim

    s_base = pid_b * stride_s_b + pid_h * stride_s_h
    val = tl.load(
        src_ptr + s_base + t_q[:, None] * stride_s_l + offs_p[None, :] * stride_s_p,
        mask=mask_q[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)

    if USE_DT:
        da_base = (pid_b * n_heads + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
        dt_q = tl.load(dt_ptr + da_base + offs_q, mask=mask_q, other=0.0)
        val = val * dt_q[:, None]

    val = tl.where(mask_q[:, None] & mask_p[None, :], val, 0.0)
    d_base = pid_b * stride_d_b + pid_c * stride_d_c + pid_h * stride_d_h
    tl.store(
        dst_ptr + d_base + offs_q[:, None] * stride_d_q + offs_p[None, :] * stride_d_p,
        val,
        mask=(offs_q[:, None] < CHUNK_SIZE) & mask_p[None, :],
    )


@triton.jit
def _ssd_combine_fwd_out_kernel(
    x_ptr,
    y_diag_ptr,
    y_off_ptr,
    da_cs_ptr,
    d_ptr,
    seq_idx_ptr,
    out_ptr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_yd_b,
    stride_yd_c,
    stride_yd_h,
    stride_yd_q,
    stride_yd_p,
    stride_yo_b,
    stride_yo_c,
    stride_yo_g,
    stride_yo_q,
    stride_yo_ho,
    stride_yo_p,
    stride_seq_b,
    stride_seq_l,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    seq_len,
    n_chunks,
    n_heads,
    head_dim,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Combine cuBLAS ``y_diag + exp(dA_m)*y_off_raw + D*x`` into fp32 ``out[B, L, H, P]`` (0 tl.dot)."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_mp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP
    h_off = pid_h - pid_g * HEADS_PER_GROUP

    num_p_tiles = tl.cdiv(head_dim, BLOCK_P)
    pid_m = pid_mp // num_p_tiles
    pid_p = pid_mp - pid_m * num_p_tiles

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_m = pid_c * CHUNK_SIZE + offs_m
    mask_m = (offs_m < CHUNK_SIZE) & (t_m < seq_len)
    mask_p = offs_p < head_dim

    da_base = (pid_b * n_heads + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_m = tl.load(da_cs_ptr + da_base + offs_m, mask=mask_m, other=0.0)

    if HAS_SEQ_IDX:
        seq_start = tl.load(seq_idx_ptr + pid_b * stride_seq_b + (pid_c * CHUNK_SIZE) * stride_seq_l)
        seq_m = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_m * stride_seq_l, mask=mask_m, other=-1)
        off_mask_m = mask_m & (seq_m == seq_start)
    else:
        off_mask_m = mask_m

    yo_base = pid_b * stride_yo_b + pid_c * stride_yo_c + pid_g * stride_yo_g + h_off * stride_yo_ho
    y_off_tile = tl.load(
        y_off_ptr + yo_base + offs_m[:, None] * stride_yo_q + offs_p[None, :] * stride_yo_p,
        mask=off_mask_m[:, None] & mask_p[None, :],
        other=0.0,
    )
    off_scale = tl.where(off_mask_m, tl.exp(tl.where(off_mask_m, da_m, -1e9)), 0.0)
    acc = tl.where(off_mask_m[:, None], y_off_tile * off_scale[:, None], 0.0)

    yd_base = pid_b * stride_yd_b + pid_c * stride_yd_c + pid_h * stride_yd_h
    y_diag_tile = tl.load(
        y_diag_ptr + yd_base + offs_m[:, None] * stride_yd_q + offs_p[None, :] * stride_yd_p,
        mask=mask_m[:, None] & mask_p[None, :],
        other=0.0,
    )
    acc += y_diag_tile

    d_val = tl.load(d_ptr + pid_h).to(tl.float32)
    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    x_m = tl.load(
        x_ptr + x_base + t_m[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
        mask=mask_m[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    acc += d_val * x_m

    o_base = pid_b * stride_o_b + pid_h * stride_o_h
    tl.store(
        out_ptr + o_base + t_m[:, None] * stride_o_l + offs_p[None, :] * stride_o_p,
        acc,
        mask=mask_m[:, None] & mask_p[None, :],
    )


@triton.jit
def _ssd_bwd_dx_combine_partials_kernel(
    x_ptr,
    dout_ptr,
    out_ptr,
    dx_diag_ptr,
    dx_st_ptr,
    dt_ptr,
    da_cs_ptr,
    d_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_direct_ptr,
    dda_pos_ptr,
    dd_partial_ptr,
    dda_state_end_ptr,
    stride_x_b,
    stride_x_l,
    stride_x_h,
    stride_x_p,
    stride_do_b,
    stride_do_l,
    stride_do_h,
    stride_do_p,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_p,
    stride_dd_b,
    stride_dd_c,
    stride_dd_h,
    stride_dd_q,
    stride_dd_p,
    stride_ds_b,
    stride_ds_c,
    stride_ds_g,
    stride_ds_q,
    stride_ds_ho,
    stride_ds_p,
    stride_seq_b,
    stride_seq_l,
    stride_dx_b,
    stride_dx_l,
    stride_dx_h,
    stride_dx_p,
    seq_len,
    n_chunks,
    n_heads,
    head_dim,
    n_p_tiles,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Combine cuBLAS ``dx_diag`` + ``exp(dA_end - dA_k)*dx_st_raw`` + ``D*dout`` and emit partials (0 tl.dot)."""
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_kp = tl.program_id(2)

    pid_b = pid_bc // n_chunks
    pid_c = pid_bc - pid_b * n_chunks
    pid_g = pid_h // HEADS_PER_GROUP
    h_off = pid_h - pid_g * HEADS_PER_GROUP

    pid_k = pid_kp // n_p_tiles
    pid_p = pid_kp - pid_k * n_p_tiles

    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    t_k = pid_c * CHUNK_SIZE + offs_k
    mask_k = (offs_k < CHUNK_SIZE) & (t_k < seq_len)
    mask_p = offs_p < head_dim

    da_base = (pid_b * n_heads + pid_h) * n_chunks * CHUNK_SIZE + pid_c * CHUNK_SIZE
    da_k = tl.load(da_cs_ptr + da_base + offs_k, mask=mask_k, other=0.0)
    dt_k = tl.load(dt_ptr + da_base + offs_k, mask=mask_k, other=0.0)
    da_end = tl.load(da_cs_ptr + da_base + CHUNK_SIZE - 1)

    if HAS_SEQ_IDX:
        last_t = tl.minimum((pid_c + 1) * CHUNK_SIZE - 1, seq_len - 1)
        last_seq = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_t * stride_seq_l)
        seq_k = tl.load(seq_idx_ptr + pid_b * stride_seq_b + t_k * stride_seq_l, mask=mask_k, other=-1)
        end_mask_k = mask_k & (seq_k == last_seq)
    else:
        end_mask_k = mask_k

    ds_base = pid_b * stride_ds_b + pid_c * stride_ds_c + pid_g * stride_ds_g + h_off * stride_ds_ho
    dx_st_tile = tl.load(
        dx_st_ptr + ds_base + offs_k[:, None] * stride_ds_q + offs_p[None, :] * stride_ds_p,
        mask=end_mask_k[:, None] & mask_p[None, :],
        other=0.0,
    )
    end_scale = tl.where(end_mask_k, tl.exp(tl.where(end_mask_k, da_end - da_k, -1e9)), 0.0)
    dx_st_scaled = tl.where(end_mask_k[:, None], dx_st_tile * end_scale[:, None], 0.0)

    x_base = pid_b * stride_x_b + pid_h * stride_x_h
    x_k = tl.load(
        x_ptr + x_base + t_k[:, None] * stride_x_l + offs_p[None, :] * stride_x_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    dda_st_part = tl.sum((dx_st_scaled * dt_k[:, None]) * x_k)

    dd_base = pid_b * stride_dd_b + pid_c * stride_dd_c + pid_h * stride_dd_h
    dx_diag_tile = tl.load(
        dx_diag_ptr + dd_base + offs_k[:, None] * stride_dd_q + offs_p[None, :] * stride_dd_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    )
    dx_no_dt = dx_st_scaled + dx_diag_tile

    d_val = tl.load(d_ptr + pid_h).to(tl.float32)
    do_base = pid_b * stride_do_b + pid_h * stride_do_h
    o_base = pid_b * stride_o_b + pid_h * stride_o_h

    do_k = tl.load(
        dout_ptr + do_base + t_k[:, None] * stride_do_l + offs_p[None, :] * stride_do_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)
    out_k = tl.load(
        out_ptr + o_base + t_k[:, None] * stride_o_l + offs_p[None, :] * stride_o_p,
        mask=mask_k[:, None] & mask_p[None, :],
        other=0.0,
    ).to(tl.float32)

    dx_k = d_val * do_k + dt_k[:, None] * dx_no_dt
    dx_base = pid_b * stride_dx_b + pid_h * stride_dx_h
    tl.store(
        dx_ptr + dx_base + t_k[:, None] * stride_dx_l + offs_p[None, :] * stride_dx_p,
        dx_k.to(dx_ptr.dtype.element_ty),
        mask=mask_k[:, None] & mask_p[None, :],
    )

    ddt_dir_k = tl.sum(dx_no_dt * x_k, axis=1)
    dda_pos_k = tl.sum(do_k * (out_k - d_val * x_k), axis=1)
    dd_part = tl.sum(do_k * x_k)

    q_part_base = ((pid_b * n_heads + pid_h) * n_chunks + pid_c) * n_p_tiles * CHUNK_SIZE + pid_p * CHUNK_SIZE
    tl.store(ddt_direct_ptr + q_part_base + offs_k, tl.where(mask_k, ddt_dir_k, 0.0), mask=offs_k < CHUNK_SIZE)
    tl.store(dda_pos_ptr + q_part_base + offs_k, tl.where(mask_k, dda_pos_k, 0.0), mask=offs_k < CHUNK_SIZE)

    num_k_tiles = tl.cdiv(CHUNK_SIZE, BLOCK_K)
    kp_idx = (((pid_b * n_chunks + pid_c) * n_heads + pid_h) * num_k_tiles + pid_k) * n_p_tiles + pid_p
    tl.store(dd_partial_ptr + kp_idx, dd_part)
    tl.store(dda_state_end_ptr + kp_idx, dda_st_part)


def _build_m_decay(
    cb: torch.Tensor,
    da_cs: torch.Tensor,
    seq_c: torch.Tensor,
    has_seq: bool,
    seq_len: int,
    n_heads: int,
    heads_per_group: int,
) -> torch.Tensor:
    """Materialize transient lower-triangular ``M[B, C, H, Q, Q]`` fp32 for cuBLAS diagonal ``_strict_ieee_bmm``."""
    batch, n_chunks, _n_groups, chunk_size, _ = cb.shape
    m_decay = torch.empty((batch, n_chunks, n_heads, chunk_size, chunk_size), device=cb.device, dtype=torch.float32)
    bm = _block_size(chunk_size, 32)
    bk = _block_size(chunk_size, 64)
    grid = (batch * n_chunks, n_heads, triton.cdiv(chunk_size, bm) * triton.cdiv(chunk_size, bk))
    _ssd_build_m_decay_kernel[grid](
        cb,
        da_cs,
        seq_c,
        m_decay,
        cb.stride(0),
        cb.stride(1),
        cb.stride(2),
        cb.stride(3),
        cb.stride(4),
        seq_c.stride(0) if has_seq else 0,
        seq_c.stride(1) if has_seq else 0,
        m_decay.stride(0),
        m_decay.stride(1),
        m_decay.stride(2),
        m_decay.stride(3),
        m_decay.stride(4),
        seq_len,
        n_chunks,
        n_heads,
        HEADS_PER_GROUP=heads_per_group,
        CHUNK_SIZE=chunk_size,
        HAS_SEQ_IDX=has_seq,
        BLOCK_M=bm,
        BLOCK_K=bk,
        num_warps=4,
        num_stages=2,
    )
    return m_decay


def _pack_xdt_fp32(
    src: torch.Tensor,
    dt_eff: torch.Tensor,
    chunk_size: int,
    *,
    use_dt: bool,
) -> torch.Tensor:
    """Pack ``[B, L, H, P]`` -> zero-padded fp32 ``[B, C, H, Q, P]`` (scaled by ``dt_eff`` when ``use_dt=True``)."""
    batch, seq_len, n_heads, head_dim = src.shape
    n_chunks = triton.cdiv(seq_len, chunk_size)
    dst = torch.empty((batch, n_chunks, n_heads, chunk_size, head_dim), device=src.device, dtype=torch.float32)
    bq = _block_size(chunk_size, 32)
    bp = _block_size(head_dim, 64)
    grid = (batch * n_chunks, n_heads, triton.cdiv(chunk_size, bq) * triton.cdiv(head_dim, bp))
    _ssd_pack_xdt_fp32_kernel[grid](
        src,
        dt_eff,
        dst,
        src.stride(0),
        src.stride(1),
        src.stride(2),
        src.stride(3),
        dst.stride(0),
        dst.stride(1),
        dst.stride(2),
        dst.stride(3),
        dst.stride(4),
        seq_len,
        n_chunks,
        n_heads,
        head_dim,
        CHUNK_SIZE=chunk_size,
        USE_DT=use_dt,
        BLOCK_Q=bq,
        BLOCK_P=bp,
        num_warps=4,
        num_stages=2,
    )
    return dst


# ---------------------------------------------------------------------------
# Python / Autograd wrappers
# ---------------------------------------------------------------------------


def _pack_bc_fp32(src: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Pack ``[B, L, G, N]`` into zero-padded contiguous fp32 ``[B, C, G, Q, N]``."""
    batch, seq_len, n_groups, state_size = src.shape
    n_chunks = triton.cdiv(seq_len, chunk_size)
    dst = torch.empty((batch, n_chunks, n_groups, chunk_size, state_size), device=src.device, dtype=torch.float32)
    bq = _block_size(chunk_size, 16)
    bn = _block_size(state_size, 128)
    grid = (batch * n_chunks, n_groups, triton.cdiv(chunk_size, bq) * triton.cdiv(state_size, bn))
    _ssd_pack_bc_fp32_kernel[grid](
        src,
        dst,
        src.stride(0),
        src.stride(1),
        src.stride(2),
        src.stride(3),
        dst.stride(0),
        dst.stride(1),
        dst.stride(2),
        dst.stride(3),
        dst.stride(4),
        seq_len,
        n_chunks,
        state_size,
        CHUNK_SIZE=chunk_size,
        BLOCK_Q=bq,
        BLOCK_N=bn,
        num_warps=4,
        num_stages=2,
    )
    return dst


def _add_unpack_bc(a: torch.Tensor, b: torch.Tensor, seq_len: int, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused ``(a + b)[B, C, G, Q, N] -> out[B, L, G, N]`` cast to ``out_dtype``."""
    batch, n_chunks, n_groups, chunk_size, state_size = a.shape
    out = torch.empty((batch, seq_len, n_groups, state_size), device=a.device, dtype=out_dtype)
    bq = _block_size(chunk_size, 16)
    bn = _block_size(state_size, 128)
    grid = (batch * n_chunks, n_groups, triton.cdiv(chunk_size, bq) * triton.cdiv(state_size, bn))
    _ssd_add_unpack_bc_kernel[grid](
        a,
        b,
        out,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        a.stride(3),
        a.stride(4),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        b.stride(4),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        seq_len,
        n_chunks,
        state_size,
        CHUNK_SIZE=chunk_size,
        BLOCK_Q=bq,
        BLOCK_N=bn,
        num_warps=4,
        num_stages=2,
    )
    return out


def _scale_pack_x_end(
    x: torch.Tensor,
    dt_eff: torch.Tensor,
    da_cs: torch.Tensor,
    seq_c: torch.Tensor,
    has_seq: bool,
    n_groups: int,
    chunk_size: int,
) -> torch.Tensor:
    """Fused ``valid_end * exp(dA_end - dA_k) * dt_k * x`` packed to fp32 ``[B, C, G, Q, HPG, P]``."""
    batch, seq_len, n_heads, head_dim = x.shape
    heads_per_group = n_heads // n_groups
    n_chunks = triton.cdiv(seq_len, chunk_size)
    out = torch.empty(
        (batch, n_chunks, n_groups, chunk_size, heads_per_group, head_dim), device=x.device, dtype=torch.float32
    )
    bq = _block_size(chunk_size, 32)
    bp = _block_size(head_dim, 64)
    grid = (batch * n_chunks, n_heads, triton.cdiv(chunk_size, bq) * triton.cdiv(head_dim, bp))
    _ssd_scale_pack_x_end_kernel[grid](
        x,
        dt_eff,
        da_cs,
        seq_c,
        out,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        seq_c.stride(0) if has_seq else 0,
        seq_c.stride(1) if has_seq else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        out.stride(4),
        out.stride(5),
        seq_len,
        n_chunks,
        head_dim,
        HEADS_PER_GROUP=heads_per_group,
        CHUNK_SIZE=chunk_size,
        HAS_SEQ_IDX=has_seq,
        BLOCK_Q=bq,
        BLOCK_P=bp,
        num_warps=4,
        num_stages=2,
    )
    return out


def _scale_pack_dout_start(
    dout: torch.Tensor,
    da_cs: torch.Tensor,
    seq_c: torch.Tensor,
    has_seq: bool,
    n_groups: int,
    chunk_size: int,
) -> torch.Tensor:
    """Fused ``valid_start * exp(dA_m) * dout`` packed to fp32 ``[B, C, G, Q, HPG, P]``."""
    batch, seq_len, n_heads, head_dim = dout.shape
    heads_per_group = n_heads // n_groups
    n_chunks = triton.cdiv(seq_len, chunk_size)
    out = torch.empty(
        (batch, n_chunks, n_groups, chunk_size, heads_per_group, head_dim), device=dout.device, dtype=torch.float32
    )
    bq = _block_size(chunk_size, 32)
    bp = _block_size(head_dim, 64)
    grid = (batch * n_chunks, n_heads, triton.cdiv(chunk_size, bq) * triton.cdiv(head_dim, bp))
    _ssd_scale_pack_dout_start_kernel[grid](
        dout,
        da_cs,
        seq_c,
        out,
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
        dout.stride(3),
        seq_c.stride(0) if has_seq else 0,
        seq_c.stride(1) if has_seq else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        out.stride(4),
        out.stride(5),
        seq_len,
        n_chunks,
        head_dim,
        HEADS_PER_GROUP=heads_per_group,
        CHUNK_SIZE=chunk_size,
        HAS_SEQ_IDX=has_seq,
        BLOCK_Q=bq,
        BLOCK_P=bp,
        num_warps=4,
        num_stages=2,
    )
    return out


def _run_ssd_forward(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    seq_idx: torch.Tensor | None,
    precision: str | None = None,
    hybrid_bmm: bool = True,
    return_bwd_cache: bool = False,
):
    batch, seq_len, n_heads, head_dim = x.shape
    n_groups, state_size = B.shape[2], B.shape[3]
    heads_per_group = n_heads // n_groups
    n_chunks = triton.cdiv(seq_len, chunk_size)
    device = x.device

    bf16_dot_prec, fp32_dot_prec, use_bf16_dot = _resolve_dot_mode(x.dtype, precision)
    use_hybrid = hybrid_bmm and fp32_dot_prec == "ieee" and not use_bf16_dot
    use_diag_bmm = use_hybrid and (batch * n_chunks * n_heads * chunk_size * chunk_size * 4 <= _DIAG_BMM_MAX_BYTES)
    # Exact byte size of (m_decay, b_fp32, c_fp32, x_scaled) if cached for zero-recompute backward.
    cache_bytes = (
        batch
        * n_chunks
        * (
            n_heads * chunk_size * chunk_size
            + 2 * n_groups * chunk_size * state_size
            + n_heads * chunk_size * head_dim
        )
        * 4
    )
    cache_fwd = return_bwd_cache and use_diag_bmm and _should_cache_ssd_fwd(device, cache_bytes)
    cached_m_decay: torch.Tensor | None = None
    cached_b_fp32: torch.Tensor | None = None
    cached_c_fp32: torch.Tensor | None = None
    cached_x_scaled: torch.Tensor | None = None
    dt_min = float(dt_limit[0])
    dt_max = 3.4e38 if math.isinf(dt_limit[1]) else float(dt_limit[1])

    x_c = _ensure_inner_contiguous(x)
    dt_c = _ensure_inner_contiguous(dt)
    A_c = A.contiguous()
    B_c = _ensure_inner_contiguous(B)
    C_c = _ensure_inner_contiguous(C)
    D_c = D.contiguous()
    dt_bias_c = dt_bias.contiguous() if dt_bias is not None else A_c
    init_c = initial_states.contiguous() if initial_states is not None else x_c
    seq_c = seq_idx.contiguous() if seq_idx is not None else x_c

    has_dt_bias = dt_bias is not None
    has_init = initial_states is not None
    has_seq = seq_idx is not None

    # 1. Cumsum of A * dt_eff
    dt_eff = torch.empty((batch, n_heads, n_chunks, chunk_size), device=device, dtype=torch.float32)
    da_cs = torch.empty((batch, n_heads, n_chunks, chunk_size), device=device, dtype=torch.float32)
    block_q = max(16, triton.next_power_of_2(chunk_size))
    _ssd_cumsum_fwd_kernel[(batch * n_chunks, n_heads)](
        dt_c,
        A_c,
        dt_bias_c,
        dt_eff,
        da_cs,
        dt_c.stride(0),
        dt_c.stride(1),
        dt_c.stride(2),
        seq_len,
        n_chunks,
        dt_min,
        dt_max,
        CHUNK_SIZE=chunk_size,
        HAS_DT_BIAS=has_dt_bias,
        DT_SOFTPLUS=dt_softplus,
        BLOCK_Q=block_q,
        num_warps=4,
    )

    # 2. Group-shared CB = C @ B^T (lower-triangular per chunk; 64x64x32 + num_stages=2 -> 0 spills on sm_90a/100a/103a)
    block_m = _block_size(chunk_size, 64)
    block_k = _block_size(chunk_size, 64)
    block_p = _block_size(head_dim, 64)
    block_n = _block_size(state_size, 64)
    inner_k = _block_size(chunk_size, 32)
    inner_n = _block_size(state_size, 32)

    cb = torch.empty((batch, n_chunks, n_groups, chunk_size, chunk_size), device=device, dtype=torch.float32)
    num_m = triton.cdiv(chunk_size, block_m)
    num_k = triton.cdiv(chunk_size, block_k)
    _ssd_bmm_chunk_fwd_kernel[(batch * n_chunks, n_groups, num_m * num_k)](
        C_c,
        B_c,
        cb,
        C_c.stride(0),
        C_c.stride(1),
        C_c.stride(2),
        C_c.stride(3),
        B_c.stride(0),
        B_c.stride(1),
        B_c.stride(2),
        B_c.stride(3),
        cb.stride(0),
        cb.stride(1),
        cb.stride(2),
        cb.stride(3),
        cb.stride(4),
        seq_len,
        n_chunks,
        state_size,
        CHUNK_SIZE=chunk_size,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_N=inner_n,
        INPUT_PRECISION=bf16_dot_prec,
        USE_BF16_DOT=use_bf16_dot,
        num_warps=4,
        num_stages=2,
    )

    # 3. Chunk final states [B, C, H, P, N]
    num_p = triton.cdiv(head_dim, block_p)
    num_n = triton.cdiv(state_size, block_n)
    ieee_warps = 8 if fp32_dot_prec == "ieee" else 4
    ieee_stages = 1 if fp32_dot_prec == "ieee" else 2
    if use_hybrid:
        bcg = batch * n_chunks * n_groups
        x_scaled = _scale_pack_x_end(x_c, dt_eff, da_cs, seq_c, has_seq, n_groups, chunk_size)
        b_fp32 = _pack_bc_fp32(B_c, chunk_size)
        chunk_states = _strict_ieee_bmm(
            x_scaled.view(bcg, chunk_size, heads_per_group * head_dim).transpose(1, 2),
            b_fp32.view(bcg, chunk_size, state_size),
        ).view(batch, n_chunks, n_heads, head_dim, state_size)
        if cache_fwd:
            cached_x_scaled = x_scaled
            cached_b_fp32 = b_fp32
        else:
            del x_scaled, b_fp32
    else:
        chunk_states = torch.empty(
            (batch, n_chunks, n_heads, head_dim, state_size), device=device, dtype=torch.float32
        )
        _ssd_chunk_state_fwd_kernel[(batch * n_chunks, n_heads, num_p * num_n)](
            x_c,
            B_c,
            dt_eff,
            da_cs,
            seq_c,
            chunk_states,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            B_c.stride(0),
            B_c.stride(1),
            B_c.stride(2),
            B_c.stride(3),
            seq_c.stride(0) if has_seq else 0,
            seq_c.stride(1) if has_seq else 0,
            chunk_states.stride(0),
            chunk_states.stride(1),
            chunk_states.stride(2),
            chunk_states.stride(3),
            chunk_states.stride(4),
            seq_len,
            n_chunks,
            head_dim,
            state_size,
            HEADS_PER_GROUP=heads_per_group,
            CHUNK_SIZE=chunk_size,
            HAS_SEQ_IDX=has_seq,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            BLOCK_K=inner_k,
            INPUT_PRECISION=fp32_dot_prec,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=ieee_warps,
            num_stages=ieee_stages,
        )

    # 4. Inter-chunk state passing
    dim_pn = head_dim * state_size
    block_d = min(128, max(16, triton.next_power_of_2(dim_pn)))
    prev_states = torch.empty_like(chunk_states)
    final_states = (
        torch.empty((batch, n_heads, head_dim, state_size), device=device, dtype=torch.float32)
        if return_final_states
        else prev_states
    )
    _ssd_state_passing_fwd_kernel[(batch * n_heads, triton.cdiv(dim_pn, block_d))](
        chunk_states,
        da_cs,
        init_c,
        seq_c,
        prev_states,
        final_states,
        chunk_states.stride(0),
        chunk_states.stride(1),
        chunk_states.stride(2),
        init_c.stride(0) if has_init else 0,
        init_c.stride(1) if has_init else 0,
        seq_c.stride(0) if has_seq else 0,
        seq_c.stride(1) if has_seq else 0,
        final_states.stride(0) if return_final_states else 0,
        final_states.stride(1) if return_final_states else 0,
        seq_len,
        n_chunks,
        n_heads,
        dim_pn,
        CHUNK_SIZE=chunk_size,
        HAS_INIT_STATES=has_init,
        HAS_SEQ_IDX=has_seq,
        RETURN_FINAL_STATE=return_final_states,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )
    del chunk_states

    # 5. Off-chunk + intra-chunk diagonal + residual output
    out = torch.empty((batch, seq_len, n_heads, head_dim), device=device, dtype=torch.float32)
    if use_hybrid:
        bcg = batch * n_chunks * n_groups
        c_fp32 = _pack_bc_fp32(C_c, chunk_size)
        y_off_raw = _strict_ieee_bmm(
            c_fp32.view(bcg, chunk_size, state_size),
            prev_states.view(bcg, heads_per_group * head_dim, state_size).transpose(1, 2),
        ).view(batch, n_chunks, n_groups, chunk_size, heads_per_group, head_dim)
        if cache_fwd:
            cached_c_fp32 = c_fp32
        else:
            del c_fp32
        if use_diag_bmm:
            bch = batch * n_chunks * n_heads
            m_decay = _build_m_decay(cb, da_cs, seq_c, has_seq, seq_len, n_heads, heads_per_group)
            x_dt = _pack_xdt_fp32(x_c, dt_eff, chunk_size, use_dt=True)
            y_diag = _strict_ieee_bmm(
                m_decay.view(bch, chunk_size, chunk_size),
                x_dt.view(bch, chunk_size, head_dim),
            ).view(batch, n_chunks, n_heads, chunk_size, head_dim)
            if cache_fwd:
                cached_m_decay = m_decay
            else:
                del m_decay
            del x_dt
            cm_bm = _block_size(chunk_size, 32)
            cm_bp = _block_size(head_dim, 64)
            cm_grid = (batch * n_chunks, n_heads, triton.cdiv(chunk_size, cm_bm) * triton.cdiv(head_dim, cm_bp))
            _ssd_combine_fwd_out_kernel[cm_grid](
                x_c,
                y_diag,
                y_off_raw,
                da_cs,
                D_c,
                seq_c,
                out,
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                x_c.stride(3),
                y_diag.stride(0),
                y_diag.stride(1),
                y_diag.stride(2),
                y_diag.stride(3),
                y_diag.stride(4),
                y_off_raw.stride(0),
                y_off_raw.stride(1),
                y_off_raw.stride(2),
                y_off_raw.stride(3),
                y_off_raw.stride(4),
                y_off_raw.stride(5),
                seq_c.stride(0) if has_seq else 0,
                seq_c.stride(1) if has_seq else 0,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                seq_len,
                n_chunks,
                n_heads,
                head_dim,
                HEADS_PER_GROUP=heads_per_group,
                CHUNK_SIZE=chunk_size,
                HAS_SEQ_IDX=has_seq,
                BLOCK_M=cm_bm,
                BLOCK_P=cm_bp,
                num_warps=4,
                num_stages=2,
            )
            del y_diag
        else:
            _ssd_chunk_scan_diag_fwd_kernel[(batch * n_chunks, n_heads, num_m * num_p)](
                x_c,
                cb,
                y_off_raw,
                dt_eff,
                da_cs,
                D_c,
                seq_c,
                out,
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                x_c.stride(3),
                cb.stride(0),
                cb.stride(1),
                cb.stride(2),
                cb.stride(3),
                cb.stride(4),
                y_off_raw.stride(0),
                y_off_raw.stride(1),
                y_off_raw.stride(2),
                y_off_raw.stride(3),
                y_off_raw.stride(4),
                y_off_raw.stride(5),
                seq_c.stride(0) if has_seq else 0,
                seq_c.stride(1) if has_seq else 0,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                seq_len,
                n_chunks,
                head_dim,
                HEADS_PER_GROUP=heads_per_group,
                CHUNK_SIZE=chunk_size,
                HAS_SEQ_IDX=has_seq,
                BLOCK_M=block_m,
                BLOCK_P=block_p,
                BLOCK_K=inner_k,
                INPUT_PRECISION=fp32_dot_prec,
                USE_BF16_DOT=use_bf16_dot,
                num_warps=ieee_warps,
                num_stages=ieee_stages,
            )
        del y_off_raw
    else:
        _ssd_chunk_scan_fwd_kernel[(batch * n_chunks, n_heads, num_m * num_p)](
            x_c,
            cb,
            C_c,
            prev_states,
            dt_eff,
            da_cs,
            D_c,
            seq_c,
            out,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            cb.stride(0),
            cb.stride(1),
            cb.stride(2),
            cb.stride(3),
            cb.stride(4),
            C_c.stride(0),
            C_c.stride(1),
            C_c.stride(2),
            C_c.stride(3),
            prev_states.stride(0),
            prev_states.stride(1),
            prev_states.stride(2),
            prev_states.stride(3),
            prev_states.stride(4),
            seq_c.stride(0) if has_seq else 0,
            seq_c.stride(1) if has_seq else 0,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            seq_len,
            n_chunks,
            head_dim,
            state_size,
            HEADS_PER_GROUP=heads_per_group,
            CHUNK_SIZE=chunk_size,
            HAS_SEQ_IDX=has_seq,
            BLOCK_M=block_m,
            BLOCK_P=block_p,
            BLOCK_K=inner_k,
            BLOCK_N=inner_n,
            INPUT_PRECISION=fp32_dot_prec,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=ieee_warps,
            num_stages=ieee_stages,
        )
    del cb

    if return_bwd_cache:
        bwd_cache = (cached_m_decay, cached_b_fp32, cached_c_fp32, cached_x_scaled) if cache_fwd else None
        return out, (final_states if return_final_states else None), dt_eff, da_cs, prev_states, bwd_cache
    return out, (final_states if return_final_states else None), dt_eff, da_cs, prev_states


def _run_ssd_backward(
    dout: torch.Tensor,
    dfinal_states: torch.Tensor | None,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    out: torch.Tensor,
    dt_eff: torch.Tensor,
    da_cs: torch.Tensor,
    prev_states: torch.Tensor,
    chunk_size: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    needs_init_grad: bool,
    precision: str | None = None,
    hybrid_bmm: bool = True,
    cached_m_decay: torch.Tensor | None = None,
    cached_b_fp32: torch.Tensor | None = None,
    cached_c_fp32: torch.Tensor | None = None,
    cached_x_scaled: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    batch, seq_len, n_heads, head_dim = x.shape
    n_groups, state_size = B.shape[2], B.shape[3]
    heads_per_group = n_heads // n_groups
    n_chunks = triton.cdiv(seq_len, chunk_size)
    device = x.device

    bf16_dot_prec, fp32_dot_prec, use_bf16_dot = _resolve_dot_mode(x.dtype, precision)
    dcb_dot_prec = bf16_dot_prec if dout.dtype in (torch.bfloat16, torch.float16) else fp32_dot_prec
    use_hybrid = hybrid_bmm and fp32_dot_prec == "ieee" and not use_bf16_dot
    dt_min = float(dt_limit[0])
    dt_max = 3.4e38 if math.isinf(dt_limit[1]) else float(dt_limit[1])

    dout_c = _ensure_inner_contiguous(dout)
    x_c = _ensure_inner_contiguous(x)
    dt_c = _ensure_inner_contiguous(dt)
    A_c = A.contiguous()
    B_c = _ensure_inner_contiguous(B)
    C_c = _ensure_inner_contiguous(C)
    D_c = D.contiguous()
    out_c = _ensure_inner_contiguous(out)
    dt_bias_c = dt_bias.contiguous() if dt_bias is not None else A_c
    seq_c = seq_idx.contiguous() if seq_idx is not None else x_c
    dfinal_c = dfinal_states.contiguous() if dfinal_states is not None else prev_states

    has_dt_bias = dt_bias is not None
    has_seq = seq_idx is not None
    has_dfinal = dfinal_states is not None

    block_m = _block_size(chunk_size, 64)
    block_k = _block_size(chunk_size, 64)
    block_p = _block_size(head_dim, 64)
    block_n = _block_size(state_size, 64)
    inner_m = _block_size(chunk_size, 32)
    inner_p = _block_size(head_dim, 32)
    inner_n = _block_size(state_size, 32)
    block_q = max(16, triton.next_power_of_2(chunk_size))

    num_m = triton.cdiv(chunk_size, block_m)
    num_k = triton.cdiv(chunk_size, block_k)
    num_p = triton.cdiv(head_dim, block_p)
    num_n = triton.cdiv(state_size, block_n)

    # 1. Recompute transient group-shared CB only when m_decay was not cached from forward
    use_diag_bmm = use_hybrid and (batch * n_chunks * n_heads * chunk_size * chunk_size * 4 <= _DIAG_BMM_MAX_BYTES)
    cb: torch.Tensor | None = None
    if not (use_diag_bmm and cached_m_decay is not None):
        cb = torch.empty((batch, n_chunks, n_groups, chunk_size, chunk_size), device=device, dtype=torch.float32)
        _ssd_bmm_chunk_fwd_kernel[(batch * n_chunks, n_groups, num_m * num_k)](
            C_c,
            B_c,
            cb,
            C_c.stride(0),
            C_c.stride(1),
            C_c.stride(2),
            C_c.stride(3),
            B_c.stride(0),
            B_c.stride(1),
            B_c.stride(2),
            B_c.stride(3),
            cb.stride(0),
            cb.stride(1),
            cb.stride(2),
            cb.stride(3),
            cb.stride(4),
            seq_len,
            n_chunks,
            state_size,
            CHUNK_SIZE=chunk_size,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_N=inner_n,
            INPUT_PRECISION=bf16_dot_prec,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=4,
            num_stages=2,
        )

    # 2. Local dprev_states from y_off (under hybrid, reuses do_scaled immediately for dC_off!)
    ieee_warps = 8 if fp32_dot_prec == "ieee" else 4
    ieee_stages = 1 if fp32_dot_prec == "ieee" else 2
    bcg = batch * n_chunks * n_groups
    c_fp32: torch.Tensor | None = None
    dc_off: torch.Tensor | None = None
    if use_hybrid:
        c_fp32 = cached_c_fp32 if cached_c_fp32 is not None else _pack_bc_fp32(C_c, chunk_size)
        do_scaled = _scale_pack_dout_start(dout_c, da_cs, seq_c, has_seq, n_groups, chunk_size)
        do_scaled_2d = do_scaled.view(bcg, chunk_size, heads_per_group * head_dim)
        dprev_local = _strict_ieee_bmm(
            do_scaled_2d.transpose(1, 2),
            c_fp32.view(bcg, chunk_size, state_size),
        ).view(batch, n_chunks, n_heads, head_dim, state_size)
        dc_off = _strict_ieee_bmm(
            do_scaled_2d,
            prev_states.view(bcg, heads_per_group * head_dim, state_size),
        ).view(batch, n_chunks, n_groups, chunk_size, state_size)
        del do_scaled, do_scaled_2d
    else:
        dprev_local = torch.empty_like(prev_states)
        _ssd_bwd_dprev_states_kernel[(batch * n_chunks, n_heads, num_p * num_n)](
            dout_c,
            C_c,
            da_cs,
            seq_c,
            dprev_local,
            dout_c.stride(0),
            dout_c.stride(1),
            dout_c.stride(2),
            dout_c.stride(3),
            C_c.stride(0),
            C_c.stride(1),
            C_c.stride(2),
            C_c.stride(3),
            seq_c.stride(0) if has_seq else 0,
            seq_c.stride(1) if has_seq else 0,
            dprev_local.stride(0),
            dprev_local.stride(1),
            dprev_local.stride(2),
            dprev_local.stride(3),
            dprev_local.stride(4),
            seq_len,
            n_chunks,
            head_dim,
            state_size,
            HEADS_PER_GROUP=heads_per_group,
            CHUNK_SIZE=chunk_size,
            HAS_SEQ_IDX=has_seq,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            BLOCK_M=inner_m,
            INPUT_PRECISION=fp32_dot_prec,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=ieee_warps,
            num_stages=ieee_stages,
        )

    # 3. Reverse inter-chunk state passing -> dchunk_states, dda_end_pass, optional dinit_states
    dim_pn = head_dim * state_size
    block_d = min(128, max(16, triton.next_power_of_2(dim_pn)))
    n_d_tiles = triton.cdiv(dim_pn, block_d)
    dchunk_states = torch.empty_like(prev_states)
    dda_end_partial = torch.empty((batch, n_chunks, n_heads, n_d_tiles), device=device, dtype=torch.float32)
    dinit_states = (
        torch.empty((batch, n_heads, head_dim, state_size), device=device, dtype=torch.float32)
        if needs_init_grad
        else prev_states
    )
    _ssd_state_passing_bwd_kernel[(batch * n_heads, n_d_tiles)](
        prev_states,
        dprev_local,
        da_cs,
        dfinal_c,
        seq_c,
        dchunk_states,
        dda_end_partial,
        dinit_states,
        prev_states.stride(0),
        prev_states.stride(1),
        prev_states.stride(2),
        dfinal_c.stride(0) if has_dfinal else 0,
        dfinal_c.stride(1) if has_dfinal else 0,
        seq_c.stride(0) if has_seq else 0,
        seq_c.stride(1) if has_seq else 0,
        dinit_states.stride(0) if needs_init_grad else 0,
        dinit_states.stride(1) if needs_init_grad else 0,
        seq_len,
        n_chunks,
        n_heads,
        dim_pn,
        n_d_tiles,
        CHUNK_SIZE=chunk_size,
        HAS_DFINAL_STATES=has_dfinal,
        HAS_SEQ_IDX=has_seq,
        HAS_DINIT_STATES=needs_init_grad,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )
    del dprev_local
    dda_end_pass = dda_end_partial.sum(dim=-1)
    del dda_end_partial

    # 4. Group-shared dCB (zero-init under hybrid so skipped strictly upper-triangular tiles are exact 0.0 for bmm)
    dcb_bm = _block_size(chunk_size, 64 if dcb_dot_prec == "ieee" else 32)
    dcb_bk = _block_size(chunk_size, 64 if dcb_dot_prec == "ieee" else 32)
    dcb_num_m = triton.cdiv(chunk_size, dcb_bm)
    dcb_num_k = triton.cdiv(chunk_size, dcb_bk)
    dcb_warps = 8 if dcb_dot_prec == "ieee" else 4
    dcb_stages = 1 if dcb_dot_prec == "ieee" else 2
    dcb_alloc = torch.zeros if use_hybrid else torch.empty
    dcb = dcb_alloc((batch, n_chunks, n_groups, chunk_size, chunk_size), device=device, dtype=torch.float32)
    _ssd_bwd_dcb_kernel[(batch * n_chunks, n_groups, dcb_num_m * dcb_num_k)](
        dout_c,
        x_c,
        dt_eff,
        da_cs,
        seq_c,
        dcb,
        dout_c.stride(0),
        dout_c.stride(1),
        dout_c.stride(2),
        dout_c.stride(3),
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        x_c.stride(3),
        seq_c.stride(0) if has_seq else 0,
        seq_c.stride(1) if has_seq else 0,
        dcb.stride(0),
        dcb.stride(1),
        dcb.stride(2),
        dcb.stride(3),
        dcb.stride(4),
        seq_len,
        n_chunks,
        n_heads,
        head_dim,
        HEADS_PER_GROUP=heads_per_group,
        CHUNK_SIZE=chunk_size,
        HAS_SEQ_IDX=has_seq,
        BLOCK_M=dcb_bm,
        BLOCK_K=dcb_bk,
        BLOCK_P=inner_p,
        INPUT_PRECISION=dcb_dot_prec,
        USE_BF16_DOT=use_bf16_dot,
        num_warps=dcb_warps,
        num_stages=dcb_stages,
    )

    b_fp32: torch.Tensor | None = None
    dC: torch.Tensor | None = None
    db_diag: torch.Tensor | None = None
    if use_hybrid:
        assert c_fp32 is not None and dc_off is not None
        b_fp32 = cached_b_fp32 if cached_b_fp32 is not None else _pack_bc_fp32(B_c, chunk_size)
        dcb_2d = dcb.view(bcg, chunk_size, chunk_size)
        dc_diag = _strict_ieee_bmm(dcb_2d, b_fp32.view(bcg, chunk_size, state_size)).view(
            batch, n_chunks, n_groups, chunk_size, state_size
        )
        dC = _add_unpack_bc(dc_diag, dc_off, seq_len, C.dtype)
        del dc_diag, dc_off
        db_diag = _strict_ieee_bmm(dcb_2d.transpose(1, 2), c_fp32.view(bcg, chunk_size, state_size)).view(
            batch, n_chunks, n_groups, chunk_size, state_size
        )
        del dcb, dcb_2d, c_fp32

    # 5. dx + per-p-tile partials
    dx_bk = _block_size(chunk_size, 32 if use_diag_bmm else (64 if fp32_dot_prec == "ieee" else 32))
    dx_bm = _block_size(chunk_size, 32)
    dx_bp = _block_size(head_dim, 64)
    dx_num_k = triton.cdiv(chunk_size, dx_bk)
    dx_num_p = triton.cdiv(head_dim, dx_bp)
    dx = torch.empty((batch, seq_len, n_heads, head_dim), device=device, dtype=x.dtype)
    ddt_dir_part = torch.empty((batch, n_heads, n_chunks, dx_num_p, chunk_size), device=device, dtype=torch.float32)
    dda_pos_part = torch.empty((batch, n_heads, n_chunks, dx_num_p, chunk_size), device=device, dtype=torch.float32)
    dd_part = torch.empty((batch, n_chunks, n_heads, dx_num_k, dx_num_p), device=device, dtype=torch.float32)
    dda_st_part = torch.empty((batch, n_chunks, n_heads, dx_num_k, dx_num_p), device=device, dtype=torch.float32)

    if use_hybrid:
        assert b_fp32 is not None
        dx_st_raw = _strict_ieee_bmm(
            b_fp32.view(bcg, chunk_size, state_size),
            dchunk_states.view(bcg, heads_per_group * head_dim, state_size).transpose(1, 2),
        ).view(batch, n_chunks, n_groups, chunk_size, heads_per_group, head_dim)
        del b_fp32
        if use_diag_bmm:
            bch = batch * n_chunks * n_heads
            if cached_m_decay is not None:
                m_decay = cached_m_decay
            else:
                assert cb is not None
                m_decay = _build_m_decay(cb, da_cs, seq_c, has_seq, seq_len, n_heads, heads_per_group)
                del cb
            dout_fp32 = _pack_xdt_fp32(dout_c, dt_eff, chunk_size, use_dt=False)
            dx_diag = _strict_ieee_bmm(
                m_decay.view(bch, chunk_size, chunk_size).transpose(1, 2),
                dout_fp32.view(bch, chunk_size, head_dim),
            ).view(batch, n_chunks, n_heads, chunk_size, head_dim)
            del m_decay, dout_fp32
            _ssd_bwd_dx_combine_partials_kernel[(batch * n_chunks, n_heads, dx_num_k * dx_num_p)](
                x_c,
                dout_c,
                out_c,
                dx_diag,
                dx_st_raw,
                dt_eff,
                da_cs,
                D_c,
                seq_c,
                dx,
                ddt_dir_part,
                dda_pos_part,
                dd_part,
                dda_st_part,
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                x_c.stride(3),
                dout_c.stride(0),
                dout_c.stride(1),
                dout_c.stride(2),
                dout_c.stride(3),
                out_c.stride(0),
                out_c.stride(1),
                out_c.stride(2),
                out_c.stride(3),
                dx_diag.stride(0),
                dx_diag.stride(1),
                dx_diag.stride(2),
                dx_diag.stride(3),
                dx_diag.stride(4),
                dx_st_raw.stride(0),
                dx_st_raw.stride(1),
                dx_st_raw.stride(2),
                dx_st_raw.stride(3),
                dx_st_raw.stride(4),
                dx_st_raw.stride(5),
                seq_c.stride(0) if has_seq else 0,
                seq_c.stride(1) if has_seq else 0,
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                dx.stride(3),
                seq_len,
                n_chunks,
                n_heads,
                head_dim,
                dx_num_p,
                HEADS_PER_GROUP=heads_per_group,
                CHUNK_SIZE=chunk_size,
                HAS_SEQ_IDX=has_seq,
                BLOCK_K=dx_bk,
                BLOCK_P=dx_bp,
                num_warps=4,
                num_stages=2,
            )
            del dx_st_raw, dx_diag
        else:
            _ssd_bwd_dx_diag_partials_kernel[(batch * n_chunks, n_heads, dx_num_k * dx_num_p)](
                x_c,
                dout_c,
                out_c,
                cb,
                dx_st_raw,
                dt_eff,
                da_cs,
                D_c,
                seq_c,
                dx,
                ddt_dir_part,
                dda_pos_part,
                dd_part,
                dda_st_part,
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                x_c.stride(3),
                dout_c.stride(0),
                dout_c.stride(1),
                dout_c.stride(2),
                dout_c.stride(3),
                out_c.stride(0),
                out_c.stride(1),
                out_c.stride(2),
                out_c.stride(3),
                cb.stride(0),
                cb.stride(1),
                cb.stride(2),
                cb.stride(3),
                cb.stride(4),
                dx_st_raw.stride(0),
                dx_st_raw.stride(1),
                dx_st_raw.stride(2),
                dx_st_raw.stride(3),
                dx_st_raw.stride(4),
                dx_st_raw.stride(5),
                seq_c.stride(0) if has_seq else 0,
                seq_c.stride(1) if has_seq else 0,
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                dx.stride(3),
                seq_len,
                n_chunks,
                n_heads,
                head_dim,
                dx_num_p,
                HEADS_PER_GROUP=heads_per_group,
                CHUNK_SIZE=chunk_size,
                HAS_SEQ_IDX=has_seq,
                BLOCK_K=dx_bk,
                BLOCK_M=dx_bm,
                BLOCK_P=dx_bp,
                INPUT_PRECISION=fp32_dot_prec,
                USE_BF16_DOT=use_bf16_dot,
                num_warps=ieee_warps,
                num_stages=ieee_stages,
            )
            del dx_st_raw, cb
    else:
        _ssd_bwd_dx_partials_kernel[(batch * n_chunks, n_heads, dx_num_k * dx_num_p)](
            x_c,
            dout_c,
            out_c,
            cb,
            B_c,
            dchunk_states,
            dt_eff,
            da_cs,
            D_c,
            seq_c,
            dx,
            ddt_dir_part,
            dda_pos_part,
            dd_part,
            dda_st_part,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            dout_c.stride(0),
            dout_c.stride(1),
            dout_c.stride(2),
            dout_c.stride(3),
            out_c.stride(0),
            out_c.stride(1),
            out_c.stride(2),
            out_c.stride(3),
            cb.stride(0),
            cb.stride(1),
            cb.stride(2),
            cb.stride(3),
            cb.stride(4),
            B_c.stride(0),
            B_c.stride(1),
            B_c.stride(2),
            B_c.stride(3),
            dchunk_states.stride(0),
            dchunk_states.stride(1),
            dchunk_states.stride(2),
            dchunk_states.stride(3),
            dchunk_states.stride(4),
            seq_c.stride(0) if has_seq else 0,
            seq_c.stride(1) if has_seq else 0,
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            dx.stride(3),
            seq_len,
            n_chunks,
            n_heads,
            head_dim,
            state_size,
            dx_num_p,
            HEADS_PER_GROUP=heads_per_group,
            CHUNK_SIZE=chunk_size,
            HAS_SEQ_IDX=has_seq,
            BLOCK_K=dx_bk,
            BLOCK_M=dx_bm,
            BLOCK_P=dx_bp,
            BLOCK_N=inner_n,
            INPUT_PRECISION=fp32_dot_prec,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=ieee_warps,
            num_stages=ieee_stages,
        )
        del cb

    ddt_direct = ddt_dir_part.sum(dim=3).contiguous() if dx_num_p > 1 else ddt_dir_part.squeeze(3)
    dda_pos = dda_pos_part.sum(dim=3).contiguous() if dx_num_p > 1 else dda_pos_part.squeeze(3)
    dD = dd_part.sum(dim=(0, 1, 3, 4))
    dda_end_total = (dda_end_pass + dda_st_part.sum(dim=(3, 4))).contiguous()
    del ddt_dir_part, dda_pos_part, dd_part, dda_st_part, dda_end_pass

    # 6. Reverse cumsum -> ddt, dA, ddt_bias
    ddt = torch.empty((batch, seq_len, n_heads), device=device, dtype=dt.dtype)
    da_part = torch.empty((batch, n_chunks, n_heads), device=device, dtype=torch.float32)
    ddt_bias_part = (
        torch.empty((batch, n_chunks, n_heads), device=device, dtype=torch.float32) if has_dt_bias else da_part
    )
    _ssd_bwd_ddt_da_kernel[(batch * n_chunks, n_heads)](
        dt_c,
        dt_eff,
        A_c,
        dt_bias_c,
        ddt_direct,
        dda_pos,
        dda_end_total,
        ddt,
        da_part,
        ddt_bias_part,
        dt_c.stride(0),
        dt_c.stride(1),
        dt_c.stride(2),
        ddt.stride(0),
        ddt.stride(1),
        ddt.stride(2),
        seq_len,
        n_chunks,
        n_heads,
        dt_min,
        dt_max,
        CHUNK_SIZE=chunk_size,
        HAS_DT_BIAS=has_dt_bias,
        DT_SOFTPLUS=dt_softplus,
        BLOCK_Q=block_q,
        num_warps=4,
        num_stages=2,
    )
    dA = da_part.sum(dim=(0, 1))
    ddt_bias = ddt_bias_part.sum(dim=(0, 1)) if has_dt_bias else None
    del ddt_direct, dda_pos, dda_end_total, da_part

    # 7. Group-accumulated dC and dB
    if use_hybrid:
        assert dC is not None and db_diag is not None
        x_scaled = (
            cached_x_scaled
            if cached_x_scaled is not None
            else _scale_pack_x_end(x_c, dt_eff, da_cs, seq_c, has_seq, n_groups, chunk_size)
        )
        db_st = _strict_ieee_bmm(
            x_scaled.view(bcg, chunk_size, heads_per_group * head_dim),
            dchunk_states.view(bcg, heads_per_group * head_dim, state_size),
        ).view(batch, n_chunks, n_groups, chunk_size, state_size)
        del x_scaled, dchunk_states
        dB = _add_unpack_bc(db_diag, db_st, seq_len, B.dtype)
        del db_diag, db_st
    else:
        bc_bq = _block_size(chunk_size, 64 if fp32_dot_prec == "ieee" else 32)
        bc_bk = _block_size(chunk_size, 32)
        bc_bn = _block_size(state_size, 64)
        bc_num_q = triton.cdiv(chunk_size, bc_bq)
        bc_num_n = triton.cdiv(state_size, bc_bn)
        dC = torch.empty((batch, seq_len, n_groups, state_size), device=device, dtype=C.dtype)
        _ssd_bwd_dc_kernel[(batch * n_chunks, n_groups, bc_num_q * bc_num_n)](
            dcb,
            B_c,
            dout_c,
            prev_states,
            da_cs,
            seq_c,
            dC,
            dcb.stride(0),
            dcb.stride(1),
            dcb.stride(2),
            dcb.stride(3),
            dcb.stride(4),
            B_c.stride(0),
            B_c.stride(1),
            B_c.stride(2),
            B_c.stride(3),
            dout_c.stride(0),
            dout_c.stride(1),
            dout_c.stride(2),
            dout_c.stride(3),
            prev_states.stride(0),
            prev_states.stride(1),
            prev_states.stride(2),
            prev_states.stride(3),
            prev_states.stride(4),
            seq_c.stride(0) if has_seq else 0,
            seq_c.stride(1) if has_seq else 0,
            dC.stride(0),
            dC.stride(1),
            dC.stride(2),
            dC.stride(3),
            seq_len,
            n_chunks,
            n_heads,
            head_dim,
            state_size,
            HEADS_PER_GROUP=heads_per_group,
            CHUNK_SIZE=chunk_size,
            HAS_SEQ_IDX=has_seq,
            BLOCK_Q=bc_bq,
            BLOCK_N=bc_bn,
            BLOCK_K=bc_bk,
            BLOCK_P=inner_p,
            INPUT_PRECISION=fp32_dot_prec,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=ieee_warps,
            num_stages=ieee_stages,
        )
        dB = torch.empty((batch, seq_len, n_groups, state_size), device=device, dtype=B.dtype)
        _ssd_bwd_db_kernel[(batch * n_chunks, n_groups, bc_num_q * bc_num_n)](
            dcb,
            C_c,
            x_c,
            dchunk_states,
            dt_eff,
            da_cs,
            seq_c,
            dB,
            dcb.stride(0),
            dcb.stride(1),
            dcb.stride(2),
            dcb.stride(3),
            dcb.stride(4),
            C_c.stride(0),
            C_c.stride(1),
            C_c.stride(2),
            C_c.stride(3),
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            dchunk_states.stride(0),
            dchunk_states.stride(1),
            dchunk_states.stride(2),
            dchunk_states.stride(3),
            dchunk_states.stride(4),
            seq_c.stride(0) if has_seq else 0,
            seq_c.stride(1) if has_seq else 0,
            dB.stride(0),
            dB.stride(1),
            dB.stride(2),
            dB.stride(3),
            seq_len,
            n_chunks,
            n_heads,
            head_dim,
            state_size,
            HEADS_PER_GROUP=heads_per_group,
            CHUNK_SIZE=chunk_size,
            HAS_SEQ_IDX=has_seq,
            BLOCK_Q=bc_bq,
            BLOCK_N=bc_bn,
            BLOCK_K=bc_bk,
            BLOCK_P=inner_p,
            INPUT_PRECISION=fp32_dot_prec,
            USE_BF16_DOT=use_bf16_dot,
            num_warps=ieee_warps,
            num_stages=ieee_stages,
        )
        del dcb, dchunk_states

    return (
        dx,
        ddt,
        dA.to(A.dtype),
        dB,
        dC,
        dD.to(D.dtype),
        ddt_bias.to(dt_bias.dtype) if ddt_bias is not None and dt_bias is not None else None,
        dinit_states.to(x.dtype) if needs_init_grad else None,
    )


class _TritonMamba2ChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        return_final_states: bool,
        precision: str | None,
        hybrid_bmm: bool,
        save_bwd_cache: bool,
    ):
        fwd_res = _run_ssd_forward(
            hidden_states,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_limit,
            return_final_states,
            seq_idx,
            precision=precision,
            hybrid_bmm=hybrid_bmm,
            return_bwd_cache=save_bwd_cache,
        )
        if save_bwd_cache:
            out, final_states, dt_eff, da_cs, prev_states, bwd_cache = fwd_res
        else:
            out, final_states, dt_eff, da_cs, prev_states = fwd_res
            bwd_cache = None
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.return_final_states = return_final_states
        ctx.precision = precision
        ctx.hybrid_bmm = hybrid_bmm
        ctx.init_dtype = initial_states.dtype if initial_states is not None else torch.float32
        cached_m, cached_b, cached_c, cached_xs = bwd_cache if bwd_cache is not None else (None, None, None, None)
        ctx.save_for_backward(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            seq_idx,
            out,
            dt_eff,
            da_cs,
            prev_states,
            cached_m,
            cached_b,
            cached_c,
            cached_xs,
        )
        if return_final_states:
            return out, final_states
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        dout = grad_outputs[0]
        dfinal = grad_outputs[1] if ctx.return_final_states and len(grad_outputs) > 1 else None
        (
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            seq_idx,
            out,
            dt_eff,
            da_cs,
            prev_states,
            cached_m,
            cached_b,
            cached_c,
            cached_xs,
        ) = ctx.saved_tensors
        needs_init = bool(ctx.needs_input_grad[7])
        dx, ddt, dA, dB, dC, dD, ddt_bias, dinit = _run_ssd_backward(
            dout,
            dfinal,
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            seq_idx,
            out,
            dt_eff,
            da_cs,
            prev_states,
            ctx.chunk_size,
            ctx.dt_softplus,
            ctx.dt_limit,
            needs_init,
            precision=ctx.precision,
            hybrid_bmm=ctx.hybrid_bmm,
            cached_m_decay=cached_m,
            cached_b_fp32=cached_b,
            cached_c_fp32=cached_c,
            cached_x_scaled=cached_xs,
        )
        if dinit is not None:
            dinit = dinit.to(ctx.init_dtype)
        return dx, ddt, dA, dB, dC, dD, ddt_bias, dinit, None, None, None, None, None, None, None, None


def supports_triton_ssd(hidden_states: torch.Tensor, B: torch.Tensor, chunk_size: int) -> bool:
    """Whether ``triton_mamba2_chunk_scan`` handles these shapes (power-of-2 chunk size <= 256, heads % groups == 0)."""
    if hidden_states.ndim != 4 or B.ndim != 4:
        return False
    n_heads = hidden_states.shape[2]
    n_groups = B.shape[2]
    if n_groups <= 0 or n_heads % n_groups != 0:
        return False
    return _is_power_of_two(chunk_size) and 8 <= chunk_size <= 256


def triton_mamba2_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
    *,
    precision: str | None = None,
    hybrid_bmm: bool = True,
):
    """Hybrid strict-IEEE cuBLAS SGEMM + Triton Mamba-2 SSD chunk scan with native ``seq_idx`` isolation.

    Returns ``output`` (``[B, L, H, P]`` fp32), or ``(output, final_states)`` when ``return_final_states=True``.
    """
    if (
        seq_idx is not None
        and (initial_states is not None or return_final_states)
        and seq_idx.shape[1] > 1
        and bool((seq_idx[:, 1:] != seq_idx[:, :-1]).any())
    ):
        raise ValueError(
            "A row holding several documents has no one state to carry through a cache; seq_idx marks "
            "training rows, which take none."
        )
    save_bwd_cache = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (hidden_states, dt, A, B, C, D, dt_bias, initial_states)
    )
    return _TritonMamba2ChunkScan.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        chunk_size,
        dt_softplus,
        dt_limit,
        return_final_states,
        precision,
        hybrid_bmm,
        save_bwd_cache,
    )
