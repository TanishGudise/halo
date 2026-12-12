"""Log-probs (and entropy) of target tokens straight from hidden states, never materializing the logits: a dual-chunked
(sequence × vocab) matmul with online softmax and a recompute backward. A row may carry several targets that share its
one ``log Z`` (a sampled token and its candidates). A LoRA adapter's delta joins each tile as its low-rank pair."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.fp32_matmul import gemm_dtype, mm_fp32

# The working set is a few [seq, vocab] fp32 tiles (4096 × 16384 × 4 B = 256 MiB each); tiles sized well below this
# leave the sweep launch-bound on large-vocabulary models.
SEQ_TILE = 4096
VOCAB_TILE = 16384
_DEFAULT_SEQ_TILE = SEQ_TILE
_DEFAULT_VOCAB_TILE = VOCAB_TILE
_FAST_SEQ_TILE = 8192
_FAST_VOCAB_TILE = 32768
_TRITON_TILE_BLOCK_N = 1024
_COMPACT_MIN_ROWS = 256
_COMPACT_MAX_ACTIVE_FRAC = 0.90

FAST_HEAD_LOGPROBS_ENV = "HALO_FAST_HEAD_LOGPROBS"


def fast_head_logprobs_enabled() -> bool:
    """Whether plain single-target CUDA ``chunked_head_logprobs`` uses 128-bit Triton tiles, zero-grad row
    compaction, and direct half-precision single-tile weight gradients instead of ``torch.compile`` tiles."""
    return env_flag(FAST_HEAD_LOGPROBS_ENV, True)


# A CPU compile costs seconds per graph on a path only tests take, so there the same functions run eagerly.
_COMPILED_DEVICE_TYPES = frozenset({"cuda"})

# ``deterministic`` skips on-device benchmarking, so ranks seeing the same tiles (TP, ETP replicas) and reruns compile
# the same kernels. One thread builds a graph's few small kernels in-process, sparing a pool of up to 32 workers per
# rank.
_TILE_COMPILE_OPTIONS = {"deterministic": True, "compile_threads": 1}


@dataclass(frozen=True, eq=False)
class LowRankDelta:
    """``scaling · inputs @ down.T @ up.T`` added to the head's logits: a LoRA adapter's ``lora_A`` (``down``,
    ``[r, H]``) and ``lora_B`` (``up``, ``[V, r]``) weights, ``inputs`` its own ``(..., H)`` input (the head's input
    after the adapter's dropout)."""

    inputs: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    scaling: float


def _low_rank_deltas(scalings: tuple[float, ...], tensors: Sequence[torch.Tensor]) -> list[LowRankDelta]:
    return [
        LowRankDelta(inputs, down, up, scaling)
        for scaling, (inputs, down, up) in zip(
            scalings, (tensors[i : i + 3] for i in range(0, len(tensors), 3)), strict=True
        )
    ]


def _low_rank_factors(low_rank: Sequence[LowRankDelta], start: int, end: int) -> list[torch.Tensor]:
    """Each delta's ``scaling · inputs @ down.T`` over rows ``[start, end)``: ``[rows, r]`` fp32, once per sequence
    tile, so a vocab tile pays one ``[rows, r] @ [r, width]`` GEMM per adapter."""
    return [mm_fp32(delta.inputs[start:end], delta.down.t()) * delta.scaling for delta in low_rank]


def _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end) -> torch.Tensor:
    """The tile's fp32 logits before the bias: the base GEMM plus each low-rank delta, never ``W + B·A``. The delta's
    product runs in fp32: its inner dimension is the rank, so it costs what a bf16 one does (the tile's read and write
    bound both), while rounding the factor and ``B`` to bf16 moved log-probs by up to 4e-2 nats."""
    raw = mm_fp32(hidden_chunk, weight_chunk.t())
    for delta, factor in zip(low_rank, factors, strict=True):
        raw.addmm_(factor, delta.up[vocab_start:vocab_end].t().float())
    return raw


def _head_logits(raw, bias, vocab_start, logit_scale, softcap) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Before the temperature: the fp32 bias, the logit scale, then the softcap, as the model's forward orders them.
    Also returns the cap's ``tanh``, which its derivative reuses."""
    logits = raw
    if bias is not None:
        logits = logits + bias.narrow(0, vocab_start, raw.shape[1])
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is None:
        return logits, None
    tanh = torch.tanh(logits / softcap)
    return tanh * softcap, tanh


def _is_target(targets, vocab_start, width) -> torch.Tensor:
    """An iota compare rather than an index write, so a compiled tile keeps the one-hot inside its one kernel."""
    return torch.arange(width, device=targets.device) == (targets - vocab_start).unsqueeze(-1)


def _target_slots(targets, vocab_start, width) -> tuple[torch.Tensor, torch.Tensor]:
    """``(column, in_tile)`` of each ``[rows, m]`` target in this vocab tile; an id below 0 is in no tile."""
    column = targets - vocab_start
    in_tile = (targets >= 0) & (column >= 0) & (column < width)
    return column.clamp(0, width - 1), in_tile


def _forward_tile(
    raw, bias, targets, vocab_start, max_old, sum_exp, sum_exp_z, target_logit, inv_t, logit_scale, softcap
):
    """One vocab tile folded into ``(max, Σ exp(z − max), Σ exp(z − max)·z or None, target logit)`` over
    temperature-scaled logits ``z``. The entropy rides the same sweep (``log Z − Σ exp(z − max)·z / Σ exp(z − max)``),
    sparing a second full-vocab matmul."""
    logits = _head_logits(raw, bias, vocab_start, logit_scale, softcap)[0] * inv_t
    max_new = torch.maximum(max_old, logits.amax(dim=-1))
    rescale = torch.exp(max_old - max_new)
    exps = torch.exp(logits - max_new.unsqueeze(-1))
    sum_exp = sum_exp * rescale + exps.sum(dim=-1)
    if sum_exp_z is not None:
        sum_exp_z = sum_exp_z * rescale + (exps * logits).sum(dim=-1)
    if targets.dim() == 2:
        column, in_tile = _target_slots(targets, vocab_start, raw.shape[1])
        return max_new, sum_exp, sum_exp_z, target_logit + torch.where(in_tile, logits.gather(1, column), 0.0)
    is_target = _is_target(targets, vocab_start, raw.shape[1])
    target_logit = target_logit + torch.where(is_target, logits, 0.0).sum(dim=-1)
    return max_new, sum_exp, sum_exp_z, target_logit


def _backward_tile(raw, bias, targets, vocab_start, log_z, grad, inv_t, logit_scale, softcap, grad_dtype):
    """``grad · (onehot − softmax)`` carried through the temperature, the cap's ``1 − tanh²`` and the logit scale, in
    the dtype the gradient GEMMs take. The column sum, the bias's gradient, is taken before that cast. With ``m``
    targets per row it is ``Σ_j grad_j · onehot_j − (Σ_j grad_j) · softmax`` over the unmasked ones, the one-hots
    scatter-added so no ``[rows, m, width]`` plane exists."""
    logits, tanh = _head_logits(raw, bias, vocab_start, logit_scale, softcap)
    probs = torch.exp(logits * inv_t - log_z.unsqueeze(-1))
    if targets.dim() == 2:
        column, in_tile = _target_slots(targets, vocab_start, raw.shape[1])
        grad = torch.where(targets >= 0, grad, 0.0)
        picked = torch.zeros_like(probs).scatter_add(1, column, torch.where(in_tile, grad, 0.0))
        grad_logits = (picked - grad.sum(dim=-1, keepdim=True) * probs) * inv_t
    else:
        grad = grad.unsqueeze(-1)
        is_target = _is_target(targets, vocab_start, raw.shape[1])
        grad_logits = (torch.where(is_target, grad, 0.0) - grad * probs) * inv_t
    if tanh is not None:
        grad_logits = grad_logits * (1.0 - tanh.square())
    if logit_scale is not None:
        grad_logits = grad_logits * logit_scale
    return grad_logits.to(grad_dtype), grad_logits.sum(dim=0) if bias is not None else None


def _aligned_stride_scale(stride: int, elem_bytes: int) -> tuple[int, int]:
    """Factor out a 16-byte alignment constant so Triton lowers unspecialized row strides to ``LDG.128``/``STG.128``."""
    vec_elems = max(1, 16 // elem_bytes)
    if stride % vec_elems == 0:
        return vec_elems, stride // vec_elems
    return 1, stride


@triton.jit(do_not_specialize=["M", "N", "stride_r_units", "vocab_start", "inv_t"])
def _head_logprobs_fwd_tile_kernel(
    raw_ptr,
    targets_ptr,
    max_ptr,
    sum_exp_ptr,
    target_logit_ptr,
    M,
    N,
    stride_r_units,
    vocab_start,
    inv_t,
    BLOCK_N: tl.constexpr,
    STRIDE_R_SCALE: tl.constexpr = 1,
):
    """Single-pass 128-bit streaming online softmax over one ``[M, N]`` fp32 vocab tile + O(1) target gather."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    row_base = (row * stride_r_units) * STRIDE_R_SCALE
    m = tl.load(max_ptr + row).to(tl.float32)
    s = tl.load(sum_exp_ptr + row).to(tl.float32)

    tgt = tl.load(targets_ptr + row).to(tl.int64)
    col_tgt = tgt - vocab_start
    in_tile = (col_tgt >= 0) & (col_tgt < N)
    if in_tile:
        t_val = tl.load(raw_ptr + row_base + col_tgt).to(tl.float32) * inv_t
        tl.store(target_logit_ptr + row, tl.load(target_logit_ptr + row).to(tl.float32) + t_val)

    offs = tl.arange(0, BLOCK_N)
    n_full = (N // BLOCK_N) * BLOCK_N
    for start in range(0, n_full, BLOCK_N):
        cols = tl.max_contiguous(tl.multiple_of(start + offs, BLOCK_N), BLOCK_N)
        z = tl.load(raw_ptr + row_base + cols, eviction_policy="evict_first").to(tl.float32) * inv_t
        tile_max = tl.max(z, axis=0)
        m_new = tl.maximum(m, tile_max)
        has_old = m > float("-inf")
        rescale = tl.where(has_old, tl.exp(tl.where(has_old, m - m_new, float("-inf"))), 0.0)
        s = s * rescale + tl.sum(tl.exp(z - m_new), axis=0)
        m = m_new

    if n_full < N:
        cols = n_full + offs
        mask = cols < N
        z_raw = tl.load(raw_ptr + row_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        z = tl.where(mask, z_raw * inv_t, float("-inf"))
        tile_max = tl.max(z, axis=0)
        m_new = tl.maximum(m, tile_max)
        has_old = m > float("-inf")
        rescale = tl.where(has_old, tl.exp(tl.where(has_old, m - m_new, float("-inf"))), 0.0)
        shifted = tl.where(mask, z - m_new, float("-inf"))
        s = s * rescale + tl.sum(tl.where(mask, tl.exp(shifted), 0.0), axis=0)
        m = m_new

    tl.store(max_ptr + row, m)
    tl.store(sum_exp_ptr + row, s)


@triton.jit(do_not_specialize=["M", "N", "stride_r_units", "stride_g_units", "vocab_start", "inv_t"])
def _head_logprobs_bwd_tile_kernel(
    raw_ptr,
    targets_ptr,
    log_z_ptr,
    grad_ptr,
    grad_logits_ptr,
    M,
    N,
    stride_r_units,
    stride_g_units,
    vocab_start,
    inv_t,
    BLOCK_N: tl.constexpr,
    STRIDE_R_SCALE: tl.constexpr = 1,
    STRIDE_G_SCALE: tl.constexpr = 1,
):
    """Single-pass 128-bit ``(onehot * g - g * exp(raw * inv_t - log_z)) * inv_t`` cast straight to ``grad_dtype``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    col_base = tl.program_id(1).to(tl.int64) * BLOCK_N
    row_r = (row * stride_r_units) * STRIDE_R_SCALE
    row_g = (row * stride_g_units) * STRIDE_G_SCALE

    g = tl.load(grad_ptr + row).to(tl.float32)
    lz = tl.load(log_z_ptr + row).to(tl.float32)
    col_tgt = tl.load(targets_ptr + row).to(tl.int64) - vocab_start

    if col_base + BLOCK_N <= N:
        cols = tl.max_contiguous(tl.multiple_of(col_base + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N)
        raw = tl.load(raw_ptr + row_r + cols, eviction_policy="evict_first").to(tl.float32)
        probs = tl.exp(raw * inv_t - lz)
        gl = (tl.where(cols == col_tgt, g, 0.0) - g * probs) * inv_t
        tl.store(
            grad_logits_ptr + row_g + cols,
            gl.to(grad_logits_ptr.dtype.element_ty),
            eviction_policy="evict_first",
        )
    else:
        cols = col_base + tl.arange(0, BLOCK_N)
        mask = cols < N
        raw = tl.load(raw_ptr + row_r + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        probs = tl.exp(raw * inv_t - lz)
        gl = (tl.where(cols == col_tgt, g, 0.0) - g * probs) * inv_t
        tl.store(
            grad_logits_ptr + row_g + cols,
            gl.to(grad_logits_ptr.dtype.element_ty),
            mask=mask,
            eviction_policy="evict_first",
        )


def _triton_forward_tile(
    raw: torch.Tensor,
    targets: torch.Tensor,
    vocab_start: int,
    max_old: torch.Tensor,
    sum_exp: torch.Tensor,
    target_logit: torch.Tensor,
    inv_t: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """In-place streaming online softmax fold for one plain single-target vocab tile."""
    m_rows, n_cols = raw.shape
    if m_rows == 0 or n_cols == 0:
        return max_old, sum_exp, target_logit
    if raw.stride(-1) != 1:
        raw = raw.contiguous()
    stride_r_scale, stride_r_units = _aligned_stride_scale(raw.stride(0), raw.element_size())
    _head_logprobs_fwd_tile_kernel[(m_rows,)](
        raw,
        targets.contiguous(),
        max_old,
        sum_exp,
        target_logit,
        m_rows,
        n_cols,
        stride_r_units,
        int(vocab_start),
        float(inv_t),
        BLOCK_N=_TRITON_TILE_BLOCK_N,
        STRIDE_R_SCALE=stride_r_scale,
        num_warps=4,
    )
    return max_old, sum_exp, target_logit


def _triton_backward_tile(
    raw: torch.Tensor,
    targets: torch.Tensor,
    vocab_start: int,
    log_z: torch.Tensor,
    grad: torch.Tensor,
    inv_t: float,
    grad_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 128-bit ``grad_logits`` tile in ``grad_dtype`` for one plain single-target vocab tile."""
    m_rows, n_cols = raw.shape
    if out is None or out.shape != (m_rows, n_cols) or out.dtype != grad_dtype:
        out = torch.empty((m_rows, n_cols), device=raw.device, dtype=grad_dtype)
    if m_rows == 0 or n_cols == 0:
        return out
    if raw.stride(-1) != 1:
        raw = raw.contiguous()
    stride_r_scale, stride_r_units = _aligned_stride_scale(raw.stride(0), raw.element_size())
    stride_g_scale, stride_g_units = _aligned_stride_scale(out.stride(0), out.element_size())
    grid = (m_rows, triton.cdiv(n_cols, _TRITON_TILE_BLOCK_N))
    _head_logprobs_bwd_tile_kernel[grid](
        raw,
        targets.contiguous(),
        log_z.contiguous(),
        grad.contiguous(),
        out,
        m_rows,
        n_cols,
        stride_r_units,
        stride_g_units,
        int(vocab_start),
        float(inv_t),
        BLOCK_N=_TRITON_TILE_BLOCK_N,
        STRIDE_R_SCALE=stride_r_scale,
        STRIDE_G_SCALE=stride_g_scale,
        num_warps=4,
    )
    return out


def _can_use_triton_head_tiles(
    device_type: str,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    logit_scale: float | None,
    softcap: float | None,
    compute_entropy: bool,
    low_rank: Sequence[LowRankDelta],
) -> bool:
    """Use 128-bit Triton tiles on plain single-target CUDA heads (zero Inductor mid-run recompiles)."""
    return (
        device_type == "cuda"
        and fast_head_logprobs_enabled()
        and targets.dim() == 1
        and bias is None
        and logit_scale is None
        and softcap is None
        and not compute_entropy
        and not low_rank
        and "cuda" in _COMPILED_DEVICE_TYPES
    )


def _resolve_seq_tile(use_triton_tiles: bool) -> int:
    if use_triton_tiles and SEQ_TILE == _DEFAULT_SEQ_TILE:
        return _FAST_SEQ_TILE
    return SEQ_TILE


def _resolve_vocab_tile(n_chunk: int, use_triton_tiles: bool) -> int:
    if use_triton_tiles and VOCAB_TILE == _DEFAULT_VOCAB_TILE and n_chunk <= _DEFAULT_SEQ_TILE:
        return _FAST_VOCAB_TILE
    return VOCAB_TILE


def _compile_tile(fn):
    """Compiled whole (a graph break raises): rows, tile width and vocab offset are symbolic, head scalars inputs."""
    return torch.compile(fn, dynamic=True, fullgraph=True, options=_TILE_COMPILE_OPTIONS)


_COMPILED_TILES = (_compile_tile(_forward_tile), _compile_tile(_backward_tile))


def _tile_functions(raw: torch.Tensor):
    """Eager on a tile one row or column wide. Dynamo specializes a size of 1, so such a tile, which a ragged batch can
    end on at any step, would compile a graph of its own mid-run, on that rank alone."""
    if raw.device.type in _COMPILED_DEVICE_TYPES and min(raw.shape) > 1:
        return _COMPILED_TILES
    return _forward_tile, _backward_tile


def _rows(t: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """A contiguous copy, as a compiled tile's guards would key on a view's base sizes, which change from step to step,
    or the stride 0 of an expanded upstream gradient (``logps.sum()``)."""
    return t[start:end].clone(memory_format=torch.contiguous_format)


def _tile_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    """fp32 and detached, so neither its dtype nor whether it trains gives a compiled tile a graph of its own."""
    return None if bias is None else bias.detach().float()


def _autocast_off(device: torch.device):
    """A caller's bf16 autocast would round an fp32 GEMM's logits to bf16 and give compiled tiles a graph per state."""
    return torch.autocast(device.type, enabled=False)


def _online_softmax_tile(
    hidden_chunk,
    weight,
    targets_chunk,
    bias,
    inv_t,
    logit_scale,
    softcap,
    compute_entropy,
    low_rank,
    factors,
    *,
    use_triton_tiles: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """One sequence tile swept over every vocab tile: ``(target logit, log Z, entropy or None)``."""
    device = hidden_chunk.device
    n_chunk = hidden_chunk.shape[0]
    vocab_tile = _resolve_vocab_tile(n_chunk, use_triton_tiles)
    max_old = torch.full((n_chunk,), float("-inf"), device=device, dtype=torch.float32)
    sum_exp = torch.zeros((n_chunk,), device=device, dtype=torch.float32)
    sum_exp_z = torch.zeros((n_chunk,), device=device, dtype=torch.float32) if compute_entropy else None
    target_logit = torch.zeros(targets_chunk.shape, device=device, dtype=torch.float32)

    for vocab_start in range(0, weight.shape[0], vocab_tile):
        vocab_end = min(vocab_start + vocab_tile, weight.shape[0])
        weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
        raw = _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
        if use_triton_tiles:
            max_old, sum_exp, target_logit = _triton_forward_tile(
                raw, targets_chunk, vocab_start, max_old, sum_exp, target_logit, inv_t
            )
        else:
            forward_tile, _ = _tile_functions(raw)
            max_old, sum_exp, sum_exp_z, target_logit = forward_tile(
                raw,
                bias,
                targets_chunk,
                vocab_start,
                max_old,
                sum_exp,
                sum_exp_z,
                target_logit,
                inv_t,
                logit_scale,
                softcap,
            )

    log_z = max_old + torch.log(sum_exp)
    return target_logit, log_z, log_z - sum_exp_z / sum_exp if compute_entropy else None


@torch.no_grad()
def _logprobs_forward(
    hidden, weight, targets, bias, temperature, logit_scale, softcap, compute_entropy, low_rank
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows = hidden.shape[0]
    inv_t = 1.0 / temperature
    bias = _tile_bias(bias)
    use_triton_tiles = _can_use_triton_head_tiles(
        hidden.device.type, targets, bias, logit_scale, softcap, compute_entropy, low_rank
    )
    seq_tile = _resolve_seq_tile(use_triton_tiles)
    logprobs = torch.empty(targets.shape, device=hidden.device, dtype=torch.float32)
    log_z = torch.empty((n_rows,), device=hidden.device, dtype=torch.float32)
    entropy = torch.zeros((n_rows,), device=hidden.device, dtype=torch.float32)

    for seq_start in range(0, n_rows, seq_tile):
        seq_end = min(seq_start + seq_tile, n_rows)
        targets_chunk = (
            targets[seq_start:seq_end].contiguous() if use_triton_tiles else _rows(targets, seq_start, seq_end)
        )
        target_logit, log_z_chunk, entropy_chunk = _online_softmax_tile(
            hidden[seq_start:seq_end],
            weight,
            targets_chunk,
            bias,
            inv_t,
            logit_scale,
            softcap,
            compute_entropy,
            low_rank,
            _low_rank_factors(low_rank, seq_start, seq_end),
            use_triton_tiles=use_triton_tiles,
        )
        log_z[seq_start:seq_end] = log_z_chunk
        logprobs[seq_start:seq_end] = target_logit - (log_z_chunk if targets.dim() == 1 else log_z_chunk.unsqueeze(-1))
        if compute_entropy:
            entropy[seq_start:seq_end] = entropy_chunk
    if targets.dim() == 2:
        logprobs = logprobs.masked_fill(targets < 0, float("-inf"))
    return logprobs, log_z, entropy


def _should_compact_zero_grad_rows(
    use_fast: bool,
    n_rows: int,
    targets: torch.Tensor,
    low_rank: Sequence[LowRankDelta],
    hidden: torch.Tensor,
) -> bool:
    """Whether ``_logprobs_backward`` should compact out exact-zero gradient rows via ``torch.nonzero``.

    Disabled on multi-rank runs (``world_size > 1``): ``torch.nonzero`` introduces a mid-backward host sync and
    per-rank active-row imbalance (the 8-rank step waits on ``max_rank(n_active)``), negating DAPO compaction gains
    while the 128-bit Triton tiles and single-tile BF16 ``direct_dw`` remain active with zero host syncs.
    """
    if not (
        use_fast
        and targets.dim() == 1
        and not low_rank
        and n_rows >= _COMPACT_MIN_ROWS
        and not (hidden.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        return False
    return not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)


def _logprobs_backward(
    hidden, weight, targets, bias, log_z, grad_logprobs, temperature, logit_scale, softcap, needs_grad, low_rank
):
    """``(grad_hidden, grad_weight, grad_bias, per delta (grad_inputs, grad_down, grad_up))``, ``None`` where
    ``needs_grad`` is false, so a frozen head builds no ``[V, H]`` buffer and runs no weight-gradient GEMM. Each logits
    tile is recomputed from the saved ``log_z`` instead of a stored ``[T, V]`` plane."""
    inv_t = 1.0 / temperature
    bias = _tile_bias(bias)
    n_rows, _ = hidden.shape
    vocab_size = weight.shape[0]
    grad_dtype = gemm_dtype(hidden)
    needs_hidden, needs_weight, needs_bias, needs_low_rank = needs_grad
    use_fast = fast_head_logprobs_enabled()
    use_triton_tiles = _can_use_triton_head_tiles(
        hidden.device.type, targets, bias, logit_scale, softcap, compute_entropy=False, low_rank=low_rank
    )
    seq_tile = _resolve_seq_tile(use_triton_tiles)

    grad_logprobs = grad_logprobs.to(torch.float32)

    # Zero-grad row compaction: under single-rank GRPO / DAPO clamping, completion tokens with exact 0.0 gradient
    # contribute identically zero to grad_hidden, grad_weight, and grad_bias.
    compact_idx: torch.Tensor | None = None
    hidden_work, targets_work, log_z_work, grad_logprobs_work, n_work = (
        hidden,
        targets,
        log_z,
        grad_logprobs,
        n_rows,
    )
    if _should_compact_zero_grad_rows(use_fast, n_rows, targets, low_rank, hidden):
        active_idx = torch.nonzero(grad_logprobs != 0, as_tuple=False).squeeze(1)
        n_active = active_idx.shape[0]
        if n_active == 0:
            grad_hidden = (
                torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32) if needs_hidden else None
            )
            grad_weight = torch.zeros(weight.shape, device=weight.device, dtype=weight.dtype) if needs_weight else None
            grad_bias = (
                torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32)
                if bias is not None and needs_bias
                else None
            )
            return grad_hidden, grad_weight, grad_bias, []
        if n_active < int(n_rows * _COMPACT_MAX_ACTIVE_FRAC):
            compact_idx = active_idx
            hidden_work = hidden.index_select(0, active_idx)
            targets_work = targets.index_select(0, active_idx)
            log_z_work = log_z.index_select(0, active_idx)
            grad_logprobs_work = grad_logprobs.index_select(0, active_idx)
            n_work = n_active

    # When one sequence tile covers every active row, each vocab slice of grad_weight is written once: cuBLAS half
    # GEMM accumulates in fp32 internally and writes weight.dtype directly, saving a 1.41 GiB fp32 buffer + cast.
    direct_dw = (
        use_fast
        and needs_weight
        and 0 < n_work <= seq_tile
        and weight.is_cuda
        and weight.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == grad_dtype
        and hidden_work.dtype == grad_dtype
        and not low_rank
    )

    grad_hidden_work = (
        torch.zeros(hidden_work.shape, device=hidden.device, dtype=torch.float32) if needs_hidden else None
    )
    if not needs_weight:
        grad_weight = None
    elif direct_dw:
        grad_weight = torch.empty(weight.shape, device=weight.device, dtype=weight.dtype)
    else:
        grad_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
    grad_bias = (
        torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32)
        if bias is not None and needs_bias
        else None
    )
    grad_low_rank = [
        tuple(
            torch.zeros(t.shape, device=t.device, dtype=torch.float32) if needs else None
            for t, needs in zip((delta.inputs, delta.down, delta.up), flags, strict=True)
        )
        for delta, flags in zip(low_rank, needs_low_rank, strict=True)
    ]

    for seq_start in range(0, n_work, seq_tile):
        seq_end = min(seq_start + seq_tile, n_work)
        hidden_chunk = hidden_work[seq_start:seq_end]
        vocab_tile = _resolve_vocab_tile(hidden_chunk.shape[0], use_triton_tiles)
        if use_triton_tiles:
            targets_chunk = targets_work[seq_start:seq_end].contiguous()
            log_z_chunk = log_z_work[seq_start:seq_end].contiguous()
            grad_chunk = grad_logprobs_work[seq_start:seq_end].contiguous()
        else:
            targets_chunk, log_z_chunk, grad_chunk = (
                _rows(t, seq_start, seq_end) for t in (targets_work, log_z_work, grad_logprobs_work)
            )
        factors = _low_rank_factors(low_rank, seq_start, seq_end)
        # A delta whose input and A are both frozen needs no gradient through its factor.
        grad_factors = [
            torch.zeros_like(factor) if grad_inputs is not None or grad_down is not None else None
            for factor, (grad_inputs, grad_down, _) in zip(factors, grad_low_rank, strict=True)
        ]
        grad_logits_buf: torch.Tensor | None = None
        for vocab_start in range(0, vocab_size, vocab_tile):
            vocab_end = min(vocab_start + vocab_tile, vocab_size)
            weight_chunk = weight[vocab_start:vocab_end].to(hidden_chunk.dtype)
            raw = _tile_raw(hidden_chunk, weight_chunk, low_rank, factors, vocab_start, vocab_end)
            if use_triton_tiles:
                grad_logits = _triton_backward_tile(
                    raw,
                    targets_chunk,
                    vocab_start,
                    log_z_chunk,
                    grad_chunk,
                    inv_t,
                    grad_dtype,
                    out=grad_logits_buf,
                )
                if grad_logits_buf is None:
                    grad_logits_buf = grad_logits
                grad_bias_tile = None
            else:
                _, backward_tile = _tile_functions(raw)
                grad_logits, grad_bias_tile = backward_tile(
                    raw,
                    bias,
                    targets_chunk,
                    vocab_start,
                    log_z_chunk,
                    grad_chunk,
                    inv_t,
                    logit_scale,
                    softcap,
                    grad_dtype,
                )
            if grad_hidden_work is not None:
                mm_fp32(grad_logits, weight_chunk, out=grad_hidden_work[seq_start:seq_end])
            if grad_weight is not None:
                if direct_dw:
                    torch.mm(grad_logits.t(), hidden_chunk, out=grad_weight[vocab_start:vocab_end])
                else:
                    mm_fp32(grad_logits.t(), hidden_chunk, out=grad_weight[vocab_start:vocab_end])
            if grad_bias is not None:
                grad_bias[vocab_start:vocab_end].add_(grad_bias_tile)
            for delta, factor, grad_factor, (_, _, grad_up) in zip(
                low_rank, factors, grad_factors, grad_low_rank, strict=True
            ):
                if grad_factor is not None:
                    mm_fp32(grad_logits, delta.up[vocab_start:vocab_end].to(grad_logits.dtype), out=grad_factor)
                if grad_up is not None:
                    mm_fp32(grad_logits.t(), factor.to(grad_logits.dtype), out=grad_up[vocab_start:vocab_end])
        for delta, grad_factor, (grad_inputs, grad_down, _) in zip(low_rank, grad_factors, grad_low_rank, strict=True):
            if grad_factor is None:
                continue
            # The factor is ``scaling · x @ A.T``, so the gradient reaching ``x`` and ``A`` takes the scaling.
            grad_factor = grad_factor * delta.scaling
            inputs_chunk = delta.inputs[seq_start:seq_end]
            if grad_inputs is not None:
                mm_fp32(grad_factor, delta.down, out=grad_inputs[seq_start:seq_end])
            if grad_down is not None:
                mm_fp32(grad_factor.t(), inputs_chunk, out=grad_down)

    if grad_hidden_work is not None and compact_idx is not None:
        grad_hidden = torch.zeros(hidden.shape, device=hidden.device, dtype=torch.float32)
        grad_hidden.index_copy_(0, compact_idx, grad_hidden_work)
    else:
        grad_hidden = grad_hidden_work

    return grad_hidden, grad_weight, grad_bias, grad_low_rank


class _HeadLogprobFunction(torch.autograd.Function):
    """Only the log-probs carry gradient; the entropy is a detached diagnostic. Each low-rank delta rides as its
    ``scaling`` in ``scalings`` and its three tensors, in order, in ``low_rank_tensors``."""

    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        scalings,
        *low_rank_tensors,
    ):
        low_rank = _low_rank_deltas(scalings, low_rank_tensors)
        with _autocast_off(hidden.device):
            logprobs, log_z, entropy = _logprobs_forward(
                hidden, weight, targets, bias, temperature, logit_scale, softcap, compute_entropy, low_rank
            )
        if bias is None:
            bias = hidden.new_empty((0,))
        ctx.save_for_backward(hidden, weight, targets, bias, log_z, *low_rank_tensors)
        ctx.has_bias = bias.numel() > 0
        ctx.temperature = temperature
        ctx.logit_scale = logit_scale
        ctx.softcap = softcap
        ctx.scalings = scalings
        ctx.mark_non_differentiable(entropy)
        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs, _grad_entropy):
        hidden, weight, targets, bias, log_z, *low_rank_tensors = ctx.saved_tensors
        bias = bias if ctx.has_bias else None
        needs_hidden, needs_weight, _, needs_bias = ctx.needs_input_grad[:4]
        needs_low_rank = ctx.needs_input_grad[9:]
        with _autocast_off(hidden.device):
            grad_hidden, grad_weight, grad_bias, grad_low_rank = _logprobs_backward(
                hidden,
                weight,
                targets,
                bias,
                log_z,
                grad_logprobs,
                ctx.temperature,
                ctx.logit_scale,
                ctx.softcap,
                (
                    needs_hidden,
                    needs_weight,
                    needs_bias,
                    [needs_low_rank[i : i + 3] for i in range(0, len(needs_low_rank), 3)],
                ),
                _low_rank_deltas(ctx.scalings, low_rank_tensors),
            )
        grad_low_rank_tensors = [
            None if grad is None else grad.to(tensor.dtype)
            for grad, tensor in zip((grad for grads in grad_low_rank for grad in grads), low_rank_tensors, strict=True)
        ]
        return (
            None if grad_hidden is None else grad_hidden.to(hidden.dtype),
            None if grad_weight is None else grad_weight.to(weight.dtype),
            None,
            None if grad_bias is None else grad_bias.to(bias.dtype),
            None,
            None,
            None,
            None,
            None,
            *grad_low_rank_tensors,
        )


def _validate_low_rank(hidden: torch.Tensor, weight: torch.Tensor, low_rank: Sequence[LowRankDelta]) -> None:
    """Raises on a delta whose shapes do not match the head: the sweep slices ``inputs`` by row and ``up`` by vocab
    tile, so extra rows would otherwise be dropped without a word."""
    for index, delta in enumerate(low_rank):
        rank = delta.down.shape[0]
        expected = {
            "inputs": (tuple(delta.inputs.shape), tuple(hidden.shape)),
            "down": (tuple(delta.down.shape), (rank, hidden.shape[-1])),
            "up": (tuple(delta.up.shape), (weight.shape[0], rank)),
        }
        wrong = {name: shapes for name, shapes in expected.items() if shapes[0] != shapes[1]}
        if wrong:
            detail = ", ".join(f"{name} {got}, expected {want}" for name, (got, want) in wrong.items())
            raise ValueError(
                f"low_rank[{index}] does not match the head (hidden {tuple(hidden.shape)}, weight "
                f"{tuple(weight.shape)}): {detail}. Pass each adapter's input shaped like hidden, lora_A as [r, H] and "
                f"lora_B as [V, r], cut to the same vocabulary as weight."
            )


def chunked_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    temperature: float,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    compute_entropy: bool = False,
    low_rank: Sequence[LowRankDelta] = (),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(logps, entropy)`` of ``targets`` under ``softcap(logit_scale · (hidden @ weight.T + Σ delta + bias)) /
    temperature``, each ``low_rank`` delta's ``inputs`` shaped like ``hidden``. ``hidden`` ``(..., H)`` and ``weight``
    ``(V, H)``. ``targets`` is ``(...)``, one per position, or ``(..., m)`` (``hidden``'s leading shape plus ``m``),
    ``m`` per position sharing its one ``log Z``: column 0 the sampled token, the rest candidate ids; an id below 0 is
    masked, its log-prob ``-inf`` and its gradient zero. ``logps`` is shaped like ``targets``, ``entropy`` like one
    target per position. The ``(..., m)`` form compiles a pair of tile graphs of its own, so a run's first call in each
    form is its warm-up. Raises ``ValueError`` on a ``low_rank`` delta whose shapes do not match the head."""
    _validate_low_rank(hidden, weight, low_rank)
    multi = targets.dim() > 1 and targets.shape[:-1] == hidden.shape[:-1]
    flat_targets = targets.reshape(-1, targets.shape[-1]) if multi else targets.reshape(-1)
    low_rank_tensors = [
        tensor
        for delta in low_rank
        for tensor in (delta.inputs.reshape(-1, delta.inputs.shape[-1]), delta.down, delta.up)
    ]
    logps, entropy = _HeadLogprobFunction.apply(
        hidden.reshape(-1, hidden.shape[-1]),
        weight,
        flat_targets,
        bias,
        temperature,
        logit_scale,
        softcap,
        compute_entropy,
        tuple(delta.scaling for delta in low_rank),
        *low_rank_tensors,
    )
    entropy_shape = targets.shape[:-1] if multi else targets.shape
    return logps.reshape(targets.shape), entropy.reshape(entropy_shape) if compute_entropy else None
