"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 1024
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16
_UNSET = object()


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    valid_rows_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_VALID_ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    n_limit = tl.load(valid_rows_ptr).to(tl.int64) if HAS_VALID_ROWS else n_src
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        # Uniform CTA-wide branch: skips sentinel slots (50% at ep=2, 87.5% at ep=8) with zero divergence.
        if src_row < n_limit:
            vals = tl.load(
                src_ptr + src_row * hidden + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            if HAS_WEIGHT:
                vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
            acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_sorted", "tokens_stride_units"])
def _gather_permute_kernel(
    tokens_ptr,
    token_idx_ptr,
    out_ptr,
    valid_rows_ptr,
    n_sorted,
    hidden,
    tokens_stride_units,
    HAS_VALID_ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_VALID_ROWS:  # noqa: SIM102
        if row >= tl.load(valid_rows_ptr).to(tl.int64):
            return
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    row_base = (token * tokens_stride_units) * STRIDE_SCALE
    vals = tl.load(tokens_ptr + row_base + cols, mask=col_mask, other=0.0, eviction_policy="evict_last")
    tl.store(out_ptr + row * hidden + cols, vals, mask=col_mask, eviction_policy="evict_first")


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride_units", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    valid_rows_ptr,
    hidden,
    grad_out_stride_units,
    weight_grad,
    HAS_VALID_ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    STRIDE_SCALE: tl.constexpr = 1,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    if HAS_VALID_ROWS:  # noqa: SIM102
        if row >= tl.load(valid_rows_ptr).to(tl.int64):
            if weight_grad:
                tl.store(grad_weight_ptr + row, 0.0)
            return
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    grad_row_base = (token * grad_out_stride_units) * STRIDE_SCALE
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + grad_row_base + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(
            tl.float32
        )
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask, eviction_policy="evict_first")
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _row_tile_for_hidden(hidden: int) -> tuple[int, int]:
    """Keyed solely on ``hidden`` (never row count) so one compile serves every receive size."""
    if hidden % 1024 != 0 and hidden % 256 == 0:
        return 512, 2  # 64 threads x 8 bf16 = LDG.128, 3x less tail waste on widths like 2816
    return _BLOCK_H, 4


def _unpermute_bwd_tile_for_hidden(hidden: int) -> tuple[int, int]:
    """128-bit ``LDG.128/STG.128`` tile for ``_weighted_unpermute_bwd_kernel`` (64 threads x 8 bf16 = 512 cols)."""
    if hidden % 1024 != 0 and hidden % 256 == 0:
        return 512, 2
    return _BLOCK_H, 4


def _stride_scale_and_units(stride: int) -> tuple[int, int]:
    """Factor out an 8-element alignment constant so Triton lowers unspecialized row strides to ``LDG.128``."""
    if stride % 8 == 0:
        return 8, stride // 8
    return 1, stride


def _gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    valid_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < limit``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    block_h, num_warps = _row_tile_for_hidden(hidden)
    grid = (n_out, triton.cdiv(hidden, block_h))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        valid_rows if valid_rows is not None else src,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        HAS_VALID_ROWS=valid_rows is not None,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    return out


def _gather_permute(
    tokens: torch.Tensor, sorted_token_idx: torch.Tensor, valid_rows: torch.Tensor | None = None
) -> torch.Tensor:
    """``tokens[sorted_token_idx]`` with L2 persistence on ``tokens`` and streaming writes on ``out``; skips rows
    at or past ``valid_rows`` when given (sentinel tail ignored by grouped GEMMs)."""
    n_sorted, hidden = sorted_token_idx.shape[0], tokens.shape[-1]
    out = torch.empty((n_sorted, hidden), device=tokens.device, dtype=tokens.dtype)
    if n_sorted == 0:
        return out
    if tokens.stride(-1) != 1:
        tokens = tokens.contiguous()
    block_h, num_warps = _row_tile_for_hidden(hidden)
    stride_scale, stride_units = _stride_scale_and_units(tokens.stride(0))
    grid = (n_sorted, triton.cdiv(hidden, block_h))
    _gather_permute_kernel[grid](
        tokens,
        sorted_token_idx.contiguous(),
        out,
        valid_rows if valid_rows is not None else tokens,
        n_sorted,
        hidden,
        stride_units,
        HAS_VALID_ROWS=valid_rows is not None,
        BLOCK_H=block_h,
        STRIDE_SCALE=stride_scale,
        num_warps=num_warps,
    )
    return out


def padded_gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if valid_rows is not None:
        n_src = src.shape[0]
        limit = valid_rows.to(device=inv_map.device, dtype=inv_map.dtype)
        inv_map = torch.where(inv_map < limit, inv_map, n_src)
        row_valid = torch.arange(n_src, device=src.device, dtype=limit.dtype) < limit
        src = torch.where(row_valid.unsqueeze(-1), src, 0)
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight, valid_rows=valid_rows)
    return padded_gather_reduce(src, inv_map, weight, valid_rows=valid_rows)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        valid_rows: torch.Tensor | None = _UNSET,
    ):
        passed_valid = valid_rows is not _UNSET
        vr = None if not passed_valid else valid_rows
        ctx.passed_valid = passed_valid
        ctx.save_for_backward(inv_map, vr)
        if tokens.is_cuda:
            return _gather_permute(tokens, sorted_token_idx, valid_rows=vr)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        inv_map, vr = ctx.saved_tensors
        grad = gather_reduce_rows(grad_sorted, inv_map, valid_rows=vr)
        if ctx.passed_valid:
            return grad, None, None, None
        return grad, None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it. When ``valid_rows`` is set, rows at or past it are
    sentinel padding: never read in forward or backward, ``grad_weights`` is zeroed there, and ``grad_expert`` rows
    past ``valid_rows`` are left unwritten on CUDA (downstream grouped GEMMs ignore rows past ``offs[-1]``)."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map, valid_rows=_UNSET):
        passed_valid = valid_rows is not _UNSET
        vr = None if not passed_valid else valid_rows
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.passed_valid = passed_valid
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous(), vr)
        return gather_reduce_rows(expert_out, inv_map, weights, valid_rows=vr)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx, vr = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if vr is not None:
                row_valid = torch.arange(sorted_token_idx.shape[0], device=grad_out.device, dtype=vr.dtype) < vr
                grad_expert = torch.where(row_valid.unsqueeze(-1), grad_expert, 0)
            if not ctx.weight_grad:
                return (grad_expert, None, None, None, None) if ctx.passed_valid else (grad_expert, None, None, None)
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            safe_expert_out = torch.where(row_valid.unsqueeze(-1), expert_out, 0) if vr is not None else expert_out
            grad_weights = (gathered.to(accumulate) * safe_expert_out.to(accumulate)).sum(-1)
            if vr is not None:
                grad_weights = torch.where(row_valid, grad_weights, 0)
            gw = grad_weights.to(weights.dtype)
            return (grad_expert, gw, None, None, None) if ctx.passed_valid else (grad_expert, gw, None, None)
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            block_h, num_warps = _unpermute_bwd_tile_for_hidden(hidden)
            stride_scale, stride_units = _stride_scale_and_units(grad_out.stride(0))
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                vr if vr is not None else grad_expert,
                hidden,
                stride_units,
                int(ctx.weight_grad),
                HAS_VALID_ROWS=vr is not None,
                BLOCK_H=block_h,
                STRIDE_SCALE=stride_scale,
                num_warps=num_warps,
            )
        gw = grad_weights.to(weights.dtype) if ctx.weight_grad else None
        return (grad_expert, gw, None, None, None) if ctx.passed_valid else (grad_expert, gw, None, None)


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=torch.float32, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
