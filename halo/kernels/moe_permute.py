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


def _select_block_h(hidden: int) -> int:
    """Pick an exact power-of-two tile along ``hidden`` (e.g. ``256`` for ``2304 = 9 * 256``) to avoid masked tail lanes."""
    if hidden > 0 and hidden % 256 == 0:
        if hidden % 1024 == 0:
            return 1024
        if hidden % 512 == 0:
            return 512
        return 256
    return _BLOCK_H


def _v4_num_warps(block_h: int) -> int:
    """Choose warp count so each thread handles 8 bf16 elements (128-bit ``v4.b32`` loads/stores) on Hopper/Blackwell."""
    return max(1, min(4, block_h // 256))


@triton.jit
def _gather_permute_kernel(
    tokens_ptr,
    sorted_idx_ptr,
    out_ptr,
    hidden,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
):
    """Vectorized 128-bit ``out[row] = tokens[sorted_idx[row]]`` with L2 reuse on reads and streaming writes."""
    row = tl.program_id(0).to(tl.int64)
    src_row = tl.load(sorted_idx_ptr + row).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    if EXACT_H:
        vals = tl.load(tokens_ptr + src_row * hidden + cols, cache_modifier=".ca")
        tl.store(out_ptr + row * hidden + cols, vals, eviction_policy="evict_first")
    else:
        mask = cols < hidden
        vals = tl.load(tokens_ptr + src_row * hidden + cols, mask=mask, other=0.0, cache_modifier=".ca")
        tl.store(out_ptr + row * hidden + cols, vals, mask=mask, eviction_policy="evict_first")


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = True if EXACT_H else (cols < hidden)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        load_mask = valid if EXACT_H else (col_mask & valid)
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=load_mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    if EXACT_H:
        tl.store(out_ptr + row * hidden + cols, acc, eviction_policy="evict_first")
    else:
        tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask, eviction_policy="evict_first")


@triton.jit
def _weighted_unpermute_bwd_dx_kernel(
    grad_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    hidden: tl.constexpr,
    grad_out_stride,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
):
    """2D-tiled 128-bit ``grad_expert[row] = weight[row] * grad_out[tok[row]]`` when router weights are frozen."""
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    if EXACT_H:
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, cache_modifier=".ca").to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, eviction_policy="evict_first")
    else:
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0, cache_modifier=".ca").to(
            tl.float32
        )
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask, eviction_policy="evict_first")


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden: tl.constexpr,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
    CONTIGUOUS_GRAD: tl.constexpr = False,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    grad_base = token * hidden if CONTIGUOUS_GRAD else token * grad_out_stride
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        if EXACT_H:
            grad = tl.load(grad_out_ptr + grad_base + cols, cache_modifier=".ca").to(tl.float32)
            tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, eviction_policy="evict_first")
            if weight_grad:
                y = tl.load(expert_out_ptr + row * hidden + cols, eviction_policy="evict_first").to(tl.float32)
                dot += grad * y
        else:
            mask = cols < hidden
            grad = tl.load(grad_out_ptr + grad_base + cols, mask=mask, other=0.0, cache_modifier=".ca").to(tl.float32)
            tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask, eviction_policy="evict_first")
            if weight_grad:
                y = tl.load(
                    expert_out_ptr + row * hidden + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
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


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    block_h = _select_block_h(hidden)
    grid = (n_out, triton.cdiv(hidden, block_h))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=block_h,
        EXACT_H=(hidden % block_h == 0),
        num_warps=_v4_num_warps(block_h),
    )
    return out


def _gather_permute(tokens: torch.Tensor, sorted_token_idx: torch.Tensor) -> torch.Tensor:
    n_sorted = sorted_token_idx.shape[0]
    hidden = tokens.shape[-1]
    out = torch.empty((n_sorted, hidden), device=tokens.device, dtype=tokens.dtype)
    if n_sorted == 0 or hidden == 0:
        return out
    tokens = tokens.contiguous()
    block_h = _select_block_h(hidden)
    grid = (n_sorted, triton.cdiv(hidden, block_h))
    _gather_permute_kernel[grid](
        tokens,
        sorted_token_idx.contiguous(),
        out,
        hidden,
        BLOCK_H=block_h,
        EXACT_H=(hidden % block_h == 0),
        num_warps=_v4_num_warps(block_h),
    )
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        if tokens.is_cuda:
            return _gather_permute(tokens, sorted_token_idx)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            block_h = _select_block_h(hidden)
            exact_h = hidden % block_h == 0
            nw = _v4_num_warps(block_h)
            if not ctx.weight_grad:
                grid = (n_sorted, triton.cdiv(hidden, block_h))
                _weighted_unpermute_bwd_dx_kernel[grid](
                    grad_out,
                    weights,
                    sorted_token_idx,
                    grad_expert,
                    hidden,
                    grad_out.stride(0),
                    BLOCK_H=block_h,
                    EXACT_H=exact_h,
                    num_warps=nw,
                )
            else:
                _weighted_unpermute_bwd_kernel[(n_sorted,)](
                    grad_out,
                    expert_out,
                    weights,
                    sorted_token_idx,
                    grad_expert,
                    grad_weights,
                    hidden,
                    grad_out.stride(0),
                    1,
                    BLOCK_H=block_h,
                    EXACT_H=exact_h,
                    CONTIGUOUS_GRAD=(grad_out.stride(0) == hidden),
                    num_warps=nw,
                )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


class _FrozenMoEGluDownUnpermute(torch.autograd.Function):
    """Fused ``packed_glu -> frozen down_proj grouped_mm -> MoEWeightedUnpermute`` using the exact adjoint identity
    ``dw[r] = <g[r], act[r] @ W_down[e]> = <g[r] @ W_down[e]^T, act[r]>``:

    Eliminates saving ``expert_out`` (``-36.0 KiB/tok`` per call at Inkling-2-Mini dims, ``-27.0 GiB`` across 48 calls
    at 16k tokens), eliminates reading ``expert_out`` during backward (``-34.6 GB/step`` at 4096x5), and fuses the
    router-weight gradient inner product into the GLU backward pass with zero extra ``grouped_mm`` calls."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        down_weight: torch.Tensor,
        offs: torch.Tensor,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        combine,
    ) -> torch.Tensor:
        from halo.kernels.fused_glu import _as_rows, _glu_forward  # noqa: PLC0415

        rows2d = _as_rows(gate_up)
        width = rows2d.shape[-1] // 2
        offs_i32 = offs.to(torch.int32)
        weights_c = weights.contiguous()
        if rows2d.is_cuda:
            act = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
            expert_out = torch.nn.functional.grouped_mm(act, down_weight, offs=offs_i32)
        else:
            act = combine(rows2d[:, :width], rows2d[:, width:])
            expert_out = _cpu_grouped_mm_2d_3d(act, down_weight, offs_i32)
        del act
        out = gather_reduce_rows(expert_out.contiguous(), inv_map, weights_c)
        del expert_out

        ctx.combine = combine
        ctx.orig_shape = gate_up.shape
        ctx.weight_grad = ctx.needs_input_grad[3]
        ctx.save_for_backward(rows2d, down_weight, offs_i32, weights_c, sorted_token_idx.contiguous())
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        from halo.kernels.fused_glu import _glu_backward_weighted_dot  # noqa: PLC0415

        rows2d, down_weight, offs_i32, weights_c, sorted_token_idx = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        if any(s == 0 for s in grad_out.stride()):
            if grad_out.numel() == 0:
                grad_out = torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
            else:
                grad_out = grad_out.contiguous()

        if grad_out.is_cuda:
            g_perm = _gather_permute(grad_out, sorted_token_idx)
            u = torch.nn.functional.grouped_mm(g_perm, down_weight.transpose(-2, -1), offs=offs_i32)
            del g_perm
            d_rows2d = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
            dw_fp32 = _glu_backward_weighted_dot(
                rows2d[:, :width],
                rows2d[:, width:],
                u,
                weights_c,
                d_rows2d[:, :width],
                d_rows2d[:, width:],
                ctx.combine,
                compute_dw=ctx.weight_grad,
            )
            del u
            d_weights = dw_fp32.to(weights_c.dtype) if dw_fp32 is not None else None
            return d_rows2d.view(ctx.orig_shape), None, None, d_weights, None, None, None

        # CPU fallback for unit tests (exact same adjoint identity).
        g_perm = grad_out.index_select(0, sorted_token_idx)
        u = _cpu_grouped_mm_2d_3d(g_perm, down_weight.transpose(-2, -1), offs_i32)
        with torch.enable_grad():
            g_in = rows2d[:, :width].detach().requires_grad_(True)
            u_in = rows2d[:, width:].detach().requires_grad_(True)
            act = ctx.combine(g_in, u_in)
            dout = u * weights_c.unsqueeze(-1).to(u.dtype)
            d_g, d_u = torch.autograd.grad(act, (g_in, u_in), dout)
        d_rows2d = torch.cat([d_g, d_u], dim=-1)
        d_weights = None
        if ctx.weight_grad:
            acc = torch.promote_types(u.dtype, torch.float32)
            d_weights = (u.to(acc) * act.detach().to(acc)).sum(-1).to(weights_c.dtype)
        return d_rows2d.view(ctx.orig_shape), None, None, d_weights, None, None, None


def _cpu_grouped_mm_2d_3d(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    starts = [0] + offs[:-1].tolist()
    ends = offs.tolist()
    chunks = [mat_a[s:e] @ mat_b[i] for i, (s, e) in enumerate(zip(starts, ends, strict=True))]
    return torch.cat(chunks, dim=0) if chunks else mat_a.new_empty((0, mat_b.shape[-1]))


def frozen_moe_glu_down_unpermute(
    gate_up: torch.Tensor,
    down_weight: torch.Tensor,
    offs: torch.Tensor,
    weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    combine,
) -> torch.Tensor:
    """Fused adjoint ``GLU -> frozen down_proj -> MoEWeightedUnpermute`` (zero ``expert_out`` HBM save)."""
    return _FrozenMoEGluDownUnpermute.apply(gate_up, down_weight, offs, weights, sorted_token_idx, inv_map, combine)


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
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    unpermuted_frozen = MoEWeightedUnpermute.apply(expert_out, weights.detach(), sorted_token_idx, inv_map)
    torch.autograd.grad(unpermuted_frozen.sum(), (expert_out,))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
