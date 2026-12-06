"""A sync-free expert exchange for two-rank EP on small batches (``HALO_EP2_SYNC_FREE``, off by default).

DeepEP's dispatch reads per-expert receive counts on the host and sizes its buffers from them, so every MoE layer
stalls the host once per forward and splits the layer around a host decision. At two EP ranks and a few thousand
tokens a static exchange moves little: each rank all-gathers both ranks' tokens, routing ids and gate weights; sorts
the slots its own experts hold, sending every other slot to a sentinel group past them; runs the grouped expert FFN
over its experts' groups; gathers each token's weighted sum over those slots; and reduce-scatters, so each rank gets
its own tokens' sum over both ranks' experts. Every shape is fixed by the token count and ``top_k``, nothing is read
back, and the backward is the same exchange reversed (a reduce-scatter's gradient is an all-gather).

The per-rank partial is the sum DeepEP's receiving rank forms over its local slots (``MoEWeightedUnpermute``, slot
order), rounded to the activation dtype; the reduce-scatter then adds the two ranks' partials, as DeepEP's combine
does. Whether each expert row matches DeepEP's bit for bit depends on the grouped GEMM taking the same tile path for
the same group sizes, so the path is validated against DeepEP on GPU and documented as fp32-close until then.

Both ranks must hold the same token count (fixed-length rows do), checked once on the first call, and the count must
fit ``HALO_EP2_SYNC_FREE_TOKENS`` (default 4096): a larger micro-batch raises on every rank rather than splitting the
ranks across two exchanges."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist

from halo.env import env_flag, env_positive_int
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert

EP2_SYNC_FREE_ENV = "HALO_EP2_SYNC_FREE"
EP2_SYNC_FREE_TOKENS_ENV = "HALO_EP2_SYNC_FREE_TOKENS"
_checked_groups: set[int] = set()


def ep2_sync_free_enabled() -> bool:
    return env_flag(EP2_SYNC_FREE_ENV, False)


def ep2_sync_free_tokens() -> int:
    return env_positive_int(EP2_SYNC_FREE_TOKENS_ENV, 4096)


class _AllGatherRows(torch.autograd.Function):
    """``x`` of every rank stacked along dim 0, rank order; the gradient reduce-scatters back."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        ctx.group = group
        world = dist.get_world_size(group)
        return _all_gather(x, group, world)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return _reduce_scatter(grad, ctx.group, dist.get_world_size(ctx.group)), None


class _ReduceScatterRows(torch.autograd.Function):
    """Rank ``r`` gets block ``r`` of the rank-wise sum of ``x``; the gradient all-gathers back."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        ctx.group = group
        world = dist.get_world_size(group)
        return _reduce_scatter(x, group, world)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return _all_gather(grad, ctx.group, dist.get_world_size(ctx.group)), None


def _gloo(group: dist.ProcessGroup) -> bool:
    return dist.get_backend(group) == dist.Backend.GLOO


def _all_gather(x: torch.Tensor, group: dist.ProcessGroup, world: int) -> torch.Tensor:
    """Every rank's ``x`` stacked along dim 0 in rank order. Gloo has no single-tensor gather: its list form instead."""
    x = x.contiguous()
    if _gloo(group):
        parts = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(parts, x, group=group)
        return torch.cat(parts)
    out = x.new_empty((world * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(out, x, group=group)
    return out


def _reduce_scatter(x: torch.Tensor, group: dist.ProcessGroup, world: int) -> torch.Tensor:
    """Block ``rank`` of the rank-wise sum of ``x``. Gloo has no reduce-scatter: a summed copy, sliced."""
    x = x.contiguous()
    if _gloo(group):
        total = x.clone()
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
        return total.chunk(world)[dist.get_rank(group)].clone()
    out = x.new_empty((x.shape[0] // world, *x.shape[1:]))
    dist.reduce_scatter_tensor(out, x, op=dist.ReduceOp.SUM, group=group)
    return out


def _gather_ids(ids: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    return _all_gather(ids, group, dist.get_world_size(group))


def _check_equal_tokens(num_tokens: int, group: dist.ProcessGroup) -> None:
    """Once per group: every rank's token count, gathered on the host. The exchange's collectives take equal shapes,
    and a rank that disagreed would wait in one while its peer ran another."""
    key = id(group)
    if key in _checked_groups:
        return
    counts = [None] * dist.get_world_size(group)
    dist.all_gather_object(counts, num_tokens, group=group)
    if len(set(counts)) != 1:
        raise RuntimeError(
            f"{EP2_SYNC_FREE_ENV}=1 exchanges equal token counts per rank, got {counts}: pack or pad the rows to one "
            f"length, or unset it."
        )
    _checked_groups.add(key)


def sync_free_expert_exchange(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    group: dist.ProcessGroup,
    expert_start: int,
    experts_per_rank: int,
    expert_ffn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """``[N, H]``: each of this rank's tokens summed over its ``top_k`` experts on every rank, ``w * ffn(x)``.

    ``topk_idx`` holds global expert ids, ``topk_weights`` their gate weights; this rank owns experts
    ``[expert_start, expert_start + experts_per_rank)``. ``expert_ffn(sorted_tokens, offs, sorted_local_ids)`` runs
    the local experts over rows sorted by expert, ``offs`` the int32 group ends; rows past the last end belong to no
    local expert and are discarded."""
    num_tokens = x.shape[0]
    capacity = ep2_sync_free_tokens()
    if num_tokens > capacity:
        raise RuntimeError(
            f"{EP2_SYNC_FREE_ENV}=1 takes at most {EP2_SYNC_FREE_TOKENS_ENV}={capacity} tokens per rank, got "
            f"{num_tokens}: raise the capacity or unset the flag for this run."
        )
    _check_equal_tokens(num_tokens, group)
    x_all = _AllGatherRows.apply(x, group)
    idx_all = _gather_ids(topk_idx, group)
    w_all = _AllGatherRows.apply(topk_weights, group)

    local = idx_all - expert_start
    is_local = (local >= 0) & (local < experts_per_rank)
    # The other rank's slots form a sentinel group after the local experts, so the sort keeps a fixed size.
    local_ids = torch.where(is_local, local, torch.full_like(local, experts_per_rank))
    local_weights = torch.where(is_local, w_all, torch.zeros_like(w_all))
    sorted_token_idx, sorted_weights, sorted_ids, offs, inv_map = sort_routing_by_expert(
        local_ids, local_weights, experts_per_rank + 1, None
    )
    sorted_tokens = MoEGatherPermute.apply(x_all, sorted_token_idx, inv_map)
    expert_offs = offs[:experts_per_rank]
    expert_out = expert_ffn(sorted_tokens, expert_offs, sorted_ids.clamp(max=experts_per_rank - 1))
    # A grouped GEMM leaves rows past the last group end unwritten; zero them before the weighted sum reads them.
    rows = torch.arange(expert_out.shape[0], device=expert_out.device)
    expert_out = torch.where((rows < expert_offs[-1]).unsqueeze(-1), expert_out, torch.zeros_like(expert_out))
    partial = MoEWeightedUnpermute.apply(
        expert_out.to(out_dtype).contiguous(),
        sorted_weights.float() if expert_out.is_cuda else sorted_weights.to(out_dtype),
        sorted_token_idx,
        inv_map,
    )
    return _ReduceScatterRows.apply(partial, group)
