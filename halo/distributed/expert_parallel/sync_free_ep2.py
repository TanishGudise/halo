"""A sync-free expert exchange for two-rank EP on small batches (``HALO_EP2_SYNC_FREE``, off by default): each rank
all-gathers both ranks' tokens and routing, runs its own experts' slots through the grouped FFN with every shape fixed
and nothing read back to the host, and reduce-scatters the weighted sums, so an EP layer can sit inside a CUDA graph.
Both ranks hold the same token count; above ``HALO_EP2_SYNC_FREE_TOKENS`` the layer takes DeepEP. Design and numerics:
agent-docs/parallelism/expert-parallelism.md#sync-free-ep2-exchange."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist

from halo.env import env_flag, env_positive_int
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert

EP2_SYNC_FREE_ENV = "HALO_EP2_SYNC_FREE"
EP2_SYNC_FREE_TOKENS_ENV = "HALO_EP2_SYNC_FREE_TOKENS"
# Tokens per rank up to which the exchange runs by default on non-Gemma models; Gemma 4 overrides via
# EPGemma4MoELayer.sync_free_token_cap (4,096 standard; 16,384 on >=200 GiB GPUs with tail compaction above 8,192).
DEFAULT_SYNC_FREE_TOKENS = 1024
# Above this per-rank token count outside CUDA graph capture, trim the ~50% non-local sentinel rows to ``offs[-1]``
# before allocating sorted_tokens/gate_up/glu/expert_out, saving ~56.8 GiB at 16,384 tokens on Gemma 4 26B-A4B.
COMPACT_TAIL_MIN_TOKENS = 8192
# ``(group, token count)`` pairs whose count every rank was checked to share.
_checked_groups: set[tuple[int, int]] = set()


def ep2_sync_free_enabled() -> bool:
    return env_flag(EP2_SYNC_FREE_ENV, False)


def ep2_sync_free_tokens() -> int:
    return env_positive_int(EP2_SYNC_FREE_TOKENS_ENV, DEFAULT_SYNC_FREE_TOKENS)


def fits_sync_free_exchange(num_tokens: int, group: dist.ProcessGroup, *, max_tokens: int | None = None) -> bool:
    """COLLECTIVE the first time a group sees ``num_tokens``. Whether a micro-batch of ``num_tokens`` per rank takes the
    exchange rather than DeepEP: at most ``max_tokens`` (default :func:`ep2_sync_free_tokens`), a choice every rank
    makes alike once their counts are checked equal (a rank on the other exchange would wait in a collective its peer
    never enters)."""
    _check_equal_tokens(num_tokens, group)
    cap = ep2_sync_free_tokens() if max_tokens is None else max_tokens
    return num_tokens <= cap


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


class _AllGatherRouting(torch.autograd.Function):
    """Pack ``topk_idx`` (int32) and ``topk_weights`` (fp32 bitcast to int32) into one ``[N, K, 2]`` int32
    ``all_gather`` collective (saving 30 NCCL launches/step across 30 Gemma 4 layers) with exact ``_reduce_scatter``
    backward on ``topk_weights``."""

    @staticmethod
    def forward(
        ctx, topk_idx: torch.Tensor, topk_weights: torch.Tensor, group: dist.ProcessGroup
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.group = group
        world = dist.get_world_size(group)
        idx_i32 = topk_idx.to(torch.int32)
        w_bits = topk_weights.contiguous().view(torch.int32)
        packed = torch.stack((idx_i32, w_bits), dim=-1)
        gathered = _all_gather(packed, group, world)
        idx_all = gathered[..., 0].to(topk_idx.dtype)
        w_all = gathered[..., 1].contiguous().view(torch.float32)
        ctx.mark_non_differentiable(idx_all)
        return idx_all, w_all

    @staticmethod
    def backward(ctx, grad_idx: torch.Tensor | None, grad_w: torch.Tensor):
        return None, _reduce_scatter(grad_w, ctx.group, dist.get_world_size(ctx.group)), None


def _gather_ids(ids: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    return _all_gather(ids, group, dist.get_world_size(group))


def _gather_routing(
    topk_idx: torch.Tensor, topk_weights: torch.Tensor, group: dist.ProcessGroup
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather routing ids and gate weights in one packed collective when ``topk_weights`` is fp32 and ids fit int32."""
    if topk_weights.dtype == torch.float32 and topk_idx.dtype in (torch.int32, torch.int64):
        return _AllGatherRouting.apply(topk_idx, topk_weights, group)
    return _gather_ids(topk_idx, group), _AllGatherRows.apply(topk_weights, group)


def _check_equal_tokens(num_tokens: int, group: dist.ProcessGroup) -> None:
    """Once per group and token count: every rank's count, gathered on the host. The exchange's collectives take equal
    shapes, and a rank that disagreed would wait in one while its peer ran another."""
    key = (id(group), num_tokens)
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
    max_tokens: int | None = None,
    compact_tail: bool | None = None,
) -> torch.Tensor:
    """``[N, H]``: each of this rank's tokens summed over its ``top_k`` experts on every rank, ``w * ffn(x)``.

    ``topk_idx`` holds global expert ids, ``topk_weights`` their gate weights; this rank owns experts
    ``[expert_start, expert_start + experts_per_rank)``. ``expert_ffn(sorted_tokens, offs, sorted_local_ids)`` runs
    the local experts over rows sorted by expert, ``offs`` the int32 group ends; rows past the last end belong to no
    local expert and are discarded. Above :data:`COMPACT_TAIL_MIN_TOKENS` outside CUDA graph capture (or when
    ``compact_tail=True``), slices sorted buffers to ``int(offs[-1].item())`` so saved MoE activations match DeepEP's
    ``[~N*K]`` HBM footprint with zero extra memory."""
    num_tokens = x.shape[0]
    capacity = ep2_sync_free_tokens() if max_tokens is None else max_tokens
    if num_tokens > capacity:
        raise RuntimeError(
            f"{EP2_SYNC_FREE_ENV}=1 takes at most {EP2_SYNC_FREE_TOKENS_ENV}={capacity} tokens per rank, got "
            f"{num_tokens}: raise the capacity or unset the flag for this run."
        )
    _check_equal_tokens(num_tokens, group)
    x_all = _AllGatherRows.apply(x, group)
    idx_all, w_all = _gather_routing(topk_idx, topk_weights, group)

    # Native allow_nonlocal counting sort keeps E_PAD at experts_per_rank (64 vs 128 on Gemma 4), skips storing the
    # ~50% non-local sentinel tail, and zeroes non-local gate weight gradients in backward via F.pad(..., (0, 1)).
    sorted_token_idx, sorted_weights, sorted_ids, expert_offs, inv_map = sort_routing_by_expert(
        idx_all - expert_start, w_all, experts_per_rank, None, allow_nonlocal=True
    )
    capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    should_compact = (
        (not capturing and num_tokens > COMPACT_TAIL_MIN_TOKENS)
        if compact_tail is None
        else (compact_tail and not capturing)
    )
    end_row: torch.Tensor | None = expert_offs[-1]
    inv_for_permute = inv_map
    if should_compact:
        n_valid = int(expert_offs[-1].item())
        if n_valid > 0:
            sorted_token_idx = sorted_token_idx[:n_valid]
            sorted_weights = sorted_weights[:n_valid]
            sorted_ids = sorted_ids[:n_valid]
            # On CUDA, _gather_reduce_kernel skips inv_map entries >= n_src (= n_valid) natively; on CPU, clamp the
            # 2*N*K sentinel to n_valid so padded_gather_reduce indexes its appended zero row.
            if not x.is_cuda:
                inv_for_permute = inv_map.clamp(max=n_valid)
            end_row = None
    # A grouped GEMM ignores rows past expert_offs[-1] in forward and leaves them uninitialized in expert_out and in
    # grad_sorted_tokens. Passing end_row (when uncompacted) skips the ~50% sentinel tail in-kernel without host syncs;
    # when compacted, sorted buffers already hold exact valid rows [0:n_valid].
    sorted_tokens = MoEGatherPermute.apply(x_all, sorted_token_idx, inv_for_permute, end_row)
    expert_out = expert_ffn(sorted_tokens, expert_offs, sorted_ids)
    partial = MoEWeightedUnpermute.apply(
        expert_out.to(out_dtype).contiguous(),
        sorted_weights.float() if expert_out.is_cuda else sorted_weights.to(out_dtype),
        sorted_token_idx,
        inv_for_permute,
        end_row,
    )
    return _ReduceScatterRows.apply(partial, group)
