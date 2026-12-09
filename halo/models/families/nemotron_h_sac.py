"""Lossless 3-tier adaptive gradient checkpointing (uncheckpointed -> selective SAC -> full) for Nemotron-H.

Nemotron-3.5-Lightning-30B-A3B at EP=8 uses ~42-48 GiB static HBM out of 141 GiB on H200 (and 268 GiB on B300),
and our pure-Triton Mamba-2 SSD kernel eliminates the ~5.9 GiB ``[B, C, Q, Q, H]`` activation plane. Bypassing
full reentrant GC on layers that fit inside the HBM budget eliminates the +37% ``causal_conv1d`` recompute,
100% of Mamba-2 recompute, and 100% of DeepEP MoE recompute with bit-identical gradients.

Rank uniformity: the tier assignment depends strictly on ``(block_types, n_tokens, total_mem_gib, safety_gib,
sac_enabled)`` — never on rank-local allocator stats. For variable-length packed offline GRPO micro-batches,
:func:`nemotron_gc_token_scope` passes the rank-uniform ``max_tokens`` agreed across ranks so every EP8/FSDP2
rank selects the exact same tier per layer.
"""

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Iterator, Sequence

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from halo.distributed.expert_parallel.sync_free_ep import sync_free_moe_unckpt_gib_per_1k
from halo.env import env_flag, env_float
from halo.models.gradient_checkpointing import scoped_checkpoint_func

NEMOTRON_ADAPTIVE_GC_ENV = "HALO_NEMOTRON_ADAPTIVE_GC"
NEMOTRON_SAC_ENV = "HALO_NEMOTRON_SAC"
NEMOTRON_GC_SAFETY_GIB_ENV = "HALO_NEMOTRON_GC_SAFETY_GIB"

# Keeps peak VRAM safely <= 115 GiB on 141 GiB H200 (26 GiB safety headroom).
_NEMOTRON_GC_SAFETY_GIB_DEFAULT = 26.0
# Calibrated to Nemotron-3.5-Lightning-30B-A3B at EP=8 (~42-48 GiB static weights+grads+Adam+DeepEP).
_NEMOTRON_STATIC_GIB = 48.0
_NEMOTRON_BASE_PER_1K_TOK_GIB = 1.0
# Uncheckpointed activation cost per layer per 1k tokens with Triton SSD (no [B, C, Q, Q, H] plane):
_MAMBA_UNCKPT_PER_1K_GIB = 0.055
_MOE_UNCKPT_PER_1K_GIB = 0.075
_ATTN_UNCKPT_PER_1K_GIB = 0.040
# Selective SAC keeps long-contraction matmuls + attention (~3x smaller than uncheckpointed).
_SAC_PER_1K_GIB = 0.022

SAC_MIN_CONTRACTION = 2048

_aten = torch.ops.aten

_MATMUL_LEFT_OPERAND = {
    _aten.mm.default: 0,
    _aten.bmm.default: 0,
    _aten._grouped_mm.default: 0,
    _aten.addmm.default: 1,
    _aten.baddbmm.default: 1,
}

_ALWAYS_SAVE_OPS = frozenset(
    op
    for name in (
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
    )
    if (op := getattr(getattr(_aten, name, None), "default", None)) is not None
)

_thread_local = threading.local()


def nemotron_adaptive_gc_enabled() -> bool:
    """Whether Nemotron-H uses the rank-uniform budget-aware adaptive GC/SAC planner on CUDA."""
    return env_flag(NEMOTRON_ADAPTIVE_GC_ENV, True)


def nemotron_sac_enabled() -> bool:
    """Whether Nemotron-H's adaptive GC planner uses selective activation checkpointing before full recompute."""
    return env_flag(NEMOTRON_SAC_ENV, True)


def nemotron_gc_safety_gib() -> float:
    """Safety headroom (GiB) kept below total device HBM when planning Nemotron-H GC/SAC tiers."""
    return max(0.0, float(env_float(NEMOTRON_GC_SAFETY_GIB_ENV, _NEMOTRON_GC_SAFETY_GIB_DEFAULT)))


@contextlib.contextmanager
def nemotron_gc_token_scope(n_tokens: int) -> Iterator[None]:
    """Pin a rank-uniform token count for :func:`plan_nemotron_gc_tiers` across the enclosed forward pass."""
    prev = getattr(_thread_local, "plan_tokens", None)
    _thread_local.plan_tokens = int(n_tokens)
    try:
        yield
    finally:
        _thread_local.plan_tokens = prev


def current_nemotron_gc_plan_tokens(default_tokens: int) -> int:
    """Rank-uniform token count for adaptive GC planning (scope override when active, else ``default_tokens``)."""
    pinned = getattr(_thread_local, "plan_tokens", None)
    return int(pinned) if pinned is not None else int(default_tokens)


def nemotron_sac_policy(ctx, op, *args, **kwargs) -> CheckpointPolicy:
    """``MUST_SAVE`` for long-contraction matmuls (``>= SAC_MIN_CONTRACTION``) and SDPA, else ``PREFER_RECOMPUTE``."""
    if op in _ALWAYS_SAVE_OPS:
        return CheckpointPolicy.MUST_SAVE
    index = _MATMUL_LEFT_OPERAND.get(op)
    if index is not None and len(args) > index:
        left = args[index]
        if isinstance(left, torch.Tensor) and left.ndim >= 2 and left.shape[-1] >= SAC_MIN_CONTRACTION:
            return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _sac_context_fn():
    return create_selective_checkpoint_contexts(nemotron_sac_policy)


nemotron_sac_checkpoint = scoped_checkpoint_func(
    functools.partial(checkpoint, use_reentrant=False, context_fn=_sac_context_fn)
)


def _layer_unckpt_gib(block_type: str, k_tok: float, *, moe_per_1k_gib: float = _MOE_UNCKPT_PER_1K_GIB) -> float:
    if block_type == "moe":
        return moe_per_1k_gib * k_tok
    if block_type in ("mamba", "linear_attention"):
        return _MAMBA_UNCKPT_PER_1K_GIB * k_tok
    return _ATTN_UNCKPT_PER_1K_GIB * k_tok


def _layer_priority(block_type: str) -> int:
    """Uncheckpoint MoE first (avoids DeepEP replay + grouped GEMM), then Mamba (avoids conv1d + SSD recompute),
    then Attention."""
    if block_type == "moe":
        return 0
    if block_type in ("mamba", "linear_attention"):
        return 1
    return 2


def plan_nemotron_gc_tiers(
    block_types: Sequence[str],
    n_tokens: int,
    total_mem_gib: float,
    *,
    safety_gib: float | None = None,
    sac_enabled: bool | None = None,
    static_gib: float = _NEMOTRON_STATIC_GIB,
    sync_free_ep: bool = False,
    sync_free_cap_factor: float | None = None,
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Deterministic, rank-uniform 3-tier partition ``(uncheckpointed, selective_sac, full)`` of ``range(N)``.

    Pure function of its arguments so every EP/FSDP2 rank computes the exact same tier per layer.
    """
    num_layers = len(block_types)
    if num_layers == 0:
        return frozenset(), frozenset(), frozenset()

    safety = nemotron_gc_safety_gib() if safety_gib is None else max(0.0, float(safety_gib))
    use_sac = nemotron_sac_enabled() if sac_enabled is None else bool(sac_enabled)
    k_tok = max(float(n_tokens), 1.0) / 1000.0
    moe_per_1k = sync_free_moe_unckpt_gib_per_1k(sync_free_cap_factor) if sync_free_ep else _MOE_UNCKPT_PER_1K_GIB

    budget = float(total_mem_gib) - safety - float(static_gib) - _NEMOTRON_BASE_PER_1K_TOK_GIB * k_tok
    if budget <= 0.0:
        return frozenset(), frozenset(), frozenset(range(num_layers))

    # Order layers by recompute savings priority (MoE -> Mamba -> Attention), deterministic tie-break by index.
    ordered = sorted(range(num_layers), key=lambda idx: (_layer_priority(block_types[idx]), idx))

    unckpt: set[int] = set()
    sac: set[int] = set()
    full: set[int] = set()
    used = 0.0

    # First pass: assign uncheckpointed tier greedily by priority while staying inside budget.
    remaining: list[int] = []
    for idx in ordered:
        cost = _layer_unckpt_gib(block_types[idx], k_tok, moe_per_1k_gib=moe_per_1k)
        if used + cost <= budget:
            unckpt.add(idx)
            used += cost
        else:
            remaining.append(idx)

    # Second pass: assign selective SAC to remaining layers if enabled and within remaining budget.
    sac_cost = _SAC_PER_1K_GIB * k_tok
    for idx in remaining:
        if use_sac and used + sac_cost <= budget:
            sac.add(idx)
            used += sac_cost
        else:
            full.add(idx)

    return frozenset(unckpt), frozenset(sac), frozenset(full)
