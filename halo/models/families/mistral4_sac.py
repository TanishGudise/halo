"""VRAM-aware 3-tier adaptive GC / SAC planner for Mistral-4 (Mistral-Small-4-119B EP8 on B300/H200).

On 8x B300 (268 GiB/GPU), Mistral-Small-4-119B under EP=8 with ``fp32_experts=true`` and ``fp32_non_ep_params=true``
holds ~14.9B sharded FP32 params/rank (~222 GiB steady-state for weights + grads + AdamW m/v, plus ~10 GiB DeepEP/NCCL
overhead = ~232 GiB static), leaving ~22-24 GiB usable activation headroom (after a 14 GiB safety margin).

With packed Offline GRPO (~5-7k tokens/rank), full reentrant GC recomputes all 36 MoE/DeepEP layers unnecessarily:
- Tier 1 (uncheckpointed): neither Attention nor MoE recomputed (~0.196 GiB per 1k tokens/layer).
- Tier 2 (SAC — FSDP2-safe inside ``Mistral4DecoderLayer.forward``): checkpoints only MLA ``self_attn`` (~0.3 ms) and
  keeps ``mlp`` (DeepEP dispatch/combine + grouped GEMM + shared expert) uncheckpointed (~0.140 GiB per 1k tok/layer).
- Tier 3 (full GC): full layer checkpoint (~0.015 GiB per 1k tok/layer).

The planner reserves full steady-state ``4 * param_gib + 10`` (so Step 1 never over-allocates before AdamW allocates
``m`` and ``v``), prioritizes Tier 2 (MoE/DeepEP elimination) across as many layers as fit, then upgrades remaining
budget to Tier 1. All ranks agree ``n_tokens`` and ``param_gib`` via single-scalar collectives so tier assignments are
100% deterministic and rank-uniform.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from halo.env import env_flag, env_str

MISTRAL4_ADAPTIVE_GC_ENV = "HALO_MISTRAL4_ADAPTIVE_GC"
MISTRAL4_SAC_ENV = "HALO_MISTRAL4_SAC"
MISTRAL4_GC_SAFETY_GIB_ENV = "HALO_MISTRAL4_GC_SAFETY_GIB"

_DEFAULT_SAFETY_GIB = 14.0
_STATIC_OVERHEAD_GIB = 10.0

# Conservative activation footprints (GiB per 1,024 tokens per Mistral-Small-4 layer, H=4096, M_moe=2048, top_k=4).
_FULL_GC_GIB_PER_1K = 0.015
_SAC_DELTA_GIB_PER_1K = 0.140
_ATTN_DELTA_GIB_PER_1K = 0.056

_GC_PLAN_TOKENS: ContextVar[int | None] = ContextVar("halo_mistral4_gc_plan_tokens", default=None)


def mistral4_adaptive_gc_enabled() -> bool:
    """Whether Mistral-4 uses VRAM-aware 3-tier adaptive GC/SAC when gradient checkpointing is active."""
    return env_flag(MISTRAL4_ADAPTIVE_GC_ENV, True)


def mistral4_sac_enabled() -> bool:
    """Whether adaptive GC uses Tier-2 SAC (checkpoint MLA attention only, keep MoE/DeepEP uncheckpointed)."""
    return env_flag(MISTRAL4_SAC_ENV, True)


def mistral4_gc_safety_gib() -> float:
    """Reserved HBM safety margin (GiB) kept free below total GPU memory by the Mistral-4 GC planner."""
    raw = env_str(MISTRAL4_GC_SAFETY_GIB_ENV, "").strip()
    if not raw:
        return _DEFAULT_SAFETY_GIB
    val = float(raw)
    if val < 0.0:
        raise ValueError(f"{MISTRAL4_GC_SAFETY_GIB_ENV} must be >= 0, got {val}")
    return val


@contextmanager
def mistral4_gc_token_scope(n_tokens: int) -> Iterator[None]:
    """Pin the rank-uniform token count read by Mistral-4's adaptive GC planner for this forward."""
    token = _GC_PLAN_TOKENS.set(int(n_tokens))
    try:
        yield
    finally:
        _GC_PLAN_TOKENS.reset(token)


def current_mistral4_gc_plan_tokens(local_tokens: int) -> int:
    """Return the rank-uniform scoped token count if set, else ``local_tokens``."""
    scoped = _GC_PLAN_TOKENS.get()
    return local_tokens if scoped is None else scoped


def estimate_local_trainable_param_gib(model: torch.nn.Module) -> float:
    """Local-shard trainable parameter footprint (GiB), accounting for FSDP2 DTensors."""
    total_bytes = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        local = param.to_local() if hasattr(param, "to_local") else param
        total_bytes += local.numel() * local.element_size()
    return total_bytes / (1024.0**3)


def plan_mistral4_gc_tiers(
    num_layers: int,
    n_tokens: int,
    total_mem_gib: float,
    param_gib: float,
    *,
    safety_gib: float = _DEFAULT_SAFETY_GIB,
    sac_enabled: bool = True,
    extra_static_gib: float = 0.0,
    moe_skew_factor: float = 1.0,
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Deterministically partition ``range(num_layers)`` into ``(unckpt, sac, full)`` tiers.

    Reserves steady-state ``4 * param_gib + 10 + extra_static_gib`` GiB (weights + grads + AdamW m/v + DeepEP/NCCL
    overhead + double-buffered expert prefetch slots) plus ``safety_gib`` so Step 1 never over-allocates before
    optimizer states materialize. ``moe_skew_factor`` scales per-layer MoE activation estimates to cover worst-case
    EP routing skew (e.g. ``1.25`` for +25% skew).
    """
    if num_layers <= 0:
        return frozenset(), frozenset(), frozenset()

    tokens_k = max(n_tokens, 1) / 1024.0
    skew = max(float(moe_skew_factor), 1.0)
    static_gib = 4.0 * max(param_gib, 0.0) + _STATIC_OVERHEAD_GIB + max(extra_static_gib, 0.0)
    base_full_gib = num_layers * _FULL_GC_GIB_PER_1K * tokens_k
    remaining = total_mem_gib - static_gib - safety_gib - base_full_gib

    if remaining <= 0.0:
        return frozenset(), frozenset(), frozenset(range(num_layers))

    unckpt: set[int] = set()
    sac: set[int] = set()
    full: set[int] = set(range(num_layers))

    if sac_enabled:
        sac_cost = _SAC_DELTA_GIB_PER_1K * skew * tokens_k
        # Pass 1: upgrade layers from full GC -> SAC (keeps MoE/DeepEP uncheckpointed, highest wall-time ROI).
        for idx in range(num_layers):
            if remaining >= sac_cost:
                full.remove(idx)
                sac.add(idx)
                remaining -= sac_cost
            else:
                break
        # Pass 2: upgrade SAC layers -> fully uncheckpointed with any leftover HBM headroom.
        attn_cost = _ATTN_DELTA_GIB_PER_1K * tokens_k
        for idx in range(num_layers):
            if idx in sac and remaining >= attn_cost:
                sac.remove(idx)
                unckpt.add(idx)
                remaining -= attn_cost
            else:
                break
    else:
        full_upgrade_cost = (_SAC_DELTA_GIB_PER_1K * skew + _ATTN_DELTA_GIB_PER_1K) * tokens_k
        for idx in range(num_layers):
            if remaining >= full_upgrade_cost:
                full.remove(idx)
                unckpt.add(idx)
                remaining -= full_upgrade_cost
            else:
                break

    return frozenset(unckpt), frozenset(sac), frozenset(full)
