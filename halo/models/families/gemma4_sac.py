"""Selective activation checkpointing (SAC) and 3-tier GC planner for Gemma 4 decoder layers.

Keeps long-contraction matmul and SDPA outputs across ``uncheckpointed -> selective_sac -> full`` tiers
inside ``scoped_checkpoint_func`` so DeepEP replays cleanly and gradients match full checkpointing bit for bit.
"""

from __future__ import annotations

import functools

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from halo.env import env_flag, env_float
from halo.models.gradient_checkpointing import scoped_checkpoint_func

GEMMA4_SAC_ENV = "HALO_GEMMA4_SAC"
GEMMA4_ADAPTIVE_GC_ENV = "HALO_GEMMA4_ADAPTIVE_GC"
GEMMA4_GC_SAFETY_GIB_ENV = "HALO_GEMMA4_GC_SAFETY_GIB"

_GEMMA4_GC_SAFETY_GIB_DEFAULT = 22.0
# Calibrated to B300 Gate A4/A5 measurements on Gemma 4 26B-A4B EP2 (75.2 GiB weights+optim, ~195-240 MiB/layer/1k tok).
_GEMMA4_GC_BASE_STATIC_GIB = 88.0
_GEMMA4_GC_BASE_PER_1K_TOK_GIB = 1.15
_GEMMA4_GC_LAYER_PER_1K_TOK_GIB = 0.24
# Selective SAC keeps only long-contraction matmul + attention outputs (~3.7x smaller than uncheckpointed per layer).
_GEMMA4_GC_SAC_PER_1K_TOK_GIB = 0.065
# Hard guard: at >=20480 tokens/rank (e.g. 4096x5, 220.7 GiB reserved uncheckpointed on B300), skip 0 uncheckpointed.
_GEMMA4_GC_FULL_CHECKPOINT_TOKENS = 20480

# Gemma 4 26B-A4B contractions: QKV/O (2816/4096/8192), dense MLP gate_up (2816) and down (2112), expert gate_up (2816).
# Expert down_proj (704) produces huge [N*K, 2816] tensors per layer and is recomputed.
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


def gemma4_sac_enabled() -> bool:
    """Whether Gemma 4's 3-tier adaptive GC uses selective activation checkpointing (SAC) before full recompute."""
    return env_flag(GEMMA4_SAC_ENV, True)


def gemma4_adaptive_gc_enabled() -> bool:
    """Budget-aware rank-uniform adaptive GC planner for GC-enabled Gemma 4 runs (no-op when GC is off)."""
    return env_flag(GEMMA4_ADAPTIVE_GC_ENV, True)


def gemma4_gc_safety_gib() -> float:
    """Safety headroom (GiB) kept below total device HBM when planning Gemma 4 GC/SAC tiers."""
    val = env_float(GEMMA4_GC_SAFETY_GIB_ENV, _GEMMA4_GC_SAFETY_GIB_DEFAULT)
    return max(0.0, float(val))


def gemma4_sac_policy(ctx, op, *args, **kwargs) -> CheckpointPolicy:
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
    return create_selective_checkpoint_contexts(gemma4_sac_policy)


gemma4_sac_checkpoint = scoped_checkpoint_func(
    functools.partial(checkpoint, use_reentrant=False, context_fn=_sac_context_fn)
)


def _spread_indices(pool: list[int], count: int) -> frozenset[int]:
    if count <= 0 or not pool:
        return frozenset()
    if count >= len(pool):
        return frozenset(pool)
    return frozenset(pool[(i * len(pool)) // count] for i in range(count))


def plan_gemma4_gc_tiers(
    num_layers: int,
    n_tokens: int,
    total_mem_gib: float,
    *,
    safety_gib: float | None = None,
    sac_enabled: bool | None = None,
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Deterministic, rank-uniform 3-tier partition ``(uncheckpointed, selective_sac, full)`` of ``range(num_layers)``.

    Depends strictly on ``(num_layers, n_tokens, total_mem_gib, safety_gib, sac_enabled)`` — never on rank-local
    allocator stats — so every EP2/FSDP2 rank chooses the identical tier assignment with zero collectives.
    """
    if num_layers <= 0:
        return frozenset(), frozenset(), frozenset()
    all_layers = list(range(num_layers))
    if n_tokens <= 0 or total_mem_gib <= 0.0:
        return frozenset(), frozenset(), frozenset(all_layers)

    margin = gemma4_gc_safety_gib() if safety_gib is None else max(0.0, float(safety_gib))
    use_sac = gemma4_sac_enabled() if sac_enabled is None else bool(sac_enabled)
    tok_k = float(n_tokens) / 1024.0
    usable_gib = float(total_mem_gib) - margin
    base_gib = _GEMMA4_GC_BASE_STATIC_GIB + _GEMMA4_GC_BASE_PER_1K_TOK_GIB * tok_k
    avail_gib = usable_gib - base_gib
    if avail_gib <= 0.0:
        return frozenset(), frozenset(), frozenset(all_layers)

    unckpt_gib = _GEMMA4_GC_LAYER_PER_1K_TOK_GIB * tok_k
    allow_unckpt = n_tokens < _GEMMA4_GC_FULL_CHECKPOINT_TOKENS

    if not use_sac:
        n_unckpt = min(num_layers, int(avail_gib // unckpt_gib)) if allow_unckpt else 0
        unckpt = _spread_indices(all_layers, n_unckpt)
        full = frozenset(i for i in all_layers if i not in unckpt)
        return unckpt, frozenset(), full

    # Phase 1: upgrade full-recompute layers to SAC first (eliminates matmul/attention recompute at ~1/4 HBM cost).
    sac_gib = _GEMMA4_GC_SAC_PER_1K_TOK_GIB * tok_k
    n_non_full = min(num_layers, int(avail_gib // sac_gib))
    # Phase 2: promote SAC layers to uncheckpointed with leftover HBM headroom (when below full-GC token guard).
    if allow_unckpt and n_non_full > 0:
        rem_gib = avail_gib - n_non_full * sac_gib
        delta_gib = unckpt_gib - sac_gib
        n_unckpt = min(n_non_full, int(rem_gib // delta_gib))
    else:
        n_unckpt = 0
    n_sac = n_non_full - n_unckpt

    unckpt = _spread_indices(all_layers, n_unckpt)
    remaining = [i for i in all_layers if i not in unckpt]
    sac = _spread_indices(remaining, n_sac)
    full = frozenset(i for i in remaining if i not in sac)
    return unckpt, sac, full
