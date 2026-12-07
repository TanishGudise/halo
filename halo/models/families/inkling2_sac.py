"""Selective activation checkpointing for Inkling 2 / Inkling-2-Mini decoder-layer calls on one GPU.

A call under it keeps the outputs of its long-contraction matmuls from the first pass and recomputes everything else in
the backward. The frozen experts take no weight gradient, so what a call saves for its backward is mostly elementwise
work over those outputs: the softcaps, the SwiGLU, norms, casts and the short convolutions. The kept matmuls hold about
a tenth of what an uncheckpointed call saves on the eager path at Mini's dims (57 of 476 to 674 KiB per token, by
layer kind, measured on CPU), and the recompute skips the GEMMs that carry most of a call's FLOPs.

The backward reads the kept outputs themselves and recomputes the rest from them with the same kernels, so the
gradients are those of full checkpointing bit for bit. The checkpoint is non-reentrant, inside the recompute scope the
layer's own checkpoint function would open (:func:`halo.models.gradient_checkpointing.scoped_checkpoint_func`), and its
default determinism check fails a recompute whose saved tensors differ in shape or dtype from the first pass's.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from halo.env import env_flag
from halo.models.gradient_checkpointing import scoped_checkpoint_func

_aten = torch.ops.aten

# Kept when the contraction is at least this long: Mini's projections (2,304 and 3,072), the expert gate/up (2,304) and
# the message gate (4,608). The expert down projection (1,152) and the rank-r and 16-wide relative-bias products, whose
# outputs are large for their FLOPs, are recomputed.
SAC_MIN_CONTRACTION = 2048

# Each kept op and the position of its left operand, whose last axis is the contraction.
_MATMUL_LEFT_OPERAND = {
    _aten.mm.default: 0,
    _aten.bmm.default: 0,
    _aten._grouped_mm.default: 0,
    _aten.addmm.default: 1,
    _aten.baddbmm.default: 1,
}


def sac_enabled() -> bool:
    return env_flag("HALO_INKLING2_SAC", True)


def sac_policy(ctx, op, *args, **kwargs) -> CheckpointPolicy:
    """``MUST_SAVE`` for a matmul whose contraction reaches :data:`SAC_MIN_CONTRACTION`, else ``PREFER_RECOMPUTE``.
    Ops outside the dispatcher (Triton kernels, compiled FlexAttention's kernels) are recomputed."""
    index = _MATMUL_LEFT_OPERAND.get(op)
    if index is not None and len(args) > index:
        left = args[index]
        if isinstance(left, torch.Tensor) and left.ndim >= 2 and left.shape[-1] >= SAC_MIN_CONTRACTION:
            return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _context_fn():
    return create_selective_checkpoint_contexts(sac_policy)


_sac_checkpoint = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=False, context_fn=_context_fn))


def run_sac_checkpointed(layer: nn.Module, inner_forward, args: tuple, kwargs: dict[str, Any]):
    """The layer call under selective checkpointing, with the cache arguments dropped as the full checkpoint drops
    them (:func:`halo.models.families.inkling2_wave1._run_checkpointed`)."""
    ckpt_kwargs = dict(kwargs)
    if ckpt_kwargs.get("use_cache"):
        ckpt_kwargs["use_cache"] = False
    if not getattr(layer, "_can_checkpoint_with_cache", False):
        if ckpt_kwargs.get("cache") is not None:
            ckpt_kwargs["cache"] = None
        if ckpt_kwargs.get("layer_past") is not None:
            ckpt_kwargs["layer_past"] = None
    return _sac_checkpoint(functools.partial(inner_forward, layer, **ckpt_kwargs), *args)
