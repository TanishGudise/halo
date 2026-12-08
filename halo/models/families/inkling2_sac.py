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
import logging
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from halo.env import env_flag
from halo.models.attention.inkling2_relative_flex import AttentionKeep, attention_keep_scope
from halo.models.gradient_checkpointing import scoped_checkpoint_func

logger = logging.getLogger(__name__)

_aten = torch.ops.aten

# The plan's price for kept attention, GiB per 1k tokens a call, before any call has measured it: the relative logits
# kept whole and then some. bd493915 priced it at 0.025 from CPU's 17.2 KiB a token, and on the H200 (HF job
# 6b175f36) it held at least 44-48 KiB: 4096x5, 1024x16 and 8192x2 ran out of memory on the step it switched on.
KEEP_FIRST_GIB_PER_1K_TOK = 0.12
# From then on: the most any call measured holding (each of its storages once), plus 15%.
_KEEP_MARGIN = 1.15
_kept_bytes_per_token: list[float] = []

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


def keep_attention_enabled() -> bool:
    return env_flag("HALO_INKLING2_KEEP_ATTENTION", True)


def kept_attention_gib_per_1k_tok() -> float:
    """What the plan charges a call that keeps its attention: :data:`KEEP_FIRST_GIB_PER_1K_TOK` until one has kept it,
    then the most a call measured holding, plus 15%."""
    if not _kept_bytes_per_token:
        return KEEP_FIRST_GIB_PER_1K_TOK
    return _kept_bytes_per_token[0] * 1024 / float(1 << 30) * _KEEP_MARGIN


def _note_kept_attention(keep: AttentionKeep) -> None:
    if not keep.tokens:
        return
    per_token = keep.kept_bytes / keep.tokens
    if _kept_bytes_per_token and per_token <= _kept_bytes_per_token[0]:
        return
    _kept_bytes_per_token[:] = [per_token]
    logger.info(
        "[inkling2] kept attention holds %.1f KiB a token a call (relative logits rebuilt from their factors %d "
        "time(s) in that call); the plan now prices it at %.4f GiB per 1k tokens",
        per_token / 1024,
        keep.rebuilt,
        kept_attention_gib_per_1k_tok(),
    )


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
_full_checkpoint = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=False))


def _with_kept_attention(fn):
    """``fn`` with its attention computed once: kept on the checkpoint's first pass, read back on the recompute
    (:class:`halo.models.attention.inkling2_relative_flex.AttentionKeep`)."""
    keep = AttentionKeep()

    def run(*args):
        with attention_keep_scope(keep):
            out = fn(*args)
        if not keep.recorded:
            keep.recorded = True
            _note_kept_attention(keep)
        return out

    return run


def run_sac_checkpointed(
    layer: nn.Module,
    inner_forward,
    args: tuple,
    kwargs: dict[str, Any],
    *,
    selective: bool = True,
    keep_attention: bool = False,
):
    """The layer call under a non-reentrant checkpoint, selective (:func:`sac_policy`) or full, with the cache arguments
    dropped as the reentrant full checkpoint drops them (:func:`halo.models.families.inkling2_wave1._run_checkpointed`).
    With ``keep_attention``, the attention kernel runs once and its recompute is skipped."""
    ckpt_kwargs = dict(kwargs)
    if ckpt_kwargs.get("use_cache"):
        ckpt_kwargs["use_cache"] = False
    if not getattr(layer, "_can_checkpoint_with_cache", False):
        if ckpt_kwargs.get("cache") is not None:
            ckpt_kwargs["cache"] = None
        if ckpt_kwargs.get("layer_past") is not None:
            ckpt_kwargs["layer_past"] = None
    fn = functools.partial(inner_forward, layer, **ckpt_kwargs)
    if keep_attention:
        fn = _with_kept_attention(fn)
    return (_sac_checkpoint if selective else _full_checkpoint)(fn, *args)
