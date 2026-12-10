"""Selective activation checkpointing for Inkling 2 / Inkling-2-Mini decoder-layer calls on one GPU, and kept
attention: a call keeps its long-contraction matmuls' outputs (:func:`sac_policy`) or its attention kernel's saved
tensors (:func:`run_sac_checkpointed`) from the first pass, recomputes the rest, and its gradients are those of full
checkpointing bit for bit.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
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
# The most a call measured holding, per kind of call (True for full attention, False for sliding window): a
# full-attention call split onto FlashAttention-3 also keeps its merged output (about 6 KiB a token at Mini's dims).
_kept_bytes_per_token: dict[bool, float] = {}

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


def kept_attention_gib_per_1k_tok(full: bool | None = None) -> float:
    """What the plan charges a call that keeps its attention: for a full-attention call (``full``) or a sliding-window
    one, the most a call of that kind measured holding, plus 15%, or :data:`KEEP_FIRST_GIB_PER_1K_TOK` until one of
    that kind has kept it. With ``full`` None, the most of either kind."""
    kinds = (True, False) if full is None else (full,)
    if any(kind not in _kept_bytes_per_token for kind in kinds):
        return KEEP_FIRST_GIB_PER_1K_TOK
    return max(_kept_bytes_per_token[kind] for kind in kinds) * 1024 / float(1 << 30) * _KEEP_MARGIN


def _note_kept_attention(keep: AttentionKeep, held_bytes: int | None = None, *, full: bool = False) -> None:
    """Price kept attention for its kind of call (``full`` attention or sliding window) by the most such a call
    held: what its hooks counted, or on CUDA, when larger, what the allocator still held after the call's first pass
    beyond its output (``held_bytes``), which counts whatever keeps a tensor alive, not only what the hooks see."""
    if not keep.tokens:
        return
    per_token = max(keep.kept_bytes, held_bytes or 0) / keep.tokens
    if per_token <= _kept_bytes_per_token.get(full, 0.0):
        return
    _kept_bytes_per_token[full] = per_token
    logger.info(
        "[inkling2] kept attention holds %.1f KiB a token a %s call (%.1f counted by its hooks%s; relative logits "
        "rebuilt from their factors %d time(s) in that call); the plan now prices such a call at %.4f GiB per 1k "
        "tokens",
        per_token / 1024,
        "full-attention" if full else "sliding-window",
        keep.kept_bytes / keep.tokens / 1024,
        "" if held_bytes is None else f", {held_bytes / keep.tokens / 1024:.1f} still allocated after the call",
        keep.rebuilt,
        kept_attention_gib_per_1k_tok(full),
    )


def _tensors(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return [t for item in value for t in _tensors(item)]
    return []


def _new_storage_bytes(out, args) -> int:
    """Bytes of the storages behind ``out`` that none of ``args`` shares."""
    old = {t.untyped_storage().data_ptr() for t in _tensors(args)}
    new = {}
    for t in _tensors(out):
        storage = t.untyped_storage()
        if storage.data_ptr() not in old:
            new[storage.data_ptr()] = storage.nbytes()
    return sum(new.values())


def sac_policy(ctx, op, *args, **kwargs) -> CheckpointPolicy:
    """``MUST_SAVE`` for a matmul whose contraction reaches :data:`SAC_MIN_CONTRACTION`, else ``PREFER_RECOMPUTE``.
    Ops outside the dispatcher (Triton kernels, compiled FlexAttention's kernels) are recomputed."""
    index = _MATMUL_LEFT_OPERAND.get(op)
    if index is not None and len(args) > index:
        left = args[index]
        if isinstance(left, torch.Tensor) and left.ndim >= 2 and left.shape[-1] >= SAC_MIN_CONTRACTION:
            return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


_sac_state = threading.local()


def is_sac_active() -> bool:
    """True while a selective-checkpoint save or recompute pass is active on this thread."""
    return bool(getattr(_sac_state, "active", False))


@contextlib.contextmanager
def _sac_active_scope(inner):
    prev = getattr(_sac_state, "active", False)
    _sac_state.active = True
    try:
        with inner:
            yield
    finally:
        _sac_state.active = prev


def _context_fn():
    save_ctx, recompute_ctx = create_selective_checkpoint_contexts(sac_policy)
    return _sac_active_scope(save_ctx), _sac_active_scope(recompute_ctx)


_sac_checkpoint = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=False, context_fn=_context_fn))
_full_checkpoint = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=False))


def _with_kept_attention(fn):
    """``fn`` with its attention computed once: kept on the checkpoint's first pass, read back on the recompute
    (:class:`halo.models.attention.inkling2_relative_flex.AttentionKeep`). Returns it and its keep."""
    keep = AttentionKeep()

    def run(*args):
        with attention_keep_scope(keep):
            out = fn(*args)
        keep.recorded = True
        return out

    return run, keep


def run_sac_checkpointed(
    layer: nn.Module,
    inner_forward,
    args: tuple,
    kwargs: dict[str, Any],
    *,
    selective: bool = True,
    keep_attention: bool = False,
    full_attention: bool = False,
):
    """The layer call under a non-reentrant checkpoint, selective (:func:`sac_policy`) or full, with the cache arguments
    dropped as the reentrant full checkpoint drops them (:func:`halo.models.families.inkling2_wave1._run_checkpointed`).
    With ``keep_attention``, the attention kernel runs once and its recompute is skipped; ``full_attention`` says
    which kind of call prices it.

    A selective call keeps the outputs of its long-contraction matmuls, and the frozen experts take no weight gradient,
    so what it saves beyond them is mostly elementwise work: softcaps, the SwiGLU, norms, casts and the short
    convolutions. The kept matmuls hold about a tenth of what an uncheckpointed call saves on the eager path at Mini's
    dims (57 of 476 to 674 KiB per token, by layer kind, on CPU), and the recompute skips the GEMMs that carry most of
    a call's FLOPs, reading the kept outputs back with the same kernels. The checkpoint runs inside the recompute scope
    the layer's own checkpoint function would open (:func:`halo.models.gradient_checkpointing.scoped_checkpoint_func`),
    and its default determinism check fails a recompute whose saved tensors differ in shape or dtype from the first
    pass's."""
    ckpt_kwargs = dict(kwargs)
    if ckpt_kwargs.get("use_cache"):
        ckpt_kwargs["use_cache"] = False
    if not getattr(layer, "_can_checkpoint_with_cache", False):
        if ckpt_kwargs.get("cache") is not None:
            ckpt_kwargs["cache"] = None
        if ckpt_kwargs.get("layer_past") is not None:
            ckpt_kwargs["layer_past"] = None
    fn = functools.partial(inner_forward, layer, **ckpt_kwargs)
    if not keep_attention:
        return (_sac_checkpoint if selective else _full_checkpoint)(fn, *args)
    fn, keep = _with_kept_attention(fn)
    # A fully checkpointed call leaves allocated its output and what its attention keeps, and on CUDA the allocator
    # measures the second as it stands (a selective call's kept matmuls would join it, so it is not measured).
    measure = not selective and any(t.is_cuda for t in _tensors(args))
    before = torch.cuda.memory_allocated() if measure else 0
    out = (_sac_checkpoint if selective else _full_checkpoint)(fn, *args)
    held = torch.cuda.memory_allocated() - before - _new_storage_bytes(out, args) if measure else None
    _note_kept_attention(keep, held, full=full_attention)
    return out
