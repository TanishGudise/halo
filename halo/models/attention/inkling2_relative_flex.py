"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per row layout and
forward. A KV-cache decode step runs the eager attention."""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import threading
import weakref
from dataclasses import dataclass
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, env_str
from halo.kernels.inkling2_ops import sink_scaled_backward
from halo.kernels.inkling2_wgmma_attention import (
    can_run_wgmma_attention,
    can_use_wgmma_factors,
    wgmma_rel_attn_enabled,
    wgmma_relative_attention,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
# Hopper's (SM 9.0, the H200). The backward: the dK/dV kernel's key tile and the dQ kernel's query tile doubled to 128,
# each kernel's reduction tile (BLOCK_M1 over queries, BLOCK_N2 over keys) left at 32, so every gradient sums in the
# shipped order: on the H200 (a605ee19, HF job 6b1770ce, 4096 tokens) the forward and backward took 16.97 ms where the
# shipped tiles took 20.59 on a sliding layer (-17.6%) and 31.24 for 38.90 on a full one (-19.7%), bit for bit. The
# forward: 128-query by 128-key tiles in two stages, loading through the Tensor Memory Accelerator. The 128-key tile
# halves the online softmax's steps and so changes the order of its fp32 sums (largest difference 1.6e-2 at unit-scale
# inputs, a bf16 unit): on the H200 at e61a090d (HF job 6b18a2de, 4096x5, Mini's 40 sliding and 8 full calls) the
# set took the forward and backward 14.0% under the shipped one, and every point passed the kit's loss checks with it
# (6-point geomean 2.903 against 2.812).
_HOPPER_KERNEL_OPTIONS = {
    "BLOCK_M1": 32,
    "BLOCK_N1": 128,
    "BLOCK_M2": 128,
    "BLOCK_N2": 32,
    "BLOCK_M": 128,
    "BLOCK_N": 128,
    "fwd_num_stages": 2,
    "fwd_USE_TMA": 1,
}
KERNEL_OPTIONS_ENV = "HALO_INKLING2_FLEX_KERNEL_OPTIONS"


@functools.cache
def _device_capability(index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(index)


def _shipped_kernel_options(device: torch.device | None) -> dict[str, int]:
    if device is not None and device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        if _device_capability(index) == (9, 0):
            return _HOPPER_KERNEL_OPTIONS
    return _KERNEL_OPTIONS


def kernel_options(dtype: torch.dtype, device: torch.device | None = None) -> dict[str, int] | None:
    """The 16-bit kernels' options on ``device``: :data:`_HOPPER_KERNEL_OPTIONS` on an SM 9.0 GPU, else
    :data:`_KERNEL_OPTIONS`, each entry overridden by ``HALO_INKLING2_FLEX_KERNEL_OPTIONS`` (``NAME=int`` pairs,
    comma-separated: FlexAttention's tile and launch options, such as ``BLOCK_M1`` or ``num_warps``), so a tile sweep on
    the GPU (``scripts/profiling/inkling2_flex_tiles_bench.py``) can run a launch without a code change. A tile changes
    only the order of the kernel's fp32 sums. fp32 inputs keep the defaults."""
    if dtype == torch.float32:
        return None
    shipped = _shipped_kernel_options(device)
    spec = env_str(KERNEL_OPTIONS_ENV)
    if not spec:
        return shipped
    options = dict(shipped)
    for pair in spec.split(","):
        name, sep, value = pair.strip().partition("=")
        if not sep or not name.strip() or not value.strip().lstrip("-").isdigit():
            raise ValueError(f"{KERNEL_OPTIONS_ENV} takes NAME=int pairs separated by commas, got {spec!r}")
        options[name.strip()] = int(value)
    return options


# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is more than one tile long and a shorter row is padded to this
# length. A batch whose rows share one mask runs as one call of two or more rows, any other batch row by row: the two
# shapes compile a graph each.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


# Set by :func:`relative_logits` on the compact logits it returns: their rank-``d_rel`` factors, from which a kept
# attention rebuilds them in the backward instead of keeping them (48 KiB a token at Mini's 24 heads and extent 1,024).
_REL_FACTORS_ATTR = "_inkling2_relative_logit_factors"
# Live autograd-connected ``(relative_states, proj)`` attached to a 0-byte zero-stride stand-in returned by
# :func:`relative_logits` when Hopper ``wgmma`` factored attention consumes the factors directly.
_REL_LIVE_FACTORS_ATTR = "_inkling2_relative_live_factors"
_wgmma_logged: set[str] = set()


def relative_logits(relative_states: torch.Tensor, proj: torch.Tensor, *, allow_factored: bool = True) -> torch.Tensor:
    """``relative_states`` ``[batch, q_len, heads, d_rel]`` times ``proj`` ``[d_rel, rel_extent]``: the compact
    ``[batch, heads, q_len, rel_extent]`` logits, contiguous — or, when Hopper ``wgmma`` factored attention is enabled
    and ``proj`` is frozen, a zero-stride stand-in carrying the live factors so the 1 GiB/call score-bias tensor is
    never materialized."""
    if allow_factored and can_use_wgmma_factors(relative_states, proj):
        batch, q_len, heads, _ = relative_states.shape
        extent = proj.shape[-1]
        standin = relative_states.new_empty((1,)).expand(batch, heads, q_len, extent)
        setattr(standin, _REL_LIVE_FACTORS_ATTR, (relative_states, proj))
        return standin
    logits = relative_states.transpose(1, 2) @ proj
    setattr(logits, _REL_FACTORS_ATTR, (relative_states.detach(), proj.detach()))
    return logits


class AttentionKeep:
    """One checkpointed layer call's attention, computed once. Under :func:`attention_keep_scope` the call's first
    forward keeps what the FlexAttention kernel saves for its backward (the relative logits as their factors, see
    :func:`relative_logits`) and its output and normalizer, and the checkpoint's recompute reads them back instead of
    running the kernel again. The recompute regenerates only the tensors the checkpoint dropped, the kernel's are not
    among them, so it skips the kernel with every saved tensor in step."""

    __slots__ = ("counted", "cursor", "kept_bytes", "rebuilt", "recorded", "results", "tokens")

    def __init__(self) -> None:
        self.results: list[tuple[torch.Tensor, torch.Tensor, bool, bool]] = []
        self.cursor = 0
        self.recorded = False
        # What the first pass keeps, for the plan to price kept attention by (``kept_bytes / tokens``): each storage
        # counted once, the relative logits rebuilt from factors not at all.
        self.kept_bytes = 0
        self.tokens = 0
        self.rebuilt = 0
        self.counted: set[int] = set()

    def count(self, tensor: torch.Tensor) -> None:
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in self.counted:
            self.counted.add(storage.data_ptr())
            self.kept_bytes += storage.nbytes()

    def replay(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cursor >= len(self.results):
            raise RuntimeError(
                f"{INKLING2_RELATIVE_FLEX}: a checkpoint recompute ran {self.cursor + 1} attention calls where its "
                f"first forward ran {len(self.results)}."
            )
        out, lse, out_grad, lse_grad = self.results[self.cursor]
        self.cursor += 1
        # Fresh leaves that require grad as the kernel's outputs did, so the ops after the kernel save what they saved
        # on the first pass.
        return out.detach().requires_grad_(out_grad), lse.detach().requires_grad_(lse_grad)

    def record(self, out: torch.Tensor, lse: torch.Tensor) -> None:
        # Detached: the outputs' graph holds the checkpoint, which holds this, so a live output would make a cycle.
        self.results.append((out.detach(), lse.detach(), out.requires_grad, lse.requires_grad))
        self.count(out)
        self.count(lse)


_keep_state = threading.local()
_deferred_sink_state = threading.local()


@dataclass
class DeferredSink:
    """Holds ``(raw_out [B,H,S,D], sink_share [B,H,S])`` when the caller fuses sink scaling into ``o_proj``."""

    raw_out: torch.Tensor | None = None
    sink_share: torch.Tensor | None = None


@contextlib.contextmanager
def deferred_sink_scope():
    """Allow non-split ``inkling2_relative_flex`` calls to hand ``(raw_out, sink_share)`` directly to a fused
    sink+sigmoid-gate+``o_proj`` kernel without allocating ``_SinkScaledTransposed``'s ``[B,S,H,D]`` buffer."""
    holder = DeferredSink()
    prev = getattr(_deferred_sink_state, "holder", None)
    _deferred_sink_state.holder = holder
    try:
        yield holder
    finally:
        _deferred_sink_state.holder = prev


@contextlib.contextmanager
def attention_keep_scope(keep: AttentionKeep):
    """The attention calls inside run under ``keep``: recorded on its first pass, replayed on every later one (the
    recompute runs on the autograd thread, so the scope is per thread)."""
    previous = getattr(_keep_state, "keep", None)
    _keep_state.keep = keep
    keep.cursor = 0
    try:
        yield
    finally:
        _keep_state.keep = previous


class _RebuiltLogits:
    """A kept attention's relative logits, saved as their factors and rebuilt with the forward's own product."""

    __slots__ = ("dtype", "factors", "offset", "size", "stride")

    def __init__(self, factors, saved: torch.Tensor) -> None:
        self.factors = factors
        self.size, self.stride, self.offset, self.dtype = (
            saved.size(),
            saved.stride(),
            saved.storage_offset(),
            saved.dtype,
        )

    def rebuild(self) -> torch.Tensor:
        relative_states, proj = self.factors
        with torch.no_grad():
            logits = relative_states.transpose(1, 2) @ proj
        if logits.dtype != self.dtype:
            raise RuntimeError(f"rebuilt relative logits are {logits.dtype}, the kernel saved {self.dtype}")
        return logits.as_strided(self.size, self.stride, self.offset)


# Per (shape, dtype, device): whether a tensor the compiled kernel saves in the relative logits' shape, but in storage
# of its own, holds the logits' values. Checked once per shape against the logits, then trusted.
_logit_copies: dict[tuple, bool] = {}


def _is_logits_copy(tensor: torch.Tensor, position_bias: torch.Tensor, head_dim: int) -> bool:
    """Whether ``tensor`` is a copy of ``position_bias`` the kernel saved in place of the logits themselves. On the
    H200 (bd493915, HF job 6b175f36), kept attention held at least 44-48 KiB a token a call where CPU measured 17.2:
    the 48 KiB of Mini's logits, which the storage match does not recognize in a copy. The relative extent must differ
    from the head width, so a query or output is never taken for one."""
    if tensor.shape != position_bias.shape or tensor.dtype != position_bias.dtype or tensor.shape[-1] == head_dim:
        return False
    key = (tuple(tensor.shape), tensor.dtype, tensor.device)
    verdict = _logit_copies.get(key)
    if verdict is None:
        verdict = _logit_copies[key] = bool(torch.equal(tensor, position_bias))
    return verdict


def _keep_saved_tensors(position_bias: torch.Tensor, keep: AttentionKeep, head_dim: int):
    """Saved-tensor hooks that keep the kernel's saved tensors outright, inside the checkpoint that would drop them,
    the relative logits as their factors when :func:`relative_logits` made them, and count what they keep.

    Autograd holds a saved tensor's pack hook for as long as it holds the tensor, so everything the hook's closure
    reaches lives until the backward frees that saved tensor. The closure reaches the logits only through a weak
    reference. At a605ee19 it held them outright: every kept call pinned its ``[batch, heads, q_len, rel_extent]``
    logits through the rest of the forward, 48 KiB a token a call at Mini's 24 heads and extent 1,024 that the count
    never saw. With all 48 calls kept, 4096x5, 1024x16 and 8192x2 needed about 64 KiB a token a call where the plan
    priced 18.6, and ran out of memory in step 3's forward on the H200 (HF job 6b1770ce)."""
    factors = getattr(position_bias, _REL_FACTORS_ATTR, None)
    storage = position_bias.untyped_storage().data_ptr()
    dtype = position_bias.dtype
    bias_ref = weakref.ref(position_bias)

    def pack(tensor: torch.Tensor):
        if factors is not None and tensor.dtype == dtype:
            bias = bias_ref()
            if tensor.untyped_storage().data_ptr() == storage or (
                bias is not None and _is_logits_copy(tensor, bias, head_dim)
            ):
                keep.rebuilt += 1
                # What stays of the logits: their relative states (the projection is a parameter, held anyway).
                keep.count(factors[0])
                return _RebuiltLogits(factors, tensor)
        keep.count(tensor)
        return tensor

    def unpack(saved):
        return saved.rebuild() if isinstance(saved, _RebuiltLogits) else saved

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares; a batch
    whose rows share their mask asks for ``batch`` 1 and gets the one mask every row runs under."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    keep = getattr(_keep_state, "keep", None)
    if _split_applies(query, sliding_window, attention_mask, position_ids, extent):
        if keep is not None and keep.recorded:
            return keep.replay()[0], None
        out = _split_rows(query, key, value, scaling, position_bias, sinks, position_ids, keep)
        if keep is not None:
            keep.record(out, out.new_zeros(()))
        return out, None
    if keep is not None and keep.recorded:
        out, lse = keep.replay()
    else:
        out, lse = _flex_rows(
            query, key, value, attention_mask, scaling, sliding_window, position_bias, position_ids, keep
        )
        if keep is not None:
            keep.record(out, lse)
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out_q = out.to(query.dtype)
    deferred = getattr(_deferred_sink_state, "holder", None)
    if deferred is not None and out_q.is_cuda and out_q.dtype == torch.bfloat16:
        deferred.raw_out = out_q
        deferred.sink_share = sink_share
        return out_q, None
    return _SinkScaledTransposed.apply(out_q, sink_share), None


class _SinkScaledTransposed(torch.autograd.Function):
    """``(out.float() * share[..., None]).to(out.dtype).transpose(1, 2).contiguous()`` in one pass: the multiply runs in
    fp32 and rounds to ``out``'s dtype on store, into the ``[batch, q_len, heads, head_dim]`` layout, where the four ops
    swept the output four times (about 45 ms a step at 4096x5 on the H200). The backward runs the ops autograd ran for
    the four, or for bf16 one Triton pass (:func:`sink_scaled_backward`): the output and ``d_out`` are those values bit
    for bit, ``d_share`` the same fp32 sum, in another order on the Triton pass. It keeps the 16-bit output, not its fp32
    copy."""

    @staticmethod
    def forward(ctx, out: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
        batch, heads, length, head_dim = out.shape
        result = torch.empty((batch, length, heads, head_dim), device=out.device, dtype=out.dtype)
        torch.mul(out.transpose(1, 2), share.transpose(1, 2).unsqueeze(-1), out=result)
        ctx.save_for_backward(out, share)
        return result

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        out, share = ctx.saved_tensors
        # One Triton pass on CUDA: the casts and the transposed copy below cost about 27 ms a step at 4096x5 (HF job
        # profile at efd6b589), and the FlexAttention backward copied the transposed d_out once more.
        fused = sink_scaled_backward(grad, out, share)
        if fused is not None:
            d_out, d_share = fused
            return (d_out if ctx.needs_input_grad[0] else None), (d_share if ctx.needs_input_grad[1] else None)
        grad = grad.transpose(1, 2).float()
        d_out = (grad * share.unsqueeze(-1)).to(out.dtype) if ctx.needs_input_grad[0] else None
        d_share = (grad * out.float()).sum(-1) if ctx.needs_input_grad[1] else None
        return d_out, d_share


def _heads_by_seq(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` ``[batch, heads, seq, head_dim]`` as a view of ``[batch, seq, heads, head_dim]`` storage, the layout
    Inkling 2's layers hand over (``norm(...).transpose(1, 2)``): copied only when it comes in another one."""
    if tensor.transpose(1, 2).is_contiguous():
        return tensor
    return tensor.transpose(1, 2).contiguous().transpose(1, 2)


def _wgmma_rows(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
    states: torch.Tensor,
    proj: torch.Tensor,
    position_ids: torch.Tensor,
    keep: AttentionKeep | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Hopper ``wgmma`` factored relative-bias FlashAttention with optional ``AttentionKeep`` accounting."""
    batch, heads, length, head_dim = query.shape
    uniform_causal = attention_mask is None and _single_document(position_ids, length)
    if uniform_causal:
        first = valid = None
    else:
        shared_mask = batch > 1 and attention_mask is None and position_ids.shape[0] == 1
        mask_rows = 1 if shared_mask else batch
        first = _first_keys(position_ids, sliding_window, mask_rows, length)
        valid = (
            torch.ones(mask_rows, length, dtype=torch.int32, device=first.device)
            if attention_mask is None
            else attention_mask.bool().to(torch.int32)
        )
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, states))
    if keep is not None:
        keep.tokens += batch * length
    kept = (
        _keep_saved_tensors(states, keep, head_dim) if keep is not None and records_grad else contextlib.nullcontext()
    )
    tag = f"D={head_dim}, R={proj.shape[0]}, extent={proj.shape[1]}, uniform_causal={uniform_causal}"
    if tag not in _wgmma_logged and is_global_main_process():
        _wgmma_logged.add(tag)
        logger.info("[inkling2] Hopper wgmma factored relative-bias attention: active (%s)", tag)
    with kept, torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        return wgmma_relative_attention(
            query,
            key,
            value,
            states,
            proj,
            scaling,
            sliding_window=sliding_window,
            first=first,
            valid=valid,
        )


def _flex_rows(query, key, value, attention_mask, scaling, sliding_window, position_bias, position_ids, keep):
    """The kernel's ``(out, lse)`` ``[batch, heads, q_len, ...]`` over the batch's rows, one call when they share a
    mask. Under a recording ``keep``, what the kernel saves is kept (see :class:`AttentionKeep`)."""
    live_factors = getattr(position_bias, _REL_LIVE_FACTORS_ATTR, None)
    if live_factors is not None:
        states, proj = live_factors
        if can_run_wgmma_attention(query, key, value, states, proj):
            return _wgmma_rows(
                query, key, value, attention_mask, scaling, sliding_window, states, proj, position_ids, keep
            )
        # Fallback if head_dim/dtype did not match wgmma requirements: materialize logits cleanly.
        position_bias = states.transpose(1, 2) @ proj
        setattr(position_bias, _REL_FACTORS_ATTR, (states.detach(), proj.detach()))
    batch, _, length, _ = query.shape
    # No padding mask and one position row for the batch: every row's block mask is the same, so one call serves them.
    shared_mask = batch > 1 and attention_mask is None and position_ids.shape[0] == 1
    block_masks = _row_block_masks(position_ids, attention_mask, sliding_window, 1 if shared_mask else batch, length)
    n_rows = 1 if shared_mask else batch
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        # Padded along the sequence of [batch, seq, heads, dim] storage, the layout every call reads.
        query, key, value = (
            torch.nn.functional.pad(t.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(1, 2)
            for t in (query, key, value)
        )
        position_bias = torch.nn.functional.pad(position_bias, (0, 0, 0, padding))
    else:
        # The compiled graph guards on strides: every call reads the layout the layers hand over, so the kernel takes
        # their transposed views as they are, with no copy (about 10 KiB a token a call at Mini's dims).
        query, key, value = (_heads_by_seq(t) for t in (query, key, value))
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if keep is not None:
        keep.tokens += batch * length
    kept = (
        _keep_saved_tensors(position_bias, keep, query.shape[-1])
        if keep is not None and records_grad
        else contextlib.nullcontext()
    )
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    outputs, normalizers = [], []
    with kept, torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        # One call takes the tensors whole; several take one row each through split, whose backward concatenates the
        # rows' gradients. An index (``t[slice(None)]``, ``t[row:row + 1]``) would zero a tensor of the whole input's
        # size in its backward and copy the gradient in: 1 GiB of relative-logits gradient a call at 4096x5.
        pieces = (
            zip([query], [key], [value], [position_bias], strict=True)
            if n_rows == 1
            else zip(query.split(1), key.split(1), value.split(1), position_bias.split(1), strict=True)
        )
        for (row_query, row_key, row_value, row_bias), block_mask in zip(pieces, block_masks, strict=True):
            out, aux = _compiled_flex(
                row_query,
                row_key,
                row_value,
                score_mod=_relative_score_mod(row_bias),
                block_mask=block_mask,
                scale=scaling,
                enable_gqa=key.shape[1] != query.shape[1],
                return_aux=AuxRequest(lse=True),
                kernel_options=kernel_options(query.dtype, query.device),
            )
            outputs.append(out)
            normalizers.append(aux.lse)
    out, lse = (outputs[0], normalizers[0]) if len(outputs) == 1 else (torch.cat(outputs), torch.cat(normalizers))
    # Sliced only past a padded tail: a full-length slice's backward would zero and copy the output's gradient too.
    return (out[:, :, :length], lse[:, :, :length]) if padding else (out, lse)


# Full-attention layers split at the relative extent: the keys within it (where the relative logits act) run the
# compiled FlexAttention kernel under the sliding-window mask of that width, and the keys at or past it (where no
# bias acts) run FlashAttention-3 as plain causal attention of the queries from ``extent`` on against the keys up to
# ``length - extent``. The two halves and the sinks merge through one log-sum-exp, exactly as one softmax over all of
# them. Each half sums in its own kernel's order, so the output agrees with the unsplit kernel to rounding.
SPLIT_ENV = "HALO_INKLING2_SPLIT_FA3"
_SINGLE_DOCUMENT_ATTR = "_inkling2_relative_flex_single_document"
_FA3_HEAD_DIMS = frozenset({64, 96, 128, 192, 256})


def split_enabled() -> bool:
    return env_flag(SPLIT_ENV, True)


@functools.cache
def _fa3_kernels() -> tuple | None:
    try:
        from flash_attn_interface import _flash_attn_backward, _flash_attn_forward  # noqa: PLC0415
    except ImportError:
        return None
    return _flash_attn_forward, _flash_attn_backward


def _far_kernels(device: torch.device, dtype: torch.dtype) -> tuple | None:
    """FlashAttention-3's ``(forward, backward)`` for 16-bit inputs on a CUDA ``device`` where it is installed, else
    None."""
    return _fa3_kernels() if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16) else None


def _single_document(position_ids: torch.Tensor | None, length: int) -> bool:
    """Whether every row is one document from position 0: the far half has no document mask. Read once per
    forward's ``position_ids`` (one host read), and never while a CUDA graph captures."""
    if position_ids is None:
        return True
    cached = getattr(position_ids, _SINGLE_DOCUMENT_ATTR, None)
    if cached is None:
        if position_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
        expected = torch.arange(length, device=position_ids.device)
        cached = bool((position_ids == expected).all())
        setattr(position_ids, _SINGLE_DOCUMENT_ATTR, cached)
    return cached


def _split_declined(query, sliding_window, attention_mask, position_ids, extent) -> str | None:
    """None when a call splits, else why not. A sliding-window call is not a candidate and gives an empty reason."""
    length = query.shape[2]
    if sliding_window is not None:
        return ""
    if not split_enabled():
        return f"{SPLIT_ENV}=0"
    if attention_mask is not None:
        return "padding mask"
    if length <= 2 * extent:
        return f"length {length} not past twice the extent {extent}"
    if query.shape[-1] not in _FA3_HEAD_DIMS:
        return f"head dim {query.shape[-1]}"
    if _far_kernels(query.device, query.dtype) is None:
        if query.device.type != "cuda" or query.dtype not in (torch.bfloat16, torch.float16):
            return f"{query.device.type} {query.dtype}"
        return "flash_attn_interface not installed"
    if not _single_document(position_ids, length):
        return "packed documents"
    return None


_split_logged: set[str] = set()


def _split_applies(query, sliding_window, attention_mask, position_ids, extent) -> bool:
    """Whether a call splits; the first time each outcome occurs, rank 0 logs it (active, or declined and why)."""
    reason = _split_declined(query, sliding_window, attention_mask, position_ids, extent)
    if reason != "":
        line = (
            f"active (full-attention length {query.shape[2]}, extent {extent})"
            if reason is None
            else f"declined ({reason})"
        )
        if line not in _split_logged and is_global_main_process():
            _split_logged.add(line)
            logger.info("[inkling2] split FA3 full attention: %s", line)
    return reason is None


def _split_rows(query, key, value, scaling, position_bias, sinks, position_ids, keep) -> torch.Tensor:
    """A full-attention call split at the relative extent: ``[batch, q_len, heads, head_dim]``, the sinks applied."""
    extent = position_bias.shape[-1]
    if position_ids is None:
        position_ids = torch.arange(query.shape[2], device=query.device).unsqueeze(0)
    near_out, near_lse = _flex_rows(query, key, value, None, scaling, extent, position_bias, position_ids, keep)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias, sinks))
    kept = (
        _keep_saved_tensors(position_bias, keep, query.shape[-1])
        if keep is not None and records_grad
        else contextlib.nullcontext()
    )
    with kept:
        return _SplitMerge.apply(near_out, near_lse, query, key, value, sinks, scaling, extent)


class _SplitMerge(torch.autograd.Function):
    """The near half's ``(out, lse)`` (``[batch, heads, q_len, ...]``), FlashAttention-3 over the far keys, and the
    sinks, merged through one log-sum-exp into ``[batch, q_len, heads, head_dim]``. The backward hands FlashAttention-3
    the merged output and log-sum-exp, which is the far keys' exact gradient (the softmax over all keys factors through
    them), and the near half the gradients of its output and log-sum-exp, which FlexAttention's backward takes."""

    @staticmethod
    def forward(ctx, near_out, near_lse, query, key, value, sinks, scale, extent):
        forward, _ = _far_kernels(query.device, query.dtype)
        length = query.shape[2]
        # [batch, seq, heads, head_dim] views, as FlashAttention-3 reads them.
        far_q = query.transpose(1, 2)[:, extent:]
        far_k = key.transpose(1, 2)[:, : length - extent]
        far_v = value.transpose(1, 2)[:, : length - extent]
        far_out, far_lse, *_ = forward(far_q, far_k, far_v, softmax_scale=scale, causal=True)
        if near_out.is_cuda:
            from halo.kernels.inkling2_ops import fused_split_merge_fwd  # noqa: PLC0415

            out, lse, sink_share = fused_split_merge_fwd(near_out, near_lse, far_out, far_lse, sinks, extent)
        else:
            sink = sinks.squeeze(-1).float()
            lse = torch.logaddexp(near_lse.float(), sink)
            lse[..., extent:] = torch.logaddexp(lse[..., extent:], far_lse)
            merged = near_out.float() * torch.exp(near_lse - lse).unsqueeze(-1)
            merged = merged.transpose(1, 2).contiguous()
            far_weight = torch.exp(far_lse - lse[..., extent:]).transpose(1, 2).unsqueeze(-1)
            merged[:, extent:] += far_out.float() * far_weight
            out = merged.to(near_out.dtype)
            # The sinks' share of each softmax, not the sinks: they are a view of the packed projection's output (about
            # 13 KiB a token at Mini's dims), which saving them would hold through the backward under kept attention.
            sink_share = torch.exp(sink - lse)
        ctx.save_for_backward(near_out, near_lse, query, key, value, sink_share, out, lse)
        ctx.scale, ctx.extent, ctx.sinks_dtype = scale, extent, sinks.dtype
        return out

    @staticmethod
    def backward(ctx, grad):
        near_out, near_lse, query, key, value, sink_share, out, lse = ctx.saved_tensors
        _, backward = _far_kernels(query.device, query.dtype)
        extent, length = ctx.extent, query.shape[2]
        grad = grad.contiguous()
        if grad.is_cuda:
            from halo.kernels.inkling2_ops import fused_split_merge_bwd  # noqa: PLC0415

            grad_near_out, grad_near_lse, grad_sinks = fused_split_merge_bwd(
                grad, out, near_out, near_lse, lse, sink_share, ctx.sinks_dtype
            )
        else:
            grad_f = grad.float().transpose(1, 2)  # [batch, heads, seq, head_dim]
            dot = (grad_f * out.float().transpose(1, 2)).sum(-1)
            near_weight = torch.exp(near_lse - lse)
            grad_near_out = (grad_f * near_weight.unsqueeze(-1)).to(near_out.dtype)
            grad_near_lse = near_weight * ((grad_f * near_out.float()).sum(-1) - dot)
            grad_sinks = (-sink_share * dot).unsqueeze(-1).to(ctx.sinks_dtype)
        far_q = query.transpose(1, 2)[:, extent:]
        far_k = key.transpose(1, 2)[:, : length - extent]
        far_v = value.transpose(1, 2)[:, : length - extent]
        far_dq, far_dk, far_dv = (torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (far_q, far_k, far_v))
        backward(
            grad[:, extent:], far_q, far_k, far_v, out[:, extent:], lse[..., extent:].contiguous(),
            dq=far_dq, dk=far_dk, dv=far_dv, softmax_scale=ctx.scale, is_causal=True,
        )  # fmt: skip
        grad_query = torch.zeros(query.transpose(1, 2).shape, dtype=query.dtype, device=query.device)
        grad_query[:, extent:] = far_dq
        grad_key = torch.zeros(key.transpose(1, 2).shape, dtype=key.dtype, device=key.device)
        grad_key[:, : length - extent] = far_dk
        grad_value = torch.zeros(value.transpose(1, 2).shape, dtype=value.dtype, device=value.device)
        grad_value[:, : length - extent] = far_dv
        return (
            grad_near_out,
            grad_near_lse,
            grad_query.transpose(1, 2),
            grad_key.transpose(1, 2),
            grad_value.transpose(1, 2),
            grad_sinks,
            None,
            None,
        )


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def _all_layers_use_wgmma(model: torch.nn.Module, dtype: torch.dtype, device: torch.device) -> bool:
    if device.type != "cuda" or not wgmma_rel_attn_enabled() or dtype not in (torch.bfloat16, torch.float16):
        return False
    found = False
    for module in model.modules():
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX:
            found = True
            rpb = getattr(module, "relative_position_bias", None)
            proj = getattr(rpb, "proj", None)
            if (
                proj is None
                or proj.requires_grad
                or proj.ndim != 2
                or proj.shape[0] != 16
                or module.head_dim not in (64, 128)
            ):
                return False
    return found


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graph and, per attention signature of the model, the training and forward-only graphs of
    a one-row call and of a batched call, so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if _all_layers_use_wgmma(model, dtype, device):
        for call in sorted(calls, key=str):
            seq = max(call.extent, 128)
            q = torch.zeros((1, seq, call.heads, call.head_dim), device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros((1, seq, call.kv_heads, call.head_dim), device=device, dtype=dtype, requires_grad=True)
            v = torch.zeros((1, seq, call.kv_heads, call.head_dim), device=device, dtype=dtype, requires_grad=True)
            st = torch.zeros((1, seq, call.heads, 16), device=device, dtype=dtype, requires_grad=True)
            proj = torch.zeros((16, call.extent), device=device, dtype=dtype, requires_grad=False)
            for window in (call.extent, None):
                out, lse = wgmma_relative_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    st,
                    proj,
                    call.scaling,
                    sliding_window=window,
                )
                (out.sum() + lse.sum()).backward()
        logger.info(f"Compiled Hopper wgmma factored relative-bias attention kernels of {len(calls)} call(s)")
        return
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        # Batch 2 shares its one position row, so it takes the batched call.
        for batch, records_grad in itertools.product((1, 2), (True, False)):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            out, _ = inkling2_relative_flex_attention(
                None,
                # Laid out as the layers hand them over: the compiled graph guards on the strides.
                zeros(batch, seq, call.heads, call.head_dim).transpose(1, 2),
                zeros(batch, seq, call.kv_heads, call.head_dim).transpose(1, 2),
                zeros(batch, seq, call.kv_heads, call.head_dim).transpose(1, 2),
                None,
                call.scaling,
                # Laid out as relative_logits makes it: the compiled graph guards on the strides.
                position_bias=zeros(batch, call.heads, seq, call.extent),
                sinks=zeros(batch, call.heads, seq, 1),
                position_ids=position_ids,
            )
            if records_grad:
                out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (one row and batched, "
        "training and forward-only)"
    )
