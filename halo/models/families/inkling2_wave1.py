"""Inkling-2-Mini (and Inkling 2) Wave 1 optimizations: fused frozen Liger FLCE head with supervised-token
compaction (P1), budget-aware adaptive activation-checkpoint bypass, and 1-GPU per-call-ordinal whole-layer
CUDA graphs (P0)."""

from __future__ import annotations

import functools
import gc
import logging
import math
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2.modeling_inkling2 import Inkling2Softcap
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcap

try:
    from liger_kernel.transformers import functional as _liger_functional
except ImportError:
    _liger_functional = None

from halo.env import env_flag, env_float, env_positive_int
from halo.models.families.inkling2_sac import (
    KEEP_FIRST_GIB_PER_1K_TOK,
    keep_attention_enabled,
    kept_attention_gib_per_1k_tok,
    run_sac_checkpointed,
    sac_enabled,
)
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.upstream.upstream_guard import takes_legacy_cache_names
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

_LABEL_IGNORE_INDEX = -100
_DEFAULT_FLCE_CHUNK_TOKENS = 2048
_DEFAULT_GRAPH_MAX_TOKENS = 8192
# Headroom left under the plan's predicted peak. Refit on the 53429671 live H200 ik-gate16 measurements (139.8 GiB
# H200, 49.3 GiB base alloc, empirical checkpoint floor 0.489 GiB/1k) + Wave 10's three exact activation-HBM cuts
# (fused MessageGate+RMSNorm: -36 KiB/tok per looped call; Gram-fused AttentionResidual+RMSNorm: -18 to -36 KiB/tok
# per non-looped call; fused SigmoidGate+o_proj + compact router picked_s: -6.5 KiB/tok per call), keeping measured
# H200 peaks safely <= 133.5 GiB reserved (+6.3 GiB headroom on 139.8 GiB) while unlocking 16/48 uncheckpointed calls
# on 16k shapes, 48/48 SAC on 4096x5, 20/48 SAC + 48/48 keep_attention on 32768x1, and 48/48 unified graphs <= 8192.
_DEFAULT_GC_SAFETY_GIB = 4.5
# Memory model of one Inkling-2-Mini training step on one GPU, refit on 1a120b88 live H200 lock measurements
# (139.8 GiB H200, 49.3 GiB base alloc, empirical checkpoint floor 0.441 GiB/1k) + Wave 12's exact activation cuts
# (W12-1 recipe-reconstructed AttentionResidual inputs in fused MessageGate+RMSNorm above 8,192 tokens: -54.0 to -72.0
# KiB/tok per looped call, -57.0 KiB/tok mean; W12-2 zero-x_s plain L2Clip backward sharing attention's K/V output:
# -4.0 KiB/tok per call):
# - Checkpointed step floor: 0.441 GiB/1k empirical -> 0.47 GiB/1k (+6.6% margin).
# - Uncheckpointed call delta over checkpointed floor: 0.0793 non-looped / 0.1029 looped empirical ->
#   0.098 GiB/1k mean (0.086 non-looped, 0.110 looped), unlocking 48/48 full uncheckpointed calls on all four 16k
#   shapes (zero recomputation at <= 132 GiB rsvd), 12-13/48 uncheckpointed + 35-36/48 SAC on 4096x5 (<= 133.6 GiB
#   rsvd), and 21/48 SAC + 48/48 keep_attention on 32768x1 (<= 131.5 GiB rsvd).
# - Selective call kept matmuls (inkling2_sac.py): 0.0564 empirical -> 0.057 GiB/1k.
_ACTIVATION_GIB_PER_1K_TOK_PER_CALL = 0.098
_NON_LOOPED_ACTIVATION_GIB_PER_1K_TOK_PER_CALL = 0.086
_LOOPED_ACTIVATION_GIB_PER_1K_TOK_PER_CALL = 0.110
_CHECKPOINTED_GIB_PER_1K_TOK = 0.47
_SAC_GIB_PER_1K_TOK_PER_CALL = 0.057
# What a checkpointed call keeps of its attention under ``HALO_INKLING2_KEEP_ATTENTION``, per 1k tokens: priced by
# ``kept_attention_gib_per_1k_tok`` (pessimistic until a call measures it, then the measurement plus 15%).
_KEEP_ATTENTION_GIB_PER_1K_TOK_PER_CALL = KEEP_FIRST_GIB_PER_1K_TOK
# The fused head's chunk of logits and the step's other fixed scratch.
_STEP_FIXED_GIB = 1.0
# Reserved but unallocated in the per-call graphs' private pools: 10.3 GiB at 1,024 tokens, 16.3 at 2,048.
_GRAPH_POOL_GIB = 4.3
_GRAPH_POOL_GIB_PER_1K_TOK = 6.0
# Single shared pool for unified whole-model 48-call capture reuses all transient scratch across calls (measured
# rsvd - alloc = 0.7 / 1.0 / 2.7 GiB at 1k / 2k / 4k tokens), unlocking unified capture through 8,192 tokens on H200.
_UNIFIED_GRAPH_POOL_GIB = 3.5
# Eager warmup calls per (call_idx, geometry) before capturing a whole-layer CUDA graph so FlexAttention,
# attention_residual, causal_conv1d, grouped_mm, and crossing_taps/BlockMask caches are all populated first.
_GRAPH_WARMUP_CALLS = 2
_GRAPH_CAPTURE_WARMUP_ITERS = 2

_SOFTCAP_TYPES = (Inkling2LoopSoftcap, Inkling2Softcap, nn.Identity)

_fused_head_logged = False
_adaptive_gc_logged_shapes: set[tuple[int, int, int, int, bool, str]] = set()
_graph_active_logged_models: set[int] = set()
_graph_fallback_logged: set[tuple[int, int]] = set()
_graph_refusal_logged: set[tuple[int, str]] = set()


def _log_graph_refusal_once(model_id: int, reason: str, detail: str = "") -> None:
    """Emit one INFO line per (model, reason) when a decoder layer skips CUDA graph capture."""
    key = (model_id, reason)
    if key not in _graph_refusal_logged and is_global_main_process():
        _graph_refusal_logged.add(key)
        suffix = f" ({detail})" if detail else ""
        logger.info("[inkling2] whole-layer CUDA graph skipped: reason=%s%s", reason, suffix)


def _first_hooked_submodule(
    module: nn.Module, *, exclude_prefix: str | None = None, exclude_root: bool = False
) -> str | None:
    for name, sub in module.named_modules():
        if exclude_root and not name:
            continue
        if exclude_prefix and (name == exclude_prefix or name.startswith(f"{exclude_prefix}.")):
            continue
        if _has_hooks(sub):
            return name or type(sub).__name__
    return None


def _cached_mask_all_ones(attention_mask: torch.Tensor) -> bool | None:
    """Return CPU-precomputed all-ones flag attached by ``DistributedSFTTrainer._prepare_inputs``, or ``None``."""
    cached = getattr(attention_mask, "_halo_all_ones", None)
    if (
        cached is not None
        and len(cached) == 3
        and cached[0] == attention_mask.data_ptr()
        and cached[1] == attention_mask._version
    ):
        return bool(cached[2])
    return None


def _attention_mask_is_unpadded(attention_mask: torch.Tensor | dict | None, batch_size: int, seq_len: int) -> bool:
    """True when ``attention_mask`` is absent, an all-None mask mapping, or an all-ones ``[batch, seq]`` tensor."""
    if attention_mask is None:
        return True
    if isinstance(attention_mask, dict):
        return all(v is None for v in attention_mask.values())
    if (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.ndim == 2
        and tuple(attention_mask.shape) == (batch_size, seq_len)
    ):
        cached = _cached_mask_all_ones(attention_mask)
        if cached is not None:
            return cached
        return bool(attention_mask.all())
    return False


_plan_state = threading.local()
# Static canonical position_ids ([1, seq_len]) per (device, seq_len) so warmup populates BlockMask and crossing_taps
# caches on the exact tensor closed over by graphed callables.
_canonical_position_ids_cache: dict[tuple[torch.device, int], torch.Tensor] = {}


def fused_head_enabled() -> bool:
    return env_flag("HALO_INKLING2_FUSED_HEAD", True)


def flce_chunk_tokens() -> int:
    return env_positive_int("HALO_INKLING2_FLCE_CHUNK_TOKENS", _DEFAULT_FLCE_CHUNK_TOKENS)


def aligned_head_enabled() -> bool:
    return env_flag("HALO_INKLING2_ALIGNED_HEAD", True)


# The vocabulary the head's GEMMs run over, in elements: Mini's 200,058 is not a multiple of 8, and cuBLAS picks its
# sm80 ``align2`` kernels for a GEMM whose vocabulary extent is not (about 275 TFLOPS on the H200, 97 ms a step at
# 4096x5 for the forward and input-gradient GEMMs). An aligned row stride alone left them in place (efd6b589, HF job
# profile at 4096x5: the same kernels at the same 41-43 ms each). The GEMMs run over 200,064 columns against a copy of
# the frozen weight padded with zero rows: each padding column's logit is exactly 0, the CE kernel reads only the
# vocabulary's columns, and in the input gradient each padding column meets a zero row.
_LOGITS_ROW_ALIGN = 64
# Liger's CE kernel's widest block over the vocabulary.
_CE_MAX_BLOCK = 65536 // 2


def _flce_chunk_size(n_tokens: int, hidden_size: int, vocab_size: int, chunk_mem_const: int) -> int:
    """The chunk ``liger_fused_linear_cross_entropy`` takes for ``chunk_mem_const``, so the aligned head keeps its
    transient logits."""
    inc_factor = -(-vocab_size // (chunk_mem_const * hidden_size))
    per_chunk = -(-n_tokens // inc_factor)
    return min(1 << max(0, per_chunk - 1).bit_length(), n_tokens)


def _padded_head_weight(weight: torch.Tensor, rows: int) -> torch.Tensor:
    """``weight`` ``[vocab, hidden]`` with zero rows up to ``rows``, as a view. A parameter is moved once into a
    zero-padded storage and left a view of its leading rows, so the padding costs ``rows - vocab`` rows, not a second
    0.9 GiB head (its peaks sit within 2.5 GiB of the 127 GiB line at 32768x1). Writes through the parameter reach
    only its own rows; a new ``.data`` is padded again on its next call. Any other tensor gets a padded copy."""
    vocab, width = weight.shape
    if not isinstance(weight, nn.Parameter):
        padded = weight.new_zeros((rows, width))
        padded[:vocab].copy_(weight)
        return padded
    if getattr(weight, _PADDED_HEAD_ATTR, None) != (weight.data_ptr(), rows):
        with torch.no_grad():
            padded = weight.new_zeros((rows, width))
            padded[:vocab].copy_(weight)
        weight.data = padded[:vocab]
        setattr(weight, _PADDED_HEAD_ATTR, (weight.data_ptr(), rows))
    return weight.detach().as_strided((rows, width), (width, 1))


_PADDED_HEAD_ATTR = "_inkling2_padded_head"


class _AlignedHeadCE(torch.autograd.Function):
    """Liger's fused linear cross-entropy for a frozen head (``liger_fused_linear_cross_entropy`` with no weight
    gradient, hard labels, no z-loss or label smoothing), its GEMMs run over the vocabulary padded to
    :data:`_LOGITS_ROW_ALIGN` columns against the weight padded with zero rows, so cuBLAS takes aligned kernels. Each
    chunk's logits (the padding columns exactly 0), the CE kernel (Liger's own, reading the vocabulary's columns
    through their row stride and writing their gradient in place) and the input gradient (each padding column meeting
    a zero row) are those Liger computes, summed in another kernel's order; the loss sums the same per-token terms. The
    target count comes from the caller, so no host read happens here."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, ignore_index, reduction, softcap, n_valid, chunk_size, want_accuracy):
        from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel  # noqa: PLC0415

        tokens = hidden.shape[0]
        vocab = weight.shape[0]
        row = -(-vocab // _LOGITS_ROW_ALIGN) * _LOGITS_ROW_ALIGN
        grad_input = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        losses = torch.zeros(tokens, dtype=torch.float32, device=hidden.device)
        accuracy = torch.zeros(tokens, dtype=torch.float32, device=hidden.device) if want_accuracy else None
        padded = _padded_head_weight(weight, row)
        buffer = torch.empty((min(chunk_size, tokens), row), dtype=hidden.dtype, device=hidden.device)
        block = min(_CE_MAX_BLOCK, 1 << (vocab - 1).bit_length())
        for start in range(0, tokens, chunk_size):
            end = min(start + chunk_size, tokens)
            logits = buffer[: end - start]
            torch.mm(hidden[start:end], padded.t(), out=logits)
            liger_cross_entropy_kernel[(end - start,)](
                X_ptr=logits,
                X_stride=logits.stride(-2),
                Y_ptr=targets[start:end],
                Y_stride=1,
                weight_ptr=None,
                loss_ptr=losses[start:end],
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=accuracy[start:end] if accuracy is not None else None,
                token_accuracy_stride=1 if accuracy is not None else 0,
                predicted_tokens_ptr=None,
                predicted_tokens_stride=0,
                n_cols=vocab,
                n_non_ignore=n_valid,
                sum_non_ignore_weight=n_valid,
                weight_sum=0.0,
                ignore_index=ignore_index,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction=reduction,
                softcap=softcap,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=accuracy is not None,
                RETURN_PREDICTED_TOKENS=False,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=softcap is not None,
                HAS_GRADIENTS=grad_input is not None,
                BLOCK_SIZE=block,
                num_warps=32,
            )
            if grad_input is not None:
                torch.mm(logits, padded, out=grad_input[start:end])
        ctx.save_for_backward(grad_input)
        loss = losses.sum()
        token_accuracy = accuracy.sum() / n_valid if accuracy is not None else losses.new_zeros(())
        ctx.mark_non_differentiable(token_accuracy)
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss, _grad_accuracy):
        (grad_input,) = ctx.saved_tensors
        if grad_input is not None:
            grad_input = grad_input * grad_loss
        return grad_input, None, None, None, None, None, None, None, None


def adaptive_gc_enabled() -> bool:
    return env_flag("HALO_INKLING2_ADAPTIVE_GC", True)


def cuda_graphs_enabled() -> bool:
    return env_flag("HALO_INKLING2_CUDA_GRAPHS", True)


def unified_graph_enabled() -> bool:
    return env_flag("HALO_INKLING2_UNIFIED_GRAPH", True)


def graph_max_tokens() -> int:
    return env_positive_int("HALO_INKLING2_GRAPH_MAX_TOKENS", _DEFAULT_GRAPH_MAX_TOKENS)


def gc_safety_gib() -> float:
    return max(0.0, float(env_float("HALO_INKLING2_GC_SAFETY_GIB", _DEFAULT_GC_SAFETY_GIB)))


def _has_liger_flce() -> bool:
    return _liger_functional is not None and hasattr(_liger_functional, "liger_fused_linear_cross_entropy")


def _is_plain_tensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and type(tensor) in (torch.Tensor, nn.Parameter)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def _is_fsdp_module(module: nn.Module) -> bool:
    return any(cls.__name__ == "FSDPModule" for cls in type(module).__mro__)


def _layer_has_stateful_moe_tracking(layer: nn.Module) -> bool:
    """True when an EP MoE submodule tracks balancing load counts or routing replay/capture state."""
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return False
    if getattr(mlp, BALANCING_BIASES_ATTR, None) is not None:
        return True
    if getattr(mlp, "_capture_routing", False):
        return True
    return getattr(mlp, "_forced_topk_indices", None) is not None


# ---------------------------------------------------------------------------
# P1: Fused Frozen LM-Head + Softcap + Cross-Entropy
# ---------------------------------------------------------------------------


def _inkling2_flce_chunk_mem_const(
    n_tokens: int,
    hidden_size: int,
    vocab_size: int,
    target_chunk: int = _DEFAULT_FLCE_CHUNK_TOKENS,
) -> int:
    """Choose Liger FLCE's ``chunk_mem_const`` so ``chunk_size`` lands near ``min(n_tokens, target_chunk)``.

    Liger sets ``inc_factor = cdiv(V, chunk_mem_const * H)`` and ``chunk_size = min(BT, next_pow2(cdiv(BT, inc_factor)))``.
    With default ``chunk_mem_const=1`` on Inkling-2-Mini (``V=200058, H=2304``), ``inc_factor=87`` splits 16k tokens
    into 64 tiny chunks; picking ``C = cdiv(V, H * max(1, BT // target))`` keeps transient logits bounded (~0.76 GiB
    at ``target=2048``) while saturating cuBLAS and Triton.
    """
    if n_tokens <= 0 or hidden_size <= 0 or vocab_size <= 0:
        return 1
    target = max(1, min(int(n_tokens), max(1, int(target_chunk))))
    max_inc = max(1, int(n_tokens) // target)
    denom = int(hidden_size) * max_inc
    return max(1, math.ceil(int(vocab_size) / denom))


def _resolve_softcap(model: nn.Module) -> tuple[bool, float | None]:
    """Return ``(compatible, softcap_value)`` for ``model.logit_softcap``."""
    mod = getattr(model, "logit_softcap", None)
    if mod is None:
        return True, None
    if type(mod) not in _SOFTCAP_TYPES or _has_hooks(mod):
        return False, None
    if isinstance(mod, nn.Identity):
        return True, None
    softcap = getattr(mod, "softcap", None)
    if softcap is None:
        return True, None
    return True, float(softcap)


def _can_use_fused_inkling2_head(
    model: nn.Module,
    *,
    skip_logits: bool | None,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    kwargs: dict[str, Any],
) -> bool:
    """Whether Inkling 2 / Inkling-2-Mini can score through fused Liger FLCE without materializing ``[B, S, V]`` logits.

    Matches ``halo/model_loading/liger/cross_entropy.py:_resolve_fused_scoring``: when ``skip_logits`` is omitted
    (the default on multimodal wrappers whose ``use_liger_kernel`` is cleared during load), a training forward with
    labels takes the fused head automatically while ``skip_logits=False`` or eval forwards keep full logits.
    """
    if not (fused_head_enabled() and _has_liger_flce()):
        return False
    has_labels = labels is not None or shift_labels is not None
    if not has_labels:
        return False
    effective_skip = (model.training and has_labels) if skip_logits is None else bool(skip_logits)
    if not effective_skip:
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
        return False
    if kwargs.get("return_dict") is False or kwargs.get("use_token_scaling", False):
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not nn.Linear or head.bias is not None or _has_hooks(head):
        return False
    if not (_is_plain_tensor(head.weight) and head.weight.is_cuda):
        return False
    softcap_ok, _ = _resolve_softcap(model)
    return softcap_ok


def _aligned_head_declined(hidden: torch.Tensor, weight: torch.Tensor) -> str | None:
    if not aligned_head_enabled():
        return "HALO_INKLING2_ALIGNED_HEAD=0"
    if not hidden.is_cuda:
        return f"{hidden.device.type}"
    if weight.requires_grad:
        return "the head trains"
    if hidden.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != hidden.dtype:
        return f"hidden {hidden.dtype}, head {weight.dtype}"
    if weight.shape[0] % 8 == 0:
        return f"vocabulary {weight.shape[0]} already aligned"
    return None


_aligned_head_logged: set[str] = set()


def _takes_aligned_head(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    """A frozen 16-bit head on CUDA whose vocabulary leaves its logits rows unaligned takes :class:`_AlignedHeadCE`;
    the first time each outcome occurs, rank 0 logs it (active, or declined and why)."""
    reason = _aligned_head_declined(hidden, weight)
    vocab = weight.shape[0]
    row = -(-vocab // _LOGITS_ROW_ALIGN) * _LOGITS_ROW_ALIGN
    line = f"active (vocabulary {vocab}, logits rows of {row})" if reason is None else f"declined ({reason})"
    if line not in _aligned_head_logged and is_global_main_process():
        _aligned_head_logged.add(line)
        logger.info("[inkling2] aligned LM head: %s", line)
    return reason is None


def fused_inkling2_lm_head_ce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    ignore_index: int = _LABEL_IGNORE_INDEX,
    num_items_in_batch: int | torch.Tensor | None = None,
    return_token_accuracy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused ``lm_head`` + ``softcap`` + cross-entropy over compacted supervised tokens.

    Under ``train_on_completions_only=True``, compacting ``shift_targets != ignore_index`` before Liger FLCE skips
    both the ``[N, V]`` projection and softmax on prompt tokens. When ``lm_head_weight.requires_grad`` is False
    (attention-only LoRA), Liger skips ``grad_weight`` allocation and the ``dW`` GEMM automatically.
    """
    if _liger_functional is None:
        raise RuntimeError("liger_kernel is required for fused_inkling2_lm_head_ce")
    liger_fused_linear_cross_entropy = _liger_functional.liger_fused_linear_cross_entropy

    hidden_size = hidden_states.shape[-1]
    if shift_labels is None:
        if labels is None:
            raise ValueError("fused_inkling2_lm_head_ce requires either labels or shift_labels")
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_size)
        shift_targets = labels[..., 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_size)
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.device != shift_hidden.device:
        shift_targets = shift_targets.to(shift_hidden.device)
    if shift_targets.dtype != torch.long:
        shift_targets = shift_targets.to(torch.long)

    valid_idx: torch.Tensor | None = None
    n_valid: int | None = None
    if shift_labels is None and ignore_index == _LABEL_IGNORE_INDEX and labels is not None:
        cached = getattr(labels, "_halo_shift_valid", None)
        if (
            cached is not None
            and len(cached) == 5
            and cached[0] == labels.data_ptr()
            and cached[1] == labels._version
            and cached[4] == shift_targets.numel()
        ):
            valid_idx, n_valid = cached[2], int(cached[3])
            if valid_idx is not None and valid_idx.device != shift_hidden.device:
                valid_idx = valid_idx.to(shift_hidden.device, non_blocking=True)

    if n_valid is None:
        valid_idx = (shift_targets != ignore_index).nonzero(as_tuple=True)[0]
        n_valid = int(valid_idx.numel())
    if n_valid == 0:
        zero_loss = (hidden_states.sum() * 0.0).float()
        if lm_head_weight.requires_grad:
            zero_loss = zero_loss + (lm_head_weight.sum() * 0.0).float()
        acc = hidden_states.new_zeros((), dtype=torch.float32) if return_token_accuracy else None
        return zero_loss, acc

    if n_valid < shift_targets.numel():
        assert valid_idx is not None
        compact_hidden = shift_hidden.index_select(0, valid_idx).contiguous()
        compact_targets = shift_targets.index_select(0, valid_idx).contiguous()
    else:
        compact_hidden = shift_hidden.contiguous()
        compact_targets = shift_targets.contiguous()

    weight = lm_head_weight
    if weight.dtype != compact_hidden.dtype:
        weight = weight.to(compact_hidden.dtype)

    chunk_tokens = flce_chunk_tokens()
    chunk_mem_const = _inkling2_flce_chunk_mem_const(n_valid, hidden_size, weight.shape[0], target_chunk=chunk_tokens)
    reduction = "sum" if num_items_in_batch is not None else "mean"

    global _fused_head_logged
    if not _fused_head_logged and is_global_main_process():
        _fused_head_logged = True
        logger.info(
            "[inkling2] fused LM-head CE active: softcap=%s, chunk_tokens=%d, chunk_mem_const=%d, "
            "frozen_head=%s, supervised=%d/%d",
            softcap,
            chunk_tokens,
            chunk_mem_const,
            not lm_head_weight.requires_grad,
            n_valid,
            shift_targets.numel(),
        )

    if _takes_aligned_head(compact_hidden, weight):
        loss, token_accuracy = _AlignedHeadCE.apply(
            compact_hidden,
            weight,
            compact_targets,
            ignore_index,
            reduction,
            softcap,
            n_valid,
            _flce_chunk_size(n_valid, hidden_size, weight.shape[0], chunk_mem_const),
            return_token_accuracy,
        )
        token_accuracy = token_accuracy if return_token_accuracy else None
    else:
        result = liger_fused_linear_cross_entropy(
            compact_hidden,
            weight,
            compact_targets,
            None,
            ignore_index=ignore_index,
            reduction=reduction,
            softcap=softcap,
            accum_dtype=torch.float32,
            return_token_accuracy=return_token_accuracy,
            chunk_mem_const=chunk_mem_const,
        )
        loss = result.loss
        token_accuracy = result.token_accuracy if return_token_accuracy else None
    if num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            denom = num_items_in_batch.to(device=loss.device, dtype=loss.dtype)
        else:
            denom = float(num_items_in_batch)
        loss = loss / denom
    return loss, token_accuracy


def wrap_conditional_gen_forward(upstream, output_cls):
    """Wrap ``Inkling2[Loop]ForConditionalGeneration.forward`` with the P1 fused head fast path."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        skip_logits = kwargs.pop("skip_logits", None)
        shift_labels = kwargs.pop("shift_labels", None)
        if not _can_use_fused_inkling2_head(
            self,
            skip_logits=skip_logits,
            labels=labels,
            shift_labels=shift_labels,
            logits_to_keep=logits_to_keep,
            kwargs=kwargs,
        ):
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        ignore_index = kwargs.pop("ignore_index", _LABEL_IGNORE_INDEX)
        return_token_accuracy = kwargs.pop("return_token_accuracy", True)

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        _, softcap = _resolve_softcap(self)
        loss, token_accuracy = fused_inkling2_lm_head_ce(
            hidden_states,
            self.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            softcap=softcap,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=bool(return_token_accuracy),
        )
        out = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            audio_outputs=getattr(outputs, "audio_outputs", None),
            router_logits=outputs.router_logits,
        )
        if token_accuracy is not None:
            out["token_accuracy"] = token_accuracy
        return out

    return forward


def wrap_causal_lm_forward(upstream, output_cls):
    """Wrap ``Inkling2[Loop]ForCausalLM.forward`` with the P1 fused head fast path."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        skip_logits = kwargs.pop("skip_logits", None)
        shift_labels = kwargs.pop("shift_labels", None)
        if not _can_use_fused_inkling2_head(
            self,
            skip_logits=skip_logits,
            labels=labels,
            shift_labels=shift_labels,
            logits_to_keep=logits_to_keep,
            kwargs=kwargs,
        ):
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        ignore_index = kwargs.pop("ignore_index", _LABEL_IGNORE_INDEX)
        return_token_accuracy = kwargs.pop("return_token_accuracy", True)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        _, softcap = _resolve_softcap(self)
        loss, token_accuracy = fused_inkling2_lm_head_ce(
            hidden_states,
            self.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            softcap=softcap,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=bool(return_token_accuracy),
        )
        out = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )
        if token_accuracy is not None:
            out["token_accuracy"] = token_accuracy
        return out

    return forward


# ---------------------------------------------------------------------------
# P0: Budget-Aware Adaptive GC Bypass + 1-GPU Whole-Layer CUDA Graphs
# ---------------------------------------------------------------------------


def _build_call_schedule(text_model: nn.Module) -> tuple[bool, ...]:
    """Return ``is_full_attention`` per decoder-layer call in exact ``forward`` execution order."""
    layers = getattr(text_model, "layers", None)
    if not layers:
        return ()
    config = getattr(text_model, "config", None)
    loop_start = getattr(config, "loop_layer_index_start", None)
    loop_end = getattr(config, "loop_layer_index_end", None)
    loop_passes = getattr(config, "loop_num_passes", 1)

    def _is_full(layer: nn.Module) -> bool:
        return getattr(layer, "attention_type", None) == "full_attention" or "Full" in type(layer).__name__

    if loop_start is None or loop_end is None or loop_passes <= 1:
        return tuple(_is_full(layer) for layer in layers)

    schedule: list[bool] = []
    # Pre-loop
    schedule.extend(_is_full(layer) for layer in layers[:loop_start])
    # First pass + remaining loop passes
    loop_flags = [_is_full(layer) for layer in layers[loop_start:loop_end]]
    for _ in range(int(loop_passes)):
        schedule.extend(loop_flags)
    # Post-loop
    schedule.extend(_is_full(layer) for layer in layers[loop_end:])
    return tuple(schedule)


def _build_looped_schedule(text_model: nn.Module) -> tuple[bool, ...]:
    """Return whether each decoder-layer call receives looped ``messages`` (pass >= 1 of the loop core)."""
    layers = getattr(text_model, "layers", None)
    if not layers:
        return ()
    config = getattr(text_model, "config", None)
    loop_start = getattr(config, "loop_layer_index_start", None)
    loop_end = getattr(config, "loop_layer_index_end", None)
    loop_passes = getattr(config, "loop_num_passes", 1)
    if loop_start is None or loop_end is None or loop_passes <= 1:
        return (False,) * len(layers)
    n_pre = len(layers[:loop_start])
    n_core = len(layers[loop_start:loop_end])
    n_post = len(layers[loop_end:])
    schedule: list[bool] = [False] * n_pre
    for pass_idx in range(int(loop_passes)):
        schedule.extend([pass_idx > 0] * n_core)
    schedule.extend([False] * n_post)
    return tuple(schedule)


def _pick_evenly_spaced(indices: list[int], count: int) -> list[int]:
    if count <= 0 or not indices:
        return []
    if count >= len(indices):
        return list(indices)
    n = len(indices)
    return [indices[int(j * n / count)] for j in range(count)]


def _checkpointed_step_gib(n_tokens: int, alloc_bytes: int) -> float:
    """Predicted peak allocated GiB of a step of ``n_tokens`` with every decoder-layer call checkpointed."""
    return max(0, alloc_bytes) / float(1 << 30) + _STEP_FIXED_GIB + _CHECKPOINTED_GIB_PER_1K_TOK * (n_tokens / 1024.0)


def _graph_pool_gib(n_tokens: int) -> float:
    """Predicted GiB the per-call graphs' private pools reserve beyond what they allocate."""
    return _GRAPH_POOL_GIB + _GRAPH_POOL_GIB_PER_1K_TOK * (n_tokens / 1024.0)


def _graph_vram_gib(
    total_calls: int, n_tokens: int, total_mem_bytes: int, alloc_bytes: int, safety_gib: float
) -> tuple[float, float]:
    """``(available, needed)`` GiB for graphing every call: graphs hold every call's activations in private pools,
    which reserve more than they allocate."""
    total_gib = total_mem_bytes / float(1 << 30)
    avail_gib = max(0.0, total_gib - _checkpointed_step_gib(n_tokens, alloc_bytes) - max(0.0, safety_gib))
    needed_gib = total_calls * _ACTIVATION_GIB_PER_1K_TOK_PER_CALL * (n_tokens / 1024.0) + _graph_pool_gib(n_tokens)
    return avail_gib, needed_gib


def _unified_graph_vram_gib(
    total_calls: int, n_tokens: int, total_mem_bytes: int, alloc_bytes: int, safety_gib: float
) -> tuple[float, float]:
    """``(available, needed)`` GiB for one unified whole-model CUDA graph sharing a single pool across all calls."""
    total_gib = total_mem_bytes / float(1 << 30)
    avail_gib = max(0.0, total_gib - _checkpointed_step_gib(n_tokens, alloc_bytes) - max(0.0, safety_gib))
    needed_gib = total_calls * _ACTIVATION_GIB_PER_1K_TOK_PER_CALL * (n_tokens / 1024.0) + _UNIFIED_GRAPH_POOL_GIB
    return avail_gib, needed_gib


def _select_skip_gc_calls(
    is_full_flags: tuple[bool, ...],
    n_tokens: int,
    total_mem_bytes: int,
    alloc_bytes: int,
    *,
    safety_gib: float = _DEFAULT_GC_SAFETY_GIB,
    gib_per_1k_tok_per_call: float = _ACTIVATION_GIB_PER_1K_TOK_PER_CALL,
) -> frozenset[int]:
    """The decoder-layer call ordinals that run uncheckpointed when no call runs under selective checkpointing: the
    first set of :func:`_select_gc_tiers` with ``sac=False``."""
    return _select_gc_tiers(
        is_full_flags,
        n_tokens,
        total_mem_bytes,
        alloc_bytes,
        safety_gib=safety_gib,
        sac=False,
        gib_per_1k_tok_per_call=gib_per_1k_tok_per_call,
    )[0]


def _pick_by_priority(is_full_flags: tuple[bool, ...], count: int, taken: frozenset[int]) -> frozenset[int]:
    """``count`` call ordinals outside ``taken``: full-attention calls first (the dearest to recompute), then evenly
    spaced sliding calls."""
    full_indices = [i for i, is_full in enumerate(is_full_flags) if is_full and i not in taken]
    sliding_indices = [i for i, is_full in enumerate(is_full_flags) if not is_full and i not in taken]
    count = min(count, len(full_indices) + len(sliding_indices))
    if count <= 0:
        return frozenset()
    chosen = _pick_evenly_spaced(full_indices, min(count, len(full_indices)))
    remaining = count - len(chosen)
    if remaining > 0:
        chosen.extend(_pick_evenly_spaced(sliding_indices, remaining))
    return frozenset(chosen)


def _select_gc_tiers(
    is_full_flags: tuple[bool, ...],
    n_tokens: int,
    total_mem_bytes: int,
    alloc_bytes: int,
    *,
    safety_gib: float = _DEFAULT_GC_SAFETY_GIB,
    sac: bool = True,
    gib_per_1k_tok_per_call: float = _ACTIVATION_GIB_PER_1K_TOK_PER_CALL,
    sac_gib_per_1k_tok_per_call: float = _SAC_GIB_PER_1K_TOK_PER_CALL,
) -> tuple[frozenset[int], frozenset[int]]:
    """``(uncheckpointed, selective)`` call ordinals of :func:`_select_gc_plan` with no attention kept."""
    skip, selective, _ = _select_gc_plan(
        is_full_flags,
        n_tokens,
        total_mem_bytes,
        alloc_bytes,
        safety_gib=safety_gib,
        sac=sac,
        keep_attention=False,
        gib_per_1k_tok_per_call=gib_per_1k_tok_per_call,
        sac_gib_per_1k_tok_per_call=sac_gib_per_1k_tok_per_call,
    )
    return skip, selective


def _select_gc_plan(
    is_full_flags: tuple[bool, ...],
    n_tokens: int,
    total_mem_bytes: int,
    alloc_bytes: int,
    *,
    safety_gib: float = _DEFAULT_GC_SAFETY_GIB,
    sac: bool = True,
    keep_attention: bool = True,
    gib_per_1k_tok_per_call: float = _ACTIVATION_GIB_PER_1K_TOK_PER_CALL,
    sac_gib_per_1k_tok_per_call: float = _SAC_GIB_PER_1K_TOK_PER_CALL,
    keep_gib_per_1k_tok_per_call: float | tuple[float, float] = _KEEP_ATTENTION_GIB_PER_1K_TOK_PER_CALL,
    is_looped_flags: tuple[bool, ...] | None = None,
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """``(uncheckpointed, selective, kept_attention)`` call ordinals; every call outside the first two is checkpointed,
    and those in the third keep their attention.

    The budget is what the step leaves free with every call checkpointed (:func:`_checkpointed_step_gib`) less
    ``safety_gib``, and it buys recompute in order of what each GiB saves. Keeping a checkpointed call's attention comes
    first: its recompute's dearest kernel (6 of ~14 ms a call at 4096x5 on the H200). When the budget cannot keep every
    call's, it keeps as many as it can, full-attention calls first, and buys nothing else. Otherwise every checkpointed
    call keeps its attention and what is left moves calls to selective, then lifts calls to uncheckpointed (an
    uncheckpointed call keeps its attention anyway, so a lifted call is charged the difference). When
    ``is_looped_flags`` is supplied, non-looped calls (which do not materialize 36 KiB/tok deferred messages) are
    lifted from SAC to uncheckpointed first at their lower exact byte cost, maximizing uncheckpointed calls per GiB.
    """
    total_calls = len(is_full_flags)
    if total_calls == 0 or n_tokens <= 0 or total_mem_bytes <= 0:
        return frozenset(), frozenset(), frozenset()
    total_gib = total_mem_bytes / float(1 << 30)
    avail_gib = max(0.0, total_gib - _checkpointed_step_gib(n_tokens, alloc_bytes) - max(0.0, safety_gib))
    tokens_k = n_tokens / 1024.0
    per_call_gib = max(1e-9, gib_per_1k_tok_per_call) * tokens_k
    sac_call_gib = min(per_call_gib, max(1e-9, sac_gib_per_1k_tok_per_call) * tokens_k)
    # Kept attention per call, a full-attention call's price and a sliding-window one's.
    full_price, sliding_price = (
        keep_gib_per_1k_tok_per_call
        if isinstance(keep_gib_per_1k_tok_per_call, tuple)
        else (keep_gib_per_1k_tok_per_call,) * 2
    )
    full_keep_gib = max(0.0, full_price) * tokens_k
    sliding_keep_gib = max(0.0, sliding_price) * tokens_k
    n_full = sum(is_full_flags)
    n_sliding = total_calls - n_full

    if keep_attention:
        # Full-attention calls first, as _pick_by_priority takes them.
        full_kept = n_full if full_keep_gib <= 0 else min(n_full, int(avail_gib // full_keep_gib))
        left_gib = avail_gib - full_kept * full_keep_gib
        sliding_kept = 0
        if full_kept == n_full:
            sliding_kept = n_sliding if sliding_keep_gib <= 0 else min(n_sliding, int(left_gib // sliding_keep_gib))
        kept = full_kept + sliding_kept
        if kept < total_calls:
            return frozenset(), frozenset(), _pick_by_priority(is_full_flags, kept, frozenset())
        keep_total_gib = n_full * full_keep_gib + n_sliding * sliding_keep_gib
        avail_gib -= keep_total_gib
        # A lifted call keeps its attention anyway: charged the difference, at the calls' mean kept price.
        # A selective call still pays its kept matmuls on top of kept attention, so ``sac_call_gib`` is not clamped.
        per_call_gib = max(1e-9, per_call_gib - keep_total_gib / total_calls)

    if not sac:
        uncheckpointed, selective = min(total_calls, int(avail_gib // per_call_gib)), 0
        skip = _pick_by_priority(is_full_flags, uncheckpointed, frozenset())
    elif avail_gib < total_calls * sac_call_gib:
        uncheckpointed, selective = 0, int(avail_gib // sac_call_gib)
        skip = frozenset()
    elif (
        is_looped_flags is not None
        and len(is_looped_flags) == total_calls
        and any(is_looped_flags)
        and not all(is_looped_flags)
        and gib_per_1k_tok_per_call == _ACTIVATION_GIB_PER_1K_TOK_PER_CALL
    ):
        # Lift non-looped calls first (no 36 KiB/tok deferred message materialization), then looped calls.
        rem_gib = avail_gib - total_calls * sac_call_gib
        chosen: list[int] = []
        ordered_groups = (
            ([i for i in range(total_calls) if not is_looped_flags[i] and is_full_flags[i]], False, True),
            ([i for i in range(total_calls) if not is_looped_flags[i] and not is_full_flags[i]], False, False),
            ([i for i in range(total_calls) if is_looped_flags[i] and is_full_flags[i]], True, True),
            ([i for i in range(total_calls) if is_looped_flags[i] and not is_full_flags[i]], True, False),
        )
        for indices, is_looped, is_full in ordered_groups:
            if not indices:
                continue
            base_rate = (
                _LOOPED_ACTIVATION_GIB_PER_1K_TOK_PER_CALL
                if is_looped
                else _NON_LOOPED_ACTIVATION_GIB_PER_1K_TOK_PER_CALL
            )
            call_keep = (full_keep_gib if is_full else sliding_keep_gib) if keep_attention else 0.0
            lift_gib = max(1e-9, base_rate * tokens_k - call_keep - sac_call_gib)
            take = min(len(indices), int(rem_gib // lift_gib))
            if take > 0:
                chosen.extend(_pick_evenly_spaced(indices, take))
                rem_gib -= take * lift_gib
        skip = frozenset(chosen)
        selective = total_calls - len(skip)
    else:
        lift_gib = per_call_gib - sac_call_gib
        lifted = total_calls if lift_gib <= 0 else int((avail_gib - total_calls * sac_call_gib) // lift_gib)
        uncheckpointed = min(total_calls, lifted)
        selective = total_calls - uncheckpointed
        skip = _pick_by_priority(is_full_flags, uncheckpointed, frozenset())

    kept_calls = frozenset(range(total_calls)) - skip if keep_attention else frozenset()
    return skip, _pick_by_priority(is_full_flags, selective, skip), kept_calls


def _is_first_training_forward(text_model: nn.Module) -> bool:
    """Whether this is the model's first planned training forward. It runs every checkpointed call under the reentrant
    full checkpoint, selective and kept-attention calls from the second on: the first launches each MoE layer's
    expert-kernel warm-up, whose GEMMs the recompute does not replay, so under a non-reentrant checkpoint they would
    misalign the saved tensors."""
    forwards_before = _training_forwards.get(text_model, 0)
    _training_forwards[text_model] = forwards_before + 1
    return forwards_before == 0


def _get_canonical_position_ids(device: torch.device, seq_len: int) -> torch.Tensor:
    key = (device, seq_len)
    cached = _canonical_position_ids_cache.get(key)
    if cached is None:
        cached = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        _canonical_position_ids_cache[key] = cached
    return cached


def _position_ids_are_canonical(position_ids: torch.Tensor | None, seq_len: int, device: torch.device) -> bool:
    """True when ``position_ids`` is absent or every row equals ``0..seq_len-1``."""
    if position_ids is None:
        return True
    if position_ids.ndim != 2 or position_ids.shape[1] != seq_len:
        return False
    canonical = _get_canonical_position_ids(device, seq_len)
    if position_ids is canonical:
        return True
    return bool((position_ids == canonical).all())


@dataclass
class _GraphEntry:
    graphed: Any
    param_ptrs: tuple[int, ...]
    param_count: int
    trainable_slots: tuple[tuple[nn.Module, str], ...] = ()
    submodules: tuple[nn.Module, ...] = ()


def _any_hook_on(submodules: tuple[nn.Module, ...]) -> bool:
    for m in submodules:
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks:
            return True
    return False


def _trainable_slots_unchanged(slots: tuple[tuple[nn.Module, str], ...], ptrs: tuple[int, ...]) -> bool:
    for (mod, name), ptr in zip(slots, ptrs, strict=True):
        param = mod._parameters.get(name)
        if param is None or not param.requires_grad or param.data_ptr() != ptr:
            return False
    return True


def _layer_param_signature(
    layer: nn.Module, *, exclude_prefix: str | None = None
) -> tuple[tuple[tuple[nn.Module, str], ...], tuple[int, ...], int]:
    slots: list[tuple[nn.Module, str]] = []
    ptrs: list[int] = []
    total = 0
    for mod_name, mod in layer.named_modules():
        if exclude_prefix and (mod_name == exclude_prefix or mod_name.startswith(f"{exclude_prefix}.")):
            continue
        for p_name, p in mod._parameters.items():
            if p is None:
                continue
            total += 1
            if p.requires_grad:
                slots.append((mod, p_name))
                ptrs.append(p.data_ptr())
    return tuple(slots), tuple(ptrs), total


class _GraphedLayerAdapter(nn.Module):
    """Thin ``nn.Module`` wrapper passed to ``torch.cuda.make_graphed_callables``.

    Holding ``self.layer`` as a submodule lets ``make_graphed_callables`` register every trainable parameter of
    ``layer`` in its autograd function without mutating ``layer.forward`` itself. Reconstructs the zero-stride
    ``relative_distance`` view inside the capture so PyTorch never materializes a dense ``[S, S]`` clone.
    """

    def __init__(
        self,
        layer: nn.Module,
        inner_forward,
        static_position_ids: torch.Tensor,
        seq_len: int,
        cache_offset: int | None,
    ) -> None:
        super().__init__()
        self.layer = layer
        self._inner_forward = inner_forward
        self._static_position_ids = static_position_ids
        self._seq_len = seq_len
        self._cache_offset = cache_offset

    def forward(self, *dynamic_tensors: torch.Tensor) -> torch.Tensor:
        rel_dist = torch.zeros((), dtype=torch.long, device=dynamic_tensors[0].device).expand(
            self._seq_len, self._seq_len
        )
        call_kwargs: dict[str, Any] = {
            "attention_mask": None,
            "relative_distance": rel_dist,
            "conv_mask": None,
            "cache": None,
            "position_ids": self._static_position_ids,
        }
        if self._cache_offset is not None:
            call_kwargs["cache_offset"] = self._cache_offset
        return self._inner_forward(self.layer, *dynamic_tensors, **call_kwargs)


@dataclass
class _ModelGraphState:
    """Per-model 1-GPU CUDA graph cache keyed by ``(call_idx, geometry_key)``."""

    warmups: dict[tuple[int, tuple], int] = field(default_factory=dict)
    entries: dict[tuple[int, tuple], _GraphEntry] = field(default_factory=dict)
    failed: set[tuple[int, tuple]] = field(default_factory=set)
    # Step geometries (seq_len, training, autocast) a garbage collection has run before capturing.
    collected: set[tuple] = field(default_factory=set)

    def run_or_capture(
        self,
        *,
        call_idx: int,
        layer: nn.Module,
        inner_forward,
        dynamic_tensors: tuple[torch.Tensor, ...],
        static_position_ids: torch.Tensor,
        seq_len: int,
        cache_offset: int | None,
        model_id: int,
    ) -> torch.Tensor | None:
        """Run a cached CUDA graph, warm up eagerly, or capture one. Returns ``None`` to fall back to eager."""
        ac_enabled = torch.is_autocast_enabled("cuda")
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        geometry_key = (
            tuple((t.shape, t.dtype, t.requires_grad) for t in dynamic_tensors),
            seq_len,
            cache_offset,
            layer.training,
            ac_enabled,
            ac_dtype,
        )
        cache_key = (call_idx, geometry_key)
        if cache_key in self.failed:
            return None

        entry = self.entries.get(cache_key)
        if entry is not None:
            if (
                not _any_hook_on(entry.submodules)
                and not _layer_has_stateful_moe_tracking(layer)
                and _trainable_slots_unchanged(entry.trainable_slots, entry.param_ptrs)
                and sum(1 for _ in layer.parameters()) == entry.param_count
            ):
                return entry.graphed(*dynamic_tensors)
            del self.entries[cache_key]

        if (hooked := _first_hooked_submodule(layer)) is not None:
            _log_graph_refusal_once(model_id, f"hooks:{hooked}", f"call_idx={call_idx}, layer={type(layer).__name__}")
            return None
        if _is_fsdp_module(layer):
            _log_graph_refusal_once(model_id, "fsdp_module", f"call_idx={call_idx}, layer={type(layer).__name__}")
            return None
        if _layer_has_stateful_moe_tracking(layer):
            _log_graph_refusal_once(
                model_id, "stateful_moe_tracking", f"call_idx={call_idx}, layer={type(layer).__name__}"
            )
            return None

        trainable_slots, trainable_ptrs, param_count = _layer_param_signature(layer)

        seen = self.warmups.get(cache_key, 0)
        if seen < _GRAPH_WARMUP_CALLS:
            self.warmups[cache_key] = seen + 1
            return None

        # A graph a reference cycle holds (an autograd Function keeping a tensor on its ctx) outlives its loss. Its
        # parameters' AccumulateGrad nodes, made on the default stream, would then take the captured backward's
        # gradients and invalidate the capture. Collect once per step geometry, before its first capture.
        collect_key = (seq_len, layer.training, ac_enabled, ac_dtype)
        if collect_key not in self.collected:
            self.collected.add(collect_key)
            gc.collect()

        # Capture in its own private graph pool (pool=None) so disjoint call ordinals (including passes 0/1/2 of
        # looped layers) NEVER overwrite one another's saved-for-backward buffers before backward replays.
        adapter = _GraphedLayerAdapter(layer, inner_forward, static_position_ids, seq_len, cache_offset)
        adapter.train(layer.training)
        sample_args = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in dynamic_tensors)
        try:
            with torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype, cache_enabled=False):
                graphed = torch.cuda.make_graphed_callables(
                    adapter,
                    sample_args,
                    num_warmup_iters=_GRAPH_CAPTURE_WARMUP_ITERS,
                    allow_unused_input=True,
                )
        except Exception as exc:
            self.failed.add(cache_key)
            warn_key = (model_id, call_idx)
            if warn_key not in _graph_fallback_logged:
                _graph_fallback_logged.add(warn_key)
                logger.warning(
                    "[inkling2] whole-layer CUDA graph capture fell back to eager_no_gc at call_idx=%d (%s): %s",
                    call_idx,
                    type(layer).__name__,
                    exc,
                )
            return None

        self.entries[cache_key] = _GraphEntry(
            graphed=graphed,
            param_ptrs=trainable_ptrs,
            param_count=param_count,
            trainable_slots=trainable_slots,
            submodules=tuple(layer.modules()),
        )
        if model_id not in _graph_active_logged_models and is_global_main_process():
            _graph_active_logged_models.add(model_id)
            logger.info(
                "[inkling2] 1-GPU whole-layer CUDA graphs active (seq_len=%d, first_call_idx=%d)",
                seq_len,
                call_idx,
            )
        return graphed(*dynamic_tensors)


class _UnifiedTextModelAdapter(nn.Module):
    """Wraps all decoder calls + block_states cats + message_inputs + final norm of ``text_model`` into ONE
    ``make_graphed_callables`` graph sharing a single memory pool across all calls."""

    def __init__(
        self,
        text_model: nn.Module,
        upstream_forward,
        static_position_ids: torch.Tensor,
        total_calls: int,
        seq_len: int,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_text_model", text_model)
        object.__setattr__(self, "_upstream_forward", upstream_forward)
        object.__setattr__(self, "_static_position_ids", static_position_ids)
        object.__setattr__(self, "_total_calls", total_calls)
        object.__setattr__(self, "_seq_len", seq_len)

    def parameters(self, recurse: bool = True):
        for name, p in self._text_model.named_parameters():
            if not name.startswith("embed_tokens."):
                yield p

    def buffers(self, recurse: bool = True):
        return iter(())

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        inner_plan = _StepPlan(
            model_id=id(self._text_model),
            total_calls=self._total_calls,
            skip_gc_calls=frozenset(range(self._total_calls)),
            graph_eligible=False,
            static_position_ids=self._static_position_ids,
            graph_state=None,
            seq_len=self._seq_len,
        )
        stack = getattr(_plan_state, "stack", None)
        if stack is None:
            stack = _plan_state.stack = []
        stack.append(inner_plan)
        try:
            out = self._upstream_forward(
                self._text_model,
                input_ids=None,
                attention_mask=None,
                position_ids=self._static_position_ids,
                cache=None,
                inputs_embeds=inputs_embeds,
                use_cache=False,
            )
        finally:
            stack.pop()
        return out.last_hidden_state


@dataclass
class _UnifiedModelGraphState:
    """Single-pool whole-model CUDA graph cache for ``Inkling2[Loop]TextModel``."""

    warmups: dict[tuple, int] = field(default_factory=dict)
    entries: dict[tuple, _GraphEntry] = field(default_factory=dict)
    failed: set[tuple] = field(default_factory=set)
    pool: Any = None
    last_failed: bool = False

    @staticmethod
    def _decoder_signature(text_model: nn.Module) -> tuple[tuple[tuple[nn.Module, str], ...], tuple[int, ...], int]:
        return _layer_param_signature(text_model, exclude_prefix="embed_tokens")

    def run_or_capture(
        self,
        *,
        text_model: nn.Module,
        upstream_forward,
        inputs_embeds: torch.Tensor,
        static_position_ids: torch.Tensor,
        total_calls: int,
        seq_len: int,
    ) -> torch.Tensor | None:
        self.last_failed = False
        ac_enabled = torch.is_autocast_enabled("cuda")
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        key = (
            inputs_embeds.shape,
            inputs_embeds.dtype,
            inputs_embeds.requires_grad,
            seq_len,
            text_model.training,
            ac_enabled,
            ac_dtype,
        )
        if key in self.failed:
            self.last_failed = True
            return None

        entry = self.entries.get(key)
        if entry is not None:
            if (
                not _any_hook_on(entry.submodules)
                and not any(_layer_has_stateful_moe_tracking(layer) for layer in text_model.layers)
                and _trainable_slots_unchanged(entry.trainable_slots, entry.param_ptrs)
            ):
                return entry.graphed(inputs_embeds)
            del self.entries[key]

        hooked = _first_hooked_submodule(text_model, exclude_prefix="embed_tokens", exclude_root=True)
        if hooked is not None:
            self.failed.add(key)
            self.last_failed = True
            _log_graph_refusal_once(id(text_model), f"unified_hooks:{hooked}", f"seq_len={seq_len}")
            return None
        if any(_layer_has_stateful_moe_tracking(layer) for layer in text_model.layers):
            self.failed.add(key)
            self.last_failed = True
            _log_graph_refusal_once(id(text_model), "unified_stateful_moe_tracking", f"seq_len={seq_len}")
            return None

        seen = self.warmups.get(key, 0)
        if seen < _GRAPH_WARMUP_CALLS:
            self.warmups[key] = seen + 1
            return None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        trainable_slots, param_ptrs, param_count = self._decoder_signature(text_model)
        adapter = _UnifiedTextModelAdapter(text_model, upstream_forward, static_position_ids, total_calls, seq_len)
        adapter.train(text_model.training)
        sample = (inputs_embeds.detach().clone().requires_grad_(inputs_embeds.requires_grad),)
        try:
            with torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype, cache_enabled=False):
                graphed = torch.cuda.make_graphed_callables(
                    adapter,
                    sample,
                    num_warmup_iters=_GRAPH_CAPTURE_WARMUP_ITERS,
                    allow_unused_input=True,
                    pool=self.pool,
                )
        except Exception as exc:  # noqa: BLE001 - fall back cleanly to per-layer / eager
            self.failed.add(key)
            self.last_failed = True
            logger.warning(
                "[inkling2] unified %d-call CUDA graph capture failed at %s; falling back: %s",
                total_calls,
                tuple(inputs_embeds.shape),
                exc,
            )
            return None

        self.entries[key] = _GraphEntry(
            graphed=graphed,
            param_ptrs=param_ptrs,
            param_count=param_count,
            trainable_slots=trainable_slots,
            submodules=tuple(
                m
                for name, m in text_model.named_modules()
                if name and name != "embed_tokens" and not name.startswith("embed_tokens.")
            ),
        )
        if is_global_main_process():
            logger.info(
                "[inkling2] unified %d-call shared-pool CUDA graph active at %s",
                total_calls,
                tuple(inputs_embeds.shape),
            )
        return graphed(inputs_embeds)


_unified_graph_states: weakref.WeakKeyDictionary[nn.Module, _UnifiedModelGraphState] = weakref.WeakKeyDictionary()


def _get_unified_graph_state(text_model: nn.Module) -> _UnifiedModelGraphState:
    state = _unified_graph_states.get(text_model)
    if state is None:
        state = _UnifiedModelGraphState()
        _unified_graph_states[text_model] = state
    return state


_model_graph_states: weakref.WeakKeyDictionary[nn.Module, _ModelGraphState] = weakref.WeakKeyDictionary()
# Training forwards each text model has planned, to hold selective checkpointing off its first.
_training_forwards: weakref.WeakKeyDictionary[nn.Module, int] = weakref.WeakKeyDictionary()
# Allocated bytes each text model's plan reads per (batch, seq_len), on that geometry's first training forward.
_plan_alloc_bytes: weakref.WeakKeyDictionary[nn.Module, dict[tuple[int, int], int]] = weakref.WeakKeyDictionary()


def _plan_time_alloc_bytes(text_model: nn.Module, device: torch.device, batch_size: int, seq_len: int) -> int:
    """What the plan for this geometry counts as allocated: read on its first training forward, then kept, so one
    geometry plans the same way every step. A later read also counts the step's own leftovers, the graphs' static
    buffers among them. On the 55976fef gate, 2048x1 re-planned on step 3 from 59.1 GiB instead of 49.2, dropped the
    graphs it had captured for VRAM and ran eager: 476 ms a step against 380 at c014dd7a."""
    per_geometry = _plan_alloc_bytes.setdefault(text_model, {})
    key = (batch_size, seq_len)
    if key not in per_geometry:
        per_geometry[key] = int(torch.cuda.memory_allocated(device))
    return per_geometry[key]


def _get_model_graph_state(text_model: nn.Module) -> _ModelGraphState:
    state = _model_graph_states.get(text_model)
    if state is None:
        state = _ModelGraphState()
        _model_graph_states[text_model] = state
    return state


@dataclass
class _StepPlan:
    model_id: int
    total_calls: int
    skip_gc_calls: frozenset[int]
    graph_eligible: bool
    static_position_ids: torch.Tensor | None
    graph_state: _ModelGraphState | None
    seq_len: int
    call_idx: int = 0
    # Calls under selective checkpointing; empty on a model's first training forward, which warms the expert kernels.
    sac_calls: frozenset[int] = frozenset()
    # Checkpointed calls that keep their attention (none on that first forward either).
    keep_calls: frozenset[int] = frozenset()
    # Full-attention calls, which kept attention prices apart from the sliding-window ones.
    full_calls: frozenset[int] = frozenset()
    unified_graph_eligible: bool = False
    unified_graph_state: _UnifiedModelGraphState | None = None
    per_layer_fallback_eligible: bool = False
    checkpointing_enabled: bool = True
    deferred_message: tuple[Any, nn.Module, torch.Tensor, torch.Tensor, int] | None = None
    deferred_message_sentinel: torch.Tensor | None = None

    def next_call_idx(self) -> int:
        idx = self.call_idx
        self.call_idx = idx + 1
        return idx


def _active_step_plan() -> _StepPlan | None:
    stack: list[_StepPlan] | None = getattr(_plan_state, "stack", None)
    return stack[-1] if stack else None


def defer_message_input_if_checkpointed(
    compute_fn,
    module: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    loop_layer_idx: int,
) -> torch.Tensor | None:
    """Defer ``Inkling2LoopMessageAttentionResidual`` into the immediately following checkpointed decoder-layer call.

    Returns a 0-byte sentinel tensor when deferred (avoiding keeping 24 x 36 KiB/tok = 0.844 GiB/1k of fp32 message
    tensors live across checkpoint boundaries), else ``None`` so the caller computes messages immediately.
    """
    plan = _active_step_plan()
    if (
        plan is None
        or not plan.checkpointing_enabled
        or not torch.is_grad_enabled()
        or not module.training
        or plan.call_idx in plan.skip_gc_calls
        or _has_hooks(module)
        or _is_fsdp_module(module)
    ):
        return None
    if plan.deferred_message_sentinel is None or plan.deferred_message_sentinel.device != block_states.device:
        plan.deferred_message_sentinel = block_states.new_empty(0)
    plan.deferred_message = (compute_fn, module, block_states, partial_block_states, loop_layer_idx)
    return plan.deferred_message_sentinel


def _build_step_plan(
    text_model: nn.Module,
    *,
    input_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    attention_mask: torch.Tensor | dict | None,
    position_ids: torch.Tensor | None,
    cache,
    use_cache: bool | None,
    kwargs: dict[str, Any],
) -> tuple[_StepPlan | None, torch.Tensor | None]:
    """Compute this forward's adaptive GC / CUDA-graph plan (or ``None`` when Wave 1 P0 does not apply).

    Returns ``(plan, replacement_position_ids)`` where ``replacement_position_ids`` is the cached static canonical
    ``position_ids`` tensor whenever graph capture is eligible so warmup and capture share the same cache attributes.
    """
    if not (adaptive_gc_enabled() and text_model.training and torch.is_grad_enabled()):
        return None, position_ids
    if get_global_world_size() > 1 or _is_fsdp_module(text_model):
        return None, position_ids
    ref = inputs_embeds if inputs_embeds is not None else input_ids
    if ref is None or not ref.is_cuda or ref.ndim < 2:
        return None, position_ids

    device = ref.device
    batch_size, seq_len = int(ref.shape[0]), int(ref.shape[1])
    n_tokens = batch_size * seq_len
    is_full_flags = _build_call_schedule(text_model)
    is_looped_flags = _build_looped_schedule(text_model)
    total_calls = len(is_full_flags)
    if total_calls == 0:
        return None, position_ids

    total_mem_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    alloc_bytes = _plan_time_alloc_bytes(text_model, device, batch_size, seq_len)
    safety_gib = gc_safety_gib()
    skip_gc_calls, sac_calls, keep_calls = _select_gc_plan(
        is_full_flags,
        n_tokens,
        total_mem_bytes,
        alloc_bytes,
        safety_gib=safety_gib,
        sac=sac_enabled(),
        keep_attention=keep_attention_enabled(),
        keep_gib_per_1k_tok_per_call=(kept_attention_gib_per_1k_tok(True), kept_attention_gib_per_1k_tok(False)),
        is_looped_flags=is_looped_flags,
    )
    if _is_first_training_forward(text_model):
        sac_calls, keep_calls = frozenset(), frozenset()

    avail_gib, graph_vram_needed = _graph_vram_gib(total_calls, n_tokens, total_mem_bytes, alloc_bytes, safety_gib)
    u_avail_gib, u_graph_vram_needed = _unified_graph_vram_gib(
        total_calls, n_tokens, total_mem_bytes, alloc_bytes, safety_gib
    )

    # Allow 1-GPU unified or whole-layer graphs only when every call skips GC, VRAM fits the pool,
    # no cache/extra outputs are requested, and position_ids is canonical single-document 0..S-1.
    graph_reason = "ok"
    if not cuda_graphs_enabled():
        graph_reason = "disabled"
    elif len(skip_gc_calls) != total_calls:
        graph_reason = f"partial_gc({len(skip_gc_calls)}/{total_calls})"
    elif n_tokens > graph_max_tokens():
        graph_reason = f"tokens>{graph_max_tokens()}"
    elif cache is not None or use_cache:
        graph_reason = "cache_active"
    elif isinstance(attention_mask, dict):
        graph_reason = "dict_attention_mask"
    elif (
        kwargs.get("output_attentions", False)
        or kwargs.get("output_hidden_states", False)
        or kwargs.get("output_router_logits", False)
    ):
        graph_reason = "extra_outputs"
    elif torch.cuda.is_current_stream_capturing():
        graph_reason = "already_capturing"
    elif not _position_ids_are_canonical(position_ids, seq_len, device):
        graph_reason = "non_canonical_position_ids"

    want_unified = (
        graph_reason == "ok"
        and unified_graph_enabled()
        and _extra_kwargs_graph_refusal(kwargs) is None
        and _attention_mask_is_unpadded(attention_mask, batch_size, seq_len)
    )
    unified_graph_eligible = want_unified and u_avail_gib >= u_graph_vram_needed
    per_layer_eligible = graph_reason == "ok" and avail_gib >= graph_vram_needed
    if graph_reason == "ok" and not unified_graph_eligible and not per_layer_eligible:
        if want_unified:
            graph_reason = f"vram({u_avail_gib:.1f}<{u_graph_vram_needed:.1f}GiB)"
        else:
            graph_reason = f"vram({avail_gib:.1f}<{graph_vram_needed:.1f}GiB)"

    static_pos: torch.Tensor | None = None
    replacement_pos = position_ids
    # When unified whole-model graph is active, suppress per-layer graph capture so private per-layer pools never form.
    graph_eligible = per_layer_eligible and not unified_graph_eligible
    if unified_graph_eligible or graph_eligible:
        static_pos = _get_canonical_position_ids(device, seq_len)
        # Re-use static canonical [1, S] position_ids on warmup steps so BlockMask + crossing_taps caches attach to it.
        replacement_pos = static_pos
    elif cache is None and not use_cache and position_ids is None:
        # Reuse the cached canonical [1, S] position_ids on ungraphed shapes too so crossing_taps and _single_document
        # hit their tensor-attribute cache on steps 2+ instead of running GPU nonzero()/all() syncs every step.
        replacement_pos = _get_canonical_position_ids(device, seq_len)

    log_key = (
        n_tokens,
        len(skip_gc_calls),
        len(sac_calls),
        len(keep_calls),
        total_calls,
        unified_graph_eligible or graph_eligible,
        "unified" if unified_graph_eligible else graph_reason,
    )
    if log_key not in _adaptive_gc_logged_shapes and is_global_main_process():
        _adaptive_gc_logged_shapes.add(log_key)
        logger.info(
            "[inkling2] adaptive GC plan: tokens=%d (%dx%d), skip_gc=%d/%d, sac=%d, keep_attention=%d, "
            "graph_eligible=%s (mode=%s, "
            "alloc=%.1f GiB, total=%.1f GiB, safety=%.1f GiB)",
            n_tokens,
            batch_size,
            seq_len,
            len(skip_gc_calls),
            total_calls,
            len(sac_calls),
            len(keep_calls),
            unified_graph_eligible or graph_eligible,
            "unified" if unified_graph_eligible else graph_reason,
            alloc_bytes / float(1 << 30),
            total_mem_bytes / float(1 << 30),
            safety_gib,
        )

    plan = _StepPlan(
        model_id=id(text_model),
        total_calls=total_calls,
        skip_gc_calls=skip_gc_calls,
        graph_eligible=graph_eligible,
        static_position_ids=static_pos,
        graph_state=_get_model_graph_state(text_model) if graph_eligible else None,
        seq_len=seq_len,
        sac_calls=sac_calls,
        keep_calls=keep_calls,
        full_calls=frozenset(i for i, is_full in enumerate(is_full_flags) if is_full),
        unified_graph_eligible=unified_graph_eligible,
        unified_graph_state=_get_unified_graph_state(text_model) if unified_graph_eligible else None,
        per_layer_fallback_eligible=per_layer_eligible,
        checkpointing_enabled=any(
            getattr(layer, "gradient_checkpointing", False) for layer in getattr(text_model, "layers", ())
        ),
    )
    return plan, replacement_pos


def wrap_text_model_forward(upstream):
    """Wrap ``Inkling2LoopTextModel.forward`` (and ``Inkling2TextModel.forward``) to publish a per-forward step plan."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        plan, effective_position_ids = _build_step_plan(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            kwargs=kwargs,
        )
        if plan is None:
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if (
            plan.unified_graph_eligible
            and plan.unified_graph_state is not None
            and plan.static_position_ids is not None
            and ((input_ids is None) ^ (inputs_embeds is None))
        ):
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
                input_ids = None
            unified_out = plan.unified_graph_state.run_or_capture(
                text_model=self,
                upstream_forward=upstream,
                inputs_embeds=inputs_embeds,
                static_position_ids=plan.static_position_ids,
                total_calls=plan.total_calls,
                seq_len=plan.seq_len,
            )
            if unified_out is not None:
                return MoeModelOutputWithPast(last_hidden_state=unified_out, cache=None)
            # If unified capture permanently declined or failed (not just warming up), fall back to per-layer graphs.
            if plan.unified_graph_state.last_failed and plan.per_layer_fallback_eligible:
                plan.graph_eligible = True
                plan.graph_state = _get_model_graph_state(self)

        effective_attention_mask = attention_mask
        if (
            cache is None
            and not use_cache
            and isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and _cached_mask_all_ones(attention_mask) is True
        ):
            # CPU-verified all-ones mask is identical to None for causal masking and skips 3 GPU all() syncs.
            effective_attention_mask = None

        stack = getattr(_plan_state, "stack", None)
        if stack is None:
            stack = _plan_state.stack = []
        stack.append(plan)
        try:
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=effective_attention_mask,
                position_ids=effective_position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        finally:
            stack.pop()

    return forward


def _extra_kwargs_graph_refusal(kwargs: dict[str, Any]) -> str | None:
    """Return refusal reason if caller passed non-trivial extra kwargs (e.g. tensors or output flags), else ``None``."""
    for key, value in kwargs.items():
        if key in (
            "attention_mask",
            "relative_distance",
            "conv_mask",
            "cache",
            "cache_offset",
            "position_ids",
            "num_items_in_batch",
        ):
            continue
        if isinstance(value, torch.Tensor):
            return f"tensor_kwarg:{key}"
        if key in ("output_attentions", "output_router_logits", "use_cache") and value:
            return f"flag_kwarg:{key}"
    return None


def _run_checkpointed(layer: nn.Module, inner_forward, args: tuple, kwargs: dict[str, Any]):
    """Exact ``GradientCheckpointingLayer`` checkpoint branch when Wave 1 keeps a layer checkpointed."""
    ckpt_kwargs = dict(kwargs)
    if ckpt_kwargs.get("use_cache"):
        ckpt_kwargs["use_cache"] = False
    if not getattr(layer, "_can_checkpoint_with_cache", False):
        if ckpt_kwargs.get("cache") is not None:
            ckpt_kwargs["cache"] = None
        if ckpt_kwargs.get("layer_past") is not None:
            ckpt_kwargs["layer_past"] = None
    return layer._gradient_checkpointing_func(functools.partial(inner_forward, layer, **ckpt_kwargs), *args)


def wrap_decoder_layer_with_wave1(inner_forward):
    """Outermost decoder-layer forward combining ``GradientCheckpointingLayer``, adaptive GC bypass, and 1-GPU graphs.

    Installed directly as ``layer_cls.forward`` (without re-running ``GradientCheckpointingLayer.__init_subclass__`` on
    the base class). If FSDP2 later creates a dynamic ``FSDP<Layer>`` subclass, ``GradientCheckpointingLayer`` wraps
    that subclass outside this wrapper, so ``is_outermost`` becomes False here and FSDP2's own checkpointing runs once
    with zero double-checkpointing.
    """

    @takes_legacy_cache_names
    @functools.wraps(inner_forward)
    def forward(self, *args, **kwargs):
        is_outermost = type(self).forward is forward
        plan = _active_step_plan() if (is_outermost and self.training and torch.is_grad_enabled()) else None
        deferred_msg = None
        if (
            plan is not None
            and plan.deferred_message is not None
            and len(args) >= 3
            and args[2] is plan.deferred_message_sentinel
        ):
            deferred_msg = plan.deferred_message
            plan.deferred_message = None

        call_idx = plan.next_call_idx() if plan is not None else -1

        should_checkpoint = is_outermost and self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if plan is None or _is_fsdp_module(self) or get_global_world_size() > 1:
            if deferred_msg is not None:
                compute_fn, msg_mod, prev_bs, prev_h, loop_layer_idx = deferred_msg
                msgs = compute_fn(msg_mod, prev_bs, prev_h, loop_layer_idx)
                args = (args[0], args[1], msgs, *args[3:])
            if should_checkpoint:
                return _run_checkpointed(self, inner_forward, args, kwargs)
            return inner_forward(self, *args, **kwargs)

        skip_gc = call_idx in plan.skip_gc_calls
        if should_checkpoint and not skip_gc:
            ckpt_fn = inner_forward
            ckpt_args = args
            if deferred_msg is not None:
                compute_fn, msg_mod, prev_bs, prev_h, loop_layer_idx = deferred_msg

                def _inner_with_deferred_msg(layer_self, h, bs, p_bs, p_h, *rest, **kw):
                    msgs = compute_fn(msg_mod, p_bs, p_h, loop_layer_idx)
                    return inner_forward(layer_self, h, bs, msgs, *rest, **kw)

                ckpt_fn = _inner_with_deferred_msg
                ckpt_args = (args[0], args[1], prev_bs, prev_h, *args[3:])

            stateful = _layer_has_stateful_moe_tracking(self)
            selective = call_idx in plan.sac_calls and not stateful
            keep_attention = call_idx in plan.keep_calls and not stateful
            if selective or keep_attention:
                return run_sac_checkpointed(
                    self,
                    ckpt_fn,
                    ckpt_args,
                    kwargs,
                    selective=selective,
                    keep_attention=keep_attention,
                    full_attention=call_idx in plan.full_calls,
                )
            return _run_checkpointed(self, ckpt_fn, ckpt_args, kwargs)

        if deferred_msg is not None:
            compute_fn, msg_mod, prev_bs, prev_h, loop_layer_idx = deferred_msg
            msgs = compute_fn(msg_mod, prev_bs, prev_h, loop_layer_idx)
            args = (args[0], args[1], msgs, *args[3:])

        # Try 1-GPU whole-layer CUDA graph when eligible (all calls skip GC, canonical unpadded single-doc sequence).
        if plan.graph_eligible and plan.graph_state is not None and plan.static_position_ids is not None:
            refusal: str | None = None
            if kwargs.get("attention_mask") is not None:
                refusal = "attention_mask_present"
            elif kwargs.get("conv_mask") is not None:
                refusal = "conv_mask_present"
            elif kwargs.get("cache") is not None:
                refusal = "cache_present"
            elif len(args) not in (2, 3) or not all(isinstance(arg, torch.Tensor) and arg.is_cuda for arg in args):
                refusal = f"unsupported_args(len={len(args)})"
            else:
                refusal = _extra_kwargs_graph_refusal(kwargs)

            if refusal is not None:
                _log_graph_refusal_once(plan.model_id, refusal, f"call_idx={call_idx}, layer={type(self).__name__}")
            else:
                cache_offset = kwargs.get("cache_offset") if "cache_offset" in kwargs else None
                graphed_out = plan.graph_state.run_or_capture(
                    call_idx=call_idx,
                    layer=self,
                    inner_forward=inner_forward,
                    dynamic_tensors=args,
                    static_position_ids=plan.static_position_ids,
                    seq_len=plan.seq_len,
                    cache_offset=cache_offset,
                    model_id=plan.model_id,
                )
                if graphed_out is not None:
                    return graphed_out

        return inner_forward(self, *args, **kwargs)

    return forward
