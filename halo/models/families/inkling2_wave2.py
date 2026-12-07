"""Inkling 2 / Inkling-2-Mini Wave 2 family wrappers: fused Triton convs (P2), fused ``MessageGate`` (P3),
packed frozen attention base + LoRA ``addmm`` + fused ``L2Clip``/sigmoid gate (P4), and fused sigmoid router (P5)."""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.inkling2_conv import fused_dynamic_short_conv, fused_short_conv
from halo.kernels.inkling2_ops import (
    fused_dual_rms_norm_cat,
    fused_l2_clip,
    fused_lora_scaled_addmm,
    fused_message_gate_mix,
    fused_sigmoid_gate_mul,
    fused_sigmoid_topk_renorm,
)
from halo.models.attention.inkling2_relative_flex import relative_logits
from halo.models.upstream.upstream_guard import takes_legacy_cache_names
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_logged_paths: set[str] = set()


def _log_once(key: str, message: str, *args) -> None:
    if key not in _logged_paths and is_global_main_process():
        _logged_paths.add(key)
        logger.info(message, *args)


def fused_conv_enabled() -> bool:
    return env_flag("HALO_INKLING2_FUSED_CONV", True)


def fused_msg_gate_enabled() -> bool:
    return env_flag("HALO_INKLING2_FUSED_MSG_GATE", True)


def fused_attn_enabled() -> bool:
    return env_flag("HALO_INKLING2_FUSED_ATTN", True)


def fused_router_enabled() -> bool:
    return env_flag("HALO_INKLING2_FUSED_ROUTER", True)


def _is_plain_tensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and type(tensor) in (torch.Tensor, nn.Parameter)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def _is_plain_frozen_linear(mod: nn.Module | None) -> bool:
    return (
        type(mod) is nn.Linear
        and mod.bias is None
        and not _has_hooks(mod)
        and _is_plain_tensor(mod.weight)
        and not mod.weight.requires_grad
    )


class _LinearSpec(NamedTuple):
    base_weight: torch.Tensor
    lora_a: torch.Tensor | None
    lora_b: torch.Tensor | None
    scaling: float


def _extract_frozen_or_lora(mod: nn.Module | None) -> _LinearSpec | None:
    """Extract frozen base weight (+ optional single-adapter dropout-free LoRA weights) or return ``None``."""
    if mod is None or _has_hooks(mod):
        return None
    if _is_plain_frozen_linear(mod):
        return _LinearSpec(mod.weight, None, None, 0.0)

    base = getattr(mod, "base_layer", None)
    if not _is_plain_frozen_linear(base):
        return None
    if getattr(mod, "merged", False) or getattr(mod, "disable_adapters", False):
        return None
    active_adapters = getattr(mod, "active_adapters", None)
    if not active_adapters or len(active_adapters) != 1:
        return None
    active = active_adapters[0]
    if getattr(mod, "use_dora", {}).get(active, False):
        return None
    lora_a_dict = getattr(mod, "lora_A", None)
    lora_b_dict = getattr(mod, "lora_B", None)
    scaling_dict = getattr(mod, "scaling", None)
    if lora_a_dict is None or lora_b_dict is None or scaling_dict is None:
        return None
    if active not in lora_a_dict or active not in lora_b_dict or active not in scaling_dict:
        return None
    dropout_dict = getattr(mod, "lora_dropout", None)
    if dropout_dict is not None and active in dropout_dict:
        drop = dropout_dict[active]
        if not isinstance(drop, nn.Identity) and getattr(drop, "p", 0.0) != 0.0:
            return None
    la = lora_a_dict[active]
    lb = lora_b_dict[active]
    if type(la) is not nn.Linear or type(lb) is not nn.Linear:
        return None
    if la.bias is not None or lb.bias is not None or _has_hooks(la) or _has_hooks(lb):
        return None
    if not (_is_plain_tensor(la.weight) and _is_plain_tensor(lb.weight)):
        return None
    return _LinearSpec(base.weight, la.weight, lb.weight, float(scaling_dict[active]))


def _cached_packed_weights(owner: nn.Module, attr: str, weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Concatenate frozen weights along dim 0 and cache on ``owner`` keyed by ``(data_ptr, _version)``."""
    key = tuple((w.data_ptr(), w._version, w.dtype, w.shape) for w in weights)
    cached = getattr(owner, attr, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    packed = torch.cat(weights, dim=0).contiguous()
    setattr(owner, attr, (key, packed))
    return packed


# ---------------------------------------------------------------------------
# P2: Fused ShortConvolution & DynamicShortConvolution
# ---------------------------------------------------------------------------


def try_fused_short_conv(
    module: nn.Module,
    hidden_states: torch.Tensor,
    *,
    taps: tuple,
    cache,
    conv_mask: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor | None:
    """Run ``[B, S, D]``-native Triton ``ShortConvolution`` on CUDA when uncached/unmasked/unpacked, else ``None``."""
    if not (
        fused_conv_enabled()
        and hidden_states.is_cuda
        and cache is None
        and conv_mask is None
        and not taps
        and kwargs.get("seq_idx") is None
        and module.conv1d.bias is None
        and not _has_hooks(module.conv1d)
        and _is_plain_tensor(module.conv1d.weight)
    ):
        return None
    _log_once(
        "fused_short_conv",
        "[inkling2] fused [B,S,D] ShortConvolution active (K=%d, frozen=%s)",
        module.conv_kernel_size,
        not module.conv1d.weight.requires_grad,
    )
    return fused_short_conv(hidden_states, module.conv1d.weight.squeeze(1))


def try_fused_dynamic_short_conv(
    module: nn.Module,
    hidden_states: torch.Tensor,
    dynamic_input: torch.Tensor,
    *,
    taps: tuple,
    cache,
    conv_mask: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor | None:
    """Run ``[B, S, D]``-native Triton ``DynamicShortConvolution`` on CUDA without 5D windows, else ``None``."""
    if not (
        fused_conv_enabled()
        and hidden_states.is_cuda
        and cache is None
        and conv_mask is None
        and not taps
        and kwargs.get("seq_idx") is None
        and not _has_hooks(module.weight_proj)
        and _is_plain_tensor(module.static_weight)
    ):
        return None
    batch_size, seq_len, _ = hidden_states.shape
    dyn_w = module.weight_proj(dynamic_input).view(batch_size, seq_len, module.num_heads, module.conv_kernel_size)
    _log_once(
        "fused_dynamic_short_conv",
        "[inkling2] fused [B,S,D] DynamicShortConvolution active (K=%d, heads=%d, frozen=%s)",
        module.conv_kernel_size,
        module.num_heads,
        not module.static_weight.requires_grad,
    )
    return fused_dynamic_short_conv(hidden_states, dyn_w, module.static_weight)


# ---------------------------------------------------------------------------
# P3: Fused Inkling2LoopMessageGate
# ---------------------------------------------------------------------------


def try_fused_message_gate(
    module: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor | None:
    """Run fused dual-RMSNorm-cat + packed gate GEMM + fused tanh-mix on CUDA, else ``None``."""
    if not (
        fused_msg_gate_enabled()
        and hidden_states.is_cuda
        and not _has_hooks(module.norm)
        and not _has_hooks(module.down_proj)
        and _is_plain_frozen_linear(module.forget_gate_proj)
        and _is_plain_frozen_linear(module.message_gate_proj)
        and module.forget_gate_proj.weight.dtype == module.message_gate_proj.weight.dtype
        and _is_plain_tensor(module.down_proj.weight)
    ):
        return None
    normed_cat = fused_dual_rms_norm_cat(hidden_states, message, float(module.norm.eps), module.down_proj.weight.dtype)
    gate_hidden = module.down_proj(normed_cat)
    packed_w = _cached_packed_weights(
        module, "_wave2_packed_gate_w", (module.forget_gate_proj.weight, module.message_gate_proj.weight)
    )
    raw_gates = F.linear(gate_hidden.to(packed_w.dtype), packed_w)
    _log_once(
        "fused_message_gate",
        "[inkling2] fused MessageGate active (hidden=%d, rank=%d, gate_dtype=%s)",
        hidden_states.shape[-1],
        gate_hidden.shape[-1],
        packed_w.dtype,
    )
    return fused_message_gate_mix(raw_gates, hidden_states, message)


# ---------------------------------------------------------------------------
# P4: Fused L2Clip / ScaledL2Clip / LogScaledL2Clip + Packed Frozen Attention
# ---------------------------------------------------------------------------


def wrap_l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if fused_attn_enabled() and hidden_states.is_cuda and hidden_states.ndim == 4:
            return fused_l2_clip(hidden_states, threshold=float(self.threshold))
        return upstream(self, hidden_states)

    return forward


def wrap_scaled_l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if fused_attn_enabled() and hidden_states.is_cuda and hidden_states.ndim == 4 and _is_plain_tensor(self.scale):
            return fused_l2_clip(hidden_states, scale=self.scale, threshold=float(self.threshold))
        return upstream(self, hidden_states, position_ids)

    return forward


def wrap_log_scaled_l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            fused_attn_enabled()
            and hidden_states.is_cuda
            and hidden_states.ndim == 4
            and _is_plain_tensor(self.scale)
            and not _has_hooks(self.l2_clip)
            and not _has_hooks(self.log_scale)
        ):
            return fused_l2_clip(
                hidden_states,
                scale=self.scale,
                position_ids=position_ids,
                threshold=float(self.l2_clip.threshold),
                log_alpha=float(self.log_scale.log_scaling_alpha),
                log_n_floor=float(self.log_scale.log_scaling_n_floor),
            )
        return upstream(self, hidden_states, position_ids)

    return forward


def _apply_single_spec(x: torch.Tensor, spec: _LinearSpec) -> torch.Tensor:
    base = F.linear(x, spec.base_weight)
    if spec.lora_a is None or spec.lora_b is None:
        return base
    h_a = F.linear(x, spec.lora_a)
    return fused_lora_scaled_addmm(base, h_a, spec.lora_b, spec.scaling)


def _packed_project_group(
    owner: nn.Module,
    cache_attr: str,
    x: torch.Tensor,
    specs: tuple[_LinearSpec, ...],
) -> tuple[torch.Tensor, ...]:
    """Run one packed frozen base GEMM, one packed LoRA-A GEMM, and per-output fused LoRA-B ``addmm``."""
    base_weights = tuple(spec.base_weight for spec in specs)
    packed_base_w = _cached_packed_weights(owner, cache_attr, base_weights)
    packed_base = F.linear(x, packed_base_w)
    sizes = [w.shape[0] for w in base_weights]
    base_slices = list(packed_base.split(sizes, dim=-1))

    lora_indices = [i for i, spec in enumerate(specs) if spec.lora_a is not None and spec.lora_b is not None]
    if not lora_indices:
        return tuple(base_slices)

    # Concatenate trainable lora_A weights live (tiny [K*r, H] tensor) so autograd reaches every lora_A.
    lora_a_weights = [specs[i].lora_a for i in lora_indices]
    packed_a = torch.cat(lora_a_weights, dim=0)
    h_a_all = F.linear(x, packed_a)
    ranks = [w.shape[0] for w in lora_a_weights]
    h_a_slices = h_a_all.split(ranks, dim=-1)

    for idx, h_a in zip(lora_indices, h_a_slices, strict=True):
        spec = specs[idx]
        base_slices[idx] = fused_lora_scaled_addmm(base_slices[idx], h_a, spec.lora_b, spec.scaling)
    return tuple(base_slices)


def _compute_rel_bias_from_projected(
    rpb: nn.Module,
    rel_linear_out: torch.Tensor,
    relative_distance: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    q_len, kv_len = relative_distance.shape[-2:]
    relative_states = rel_linear_out.view(*rel_linear_out.shape[:-1], rpb.num_heads, -1)
    relative_states = rpb.norm(relative_states, position_ids)
    rel_logits = relative_logits(relative_states, rpb.proj)
    if getattr(rpb, "emits_compact_logits", False) and q_len == kv_len:
        return rel_logits
    if relative_distance.stride() == (0, 0):
        positions = torch.arange(q_len, device=relative_distance.device)
        relative_distance = positions[:, None] - positions[None, :]
    gather_index = relative_distance.clamp(0, rpb.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
    position_bias = rel_logits.gather(-1, gather_index)
    return position_bias.masked_fill((relative_distance < 0) | (relative_distance >= rpb.rel_extent), 0.0)


def _try_fused_attention(
    self: nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    conv_mask: torch.Tensor | None,
    cache,
    cache_offset: int,
    kwargs: dict,
    eager_attention_forward,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    if not (fused_attn_enabled() and hidden_states.is_cuda and cache is None):
        return None
    if (
        _has_hooks(self.q_proj)
        or _has_hooks(self.k_proj)
        or _has_hooks(self.v_proj)
        or _has_hooks(self.o_proj)
        or _has_hooks(self.relative_position_bias)
    ):
        return None

    q_spec = _extract_frozen_or_lora(self.q_proj.linear)
    k_spec = _extract_frozen_or_lora(self.k_proj.linear)
    v_spec = _extract_frozen_or_lora(self.v_proj.linear)
    rel_spec = _extract_frozen_or_lora(self.relative_position_bias.linear)
    sink_spec = _extract_frozen_or_lora(self.sink_proj)
    gate_spec = _extract_frozen_or_lora(self.o_proj.gate_proj)
    o_spec = _extract_frozen_or_lora(self.o_proj.linear)
    if None in (q_spec, k_spec, v_spec, rel_spec, sink_spec, gate_spec, o_spec):
        return None

    # All weights packed into one GEMM must share dtype with hidden_states.
    h_dtype = hidden_states.dtype
    shared_kv = key_hidden_states is hidden_states and value_hidden_states is hidden_states
    if shared_kv:
        if any(s.base_weight.dtype != h_dtype for s in (q_spec, k_spec, v_spec, rel_spec, sink_spec, gate_spec)):
            return None
        q_raw, k_raw, v_raw, rel_raw, sink_raw, gate_logits = _packed_project_group(
            self,
            "_wave2_packed_qkvrsg_w",
            hidden_states,
            (q_spec, k_spec, v_spec, rel_spec, sink_spec, gate_spec),
        )
    else:
        if any(s.base_weight.dtype != h_dtype for s in (q_spec, rel_spec, sink_spec, gate_spec)):
            return None
        if (
            k_spec.base_weight.dtype != key_hidden_states.dtype
            or v_spec.base_weight.dtype != value_hidden_states.dtype
        ):
            return None
        q_raw, rel_raw, sink_raw, gate_logits = _packed_project_group(
            self,
            "_wave2_packed_qrsg_w",
            hidden_states,
            (q_spec, rel_spec, sink_spec, gate_spec),
        )
        k_raw = _apply_single_spec(key_hidden_states, k_spec)
        v_raw = _apply_single_spec(value_hidden_states, v_spec)

    if o_spec.base_weight.dtype != h_dtype:
        return None

    position_ids = kwargs["position_ids"]
    input_shape = hidden_states.shape[:-1]

    query_states = self.q_proj.norm(q_raw.view(*q_raw.shape[:-1], -1, self.q_proj.head_dim), position_ids).transpose(
        1, 2
    )
    k_conv = self.k_proj.sconv(
        k_raw, key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    key_states = self.k_proj.norm(k_conv.view(*k_conv.shape[:-1], -1, self.k_proj.head_dim)).transpose(1, 2)
    v_conv = self.v_proj.sconv(
        v_raw, value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    value_states = self.v_proj.norm(v_conv.view(*v_conv.shape[:-1], -1, self.v_proj.head_dim)).transpose(1, 2)

    position_bias = _compute_rel_bias_from_projected(
        self.relative_position_bias, rel_raw, relative_distance, position_ids
    )
    sinks = sink_raw.transpose(1, 2).unsqueeze(-1)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        position_bias=position_bias,
        sinks=sinks,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1)
    gated = fused_sigmoid_gate_mul(attn_output, gate_logits)
    out = _apply_single_spec(gated, o_spec)
    _log_once(
        "fused_attn",
        "[inkling2] fused packed attention active (shared_kv=%s, dtype=%s)",
        shared_kv,
        h_dtype,
    )
    return out, attn_weights


def wrap_sliding_attention_forward(upstream, eager_attention_forward):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_distance: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs,
    ):
        k_in = hidden_states if key_hidden_states is None else key_hidden_states
        v_in = hidden_states if value_hidden_states is None else value_hidden_states
        result = _try_fused_attention(
            self,
            hidden_states,
            k_in,
            v_in,
            attention_mask,
            relative_distance,
            conv_mask,
            cache,
            cache_offset,
            kwargs,
            eager_attention_forward,
        )
        if result is not None:
            return result
        return upstream(
            self,
            hidden_states,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            key_hidden_states=key_hidden_states,
            value_hidden_states=value_hidden_states,
            cache_offset=cache_offset,
            **kwargs,
        )

    return forward


def wrap_full_attention_forward(upstream, eager_attention_forward):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        key_hidden_states: torch.Tensor,
        value_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_distance: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        cache_offset: int = 0,
        **kwargs,
    ):
        result = _try_fused_attention(
            self,
            hidden_states,
            key_hidden_states,
            value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask,
            cache,
            cache_offset,
            kwargs,
            eager_attention_forward,
        )
        if result is not None:
            return result
        return upstream(
            self,
            hidden_states,
            key_hidden_states=key_hidden_states,
            value_hidden_states=value_hidden_states,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            cache_offset=cache_offset,
            **kwargs,
        )

    return forward


# ---------------------------------------------------------------------------
# P5: Fused non-EP Inkling2TopKRouter helper
# ---------------------------------------------------------------------------


def try_fused_router(
    module: nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused sigmoid top-k renorm + sparse backward on CUDA for non-EP ``Inkling2[Loop]TopKRouter``."""
    if not (fused_router_enabled() and hidden_states.is_cuda):
        return None
    flat = hidden_states.float().reshape(-1, module.hidden_dim)
    logits = F.linear(flat, module.weight.float())
    with torch.no_grad():
        scores = module.score_fn(logits)
        indices = torch.topk(scores + module.e_score_correction_bias, module.top_k, dim=-1, sorted=False).indices
    weights = fused_sigmoid_topk_renorm(logits, indices, float(module.routed_scaling_factor))
    _log_once("fused_router", "[inkling2] fused sigmoid top-k router renorm active (top_k=%d)", module.top_k)
    return logits, weights, indices
