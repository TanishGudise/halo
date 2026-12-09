"""Gemma 4 decoder-layer norm-chain, router-gate, dense MLP, QKV+norm, attention, fused LM-head, and RMSNorm patches."""

from __future__ import annotations

import functools
import logging
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.distributed.replicated_ddp import model_uses_replicated_non_expert_ddp
from halo.env import env_flag
from halo.kernels.gemma4_fused_ops import (
    can_fuse_qkv_rms_norm_rope,
    enter_mlp_overlap_stream,
    exit_mlp_overlap_stream,
    fused_gemma4_lm_head_ce,
    fused_gemma4_mlp,
    fused_qkv_linear,
    fused_qkv_rms_norm,
    fused_qkv_rms_norm_rope,
    gemma4_global_attention,
    gemma4_global_backend,
    gemma4_mlp_overlap_v2_enabled,
    gemma4_sliding_attention,
    gemma4_sliding_backend,
    get_mlp_overlap_stream,
    has_fast_sliding_backend,
    join_fused_mlp_fwd_from_side,
    join_fused_mlp_overlap_v2,
    mxfp8_gemma4_mlp_unfused,
    start_fused_mlp_fwd_on_side,
    start_fused_mlp_overlap_v2,
)
from halo.kernels.gemma4_norms import (
    fused_post_attn_add_tri_norm,
    fused_post_ffn_dual_norm_residual,
    gemma4_rms_norm_forward,
)
from halo.kernels.gemma4_router import fused_gemma4_router_gate
from halo.kernels.lowp.mxfp8_blackwell import (
    can_run_native_mxfp8_dense,
    gemma4_mxfp8_dense_enabled,
    mxfp8_linear,
)
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.families.gemma4_dense_graphs import (
    dense_graphs_enabled,
    dense_graphs_max_tokens,
    flatten_kwargs,
    layer_refusal,
    log_eager,
    log_unified_declined,
    log_unit_active,
    log_unit_declined,
    run_segment,
    run_unified_decoder_graph,
    run_unit_segment,
    unflatten_kwargs,
    unified_capture_failed,
    unified_chunk_spans,
    unified_decoder_refusal,
    unified_graph_enabled,
    unified_graph_max_tokens,
    unit_capture_failed,
    unit_fsdp_groups,
    unit_graphs_enabled,
    unit_refusal,
    whole_layer_graphable,
)
from halo.models.families.gemma4_full_step_graph import (
    full_step_graph_active_for_tokens,
    full_step_graph_enabled,
    full_step_graph_max_tokens,
)
from halo.models.families.gemma4_sac import (
    gemma4_adaptive_gc_enabled,
    gemma4_gc_safety_gib,
    gemma4_sac_checkpoint,
    gemma4_sac_enabled,
    plan_gemma4_gc_tiers,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Escape hatches for A/B profiling on GPU.
_FUSED_LAYER_ENABLED = env_flag("HALO_GEMMA4_FUSED_LAYER", True)
_FUSED_RMS_NORM_ENABLED = env_flag("HALO_GEMMA4_FUSED_RMS_NORM", True)
_FUSED_MLP_ENABLED = env_flag("HALO_GEMMA4_FUSED_MLP", True)
_FUSED_QKV_ENABLED = env_flag("HALO_GEMMA4_FUSED_QKV", True)
_FUSED_HEAD_ENABLED = env_flag("HALO_GEMMA4_FUSED_HEAD", True)
# Disabled by default: running MLP backward on a side stream races FSDP2 post-backward on dw_gate/dw_up/dw_down
# and adds 120 stream wait-events/step. Opt-in via HALO_GEMMA4_MLP_OVERLAP=1 only for non-FSDP A/B profiling.
_MLP_OVERLAP_ENABLED = env_flag("HALO_GEMMA4_MLP_OVERLAP", False)
# Opt-in FSDP2-safe forward-only MLP overlap: runs dense MLP forward on a side stream concurrently with
# router -> DeepEP dispatch -> experts -> combine, joins onto current stream before post-FFN dual-norm,
# and executes 100% of MLP backward (and AccumulateGrad / FSDP2 reduce_scatter) on current stream.
_MLP_OVERLAP_FWD_ENABLED = env_flag("HALO_GEMMA4_MLP_OVERLAP_FWD", False)

# Minimum token count per rank for weight-concatenating QKV / Gate+Up GEMM fusion. Below 4096 tokens, activations
# fit in B300 L2 cache (~11.5 MB at 2048x1) while torch.cat copies 8.5 GB/step of weights across 30 layers.
_FUSED_PROJ_MIN_TOKENS = 4096

# Kept for parity tests: this module is the only one that replaces them.
UPSTREAM_DECODER_LAYER_FORWARD = gemma4_modeling.Gemma4TextDecoderLayer.forward
UPSTREAM_ATTENTION_FORWARD = gemma4_modeling.Gemma4TextAttention.forward
UPSTREAM_TEXT_MODEL_FORWARD = getattr(getattr(gemma4_modeling, "Gemma4TextModel", None), "forward", None)
UPSTREAM_CONDITIONAL_GEN_FORWARD = getattr(gemma4_modeling, "Gemma4ForConditionalGeneration", None)
UPSTREAM_CONDITIONAL_GEN_FORWARD = (
    UPSTREAM_CONDITIONAL_GEN_FORWARD.forward if UPSTREAM_CONDITIONAL_GEN_FORWARD is not None else None
)
UPSTREAM_CREATE_CAUSAL_MASK = gemma4_modeling.create_causal_mask
UPSTREAM_CREATE_SLIDING_MASK = gemma4_modeling.create_sliding_window_causal_mask
UPSTREAM_CREATE_MASKS_FOR_GENERATE = getattr(gemma4_modeling, "create_masks_for_generate", None)

# Stamped on a sliding mask built by ``Gemma4TextModel.forward`` when ``create_causal_mask`` returned None
# (unpacked, unpadded, cache-free single-document sequence), proving pure causal sliding-window semantics.
_PURE_CAUSAL_SLIDING_ATTR = "_halo_pure_causal_sliding"
_mask_tag_state = threading.local()

_EXPECTED_TEXT_MODEL_PARAMS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "per_layer_inputs",
    "use_cache",
    "logits_to_keep",
    "kwargs",
)

_EXPECTED_DECODER_PARAMS = (
    "self",
    "hidden_states",
    "per_layer_input",
    "shared_kv_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
    "kwargs",
)
_EXPECTED_ATTENTION_PARAMS = (
    "self",
    "hidden_states",
    "position_embeddings",
    "attention_mask",
    "shared_kv_states",
    "cache",
    "kwargs",
)
_EXPECTED_CONDITIONAL_GEN_PARAMS = (
    "self",
    "input_ids",
    "pixel_values",
    "pixel_values_videos",
    "input_features",
    "attention_mask",
    "input_features_mask",
    "position_ids",
    "image_position_ids",
    "video_position_ids",
    "num_frames_per_video",
    "cache",
    "mm_token_type_ids",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "per_layer_inputs",
    "mm_encoder_outputs",
    "kwargs",
)

_liger_flce_available: bool | None = None


def _has_liger_flce() -> bool:
    global _liger_flce_available
    if _liger_flce_available is None:
        try:
            from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy  # noqa: F401, PLC0415

            _liger_flce_available = True
        except Exception:
            _liger_flce_available = False
    return _liger_flce_available


_GELU_PROBE = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)
_GELU_CACHE_ATTR = "_halo_gemma4_is_gelu_tanh"

_patched = False


def _has_hooks(module: nn.Module) -> bool:
    return bool(getattr(module, "_forward_pre_hooks", None) or getattr(module, "_forward_hooks", None))


def _is_plain_tensor(obj: object) -> bool:
    return type(obj) in (nn.Parameter, torch.Tensor)


def _plain_norm_weight(module: nn.Module) -> torch.Tensor | None:
    """Return ``module.weight`` when it is a plain unsharded tensor without forward hooks, else None."""
    if _has_hooks(module):
        return None
    if not getattr(module, "with_scale", True):
        return None
    weight = getattr(module, "weight", None)
    if not _is_plain_tensor(weight):
        return None
    return weight


def _plain_no_bias_linear(module: object) -> bool:
    """True when ``module`` is a stock ``nn.Linear`` (not PEFT/quantized) with no bias, no hooks, plain weight."""
    if type(module) is not nn.Linear:
        return False
    if module.bias is not None or _has_hooks(module):
        return False
    return _is_plain_tensor(module.weight)


def _is_gelu_tanh_mlp(mlp: nn.Module) -> bool:
    cached = getattr(mlp, _GELU_CACHE_ATTR, None)
    if cached is not None:
        return cached
    act_fn = getattr(mlp, "act_fn", None)
    ok = False
    if callable(act_fn):
        try:
            probe = torch.tensor(_GELU_PROBE, dtype=torch.float32, device="cpu")
            with torch.no_grad():
                out = act_fn(probe)
            expected = F.gelu(probe, approximate="tanh")
            ok = (
                isinstance(out, torch.Tensor)
                and out.shape == expected.shape
                and out.dtype == expected.dtype
                and torch.equal(out, expected)
            )
        except Exception:
            ok = False
    setattr(mlp, _GELU_CACHE_ATTR, ok)
    return ok


def _num_tokens(x: torch.Tensor) -> int:
    return x.numel() // x.shape[-1] if x.ndim >= 1 and x.shape[-1] > 0 else 0


def _can_use_mxfp8_linear(module: object, x: torch.Tensor) -> bool:
    """True when ``module`` is a plain bias-free ``nn.Linear`` eligible for Blackwell MXFP8 ``F.scaled_mm``."""
    if not _plain_no_bias_linear(module):
        return False
    w = module.weight  # type: ignore[union-attr]
    return can_run_native_mxfp8_dense(x, w.shape[1], w.shape[0])


def _can_use_mxfp8_mlp(mlp: nn.Module, x: torch.Tensor) -> bool:
    if not gemma4_mxfp8_dense_enabled() or _has_hooks(mlp):
        return False
    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    down = getattr(mlp, "down_proj", None)
    if not (_can_use_mxfp8_linear(gate, x) and _can_use_mxfp8_linear(up, x) and _can_use_mxfp8_linear(down, x)):
        return False
    if gate.weight.shape != up.weight.shape:
        return False
    return _is_gelu_tanh_mlp(mlp)


def _run_gemma4_mlp(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if _can_use_fused_mlp(mlp, x):
        return fused_gemma4_mlp(mlp, x)
    if _can_use_mxfp8_mlp(mlp, x):
        return mxfp8_gemma4_mlp_unfused(mlp, x)
    return mlp(x)


def _can_use_fused_mlp(mlp: nn.Module, x: torch.Tensor) -> bool:
    if not (_FUSED_MLP_ENABLED and x.is_cuda):
        return False
    if _num_tokens(x) < _FUSED_PROJ_MIN_TOKENS:
        return False
    if _has_hooks(mlp):
        return False
    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    down = getattr(mlp, "down_proj", None)
    if not (_plain_no_bias_linear(gate) and _plain_no_bias_linear(up) and _plain_no_bias_linear(down)):
        return False
    if gate.weight.shape != up.weight.shape:
        return False
    return _is_gelu_tanh_mlp(mlp)


def _can_overlap_mlp_v2(layer: nn.Module, x: torch.Tensor) -> bool:
    """Bidirectional FSDP2-safe Dense-MLP x MoE/DeepEP overlap on non-graphed large batches (``>= 4096`` tok, ``ep > 1``)."""
    if not (gemma4_mlp_overlap_v2_enabled() and x.is_cuda):
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    if (
        getattr(layer, "gradient_checkpointing", False)
        or getattr(layer, "_halo_sac_active", False)
        or active_recompute_scope() is not None
    ):
        return False
    if _num_tokens(x) < _FUSED_PROJ_MIN_TOKENS:
        return False
    if getattr(layer.experts, "ep_size", 1) <= 1:
        return False
    return _can_use_fused_mlp(layer.mlp, x)


def _is_standard_rotary_fn(fn: object) -> bool:
    """True for stock Gemma 4 ``apply_rotary_pos_emb`` or Halo's fused drop-in (never overrides custom patches)."""
    if getattr(fn, "_halo_fused_rotary", False):
        return True
    return (
        getattr(fn, "__module__", "") == "transformers.models.gemma4.modeling_gemma4"
        and getattr(fn, "__name__", "") == "apply_rotary_pos_emb"
    )


def _can_overlap_mlp_fwd_with_ep(layer: nn.Module, h_mlp: torch.Tensor) -> bool:
    """Overlap Gemma 4's parallel dense MLP forward (only) with DeepEP when ``ep_size > 1`` (FSDP2-safe)."""
    if not (_MLP_OVERLAP_FWD_ENABLED and h_mlp.is_cuda):
        return False
    if (
        getattr(layer, "gradient_checkpointing", False)
        or getattr(layer, "_halo_sac_active", False)
        or active_recompute_scope() is not None
    ):
        return False
    if _num_tokens(h_mlp) < _FUSED_PROJ_MIN_TOKENS:
        return False
    return getattr(layer.experts, "ep_size", 1) > 1


def _can_overlap_mlp_with_ep(layer: nn.Module, h_mlp: torch.Tensor) -> bool:
    """Overlap Gemma 4's parallel dense MLP with DeepEP all-to-all dispatch/combine when ``ep_size > 1``."""
    if not (_MLP_OVERLAP_ENABLED and h_mlp.is_cuda):
        return False
    if (
        getattr(layer, "gradient_checkpointing", False)
        or getattr(layer, "_halo_sac_active", False)
        or active_recompute_scope() is not None
    ):
        return False
    if _num_tokens(h_mlp) < _FUSED_PROJ_MIN_TOKENS:
        return False
    if getattr(layer.experts, "ep_size", 1) <= 1:
        return False
    # Avoid racing AccumulateGrad on side stream when grads already exist (grad_accum > 1).
    mlp = layer.mlp
    return mlp.gate_proj.weight.grad is None and mlp.up_proj.weight.grad is None and mlp.down_proj.weight.grad is None


def _can_use_fused_moe_chain(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``layer``'s MoE norm-and-router chain matches the stock Gemma 4 layout for fused execution."""
    if not (_FUSED_LAYER_ENABLED and getattr(layer, "enable_moe_block", False) and hidden_states.is_cuda):
        return False
    router = getattr(layer, "router", None)
    if router is None or _has_hooks(router):
        return False
    # Verify plain tensors on the norm and router scale params (FSDP2 unshards them before layer.forward).
    norm_modules = (
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.pre_feedforward_layernorm_2,
        layer.post_feedforward_layernorm_1,
        layer.post_feedforward_layernorm_2,
        layer.post_feedforward_layernorm,
    )
    if any(_plain_norm_weight(m) is None for m in norm_modules):
        return False
    eps = getattr(layer.post_attention_layernorm, "eps", None)
    if eps is None or any(getattr(m, "eps", None) != eps for m in norm_modules):
        return False
    if getattr(router, "eps", None) != eps:
        return False
    scale = getattr(router, "scale", None)
    per_expert_scale = getattr(router, "per_expert_scale", None)
    return _is_plain_tensor(scale) and _is_plain_tensor(per_expert_scale)


def _can_use_fused_qkv(attn: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``attn`` can run the fused QKV/QK projection + single-pass strided QKV-RMSNorm."""
    if not (_FUSED_QKV_ENABLED and hidden_states.is_cuda):
        return False
    # Under HALO_GEMMA4_MXFP8_DENSE=1, q_proj runs in MXFP8 while k_proj/v_proj stay BF16 to protect loss_band.
    if gemma4_mxfp8_dense_enabled():
        return False
    if _num_tokens(hidden_states) < _FUSED_PROJ_MIN_TOKENS:
        return False
    if getattr(attn, "is_kv_shared_layer", False):
        return False
    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    if not (_plain_no_bias_linear(q_proj) and _plain_no_bias_linear(k_proj)):
        return False
    if v_proj is not None and not _plain_no_bias_linear(v_proj):
        return False
    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    v_norm = getattr(attn, "v_norm", None)
    if q_norm is None or k_norm is None or v_norm is None:
        return False
    if _plain_norm_weight(q_norm) is None or _plain_norm_weight(k_norm) is None:
        return False
    if _has_hooks(v_norm) or getattr(v_norm, "with_scale", True):
        return False
    eps = getattr(q_norm, "eps", None)
    if eps is None or getattr(k_norm, "eps", None) != eps or getattr(v_norm, "eps", None) != eps:
        return False
    head_dim = getattr(attn, "head_dim", 0)
    if head_dim <= 0 or q_proj.weight.shape[0] % head_dim != 0 or k_proj.weight.shape[0] % head_dim != 0:
        return False
    return not (v_proj is not None and v_proj.weight.shape[0] != k_proj.weight.shape[0])


def _segment_a(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    shared_kv_states,
    cache,
    kwargs: dict,
):
    """The dense half of a decoder layer up to the MoE, as the fused forward runs it without the MLP-overlap streams:
    attention, the post-attention norm chain, the dense MLP and the router. Returns what the MoE and segment ``b``
    read: ``(residual, mlp_out, h_moe_flat, top_k_weights, top_k_index)``."""
    residual = hidden_states
    hidden_states = layer.input_layernorm(hidden_states)
    hidden_states, _ = layer.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    router = layer.router
    residual, h_mlp, h_router_flat, h_moe_flat = fused_post_attn_add_tri_norm(
        hidden_states,
        residual,
        layer.post_attention_layernorm.weight,
        layer.pre_feedforward_layernorm.weight,
        router.scale,
        layer.pre_feedforward_layernorm_2.weight,
        float(router.scalar_root_size),
        float(layer.post_attention_layernorm.eps),
    )
    mlp_out = _run_gemma4_mlp(layer.mlp, h_mlp)
    # Call router.proj as a module so any PEFT adapter or FSDP hook on the linear runs normally.
    expert_scores = router.proj(h_router_flat)
    top_k_weights, top_k_index = fused_gemma4_router_gate(
        expert_scores, router.per_expert_scale, int(router.config.top_k_experts)
    )
    return residual, mlp_out, h_moe_flat, top_k_weights, top_k_index


def _graphed_segment_a(layer, hidden_states, cos, sin, attention_mask, position_ids, *kwarg_tensors, spec=()):
    """Segment ``a`` over tensors only, as a graph captures it: ``layer_refusal`` admitted no cache or KV sharing, and
    the keyword arguments come back from ``spec`` (their names and scalars) and ``kwarg_tensors``."""
    kwargs = unflatten_kwargs(spec, kwarg_tensors)
    return _segment_a(layer, hidden_states, (cos, sin), attention_mask, position_ids, {}, None, kwargs)


def _graphed_layer(layer, hidden_states, cos, sin, attention_mask, position_ids, *kwarg_tensors, spec=()):
    """The whole decoder layer over tensors only, when its experts exchange tokens with no host decision."""
    residual, mlp_out, h_moe_flat, top_k_weights, top_k_index = _graphed_segment_a(
        layer, hidden_states, cos, sin, attention_mask, position_ids, *kwarg_tensors, spec=spec
    )
    experts_out = layer.experts(h_moe_flat, top_k_index, top_k_weights)
    return _segment_b(layer, mlp_out, experts_out, residual)


def _fused_moe_chain_refusal(layer: nn.Module, hidden_states: torch.Tensor) -> str | None:
    """Why ``_can_use_fused_moe_chain`` returned ``False`` for ``layer``, for rank-0 decline diagnostics."""
    if not _FUSED_LAYER_ENABLED:
        return "HALO_GEMMA4_FUSED_LAYER=0"
    if not getattr(layer, "enable_moe_block", False):
        return "enable_moe_block=False"
    if not hidden_states.is_cuda:
        return "non-CUDA hidden_states"
    router = getattr(layer, "router", None)
    if router is None:
        return "missing router"
    if _has_hooks(router):
        return "hooks on router"
    norm_names = (
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "pre_feedforward_layernorm_2",
        "post_feedforward_layernorm_1",
        "post_feedforward_layernorm_2",
        "post_feedforward_layernorm",
    )
    for name in norm_names:
        mod = getattr(layer, name)
        if _plain_norm_weight(mod) is None:
            w = getattr(mod, "weight", None)
            return f"{name}.weight is {type(w).__name__} (hooks={_has_hooks(mod)})"
    eps = getattr(layer.post_attention_layernorm, "eps", None)
    if eps is None or any(getattr(getattr(layer, name), "eps", None) != eps for name in norm_names):
        return "mismatched layernorm eps"
    if getattr(router, "eps", None) != eps:
        return "mismatched router eps"
    for attr in ("scale", "per_expert_scale"):
        val = getattr(router, attr, None)
        if not _is_plain_tensor(val):
            return f"router.{attr} is {type(val).__name__}"
    return None


class _UnitRunPlan:
    """Transient plan attached to a multi-layer FSDP2 unit's first layer during one unit-graph forward."""

    __slots__ = (
        "active_unit_sizes",
        "fell_back",
        "kwarg_tensors",
        "layer_types",
        "layers",
        "spec",
        "start_idx",
        "type_tensors",
        "unique_types",
    )

    def __init__(
        self,
        layers: tuple[nn.Module, ...],
        layer_types: tuple[str, ...],
        unique_types: tuple[str, ...],
        type_tensors: tuple[torch.Tensor | None, ...],
        spec: tuple,
        kwarg_tensors: tuple[torch.Tensor, ...],
        *,
        start_idx: int = 0,
        active_unit_sizes: tuple[int, ...] = (),
    ) -> None:
        self.layers = layers
        self.layer_types = layer_types
        self.unique_types = unique_types
        self.type_tensors = type_tensors
        self.spec = spec
        self.kwarg_tensors = kwarg_tensors
        self.start_idx = start_idx
        self.active_unit_sizes = active_unit_sizes
        self.fell_back = False


def _graphed_unit(
    layers,
    hidden_states,
    position_ids,
    *rest,
    layer_types=(),
    unique_types=(),
    spec=(),
    final_norm: nn.Module | None = None,
):
    """Run every decoder layer of one FSDP2 shard unit (or unified DDP chunk, plus optional ``final_norm``) inside a
    single CUDA graph."""
    n_type_tensors = 3 * len(unique_types)
    type_slice = rest[:n_type_tensors]
    kwarg_tensors = rest[n_type_tensors:]
    kwargs = unflatten_kwargs(spec, kwarg_tensors)
    by_type = {
        ltype: (type_slice[3 * idx], type_slice[3 * idx + 1], type_slice[3 * idx + 2])
        for idx, ltype in enumerate(unique_types)
    }
    for layer, ltype in zip(layers, layer_types, strict=True):
        cos, sin, mask = by_type[ltype]
        residual, mlp_out, h_moe_flat, top_k_weights, top_k_index = _segment_a(
            layer, hidden_states, (cos, sin), mask, position_ids, {}, None, kwargs
        )
        experts_out = layer.experts(h_moe_flat, top_k_index, top_k_weights)
        hidden_states = _segment_b(layer, mlp_out, experts_out, residual)
    if final_norm is not None:
        hidden_states = final_norm(hidden_states)
    return hidden_states


def _cast_unit_tensor_preserve_tags(tensor: torch.Tensor | None, dtype: torch.dtype | None) -> torch.Tensor | None:
    """Match FSDP2's ``cast_forward_inputs`` for unit-graph auxiliary tensors while keeping ``_halo*`` tags."""
    if tensor is None or dtype is None or not tensor.is_floating_point() or tensor.dtype == dtype:
        return tensor
    casted = tensor.to(dtype)
    for name, value in tensor.__dict__.items():
        if name.startswith("_halo"):
            setattr(casted, name, value)
    return casted


def _unit_param_dtype(first_layer: nn.Module) -> torch.dtype | None:
    """FSDP2 ``mp_policy.param_dtype`` for a unit's first layer when input casting is active, else ``None``."""
    get_state = getattr(first_layer, "_get_fsdp_state", None)
    if get_state is None:
        return None
    policy = getattr(get_state(), "_mp_policy", None)
    if policy is not None and policy.cast_forward_inputs and policy.param_dtype:
        return policy.param_dtype
    return None


def _segment_b(layer: nn.Module, mlp_out: torch.Tensor, experts_out: torch.Tensor, residual: torch.Tensor):
    """The post-FFN norm chain and residual (with ``layer_scalar`` unless per-layer inputs follow)."""
    has_ple = bool(layer.hidden_size_per_layer_input)
    return fused_post_ffn_dual_norm_residual(
        mlp_out,
        experts_out,
        residual,
        layer.post_feedforward_layernorm_1.weight,
        layer.post_feedforward_layernorm_2.weight,
        layer.post_feedforward_layernorm.weight,
        None if has_ple else layer.layer_scalar,
        float(layer.post_attention_layernorm.eps),
    )


def _decoder_layer_forward(upstream):
    """Fuses Gemma 4's post-attention residual + tri-norm, dense MLP gate+up, router gate, and post-FFN dual-norm."""

    @functools.wraps(upstream)
    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if getattr(self, "_halo_unit_passthrough", False):
            return hidden_states
        unit_plan = getattr(self, "_halo_unit_plan", None)
        if unit_plan is not None:
            # FSDP2's first_pre_forward has now unsharded every layer in this unit from DTensor -> plain Parameter;
            # validate the fused MoE chain here rather than before first_pre_forward.
            bad_idx = next(
                (i for i, ly in enumerate(unit_plan.layers) if not _can_use_fused_moe_chain(ly, hidden_states)),
                None,
            )
            if bad_idx is not None:
                detail = _fused_moe_chain_refusal(unit_plan.layers[bad_idx], hidden_states) or "unavailable"
                log_unit_declined(f"fused MoE chain on unit layer {unit_plan.start_idx + bad_idx}: {detail}")
                unit_plan.fell_back = True
            else:
                unit_inputs = (hidden_states, position_ids, *unit_plan.type_tensors, *unit_plan.kwarg_tensors)
                out, fell_back = run_unit_segment(
                    unit_plan.layers,
                    functools.partial(
                        _graphed_unit,
                        layer_types=unit_plan.layer_types,
                        unique_types=unit_plan.unique_types,
                        spec=unit_plan.spec,
                    ),
                    unit_inputs,
                    key_extra=(unit_plan.layer_types, unit_plan.spec),
                )
                if not fell_back:
                    log_unit_active(
                        unit_plan.active_unit_sizes, max_tokens=dense_graphs_max_tokens(hidden_states.device)
                    )
                    return out
                unit_plan.fell_back = True

        if not _can_use_fused_moe_chain(self, hidden_states):
            if dense_graphs_enabled() and hidden_states.is_cuda:
                log_eager("the upstream layer forward (the fused MoE chain does not apply)")
            return upstream(
                self,
                hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        if not (_MLP_OVERLAP_ENABLED or _MLP_OVERLAP_FWD_ENABLED):
            graphable = layer_refusal(self, hidden_states, cache, kwargs) is None
            has_ple = bool(self.hidden_size_per_layer_input)
            if graphable:
                cos, sin = position_embeddings
                spec, kwarg_tensors = flatten_kwargs(kwargs)
                inputs = (hidden_states, cos, sin, attention_mask, position_ids, *kwarg_tensors)
            if graphable and not has_ple and whole_layer_graphable(self, hidden_states.shape[:-1].numel()):
                return run_segment(
                    self,
                    "layer",
                    functools.partial(_graphed_layer, spec=spec),
                    inputs,
                    graphable=True,
                    with_experts=True,
                    key_extra=spec,
                )
            if graphable:
                residual, mlp_out, h_moe_flat, top_k_weights, top_k_index = run_segment(
                    self,
                    "a",
                    functools.partial(_graphed_segment_a, spec=spec),
                    inputs,
                    graphable=True,
                    key_extra=spec,
                )
                experts_out = self.experts(h_moe_flat, top_k_index, top_k_weights)
            elif _can_overlap_mlp_v2(self, hidden_states):
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
                hidden_states, _ = self.self_attn(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    shared_kv_states=shared_kv_states,
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )
                eps = float(self.post_attention_layernorm.eps)
                router = self.router
                residual, h_mlp, h_router_flat, h_moe_flat = fused_post_attn_add_tri_norm(
                    hidden_states,
                    residual,
                    self.post_attention_layernorm.weight,
                    self.pre_feedforward_layernorm.weight,
                    router.scale,
                    self.pre_feedforward_layernorm_2.weight,
                    float(router.scalar_root_size),
                    eps,
                )
                if not torch.is_grad_enabled() or (h_mlp.requires_grad and h_moe_flat.requires_grad):
                    side = get_mlp_overlap_stream(h_mlp.device)
                    mlp_out_raw, h_moe_gated, bwd_state = start_fused_mlp_overlap_v2(self.mlp, h_mlp, h_moe_flat, side)
                    expert_scores = router.proj(h_router_flat)
                    top_k_weights, top_k_index = fused_gemma4_router_gate(
                        expert_scores, router.per_expert_scale, int(router.config.top_k_experts)
                    )
                    experts_out_raw = self.experts(h_moe_gated, top_k_index, top_k_weights)
                    experts_out, mlp_out = join_fused_mlp_overlap_v2(experts_out_raw, mlp_out_raw, bwd_state, side)
                else:
                    mlp_out = fused_gemma4_mlp(self.mlp, h_mlp)
                    expert_scores = router.proj(h_router_flat)
                    top_k_weights, top_k_index = fused_gemma4_router_gate(
                        expert_scores, router.per_expert_scale, int(router.config.top_k_experts)
                    )
                    experts_out = self.experts(h_moe_flat, top_k_index, top_k_weights)
            else:
                residual, mlp_out, h_moe_flat, top_k_weights, top_k_index = _segment_a(
                    self,
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    position_ids,
                    shared_kv_states,
                    cache,
                    kwargs,
                )
                experts_out = self.experts(h_moe_flat, top_k_index, top_k_weights)
            # Eager: one fused kernel each way, which a replay would launch anyway, after copying its three inputs.
            hidden_states = _segment_b(self, mlp_out, experts_out, residual)
        else:
            if dense_graphs_enabled():
                log_eager("the MLP-overlap streams (HALO_GEMMA4_MLP_OVERLAP / _FWD)")
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                shared_kv_states=shared_kv_states,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

            eps = float(self.post_attention_layernorm.eps)
            router = self.router
            residual, h_mlp, h_router_flat, h_moe_flat = fused_post_attn_add_tri_norm(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                router.scale,
                self.pre_feedforward_layernorm_2.weight,
                float(router.scalar_root_size),
                eps,
            )

            use_fused_mlp = _can_use_fused_mlp(self.mlp, h_mlp)
            if use_fused_mlp and _can_overlap_mlp_fwd_with_ep(self, h_mlp):
                side = get_mlp_overlap_stream(h_mlp.device)
                mlp_out_side, gate_up_side, act_side = start_fused_mlp_fwd_on_side(self.mlp, h_mlp, side)
                # Run router + EP all-to-all dispatch/compute/combine concurrently on current stream.
                expert_scores = router.proj(h_router_flat)
                top_k_weights, top_k_index = fused_gemma4_router_gate(
                    expert_scores, router.per_expert_scale, int(router.config.top_k_experts)
                )
                experts_out = self.experts(h_moe_flat, top_k_index, top_k_weights)
                # Join side onto current stream and attach the current-stream backward node (0% FSDP2 race).
                mlp_out = join_fused_mlp_fwd_from_side(self.mlp, h_mlp, mlp_out_side, gate_up_side, act_side, side)
            elif use_fused_mlp and _can_overlap_mlp_with_ep(self, h_mlp):
                side = get_mlp_overlap_stream(h_mlp.device)
                h_mlp_side = enter_mlp_overlap_stream(h_mlp, side)
                with torch.cuda.stream(side):
                    mlp_out_side = fused_gemma4_mlp(self.mlp, h_mlp_side)
                # Run router + EP all-to-all dispatch/compute/combine concurrently on current stream.
                expert_scores = router.proj(h_router_flat)
                top_k_weights, top_k_index = fused_gemma4_router_gate(
                    expert_scores, router.per_expert_scale, int(router.config.top_k_experts)
                )
                experts_out = self.experts(h_moe_flat, top_k_index, top_k_weights)
                mlp_out = exit_mlp_overlap_stream(mlp_out_side, side)
            else:
                mlp_out = _run_gemma4_mlp(self.mlp, h_mlp)
                # Call router.proj as a module so any PEFT adapter or FSDP hook on the linear runs normally.
                expert_scores = router.proj(h_router_flat)
                top_k_weights, top_k_index = fused_gemma4_router_gate(
                    expert_scores, router.per_expert_scale, int(router.config.top_k_experts)
                )
                experts_out = self.experts(h_moe_flat, top_k_index, top_k_weights)

            has_ple = bool(self.hidden_size_per_layer_input)
            hidden_states = fused_post_ffn_dual_norm_residual(
                mlp_out,
                experts_out,
                residual,
                self.post_feedforward_layernorm_1.weight,
                self.post_feedforward_layernorm_2.weight,
                self.post_feedforward_layernorm.weight,
                None if has_ple else self.layer_scalar,
                eps,
            )
        if has_ple:
            residual = hidden_states
            hidden_states = self.per_layer_input_gate(hidden_states)
            hidden_states = self.act_fn(hidden_states)
            hidden_states = hidden_states * per_layer_input
            hidden_states = self.per_layer_projection(hidden_states)
            hidden_states = self.post_per_layer_input_norm(hidden_states)
            hidden_states = residual + hidden_states
            hidden_states = hidden_states * self.layer_scalar

        return hidden_states

    return forward


def _is_pure_causal_sliding_mask(attention_mask: torch.Tensor | None) -> bool:
    """True when ``attention_mask`` is None or the pure causal sliding mask tagged by ``Gemma4TextModel``."""
    return attention_mask is None or bool(getattr(attention_mask, _PURE_CAUSAL_SLIDING_ATTR, False))


def _can_use_fast_sliding_attn(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache,
    kwargs: dict,
) -> bool:
    """Whether ``attn`` is a Gemma 4 ``D=256`` causal sliding layer eligible for the ``fa4_fa2``/``fa2`` fast path."""
    if gemma4_sliding_backend() == "stock":
        return False
    if not (hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16)):
        return False
    if not (getattr(attn, "is_sliding", False) and getattr(attn, "is_causal", False)):
        return False
    window = getattr(attn, "sliding_window", None)
    if window is None or window <= 0 or getattr(attn, "head_dim", 0) != 256:
        return False
    if cache is not None or not _is_pure_causal_sliding_mask(attention_mask):
        return False
    if attn.training and getattr(attn, "attention_dropout", 0.0) > 0.0:
        return False
    if kwargs.get("output_attentions", False) or kwargs.get("s_aux") is not None:
        return False
    return getattr(getattr(attn, "config", None), "attn_logit_softcapping", None) is None


def _can_use_fast_global_attn(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache,
    kwargs: dict,
) -> bool:
    """Whether ``attn`` is a Gemma 4 wide-head (``D>256``) pure-causal global layer eligible for ``block_mm``."""
    if gemma4_global_backend() == "stock":
        return False
    if not (hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16)):
        return False
    if getattr(attn, "is_sliding", False) or not getattr(attn, "is_causal", False):
        return False
    if getattr(attn, "head_dim", 0) <= 256:
        return False
    if cache is not None or attention_mask is not None:
        return False
    if attn.training and getattr(attn, "attention_dropout", 0.0) > 0.0:
        return False
    if kwargs.get("output_attentions", False) or kwargs.get("s_aux") is not None:
        return False
    return getattr(getattr(attn, "config", None), "attn_logit_softcapping", None) is None


def _can_use_fused_gemma4_head(
    model: nn.Module,
    *,
    skip_logits: bool | None,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    kwargs: dict,
) -> bool:
    """Whether ``Gemma4ForConditionalGeneration.forward`` can run fused LM-head + softcap + CE without logits.

    Matches ``halo/model_loading/liger/cross_entropy.py:_resolve_fused_scoring``: when ``skip_logits`` is omitted
    (which happens under ``Gemma4ForConditionalGeneration`` because ``finalize_liger_after_direct_load`` clears
    ``training_config.use_liger_kernel``), a training forward with labels takes the fused head automatically while
    ``skip_logits=False`` or eval calls stay on upstream's logits path.
    """
    if not (_FUSED_HEAD_ENABLED and _has_liger_flce()):
        return False
    has_labels = labels is not None or shift_labels is not None
    if not has_labels:
        return False
    effective_skip = (model.training and has_labels) if skip_logits is None else bool(skip_logits)
    if not effective_skip:
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        target = labels if shift_labels is None else shift_labels
        if not full_step_graph_enabled() or target is None or target.numel() > full_step_graph_max_tokens():
            return False
    if not isinstance(logits_to_keep, int) or logits_to_keep != 0:
        return False
    if kwargs.get("return_dict") is False or kwargs.get("use_token_scaling", False):
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not nn.Linear or head.bias is not None or _has_hooks(head):
        return False
    return _is_plain_tensor(head.weight) and head.weight.is_cuda


def _is_standard_mask_args(kwargs: dict) -> bool:
    """True when mask creation kwargs have no cache, no custom mask overlays, and no prebuilt 4D mask."""
    if kwargs.get("cache") is not None:
        return False
    if (
        kwargs.get("or_mask_function") is not None
        or kwargs.get("and_mask_function") is not None
        or kwargs.get("block_sequence_ids") is not None
    ):
        return False
    attn_mask = kwargs.get("attention_mask")
    if isinstance(attn_mask, torch.Tensor) and attn_mask.ndim == 4:
        return False
    config = kwargs.get("config")
    if config is not None:
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        impl = getattr(text_cfg, "_attn_implementation", None)
        if impl not in (None, "sdpa", "sdpa_flex_sliding"):
            return False
    return True


def _sliding_layers_match_fast_fa(text_cfg) -> tuple[bool, int]:
    """Return ``(ok, window)`` when every sliding layer on ``text_cfg`` has ``head_dim == 256`` and valid window."""
    per_layer = getattr(text_cfg, "per_layer_config", None)
    layer_types = getattr(text_cfg, "layer_types", None)
    if per_layer is not None and layer_types is not None and len(per_layer) == len(layer_types):
        sliding_cfgs = [lc for lt, lc in zip(layer_types, per_layer, strict=True) if lt == "sliding_attention"]
        if not sliding_cfgs:
            return False, 0
        if any(getattr(lc, "head_dim", 0) != 256 for lc in sliding_cfgs):
            return False, 0
        windows = {getattr(lc, "sliding_window", None) for lc in sliding_cfgs}
        if len(windows) != 1:
            return False, 0
        window = next(iter(windows))
        if window is None or window <= 0:
            return False, 0
        if any(getattr(lc, "attn_logit_softcapping", None) is not None for lc in sliding_cfgs):
            return False, 0
        if any(getattr(lc, "attention_dropout", 0.0) > 0.0 for lc in sliding_cfgs):
            return False, 0
        return True, int(window)
    if text_cfg.__dict__.get("head_dim", 0) != 256:
        return False, 0
    window = text_cfg.__dict__.get("sliding_window", None)
    if window is None or window <= 0:
        return False, 0
    if text_cfg.__dict__.get("attn_logit_softcapping", None) is not None:
        return False, 0
    if text_cfg.__dict__.get("attention_dropout", 0.0) > 0.0:
        return False, 0
    return True, int(window)


def _can_skip_sliding_mask(kwargs: dict) -> bool:
    """True when every sliding layer will run ``gemma4_sliding_attention`` (FA4/FA2) and never read the 4D mask."""
    if gemma4_sliding_backend() == "stock":
        return False
    inputs_embeds = kwargs.get("inputs_embeds")
    if not isinstance(inputs_embeds, torch.Tensor) or not inputs_embeds.is_cuda or inputs_embeds.ndim < 2:
        return False
    if inputs_embeds.dtype not in (torch.bfloat16, torch.float16):
        return False
    config = kwargs.get("config")
    if config is None:
        return False
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    if not (model_type_matches(config, "gemma4") or model_type_matches(text_cfg, "gemma4_text")):
        return False
    ok, window = _sliding_layers_match_fast_fa(text_cfg)
    if not ok:
        return False
    batch, seq = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
    return has_fast_sliding_backend(batch, seq, window, deterministic=flash_attention_deterministic())


def _wrapped_create_causal_mask(upstream):
    @functools.wraps(upstream)
    def create_causal_mask(*args, **kwargs):
        mask = upstream(*args, **kwargs)
        _mask_tag_state.full_is_none = mask is None and _is_standard_mask_args(kwargs)
        return mask

    return create_causal_mask


def _wrapped_create_sliding_mask(upstream):
    @functools.wraps(upstream)
    def create_sliding_window_causal_mask(*args, **kwargs):
        full_is_none = getattr(_mask_tag_state, "full_is_none", False)
        _mask_tag_state.full_is_none = False
        if full_is_none and _is_standard_mask_args(kwargs) and _can_skip_sliding_mask(kwargs):
            return None
        mask = upstream(*args, **kwargs)
        if full_is_none and _is_standard_mask_args(kwargs) and isinstance(mask, torch.Tensor):
            setattr(mask, _PURE_CAUSAL_SLIDING_ATTR, True)
        return mask

    return create_sliding_window_causal_mask


def _wrapped_create_masks_for_generate(upstream):
    """Wrap ``Gemma4Model.forward``'s mask builder so multimodal-wrapper text runs skip or tag pure-causal sliding masks."""

    @functools.wraps(upstream)
    def create_masks_for_generate(*args, **kwargs):
        if _is_standard_mask_args(kwargs) and _can_skip_sliding_mask(kwargs):
            config = kwargs.get("config")
            text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
            layer_types = getattr(text_cfg, "layer_types", None)
            if layer_types and set(layer_types) <= {"full_attention", "sliding_attention"}:
                full_mask = UPSTREAM_CREATE_CAUSAL_MASK(*args, **kwargs)
                if full_mask is None:
                    return {"full_attention": None, "sliding_attention": None}
        masks = upstream(*args, **kwargs)
        if (
            isinstance(masks, dict)
            and _is_standard_mask_args(kwargs)
            and "full_attention" in masks
            and masks["full_attention"] is None
            and isinstance(masks.get("sliding_attention"), torch.Tensor)
        ):
            setattr(masks["sliding_attention"], _PURE_CAUSAL_SLIDING_ATTR, True)
        return masks

    return create_masks_for_generate


def _attention_forward(upstream):
    """Fuses Q/K/V projection + strided Q/K/V RMSNorm and dispatches pure-causal D=256 sliding layers to FA4/FA2."""

    @functools.wraps(upstream)
    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None,
        shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]],
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        use_fused_qkv = _can_use_fused_qkv(self, hidden_states)
        use_fast_sliding = _can_use_fast_sliding_attn(self, hidden_states, attention_mask, cache, kwargs)
        use_fast_global = _can_use_fast_global_attn(self, hidden_states, attention_mask, cache, kwargs)
        mxfp8_dense = gemma4_mxfp8_dense_enabled()
        use_mxfp8_q = mxfp8_dense and _can_use_mxfp8_linear(getattr(self, "q_proj", None), hidden_states)
        use_mxfp8_o = mxfp8_dense and _can_use_mxfp8_linear(getattr(self, "o_proj", None), hidden_states)
        if not (use_fused_qkv or use_fast_sliding or use_fast_global or use_mxfp8_q or use_mxfp8_o):
            return upstream(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                shared_kv_states=shared_kv_states,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        if use_fused_qkv:
            head_dim = self.head_dim
            h_q = self.q_proj.weight.shape[0] // head_dim
            h_kv = self.k_proj.weight.shape[0] // head_dim
            k_eq_v = self.v_proj is None
            qkv = fused_qkv_linear(
                hidden_states,
                self.q_proj.weight,
                self.k_proj.weight,
                None if k_eq_v else self.v_proj.weight,
            )
            if can_fuse_qkv_rms_norm_rope(qkv, cos, sin, head_dim) and _is_standard_rotary_fn(
                gemma4_modeling.apply_rotary_pos_emb
            ):
                query_states, key_states, value_states = fused_qkv_rms_norm_rope(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos,
                    sin,
                    h_q,
                    h_kv,
                    head_dim,
                    float(self.q_norm.eps),
                    k_eq_v=k_eq_v,
                )
            else:
                query_states, key_states, value_states = fused_qkv_rms_norm(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    h_q,
                    h_kv,
                    head_dim,
                    float(self.q_norm.eps),
                    k_eq_v=k_eq_v,
                )
                # Resolve RoPE through gemma4_modeling dynamically so Swarm 2's fused rotary hook runs seamlessly.
                query_states = gemma4_modeling.apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
                key_states = gemma4_modeling.apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
        else:
            q_proj_out = mxfp8_linear(hidden_states, self.q_proj.weight) if use_mxfp8_q else self.q_proj(hidden_states)
            query_states = q_proj_out.view(hidden_shape)
            query_states = self.q_norm(query_states)
            query_states = gemma4_modeling.apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
            if self.is_kv_shared_layer:
                key_bhs, value_bhs = shared_kv_states[self.layer_type]
                key_states = key_bhs.transpose(1, 2)
                value_states = value_bhs.transpose(1, 2)
            else:
                key_states = self.k_proj(hidden_states).view(hidden_shape)
                value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states
                key_states = self.k_norm(key_states)
                key_states = gemma4_modeling.apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
                value_states = self.v_norm(value_states)

        if use_fast_sliding and query_states.shape[1] == key_states.shape[1]:
            attn_output = gemma4_sliding_attention(
                query_states,
                key_states,
                value_states,
                window=self.sliding_window,
                scale=self.scaling,
                deterministic=flash_attention_deterministic(),
            )
            if attn_output is not None:
                if self.store_full_length_kv:
                    shared_kv_states[self.layer_type] = key_states.transpose(1, 2), value_states.transpose(1, 2)
                attn_output = attn_output.reshape(*input_shape, -1)
                if not attn_output.is_contiguous():
                    attn_output = attn_output.contiguous()
                attn_output = (
                    mxfp8_linear(attn_output, self.o_proj.weight) if use_mxfp8_o else self.o_proj(attn_output)
                )
                return attn_output, None

        if use_fast_global and query_states.shape[1] == key_states.shape[1]:
            attn_output = gemma4_global_attention(
                query_states,
                key_states,
                value_states,
                scale=self.scaling,
            )
            if attn_output is not None:
                if self.store_full_length_kv:
                    shared_kv_states[self.layer_type] = key_states.transpose(1, 2), value_states.transpose(1, 2)
                attn_output = attn_output.reshape(*input_shape, -1)
                if not attn_output.is_contiguous():
                    attn_output = attn_output.contiguous()
                attn_output = (
                    mxfp8_linear(attn_output, self.o_proj.weight) if use_mxfp8_o else self.o_proj(attn_output)
                )
                return attn_output, None

        # Fallback / global D=512 path: [B, H, S, D] layout into ALL_ATTENTION_FUNCTIONS (sdpa_flex_sliding / sdpa).
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if cache is not None and not self.is_kv_shared_layer:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = key_states, value_states

        attention_interface = gemma4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, gemma4_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = mxfp8_linear(attn_output, self.o_proj.weight) if use_mxfp8_o else self.o_proj(attn_output)
        return attn_output, attn_weights

    return forward


def _conditional_gen_forward(upstream):
    """Fuses ``Gemma4ForConditionalGeneration``'s LM head + softcap + CE when ``skip_logits=True``."""

    @functools.wraps(upstream)
    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        input_features: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_features_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        video_position_ids: torch.LongTensor | None = None,
        num_frames_per_video: torch.LongTensor | None = None,
        cache=None,
        mm_token_type_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        per_layer_inputs: torch.Tensor | None = None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        skip_logits = kwargs.get("skip_logits")
        shift_labels = kwargs.get("shift_labels")
        if not _can_use_fused_gemma4_head(
            self,
            skip_logits=skip_logits,
            labels=labels,
            shift_labels=shift_labels,
            logits_to_keep=logits_to_keep,
            kwargs=kwargs,
        ):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                per_layer_inputs=per_layer_inputs,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        model_kwargs = dict(kwargs)
        model_kwargs.pop("skip_logits", None)
        model_kwargs.pop("shift_labels", None)
        model_kwargs.pop("use_token_scaling", None)
        # Default True so DistributedSFTTrainer._record_loss_metrics logs mean_token_accuracy without logits.
        return_token_accuracy = bool(model_kwargs.pop("return_token_accuracy", True))
        num_items_in_batch = model_kwargs.pop("num_items_in_batch", None)
        ignore_index = int(model_kwargs.pop("ignore_index", -100))

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            cache=cache,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            labels=labels,
            use_cache=use_cache,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            num_frames_per_video=num_frames_per_video,
            mm_encoder_outputs=mm_encoder_outputs,
            logits_to_keep=logits_to_keep,
            return_dict=True,
            **model_kwargs,
        )

        hidden_states = outputs.last_hidden_state
        text_cfg = self.config.get_text_config()
        softcap = getattr(text_cfg, "final_logit_softcapping", None)
        loss, token_accuracy = fused_gemma4_lm_head_ce(
            hidden_states,
            self.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            softcap=softcap,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
        )
        out = gemma4_modeling.Gemma4CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            shared_kv_states=outputs.shared_kv_states,
            router_logits=outputs.router_logits,
        )
        if return_token_accuracy:
            out["token_accuracy"] = token_accuracy
        return out

    forward._halo_gemma4_fused_head = True
    return forward


def _text_model_unified_decline_reason(
    model: nn.Module,
    *,
    input_ids,
    inputs_embeds,
    cache,
    per_layer_inputs,
    use_cache: bool | None,
    kwargs: dict,
) -> str | None:
    """Explicit decline reason for every early-return gate of M2 unified shared-pool decoder graphs."""
    if not unified_graph_enabled():
        return "HALO_GEMMA4_UNIFIED_GRAPH=0"
    if unified_capture_failed():
        return "earlier unified capture failed"
    if _MLP_OVERLAP_ENABLED or _MLP_OVERLAP_FWD_ENABLED:
        return "MLP overlap enabled"
    if cache is not None or kwargs.get("past_key_values") is not None:
        return "KV cache passed"
    effective_use_cache = getattr(model.config, "use_cache", False) if use_cache is None else use_cache
    if effective_use_cache:
        return "use_cache=True"
    if getattr(model, "hidden_size_per_layer_input", 0) or per_layer_inputs is not None:
        return "per_layer_inputs enabled"
    if kwargs.get("output_hidden_states", getattr(model.config, "output_hidden_states", False)):
        return "output_hidden_states=True"
    if kwargs.get("output_attentions", getattr(model.config, "output_attentions", False)):
        return "output_attentions=True"
    if kwargs.get("output_router_logits", getattr(model.config, "output_router_logits", False)):
        return "output_router_logits=True"
    if kwargs.get("return_shared_kv_states"):
        return "return_shared_kv_states=True"
    if (input_ids is None) != (inputs_embeds is not None):
        return "invalid input_ids/inputs_embeds combination"
    return None


def _text_model_unit_decline_reason(
    model: nn.Module,
    *,
    input_ids,
    inputs_embeds,
    cache,
    per_layer_inputs,
    use_cache: bool | None,
    kwargs: dict,
) -> str | None:
    """Explicit decline reason for every early-return gate in ``_text_model_forward`` (never silent)."""
    if not unit_graphs_enabled():
        return "HALO_GEMMA4_UNIT_GRAPHS=0"
    if unit_capture_failed():
        return "earlier unit capture failed"
    if _MLP_OVERLAP_ENABLED or _MLP_OVERLAP_FWD_ENABLED:
        return "MLP overlap enabled"
    if cache is not None or kwargs.get("past_key_values") is not None:
        return "KV cache passed"
    effective_use_cache = getattr(model.config, "use_cache", False) if use_cache is None else use_cache
    if effective_use_cache:
        return "use_cache=True"
    if getattr(model, "hidden_size_per_layer_input", 0) or per_layer_inputs is not None:
        return "per_layer_inputs enabled"
    if kwargs.get("output_hidden_states", getattr(model.config, "output_hidden_states", False)):
        return "output_hidden_states=True"
    if kwargs.get("output_attentions", getattr(model.config, "output_attentions", False)):
        return "output_attentions=True"
    if kwargs.get("output_router_logits", getattr(model.config, "output_router_logits", False)):
        return "output_router_logits=True"
    if kwargs.get("return_shared_kv_states"):
        return "return_shared_kv_states=True"
    if (input_ids is None) != (inputs_embeds is not None):
        return "invalid input_ids/inputs_embeds combination"
    return None


def _text_model_forward(upstream):
    """Dispatches multi-layer FSDP2 decoder units (e.g. 3 x 10 layers at ``LPU=10``) as unit-level CUDA graphs
    when ``HALO_GEMMA4_DENSE_GRAPHS=1`` + ``HALO_GEMMA4_UNIT_GRAPHS=1`` + ``HALO_EP2_SYNC_FREE=1`` on ``<= 4096``-token
    training batches, keeping FSDP2 unit hooks outside the graphs and falling back seamlessly to per-layer graphs."""

    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        def _call_upstream():
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                per_layer_inputs=per_layer_inputs,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        if not (self.training and torch.is_grad_enabled() and dense_graphs_enabled()):
            return _call_upstream()

        # M2: Under Replicated Non-Expert DDP (zero FSDP2 forward prefetch), collapse all 30 decoder layers + final
        # norm into a single shared-pool make_graphed_callables tuple (default 3 x 10 chunks, 1 shared pool, up to
        # 8,192 tokens on B300 so backward DDP all_reduce + streaming expert grad_norm overlap between chunks).
        if model_uses_replicated_non_expert_ddp(self):
            unified_decline = _text_model_unified_decline_reason(
                self,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                cache=cache,
                per_layer_inputs=per_layer_inputs,
                use_cache=use_cache,
                kwargs=kwargs,
            )
            ref_tensor = input_ids if input_ids is not None else inputs_embeds
            n_tokens = (
                ref_tensor.shape[0] * ref_tensor.shape[1] if ref_tensor is not None and ref_tensor.ndim >= 2 else 0
            )
            if unified_decline is None and (ref_tensor is None or not ref_tensor.is_cuda):
                unified_decline = "non-CUDA input"
            if unified_decline is None and n_tokens <= 0:
                unified_decline = "empty token batch"
            if unified_decline is None:
                max_unified = unified_graph_max_tokens(ref_tensor.device)
                if n_tokens > max_unified:
                    unified_decline = f"tokens={n_tokens} > max_tokens={max_unified}"
            if unified_decline is None and full_step_graph_active_for_tokens(n_tokens):
                unified_decline = "full-step graph active"

            if unified_decline is not None:
                log_unified_declined(unified_decline)
                return _call_upstream()

            layers = list(self.layers[: self.config.num_hidden_layers])
            first_kv_shared = getattr(self, "first_kv_shared_layer_idx", len(layers))
            if first_kv_shared < len(layers):
                log_unified_declined(f"KV sharing active at layer {first_kv_shared}")
                return _call_upstream()

            if input_ids is not None:
                inputs_embeds = self.embed_tokens(input_ids)
            if position_ids is None:
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
            if not isinstance(causal_mask_mapping := attention_mask, dict):
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": None,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": gemma4_modeling.create_causal_mask(**mask_kwargs),
                    "sliding_attention": gemma4_modeling.create_sliding_window_causal_mask(**mask_kwargs),
                }
            hidden_states = inputs_embeds
            position_embeddings = {
                layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
                for layer_type in self.unique_layer_types
            }
            shared_kv_states = kwargs.pop("shared_kv_states", None)
            if not isinstance(shared_kv_states, gemma4_modeling.KVSharingDict):
                shared_kv_states = gemma4_modeling.KVSharingDict(shared_kv_states)

            flattened = flatten_kwargs(kwargs)
            refusal = (
                f"ungraphable kwargs ({sorted(kwargs)})"
                if flattened is None
                else unified_decoder_refusal(layers, hidden_states, None, kwargs, final_norm=self.norm)
            )
            if refusal is None:
                bad_idx = next(
                    (i for i, ly in enumerate(layers) if not _can_use_fused_moe_chain(ly, hidden_states)),
                    None,
                )
                if bad_idx is not None:
                    detail = _fused_moe_chain_refusal(layers[bad_idx], hidden_states) or "unavailable"
                    refusal = f"fused MoE chain on layer {bad_idx}: {detail}"

            layer_types = tuple(self.config.layer_types[: len(layers)])
            if refusal is None:
                spec, kwarg_tensors = flattened
                unique_types = tuple(dict.fromkeys(layer_types))
                type_tensors: list[torch.Tensor | None] = []
                for ltype in unique_types:
                    cos, sin = position_embeddings[ltype]
                    type_tensors.extend((cos, sin, causal_mask_mapping[ltype]))
                spans = unified_chunk_spans(len(layers))
                last_chunk = len(spans) - 1
                chunk_fns = tuple(
                    functools.partial(
                        _graphed_unit,
                        layer_types=layer_types[s:e],
                        unique_types=unique_types,
                        spec=spec,
                        final_norm=self.norm if idx == last_chunk else None,
                    )
                    for idx, (s, e) in enumerate(spans)
                )
                aux_inputs = (position_ids, *type_tensors, *kwarg_tensors)
                out, fell_back = run_unified_decoder_graph(
                    self,
                    layers,
                    chunk_fns,
                    spans,
                    hidden_states,
                    aux_inputs,
                    final_norm=self.norm,
                    key_extra=(layer_types, unique_types, spec),
                )
                if not fell_back:
                    return gemma4_modeling.Gemma4TextModelOutputWithPast(
                        last_hidden_state=out,
                        cache=None,
                        shared_kv_states=None,
                    )
            else:
                log_unified_declined(refusal)

            # Seamless fallback reusing already-computed embeddings/masks/RoPE.
            for idx, layer in enumerate(layers):
                ltype = layer_types[idx]
                hidden_states = layer(
                    hidden_states,
                    None,
                    shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings[ltype],
                    attention_mask=causal_mask_mapping[ltype],
                    position_ids=position_ids,
                    cache=None,
                    **kwargs,
                )
            hidden_states = self.norm(hidden_states)
            return gemma4_modeling.Gemma4TextModelOutputWithPast(
                last_hidden_state=hidden_states,
                cache=None,
                shared_kv_states=None,
            )

        decline = _text_model_unit_decline_reason(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            per_layer_inputs=per_layer_inputs,
            use_cache=use_cache,
            kwargs=kwargs,
        )
        if decline is not None:
            log_unit_declined(decline)
            return _call_upstream()

        ref_tensor = input_ids if input_ids is not None else inputs_embeds
        n_tokens = ref_tensor.shape[0] * ref_tensor.shape[1] if ref_tensor.ndim >= 2 else 0
        layers = list(self.layers[: self.config.num_hidden_layers])
        groups = unit_fsdp_groups(layers)
        multi_sizes = tuple(end - start for start, end in groups if end - start >= 2)
        if not ref_tensor.is_cuda:
            log_unit_declined("non-CUDA input")
            return _call_upstream()
        if n_tokens <= 0:
            log_unit_declined("empty token batch")
            return _call_upstream()
        max_tok = dense_graphs_max_tokens(ref_tensor.device)
        if n_tokens > max_tok:
            log_unit_declined(f"tokens={n_tokens} > max_tokens={max_tok}")
            return _call_upstream()
        if full_step_graph_active_for_tokens(n_tokens):
            log_unit_declined("full-step graph active")
            return _call_upstream()
        if not multi_sizes:
            max_unit = max((end - start for start, end in groups), default=0)
            log_unit_declined(f"no multi-layer FSDP2 units (groups={len(groups)}, max_unit={max_unit})")
            return _call_upstream()

        if input_ids is not None:
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": gemma4_modeling.create_causal_mask(**mask_kwargs),
                "sliding_attention": gemma4_modeling.create_sliding_window_causal_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
            for layer_type in self.unique_layer_types
        }
        shared_kv_states = kwargs.pop("shared_kv_states", None)
        if not isinstance(shared_kv_states, gemma4_modeling.KVSharingDict):
            shared_kv_states = gemma4_modeling.KVSharingDict(shared_kv_states)

        flattened = flatten_kwargs(kwargs)
        layer_types = self.config.layer_types
        first_kv_shared = getattr(self, "first_kv_shared_layer_idx", len(layers))

        def _run_eager_layer(idx: int, h: torch.Tensor) -> torch.Tensor:
            ltype = layer_types[idx]
            return layers[idx](
                h,
                None,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings[ltype],
                attention_mask=causal_mask_mapping[ltype],
                position_ids=position_ids,
                cache=None,
                **kwargs,
            )

        for start, end in groups:
            unit_layers = tuple(layers[start:end])
            unit_decline: str | None = None
            if end - start < 2:
                unit_decline = "single-layer tail unit"
            elif flattened is None:
                unit_decline = f"ungraphable kwargs ({sorted(kwargs)})"
            elif start < first_kv_shared < end:
                unit_decline = f"unit [{start}:{end}) spans first_kv_shared={first_kv_shared}"
            else:
                # Note: do NOT call _can_use_fused_moe_chain here; FSDP2 params are still sharded DTensors until
                # first_pre_forward unshards the unit inside _run_eager_layer(start, ...).
                unit_decline = unit_refusal(unit_layers, hidden_states, None, kwargs)

            if unit_decline is not None:
                if end - start >= 2:
                    log_unit_declined(unit_decline)
                for i in range(start, end):
                    if i == first_kv_shared:
                        hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping = (
                            self._maybe_slice_kv_shared_inputs(
                                hidden_states,
                                per_layer_inputs,
                                position_embeddings,
                                causal_mask_mapping,
                                logits_to_keep,
                                cache=None,
                                **kwargs,
                            )
                        )
                    hidden_states = _run_eager_layer(i, hidden_states)
                continue

            if start == first_kv_shared:
                hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping = (
                    self._maybe_slice_kv_shared_inputs(
                        hidden_states,
                        per_layer_inputs,
                        position_embeddings,
                        causal_mask_mapping,
                        logits_to_keep,
                        cache=None,
                        **kwargs,
                    )
                )

            spec, kwarg_tensors = flattened
            unit_layer_types = tuple(layer_types[start:end])
            unique_types = tuple(dict.fromkeys(unit_layer_types))
            cast_dtype = _unit_param_dtype(unit_layers[0])
            type_tensors: list[torch.Tensor | None] = []
            for ltype in unique_types:
                cos, sin = position_embeddings[ltype]
                mask = causal_mask_mapping[ltype]
                type_tensors.extend(
                    (
                        _cast_unit_tensor_preserve_tags(cos, cast_dtype),
                        _cast_unit_tensor_preserve_tags(sin, cast_dtype),
                        _cast_unit_tensor_preserve_tags(mask, cast_dtype),
                    )
                )
            cast_kwarg_tensors = tuple(_cast_unit_tensor_preserve_tags(t, cast_dtype) for t in kwarg_tensors)
            plan = _UnitRunPlan(
                layers=unit_layers,
                layer_types=unit_layer_types,
                unique_types=unique_types,
                type_tensors=tuple(type_tensors),
                spec=spec,
                kwarg_tensors=cast_kwarg_tensors,
                start_idx=start,
                active_unit_sizes=multi_sizes,
            )
            first_layer, last_layer = unit_layers[0], unit_layers[-1]
            object.__setattr__(first_layer, "_halo_unit_plan", plan)
            try:
                hidden_states = _run_eager_layer(start, hidden_states)
            finally:
                object.__setattr__(first_layer, "_halo_unit_plan", None)

            if not plan.fell_back:
                # Invoke unit[-1] in pass-through mode so FSDP2's last_post_forward hook attaches pre_backward.
                object.__setattr__(last_layer, "_halo_unit_passthrough", True)
                try:
                    hidden_states = _run_eager_layer(end - 1, hidden_states)
                finally:
                    object.__setattr__(last_layer, "_halo_unit_passthrough", False)
            else:
                for i in range(start + 1, end):
                    hidden_states = _run_eager_layer(i, hidden_states)

        hidden_states = self.norm(hidden_states)
        return gemma4_modeling.Gemma4TextModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=None,
            shared_kv_states=None,
        )

    return forward


def apply_gemma4_patches() -> None:
    """Install Gemma 4's fused decoder-layer, attention, LM-head, and pure-causal mask patches. Idempotent."""
    global _patched
    if _patched:
        return
    verify_upstream_parameters(
        gemma4_modeling.Gemma4TextDecoderLayer.forward,
        _EXPECTED_DECODER_PARAMS,
        "Gemma4TextDecoderLayer.forward",
    )
    verify_upstream_parameters(
        gemma4_modeling.Gemma4TextAttention.forward,
        _EXPECTED_ATTENTION_PARAMS,
        "Gemma4TextAttention.forward",
    )
    patch_layer_forward(gemma4_modeling.Gemma4TextDecoderLayer, _decoder_layer_forward(UPSTREAM_DECODER_LAYER_FORWARD))
    patch_layer_forward(gemma4_modeling.Gemma4TextAttention, _attention_forward(UPSTREAM_ATTENTION_FORWARD))
    if UPSTREAM_TEXT_MODEL_FORWARD is not None:
        verify_upstream_parameters(
            gemma4_modeling.Gemma4TextModel.forward,
            _EXPECTED_TEXT_MODEL_PARAMS,
            "Gemma4TextModel.forward",
        )
        patch_layer_forward(gemma4_modeling.Gemma4TextModel, _text_model_forward(UPSTREAM_TEXT_MODEL_FORWARD))
    if UPSTREAM_CONDITIONAL_GEN_FORWARD is not None:
        verify_upstream_parameters(
            gemma4_modeling.Gemma4ForConditionalGeneration.forward,
            _EXPECTED_CONDITIONAL_GEN_PARAMS,
            "Gemma4ForConditionalGeneration.forward",
        )
        patch_layer_forward(
            gemma4_modeling.Gemma4ForConditionalGeneration,
            _conditional_gen_forward(UPSTREAM_CONDITIONAL_GEN_FORWARD),
        )
    gemma4_modeling.create_causal_mask = _wrapped_create_causal_mask(UPSTREAM_CREATE_CAUSAL_MASK)
    gemma4_modeling.create_sliding_window_causal_mask = _wrapped_create_sliding_mask(UPSTREAM_CREATE_SLIDING_MASK)
    if UPSTREAM_CREATE_MASKS_FOR_GENERATE is not None:
        gemma4_modeling.create_masks_for_generate = _wrapped_create_masks_for_generate(
            UPSTREAM_CREATE_MASKS_FOR_GENERATE
        )
    _patched = True
    if is_global_main_process():
        logger.info(
            "Gemma 4: installed fused decoder-layer (norm-chain/router/MLP), attention "
            f"(QKV+norm, sliding={gemma4_sliding_backend()}, global={gemma4_global_backend()}), "
            f"and fused LM-head CE (enabled={_FUSED_HEAD_ENABLED}) forwards"
        )


def gemma4_adaptive_gc_bypass_indices(
    num_layers: int,
    n_tokens: int,
    total_mem_gib: float,
    *,
    safety_gib: float | None = None,
) -> frozenset[int]:
    """Deterministic, rank-uniform decoder-layer indices eligible to skip gradient checkpointing."""
    unckpt, _, _ = plan_gemma4_gc_tiers(num_layers, n_tokens, total_mem_gib, safety_gib=safety_gib, sac_enabled=False)
    return unckpt


def _extract_token_count(args: tuple, kwargs: dict) -> tuple[int, torch.device | None]:
    """Extract rank-uniform ``batch * seq`` and device from ``Gemma4TextModel.forward`` inputs."""
    inp = kwargs.get("input_ids")
    if inp is None and args:
        inp = args[0]
    if isinstance(inp, torch.Tensor) and inp.ndim >= 2:
        return int(inp.shape[0]) * int(inp.shape[1]), inp.device
    emb = kwargs.get("inputs_embeds")
    if isinstance(emb, torch.Tensor) and emb.ndim >= 2:
        return int(emb.shape[0]) * int(emb.shape[1]), emb.device
    return 0, None


def _install_gemma4_adaptive_gc(model: nn.Module, *, total_mem_gib_override: float | None = None) -> int:
    """Attach a lightweight rank-uniform 3-tier GC/SAC pre-hook to ``Gemma4TextModel`` (no-op when GC is off)."""
    installed = 0
    for module in model.modules():
        if type(module).__name__ != "Gemma4TextModel" or not hasattr(module, "layers"):
            continue
        if getattr(module, "_halo_gemma4_adaptive_gc_hook", False):
            continue
        logged_keys: set[tuple[int, int, int, int, int]] = set()

        def _pre_hook(
            mod: nn.Module,
            args: tuple,
            kwargs: dict,
            *,
            _logged: set[tuple[int, int, int, int, int]] = logged_keys,
            _mem_override: float | None = total_mem_gib_override,
        ) -> None:
            if not (gemma4_adaptive_gc_enabled() and mod.training and torch.is_grad_enabled()):
                return
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return
            if active_recompute_scope() is not None:
                return
            layers = list(mod.layers)
            if not layers:
                return
            any_gc = any(
                getattr(layer, "_halo_gc_orig", getattr(layer, "gradient_checkpointing", False)) for layer in layers
            )
            if not any_gc:
                return
            n_tokens, dev = _extract_token_count(args, kwargs)
            if n_tokens <= 0:
                return
            if _mem_override is not None:
                total_gib = float(_mem_override)
            elif dev is not None and dev.type == "cuda":
                total_gib = float(round(torch.cuda.get_device_properties(dev).total_memory / (1024**3)))
            else:
                return
            for layer in layers:
                if not hasattr(layer, "_halo_gc_orig"):
                    layer._halo_gc_orig = bool(getattr(layer, "gradient_checkpointing", False))
                cur_func = getattr(layer, "_gradient_checkpointing_func", None)
                if cur_func is not None and cur_func is not gemma4_sac_checkpoint:
                    layer._halo_gc_orig_func = cur_func
            unckpt, sac, _full = plan_gemma4_gc_tiers(len(layers), n_tokens, total_gib)
            n_unckpt = n_sac = n_full = 0
            for idx, layer in enumerate(layers):
                orig = bool(layer._halo_gc_orig)
                orig_func = getattr(layer, "_halo_gc_orig_func", None)
                if not orig:
                    layer.gradient_checkpointing = False
                    layer._halo_sac_active = False
                    continue
                if idx in unckpt:
                    layer.gradient_checkpointing = False
                    layer._halo_sac_active = False
                    if orig_func is not None:
                        layer._gradient_checkpointing_func = orig_func
                    n_unckpt += 1
                elif idx in sac and orig_func is not None:
                    layer.gradient_checkpointing = True
                    layer._halo_sac_active = True
                    layer._gradient_checkpointing_func = gemma4_sac_checkpoint
                    n_sac += 1
                else:
                    layer.gradient_checkpointing = True
                    layer._halo_sac_active = False
                    if orig_func is not None:
                        layer._gradient_checkpointing_func = orig_func
                    n_full += 1
            key = (n_tokens, int(round(total_gib)), n_unckpt, n_sac, n_full)
            if key not in _logged:
                _logged.add(key)
                if is_global_main_process():
                    logger.info(
                        f"[gemma4] adaptive GC/SAC active: tokens={n_tokens} device_gib={total_gib:.0f} "
                        f"uncheckpointed={n_unckpt} sac={n_sac} full={n_full}/{len(layers)} "
                        f"sac_enabled={gemma4_sac_enabled()} safety_gib={gemma4_gc_safety_gib():.1f}"
                    )

        module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        module._halo_gemma4_adaptive_gc_hook = True
        installed += 1
    return installed


def apply_gemma4_model_policies(model: nn.Module, model_config) -> int:
    """Post-Liger Gemma 4 policies: bind single-pass Triton RMSNorm, re-wrap ``Gemma4ForConditionalGeneration``
    after Liger's FLCE applier, and attach rank-uniform adaptive GC bypass (no-op when GC is disabled)."""
    if not model_type_matches(model_config, "gemma4"):
        return 0
    _install_gemma4_adaptive_gc(model)
    if _FUSED_HEAD_ENABLED and hasattr(gemma4_modeling, "Gemma4ForConditionalGeneration"):
        cls = gemma4_modeling.Gemma4ForConditionalGeneration
        if not getattr(cls.forward, "_halo_gemma4_fused_head", False):
            patch_layer_forward(cls, _conditional_gen_forward(cls.forward))
            if is_global_main_process():
                logger.info(
                    "Gemma 4: installed post-Liger compacted fused LM-head CE forward on "
                    "Gemma4ForConditionalGeneration"
                )
    if not _FUSED_RMS_NORM_ENABLED:
        return 0
    bound = 0
    for module in model.modules():
        if type(module).__name__ == "Gemma4RMSNorm":
            module.forward = functools.partial(gemma4_rms_norm_forward, module)
            bound += 1
    if bound and is_global_main_process():
        logger.info(f"Gemma 4: bound single-pass Triton RMSNorm forward on {bound} Gemma4RMSNorm module(s)")
    return bound
