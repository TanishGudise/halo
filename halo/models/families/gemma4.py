"""Gemma 4 decoder-layer norm-chain, router-gate, dense MLP, QKV+norm, and RMSNorm fusions.

Installed through :func:`apply_gemma4_patches` (class-level decoder layer and attention forwards) and
:func:`apply_gemma4_model_policies` (post-Liger instance binding on ``Gemma4RMSNorm`` so every norm, including
``input_layernorm`` and fallback Q/K/V norms, runs the single-pass Triton kernel without touching
``halo/model_loading/liger`` or ``sdpa_flex_sliding.py`` or ``rotate_half_rotary.py``).
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.env import env_flag
from halo.kernels.gemma4_fused_ops import (
    enter_mlp_overlap_stream,
    exit_mlp_overlap_stream,
    fused_gemma4_mlp,
    fused_qkv_linear,
    fused_qkv_rms_norm,
    get_mlp_overlap_stream,
)
from halo.kernels.gemma4_norms import (
    fused_post_attn_add_tri_norm,
    fused_post_ffn_dual_norm_residual,
    gemma4_rms_norm_forward,
)
from halo.kernels.gemma4_router import fused_gemma4_router_gate
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Escape hatches for A/B profiling on GPU.
_FUSED_LAYER_ENABLED = env_flag("HALO_GEMMA4_FUSED_LAYER", True)
_FUSED_RMS_NORM_ENABLED = env_flag("HALO_GEMMA4_FUSED_RMS_NORM", True)
_FUSED_MLP_ENABLED = env_flag("HALO_GEMMA4_FUSED_MLP", True)
_FUSED_QKV_ENABLED = env_flag("HALO_GEMMA4_FUSED_QKV", True)
_MLP_OVERLAP_ENABLED = env_flag("HALO_GEMMA4_MLP_OVERLAP", True)

# Kept for parity tests: this module is the only one that replaces them.
UPSTREAM_DECODER_LAYER_FORWARD = gemma4_modeling.Gemma4TextDecoderLayer.forward
UPSTREAM_ATTENTION_FORWARD = gemma4_modeling.Gemma4TextAttention.forward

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


def _can_use_fused_mlp(mlp: nn.Module, x: torch.Tensor) -> bool:
    if not (_FUSED_MLP_ENABLED and x.is_cuda):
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


def _can_overlap_mlp_with_ep(layer: nn.Module, h_mlp: torch.Tensor) -> bool:
    """Overlap Gemma 4's parallel dense MLP with DeepEP all-to-all dispatch/combine when ``ep_size > 1``."""
    if not (_MLP_OVERLAP_ENABLED and h_mlp.is_cuda):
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
        if not _can_use_fused_moe_chain(self, hidden_states):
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
        if use_fused_mlp and _can_overlap_mlp_with_ep(self, h_mlp):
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
            mlp_out = fused_gemma4_mlp(self.mlp, h_mlp) if use_fused_mlp else self.mlp(h_mlp)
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


def _attention_forward(upstream):
    """Fuses Q/K/V projection + strided Q/K/V RMSNorm while keeping RoPE and attention dispatch dynamic."""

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
        if not _can_use_fused_qkv(self, hidden_states):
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
        cos, sin = position_embeddings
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
        query_states = gemma4_modeling.apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        key_states = gemma4_modeling.apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if cache is not None:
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
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return forward


def apply_gemma4_patches() -> None:
    """Install Gemma 4's fused decoder-layer and attention forwards. Idempotent."""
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
    _patched = True
    if is_global_main_process():
        logger.info("Gemma 4: installed fused decoder-layer (norm-chain/router/MLP) and attention (QKV+norm) forwards")


def apply_gemma4_model_policies(model: nn.Module, model_config) -> int:
    """Bind the single-pass Triton RMSNorm forward onto every ``Gemma4RMSNorm`` module (post-Liger).

    Uses ``functools.partial`` so patched modules survive ``torch.save``/``torch.load``. Returns the count bound.
    """
    if not _FUSED_RMS_NORM_ENABLED or not model_type_matches(model_config, "gemma4"):
        return 0
    bound = 0
    for module in model.modules():
        if type(module).__name__ == "Gemma4RMSNorm":
            module.forward = functools.partial(gemma4_rms_norm_forward, module)
            bound += 1
    if bound and is_global_main_process():
        logger.info(f"Gemma 4: bound single-pass Triton RMSNorm forward on {bound} Gemma4RMSNorm module(s)")
    return bound
