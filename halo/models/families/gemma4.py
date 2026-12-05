"""Gemma 4 decoder-layer norm-chain, router-gate, and RMSNorm fusions.

Installed through :func:`apply_gemma4_patches` (class-level decoder layer forward) and
:func:`apply_gemma4_model_policies` (post-Liger instance binding on ``Gemma4RMSNorm`` so every norm, including
``input_layernorm`` and Q/K/V norms, runs the single-pass Triton kernel without touching ``halo/model_loading/liger``).
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.env import env_flag
from halo.kernels.gemma4_norms import (
    fused_post_attn_add_tri_norm,
    fused_post_ffn_dual_norm_residual,
    gemma4_rms_norm_forward,
)
from halo.kernels.gemma4_router import fused_gemma4_router_gate
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Escape hatches for A/B profiling on GPU.
_FUSED_LAYER_ENABLED = env_flag("HALO_GEMMA4_FUSED_LAYER", True)
_FUSED_RMS_NORM_ENABLED = env_flag("HALO_GEMMA4_FUSED_RMS_NORM", True)

# Kept for parity tests: this module is the only one that replaces it.
UPSTREAM_DECODER_LAYER_FORWARD = gemma4_modeling.Gemma4TextDecoderLayer.forward

_EXPECTED_DECODER_PARAMS = (
    "self",
    "hidden_states",
    "per_layer_input",
    "shared_kv_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "past_key_values",
)

_patched = False


def _plain_norm_weight(module: nn.Module) -> torch.Tensor | None:
    """Return ``module.weight`` when it is a plain unsharded tensor without forward hooks, else None."""
    if getattr(module, "_forward_pre_hooks", None) or getattr(module, "_forward_hooks", None):
        return None
    if not getattr(module, "with_scale", True):
        return None
    weight = getattr(module, "weight", None)
    if type(weight) is not nn.Parameter and type(weight) is not torch.Tensor:
        return None
    return weight


def _can_use_fused_moe_chain(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``layer``'s MoE norm-and-router chain matches the stock Gemma 4 layout for fused execution."""
    if not (_FUSED_LAYER_ENABLED and getattr(layer, "enable_moe_block", False) and hidden_states.is_cuda):
        return False
    router = getattr(layer, "router", None)
    if router is None or getattr(router, "_forward_pre_hooks", None) or getattr(router, "_forward_hooks", None):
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
    return (type(scale) in (nn.Parameter, torch.Tensor)) and (type(per_expert_scale) in (nn.Parameter, torch.Tensor))


def _decoder_layer_forward(upstream):
    """Fuses Gemma 4's post-attention residual + tri-norm, router gate, and post-FFN dual-norm residual."""

    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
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
                past_key_values=past_key_values,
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
            past_key_values=past_key_values,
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

        mlp_out = self.mlp(h_mlp)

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


def apply_gemma4_patches() -> None:
    """Install Gemma 4's fused decoder-layer forward on ``Gemma4TextDecoderLayer``. Idempotent."""
    global _patched
    if _patched:
        return
    verify_upstream_parameters(
        gemma4_modeling.Gemma4TextDecoderLayer.forward,
        _EXPECTED_DECODER_PARAMS,
        "Gemma4TextDecoderLayer.forward",
    )
    patch_layer_forward(gemma4_modeling.Gemma4TextDecoderLayer, _decoder_layer_forward(UPSTREAM_DECODER_LAYER_FORWARD))
    _patched = True
    if is_global_main_process():
        logger.info("Gemma 4: installed fused decoder-layer norm-chain and router-gate forward")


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
