"""Fused QKV and gate-up linear projections for single-GPU dense Qwen3 (``HALO_QWEN3_FUSED_PROJECTIONS``, default on).

Merges ``q_proj + k_proj + v_proj`` into ``qkv_proj`` and ``gate_proj + up_proj`` into ``gate_up_proj``, cutting 756
decoder GEMMs/step to 432 and eliminating 108 bf16 input-gradient adds per step while keeping ``state_dict`` and
``load_state_dict`` transparently compatible with standard Hugging Face projection keys.
"""

from __future__ import annotations

import logging
import types

import torch
import torch.nn as nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward

from halo.env import env_flag
from halo.kernels.fused_gate_up_silu import fused_gate_up_silu
from halo.kernels.fused_qk_norm_rope import fused_qkv_qk_norm_rope
from halo.kernels.fused_residual_rms_norm import (
    extract_rms_norm_params,
    fused_residual_rms_norm,
    fused_residual_rms_norm_enabled,
)
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

QWEN3_FUSED_PROJECTIONS_ENV = "HALO_QWEN3_FUSED_PROJECTIONS"
_FUSED_ATTR = "_halo_qwen3_fused_projections"


def qwen3_fused_projections_enabled() -> bool:
    return env_flag(QWEN3_FUSED_PROJECTIONS_ENV, True)


def _plain_linear(module: object) -> bool:
    return type(module) is nn.Linear and not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _has_peft_or_quant(model: nn.Module) -> bool:
    return bool(
        getattr(model, "peft_config", None)
        or getattr(model, "is_loaded_in_4bit", False)
        or getattr(model, "is_loaded_in_8bit", False)
    )


def _fuse_attention(attn: nn.Module) -> bool:
    if getattr(attn, _FUSED_ATTR, False):
        return False
    q, k, v = getattr(attn, "q_proj", None), getattr(attn, "k_proj", None), getattr(attn, "v_proj", None)
    if not (_plain_linear(q) and _plain_linear(k) and _plain_linear(v)):
        return False
    if not (q.in_features == k.in_features == v.in_features):
        return False
    if not (
        q.weight.dtype == k.weight.dtype == v.weight.dtype and q.weight.device == k.weight.device == v.weight.device
    ):
        return False
    has_bias = q.bias is not None
    if (k.bias is not None) != has_bias or (v.bias is not None) != has_bias:
        return False

    q_size, k_size, v_size = q.out_features, k.out_features, v.out_features
    qkv = nn.Linear(
        q.in_features,
        q_size + k_size + v_size,
        bias=has_bias,
        device=q.weight.device,
        dtype=q.weight.dtype,
    )
    with torch.no_grad():
        qkv.weight[:q_size].copy_(q.weight)
        qkv.weight[q_size : q_size + k_size].copy_(k.weight)
        qkv.weight[q_size + k_size :].copy_(v.weight)
        if has_bias:
            qkv.bias[:q_size].copy_(q.bias)
            qkv.bias[q_size : q_size + k_size].copy_(k.bias)
            qkv.bias[q_size + k_size :].copy_(v.bias)
    qkv.weight.requires_grad_(q.weight.requires_grad)
    if has_bias:
        qkv.bias.requires_grad_(q.bias.requires_grad)

    attn.qkv_proj = qkv
    attn._qkv_sizes = (q_size, k_size, v_size)
    del attn.q_proj, attn.k_proj, attn.v_proj
    setattr(attn, _FUSED_ATTR, True)
    attn.forward = types.MethodType(_fused_qwen3_attention_forward, attn)
    attn._save_to_state_dict = types.MethodType(_qkv_save_to_state_dict, attn)
    attn._load_from_state_dict = types.MethodType(_qkv_load_from_state_dict, attn)
    return True


def _fused_qwen3_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    qkv = self.qkv_proj(hidden_states)
    cos, sin = position_embeddings
    fused = (
        fused_qkv_qk_norm_rope(qkv, self.q_norm, self.k_norm, cos, sin, self._qkv_sizes, self.head_dim)
        if qkv.is_cuda and cache is None
        else None
    )
    if fused is not None:
        query_states, key_states, value_states = fused
    else:
        q_raw, k_raw, v_raw = qkv.split(self._qkv_sizes, dim=-1)
        query_states = self.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(k_raw.view(hidden_shape)).transpose(1, 2)
        value_states = v_raw.view(hidden_shape).transpose(1, 2)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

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
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def _qkv_save_to_state_dict(self, destination, prefix, keep_vars):
    # Emit unfused HF q_proj/k_proj/v_proj keys while delegating non-qkv submodules normally.
    nn.Module._save_to_state_dict(self, destination, prefix, keep_vars)


def _qkv_state_dict_hook(module, state_dict, prefix, local_metadata):
    q_size, k_size, _ = module._qkv_sizes
    w_key = f"{prefix}qkv_proj.weight"
    if w_key in state_dict:
        w = state_dict.pop(w_key)
        state_dict[f"{prefix}q_proj.weight"] = w[:q_size].clone()
        state_dict[f"{prefix}k_proj.weight"] = w[q_size : q_size + k_size].clone()
        state_dict[f"{prefix}v_proj.weight"] = w[q_size + k_size :].clone()
    b_key = f"{prefix}qkv_proj.bias"
    if b_key in state_dict:
        b = state_dict.pop(b_key)
        state_dict[f"{prefix}q_proj.bias"] = b[:q_size].clone()
        state_dict[f"{prefix}k_proj.bias"] = b[q_size : q_size + k_size].clone()
        state_dict[f"{prefix}v_proj.bias"] = b[q_size + k_size :].clone()
    return state_dict


def _qkv_load_from_state_dict(
    self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
):
    q_w, k_w, v_w = f"{prefix}q_proj.weight", f"{prefix}k_proj.weight", f"{prefix}v_proj.weight"
    if q_w in state_dict and k_w in state_dict and v_w in state_dict:
        state_dict[f"{prefix}qkv_proj.weight"] = torch.cat(
            [state_dict.pop(q_w), state_dict.pop(k_w), state_dict.pop(v_w)], dim=0
        )
    q_b, k_b, v_b = f"{prefix}q_proj.bias", f"{prefix}k_proj.bias", f"{prefix}v_proj.bias"
    if q_b in state_dict and k_b in state_dict and v_b in state_dict:
        state_dict[f"{prefix}qkv_proj.bias"] = torch.cat(
            [state_dict.pop(q_b), state_dict.pop(k_b), state_dict.pop(v_b)], dim=0
        )
    nn.Module._load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    )


def _fuse_mlp(mlp: nn.Module) -> bool:
    if getattr(mlp, _FUSED_ATTR, False):
        return False
    gate, up, down = getattr(mlp, "gate_proj", None), getattr(mlp, "up_proj", None), getattr(mlp, "down_proj", None)
    if not (_plain_linear(gate) and _plain_linear(up) and _plain_linear(down)):
        return False
    if gate.bias is not None or up.bias is not None:
        return False
    if not (gate.in_features == up.in_features and gate.out_features == up.out_features):
        return False
    if not (gate.weight.dtype == up.weight.dtype and gate.weight.device == up.weight.device):
        return False
    act_name = getattr(getattr(mlp, "config", None), "hidden_act", "silu")
    if act_name != "silu":
        return False

    inter = gate.out_features
    gu = nn.Linear(gate.in_features, 2 * inter, bias=False, device=gate.weight.device, dtype=gate.weight.dtype)
    with torch.no_grad():
        gu.weight[:inter].copy_(gate.weight)
        gu.weight[inter:].copy_(up.weight)
    gu.weight.requires_grad_(gate.weight.requires_grad)

    mlp.gate_up_proj = gu
    mlp._gate_up_inter = inter
    del mlp.gate_proj, mlp.up_proj
    setattr(mlp, _FUSED_ATTR, True)
    mlp.forward = types.MethodType(_fused_qwen3_mlp_forward, mlp)
    mlp._load_from_state_dict = types.MethodType(_gate_up_load_from_state_dict, mlp)
    return True


def _fused_qwen3_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down_proj(fused_gate_up_silu(self.gate_up_proj(x)))


def _gate_up_state_dict_hook(module, state_dict, prefix, local_metadata):
    inter = module._gate_up_inter
    w_key = f"{prefix}gate_up_proj.weight"
    if w_key in state_dict:
        w = state_dict.pop(w_key)
        state_dict[f"{prefix}gate_proj.weight"] = w[:inter].clone()
        state_dict[f"{prefix}up_proj.weight"] = w[inter:].clone()
    return state_dict


def _gate_up_load_from_state_dict(
    self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
):
    g_w, u_w = f"{prefix}gate_proj.weight", f"{prefix}up_proj.weight"
    if g_w in state_dict and u_w in state_dict:
        state_dict[f"{prefix}gate_up_proj.weight"] = torch.cat([state_dict.pop(g_w), state_dict.pop(u_w)], dim=0)
    nn.Module._load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    )


def _fused_qwen3_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    use_cache: bool = False,
    cache_position: torch.LongTensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    norm_params = extract_rms_norm_params(self.post_attention_layernorm)
    if norm_params is not None and fused_residual_rms_norm_enabled() and hidden_states.is_cuda:
        w, eps, offset = norm_params
        hidden_states, residual = fused_residual_rms_norm(residual, hidden_states, w, eps, offset)
    else:
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


def apply_qwen3_fused_projections(model: nn.Module, model_config) -> int:
    """Fuse ``q/k/v`` and ``gate/up`` projections on single-process dense Qwen3 layers; returns layers fused."""
    if getattr(model_config, "model_type", None) != "qwen3":
        return 0
    if not qwen3_fused_projections_enabled() or get_global_world_size() > 1 or _has_peft_or_quant(model):
        return 0

    fused_layers = 0
    for module in model.modules():
        if type(module).__name__ != "Qwen3DecoderLayer":
            continue
        attn = getattr(module, "self_attn", None)
        mlp = getattr(module, "mlp", None)
        did_attn = attn is not None and _fuse_attention(attn)
        if did_attn:
            attn._register_state_dict_hook(_qkv_state_dict_hook)
        did_mlp = mlp is not None and _fuse_mlp(mlp)
        if did_mlp:
            mlp._register_state_dict_hook(_gate_up_state_dict_hook)
        if did_attn or did_mlp:
            if (
                not (
                    module._forward_hooks
                    or module._forward_pre_hooks
                    or module._backward_hooks
                    or module._backward_pre_hooks
                )
                and hasattr(module, "post_attention_layernorm")
                and extract_rms_norm_params(module.post_attention_layernorm) is not None
            ):
                module.forward = types.MethodType(_fused_qwen3_decoder_layer_forward, module)
            fused_layers += 1

    if fused_layers:
        logger.info("Qwen3 fused projections: fused QKV + gate_up on %d decoder layers", fused_layers)
    return fused_layers
