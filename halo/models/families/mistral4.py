"""Mistral-4 family patches:
1. Fused MLA YaRN RoPE (standard + interleaved) + llama-4 log scale + KV expand in ``Mistral4Attention.forward``,
   eliminating transpose/split/cat/copy/scale intermediate HBM traffic on CUDA training steps.
2. Text-only fast compacted FLCE on ``Mistral3ForConditionalGeneration.forward`` (``HALO_MISTRAL4_FAST_FLCE=1``),
   eliminating the ``[B*S, 131072]`` full logits plane on text-only SFT while leaving multimodal paths and
   ``LigerFamilySpec`` wrapper-head semantics untouched.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import transformers.models.mistral3.modeling_mistral3 as mistral3_modeling
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.mistral4_fused_ops import (
    fused_mistral4_mla_k_rope_expand,
    fused_mistral4_mla_q_rope_scale,
    supports_fused_mistral4_mla,
)
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

MISTRAL4_FAST_FLCE_ENV = "HALO_MISTRAL4_FAST_FLCE"

_STOCK_ATTN_FORWARD = mistral4_modeling.Mistral4Attention.forward
_STOCK_MISTRAL3_FORWARD = mistral3_modeling.Mistral3ForConditionalGeneration.forward


def mistral4_fast_flce_enabled() -> bool:
    """Whether ``Mistral3ForConditionalGeneration`` uses compacted chunked FLCE on text-only CUDA training steps."""
    return env_flag(MISTRAL4_FAST_FLCE_ENV, True)


def _compacted_flce_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> torch.Tensor:
    """Exact shifted cross-entropy over only supervised tokens (``label != -100``) without materializing
    ``[B*S, V]`` logits. Honors ``num_items_in_batch`` identically to ``transformers.loss.loss_utils``."""
    if shift_labels is None:
        assert labels is not None
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_targets = labels[..., 1:].contiguous()
    else:
        shift_hidden = hidden_states.contiguous()
        shift_targets = shift_labels.contiguous()

    flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
    flat_targets = shift_targets.view(-1)

    valid = flat_targets != LABEL_IGNORE_INDEX
    valid_idx = valid.nonzero(as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return flat_hidden.sum() * 0.0

    compacted_hidden = flat_hidden.index_select(0, valid_idx)
    compacted_targets = flat_targets.index_select(0, valid_idx)

    weight = lm_head.weight
    bias = lm_head.bias
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = liger_fused_linear_cross_entropy(
        compacted_hidden,
        weight,
        compacted_targets,
        bias=bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction=reduction,
    )
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss.device, dtype=loss.dtype)
            if torch.is_tensor(num_items_in_batch)
            else loss.new_tensor(float(num_items_in_batch))
        )
        loss = loss / denom
    return loss


def _fused_mistral4_attention_forward(
    self: mistral4_modeling.Mistral4Attention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    cache: Any = None,
    **kwargs: Any,
):
    """Fused CUDA MLA training forward when ``cache is None``; falls back cleanly to stock forward otherwise."""
    if (
        cache is not None
        or not hidden_states.is_cuda
        or not supports_fused_mistral4_mla(self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim)
    ):
        return _STOCK_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            position_ids,
            cache=cache,
            **kwargs,
        )

    batch_size, seq_length = hidden_states.shape[:-1]
    if self.q_lora_rank is None:
        q_flat = self.q_proj(hidden_states)
    else:
        q_flat = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
    q_states = q_flat.view(batch_size, seq_length, -1, self.qk_head_dim)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    kv_b = self.kv_b_proj(self.kv_a_layernorm(kv_pass)).view(
        batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
    )

    cos, sin = position_embeddings
    rope_params = self.config.rope_parameters or {}
    beta = rope_params.get("llama_4_scaling_beta")
    orig_max_pos = rope_params.get("original_max_position_embeddings")

    query_states = fused_mistral4_mla_q_rope_scale(
        q_states,
        cos,
        sin,
        position_ids,
        qk_nope_head_dim=self.qk_nope_head_dim,
        qk_rope_head_dim=self.qk_rope_head_dim,
        rope_interleave=bool(self.config.rope_interleave),
        llama4_beta=beta,
        orig_max_pos=orig_max_pos,
    )
    key_states, value_states = fused_mistral4_mla_k_rope_expand(
        kv_b,
        k_rot,
        cos,
        sin,
        qk_nope_head_dim=self.qk_nope_head_dim,
        qk_rope_head_dim=self.qk_rope_head_dim,
        v_head_dim=self.v_head_dim,
        rope_interleave=bool(self.config.rope_interleave),
    )

    attention_interface = mistral4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, mistral4_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        position_ids=position_ids,
        **kwargs,
    )

    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _can_use_mistral3_fast_flce(
    model: mistral3_modeling.Mistral3ForConditionalGeneration,
    *,
    pixel_values: torch.Tensor | None,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    hidden_states: torch.Tensor,
) -> bool:
    """Eligible on text-only CUDA training forwards with labels and a plain ``nn.Linear`` head."""
    return (
        mistral4_fast_flce_enabled()
        and model.training
        and pixel_values is None
        and (labels is not None or shift_labels is not None)
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and hidden_states.is_cuda
        and isinstance(model.lm_head, nn.Linear)
    )


def _fast_flce_mistral3_forward(
    self: mistral3_modeling.Mistral3ForConditionalGeneration,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Any = None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    image_sizes: torch.Tensor | None = None,
    mm_encoder_outputs: dict | None = None,
    **kwargs: Any,
):
    """Text-only fast compacted FLCE on ``Mistral3ForConditionalGeneration`` without materializing logits."""
    shift_labels = kwargs.get("shift_labels")
    if (
        not mistral4_fast_flce_enabled()
        or not self.training
        or pixel_values is not None
        or (labels is None and shift_labels is None)
        or not (isinstance(logits_to_keep, int) and logits_to_keep == 0)
        or not isinstance(self.lm_head, nn.Linear)
    ):
        return _STOCK_MISTRAL3_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        image_sizes=image_sizes,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )
    hidden_states = outputs[0]
    if not _can_use_mistral3_fast_flce(
        self,
        pixel_values=pixel_values,
        labels=labels,
        shift_labels=shift_labels,
        logits_to_keep=logits_to_keep,
        hidden_states=hidden_states,
    ):
        logits = self.lm_head(hidden_states)
        loss = self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
        )
        return mistral3_modeling.Mistral3CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
        )

    loss = _compacted_flce_loss(
        hidden_states,
        self.lm_head,
        labels,
        shift_labels=shift_labels,
        num_items_in_batch=kwargs.get("num_items_in_batch"),
    )
    return mistral3_modeling.Mistral3CausalLMOutputWithPast(
        loss=loss,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
    )


def apply_mistral4_patches() -> None:
    """Install Mistral-4 fused MLA RoPE+scale+expand and text-only compacted FLCE patches. Idempotent."""
    if (
        mistral4_modeling.Mistral4Attention.forward is _fused_mistral4_attention_forward
        and mistral3_modeling.Mistral3ForConditionalGeneration.forward is _fast_flce_mistral3_forward
    ):
        return
    patch = "apply_mistral4_patches"
    verify_upstream_parameters(
        _STOCK_ATTN_FORWARD,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        _STOCK_MISTRAL3_FORWARD,
        (
            "self",
            "input_ids",
            "pixel_values",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "image_sizes",
            "mm_encoder_outputs",
            "kwargs",
        ),
        patch,
    )
    mistral4_modeling.Mistral4Attention.forward = _fused_mistral4_attention_forward
    mistral3_modeling.Mistral3ForConditionalGeneration.forward = _fast_flce_mistral3_forward
    if is_global_main_process():
        logger.info("Mistral4 patches applied: fused MLA RoPE+scale+expand and text-only compacted FLCE.")
