"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn

from halo.distributed.expert_parallel.sync_free_ep import (
    nemotron_sync_free_ep_enabled,
    nemotron_sync_free_ep_max_tokens,
    sync_free_ep_fits_hbm,
)
from halo.distributed.replicated_ddp import (
    NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB,
    model_uses_replicated_non_expert_ddp,
)
from halo.kernels.fused_residual_rms_norm import (
    fused_residual_rms_norm,
    fused_residual_rms_norm_enabled,
    fused_rms_norm,
)
from halo.kernels.nemotron_fused_ops import (
    fused_nemotron_rms_norm_gated,
    fused_relu2,
    nemotron_fused_ops_enabled,
    supports_fused_nemotron_rms_norm_gated,
)
from halo.kernels.nemotron_ssd import (
    nemotron_triton_ssd_enabled,
    supports_triton_ssd,
    triton_mamba2_chunk_scan,
)
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.families.nemotron_h_sac import (
    current_nemotron_gc_plan_tokens,
    nemotron_adaptive_gc_enabled,
    nemotron_gc_safety_gib,
    nemotron_sac_checkpoint,
    nemotron_sac_enabled,
    plan_nemotron_gc_tiers,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        if (
            hidden_states.is_cuda
            and nemotron_triton_ssd_enabled()
            and supports_triton_ssd(hidden_states, B, chunk_size)
        ):
            return triton_mamba2_chunk_scan(
                hidden_states,
                dt,
                A,
                B,
                C,
                chunk_size,
                D,
                dt_bias,
                initial_states,
                dt_softplus,
                dt_limit,
                return_final_states,
                seq_idx=seq_idx,
            )
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def _patch_nemotron_mlp() -> None:
    """Use fused 128-bit Triton ``relu2`` on CUDA in ``NemotronHMLP`` (shared expert & dense blocks)."""
    mlp_cls = nemotron_modeling.NemotronHMLP
    if getattr(mlp_cls.forward, "_halo_fused_relu2", False):
        return
    original_forward = mlp_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x):
        if (
            x.is_cuda
            and nemotron_fused_ops_enabled()
            and getattr(getattr(self, "config", None), "mlp_hidden_act", None) == "relu2"
        ):
            return self.down_proj(fused_relu2(self.up_proj(x)))
        return original_forward(self, x)

    forward._halo_fused_relu2 = True
    mlp_cls.forward = forward


def _patch_nemotron_rms_norm_gated() -> None:
    """Use fused per-group Triton ``NemotronHRMSNormGated`` on CUDA across all 23 Mamba layers."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    if getattr(norm_cls.forward, "_halo_fused_rms_norm_gated", False):
        return
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if hidden_states.is_cuda and supports_fused_nemotron_rms_norm_gated(hidden_states, self.group_size):
            return fused_nemotron_rms_norm_gated(
                hidden_states, gate, self.weight, group_size=self.group_size, eps=self.variance_epsilon
            )
        return original_forward(self, hidden_states, gate=gate)

    forward._halo_fused_rms_norm_gated = True
    norm_cls.forward = forward


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _patch_nemotron_rms_norm() -> None:
    """Use fused Triton ``NemotronHRMSNorm`` on CUDA (exact fp32 weight-multiply math, zero atomics)."""
    norm_cls = nemotron_modeling.NemotronHRMSNorm
    if getattr(norm_cls.forward, "_halo_fused_rms_norm", False):
        return
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and fused_residual_rms_norm_enabled():
            return fused_rms_norm(hidden_states, self.weight, self.variance_epsilon, fp32_weight_mul=True)
        return original_forward(self, hidden_states)

    forward._halo_fused_rms_norm = True
    norm_cls.forward = forward


def _run_nemotron_block_mixer(
    mixer_block: nn.Module,
    normed: torch.Tensor,
    causal_mask_mapping: dict,
    position_ids: torch.Tensor,
    layer_kwargs: dict,
) -> torch.Tensor:
    if mixer_block.block_type == "linear_attention":
        return mixer_block.mixer(
            normed,
            cache=None,
            attention_mask=causal_mask_mapping.get("linear_attention"),
            **layer_kwargs,
        )
    if mixer_block.block_type == "full_attention":
        out, _ = mixer_block.mixer(
            hidden_states=normed,
            cache=None,
            attention_mask=causal_mask_mapping.get("full_attention"),
            position_ids=position_ids,
            use_cache=False,
            **layer_kwargs,
        )
        return out
    return mixer_block.mixer(normed)


def _can_fuse_nemotron_block(block: nn.Module) -> bool:
    return (
        not getattr(block, "gradient_checkpointing", False)
        and "forward" not in block.__dict__
        and not _has_module_hooks(block)
        and hasattr(block, "norm")
        and isinstance(block.norm, nemotron_modeling.NemotronHRMSNorm)
        and "forward" not in block.norm.__dict__
        and not _has_module_hooks(block.norm)
        and getattr(block, "block_type", None) in ("linear_attention", "full_attention", "moe", "mlp")
    )


def _try_nemotron_fused_boundary_forward(model: nn.Module, args: tuple, kwargs: dict):
    """Run ``NemotronHModel`` with fused ``residual + delta -> NemotronHRMSNorm`` across consecutive uncheckpointed
    layers and final ``norm_f`` (52 fused boundaries on Lightning). Returns ``None`` to fall back whenever caching,
    hooks, extra outputs, or checkpointing prevent boundary fusion."""
    if not fused_residual_rms_norm_enabled() or _has_module_hooks(model) or not len(model.layers):
        return None
    if len(args) > 6:
        return None
    arg_names = ("input_ids", "inputs_embeds", "position_ids", "cache", "use_cache", "attention_mask")
    bound = dict(zip(arg_names, args, strict=False))
    for k in arg_names:
        if k in kwargs:
            if k in bound:
                return None
            bound[k] = kwargs[k]
    if kwargs.get("past_key_values") is not None:
        return None
    if (
        kwargs.get("output_hidden_states")
        or kwargs.get("output_attentions")
        or kwargs.get("output_router_logits")
        or kwargs.get("return_dict") is False
    ):
        return None
    cache = bound.get("cache")
    use_cache = bound.get("use_cache")
    effective_use_cache = use_cache if use_cache is not None else getattr(model.config, "use_cache", False)
    if cache is not None or effective_use_cache:
        return None

    input_ids = bound.get("input_ids")
    inputs_embeds = bound.get("inputs_embeds")
    if (input_ids is None) == (inputs_embeds is None):
        return None
    ref_tensor = inputs_embeds if inputs_embeds is not None else input_ids
    if not ref_tensor.is_cuda:
        return None
    norm_f = getattr(model, "norm_f", None)
    if norm_f is not None and hasattr(norm_f, "weight") and not norm_f.weight.is_cuda:
        return None

    fusable = [_can_fuse_nemotron_block(layer) for layer in model.layers]
    norm_f_fusable = isinstance(
        getattr(model, "norm_f", None), nemotron_modeling.NemotronHRMSNorm
    ) and not _has_module_hooks(model.norm_f)
    has_any_boundary = any(fusable[i] and fusable[i + 1] for i in range(len(fusable) - 1)) or (
        fusable[-1] and norm_f_fusable
    )
    if not has_any_boundary:
        return None

    if inputs_embeds is None:
        inputs_embeds = model.embeddings(input_ids)
    hidden_states = inputs_embeds
    position_ids = bound.get("position_ids")
    if position_ids is None:
        position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)

    attention_mask = bound.get("attention_mask")
    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": model.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": nemotron_modeling.create_causal_mask(**mask_kwargs),
            "linear_attention": nemotron_modeling.create_recurrent_attention_mask(**mask_kwargs),
        }

    consumed = set(arg_names) | {
        "past_key_values",
        "output_hidden_states",
        "output_attentions",
        "output_router_logits",
        "return_dict",
    }
    layer_kwargs = {k: v for k, v in kwargs.items() if k not in consumed}

    pending_residual: torch.Tensor | None = None
    pending_delta: torch.Tensor | None = None
    for idx, mixer_block in enumerate(model.layers):
        can_fuse = fusable[idx]
        if (
            pending_residual is not None
            and pending_delta is not None
            and can_fuse
            and pending_residual.dtype == pending_delta.dtype == mixer_block.norm.weight.dtype
        ):
            normed, residual = fused_residual_rms_norm(
                pending_residual,
                pending_delta,
                mixer_block.norm.weight,
                mixer_block.norm.variance_epsilon,
                fp32_weight_mul=True,
            )
            pending_delta = _run_nemotron_block_mixer(
                mixer_block, normed, causal_mask_mapping, position_ids, layer_kwargs
            )
            pending_residual = residual
            continue

        if pending_residual is not None and pending_delta is not None:
            hidden_states = pending_residual + pending_delta
            pending_residual = None
            pending_delta = None

        if can_fuse:
            pending_residual = hidden_states
            normed = mixer_block.norm(hidden_states.to(dtype=mixer_block.norm.weight.dtype))
            pending_delta = _run_nemotron_block_mixer(
                mixer_block, normed, causal_mask_mapping, position_ids, layer_kwargs
            )
        else:
            hidden_states = mixer_block(
                hidden_states,
                attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                position_ids=position_ids,
                cache=None,
                use_cache=False,
                **layer_kwargs,
            )

    if (
        pending_residual is not None
        and pending_delta is not None
        and norm_f_fusable
        and pending_residual.dtype == pending_delta.dtype == model.norm_f.weight.dtype
    ):
        hidden_states, _ = fused_residual_rms_norm(
            pending_residual,
            pending_delta,
            model.norm_f.weight,
            model.norm_f.variance_epsilon,
            fp32_weight_mul=True,
        )
    else:
        if pending_residual is not None and pending_delta is not None:
            hidden_states = pending_residual + pending_delta
        hidden_states = model.norm_f(hidden_states)

    return nemotron_modeling.MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)


def _patch_nemotron_adaptive_gc() -> None:
    """Install the deterministic rank-uniform 3-tier GC/SAC planner and fused residual-RMSNorm boundaries on
    ``NemotronHModel.forward`` (CUDA only)."""
    model_cls = nemotron_modeling.NemotronHModel
    if getattr(model_cls.forward, "_halo_adaptive_gc", False):
        return
    original_forward = model_cls.forward
    logged_plans: set[tuple[int, int, int]] = set()

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        input_ids = args[0] if len(args) > 0 else kwargs.get("input_ids")
        inputs_embeds = args[1] if len(args) > 1 else kwargs.get("inputs_embeds")
        ref_tensor = inputs_embeds if inputs_embeds is not None else input_ids
        gc_active = getattr(self, "gradient_checkpointing", False) or any(
            getattr(layer, "gradient_checkpointing", False) for layer in self.layers
        )
        if (
            ref_tensor is None
            or not ref_tensor.is_cuda
            or not self.training
            or not torch.is_grad_enabled()
            or not gc_active
            or not nemotron_adaptive_gc_enabled()
        ):
            fused = _try_nemotron_fused_boundary_forward(self, args, kwargs)
            if fused is not None:
                return fused
            return original_forward(self, *args, **kwargs)

        raw_tokens = int(ref_tensor.shape[0] * ref_tensor.shape[1])
        plan_tokens = current_nemotron_gc_plan_tokens(raw_tokens)
        total_mem_gib = torch.cuda.get_device_properties(ref_tensor.device).total_memory / (1024**3)
        block_types = tuple(
            getattr(self.config, "layers_block_type", None)
            or getattr(self.config, "layer_types", None)
            or ("moe",) * len(self.layers)
        )
        extra_static_gib = (
            NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB if model_uses_replicated_non_expert_ddp(self) else 0.0
        )
        sync_free_active = (
            nemotron_sync_free_ep_enabled()
            and plan_tokens <= nemotron_sync_free_ep_max_tokens()
            and sync_free_ep_fits_hbm(plan_tokens, total_mem_gib, extra_static_gib=extra_static_gib)
        )
        unckpt, sac, full = plan_nemotron_gc_tiers(
            block_types[: len(self.layers)],
            plan_tokens,
            total_mem_gib,
            safety_gib=nemotron_gc_safety_gib(),
            sac_enabled=nemotron_sac_enabled(),
            sync_free_ep=sync_free_active,
            static_gib=48.0 + extra_static_gib,
        )

        plan_key = (len(unckpt), len(sac), len(full))
        if plan_key not in logged_plans and is_global_main_process():
            logged_plans.add(plan_key)
            logger.info(
                f"[nemotron_h] adaptive GC tiers active: tokens={plan_tokens} "
                f"uncheckpointed={len(unckpt)} sac={len(sac)} full={len(full)} "
                f"(device_hbm={total_mem_gib:.1f} GiB safety={nemotron_gc_safety_gib():.1f} GiB)"
            )

        if not unckpt and not sac:
            return original_forward(self, *args, **kwargs)

        saved_flags: list[tuple[nn.Module, bool, object]] = []
        try:
            for idx, layer in enumerate(self.layers):
                was_gc = getattr(layer, "gradient_checkpointing", False)
                was_fn = getattr(layer, "_gradient_checkpointing_func", None)
                if idx in unckpt and was_gc:
                    saved_flags.append((layer, was_gc, was_fn))
                    layer.gradient_checkpointing = False
                elif idx in sac and was_gc:
                    saved_flags.append((layer, was_gc, was_fn))
                    layer._gradient_checkpointing_func = nemotron_sac_checkpoint
            fused = _try_nemotron_fused_boundary_forward(self, args, kwargs)
            if fused is not None:
                return fused
            return original_forward(self, *args, **kwargs)
        finally:
            for layer, was_gc, was_fn in saved_flags:
                layer.gradient_checkpointing = was_gc
                if was_fn is not None:
                    layer._gradient_checkpointing_func = was_fn

    forward._halo_adaptive_gc = True
    model_cls.forward = forward


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_nemotron_mlp()
    _patch_nemotron_rms_norm()
    _patch_nemotron_rms_norm_gated()
    _patch_nemotron_adaptive_gc()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan (Triton SSD on CUDA + grouped per-document on CPU), adaptive GC/SAC, "
            "fused relu2, time-step limit, Radio's lambda1, and PEFT's Mamba target check to admit out_proj"
        )
