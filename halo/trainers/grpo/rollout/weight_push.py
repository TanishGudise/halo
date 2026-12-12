"""The trainer side of the rollout-engine weight sync: every rank gathers the EP experts, the buffers a family declares
and the dense shards, and the forwarding rank streams them under hub names, PEFT folded out of place."""

from __future__ import annotations

import contextlib
import inspect
import logging
import weakref
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import torch
import torch.distributed as dist
from accelerate.utils import is_peft_model
from transformers.core_model_loading import rename_source_key

from halo.checkpoint.hub_layout import export_conversions, reversed_export_transforms, revert_conversions
from halo.diagnostics.profiling import log_cuda_memory
from halo.distributed.expert_parallel.families.roster import ep_layer_classes, ep_layer_classes_for_config
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.fsdp import fsdp2_modules, reshard_fsdp2_modules
from halo.distributed.tensor_parallel.plain_params import hand_sliced_suffixes, iter_hand_sliced_full
from halo.env import env_flag, weight_sync_early_open, weight_sync_gather_ahead
from halo.model_loading.dtype import has_packed_quantized_params
from halo.models.attention.gpt_oss_sinks import SinksPolicy, neutralized_gpt_oss_sinks, stamped_sinks_policy
from halo.models.fp8_rollout import Fp8RolloutPlan, RolloutWeightPrecision, fp8_rollout_refusal
from halo.models.introspection.config_access import config_model_types, get_config_field, text_config
from halo.models.introspection.unwrapping import (
    base_transformers_model,
    plain_peft_param_name,
    unwrap_framework_wrappers,
)
from halo.models.moe.balancing import (
    NATIVE_BALANCING_BIAS_ADOPTED_ATTR,
    is_transient_balancing_router,
    iter_balancing_routers,
    resolve_balancing_slot,
)
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import find_moe_family_spec, moe_family_spellings
from halo.models.peft_adapters import LoraFolds, adapted_tied_embeddings, lora_fold_targets
from halo.runtime.collectives import (
    collective_device,
    collective_meta_stream,
    collective_side_stream,
    meta_stream_all_reduce_uint8,
)
from halo.runtime.consensus import DeferredRankFailure, barrier_on_exit, mark_exit_barrier_joined
from halo.runtime.dtensor import materialize_dtensor, to_local
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.rollout.weight_dirty_tracker import (
    IncrementalSyncPlan,
    clear_confirmed_sync_state,
    has_confirmed_sync_state,
    plan_incremental_sync,
    record_confirmed_sync_state,
    session_rotated_during_sync,
)
from halo.trainers.grpo.rollout.weight_gather import (
    iter_gathered_dense_weights,
    plan_streaming_manifest,
    start_fast_ep_gather,
    supports_fast_ep_gather,
)
from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES
from halo.weight_sync.registry import resolve_weight_sync_client
from halo.weight_sync.transport.packed_broadcast import packed_group_ends

logger = logging.getLogger(__name__)

# The rank the push sends from: accelerate's main process, which `sync_weights_to_client` takes as the forwarding rank.
FORWARDING_RANK = 0
# Whether a push into an idle engine opens its update while the dirty-skip snapshot and vote still run.
EARLY_OPEN = weight_sync_early_open()


class WeightSyncSender(Protocol):
    """What a push sends through: one engine client, or a pool of them."""

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None: ...

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None: ...

    def finish_weight_update(self) -> None: ...

    def abort_weight_update(self) -> None: ...


def _dense_params(
    model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]
) -> Iterator[tuple[str, torch.nn.Parameter]]:
    """All but the EP experts and the hand-sliced TP shards, which are not DTensors and go gathered through the
    drain."""
    hand_sliced = hand_sliced_suffixes(model)
    if not ep_layers and not hand_sliced:
        yield from model.named_parameters()
        return
    ep_prefixes = tuple((root + ".", layer) for root, layer in ep_layers.items())
    for name, param in model.named_parameters():
        expert = any(
            name.startswith(prefix) and layer.is_expert_param(name[len(prefix) :]) for prefix, layer in ep_prefixes
        )
        if expert or (hand_sliced and name.endswith(hand_sliced)):
            continue
        yield name, param


def _reject_unpushed_folds(model: torch.nn.Module, folds: LoraFolds, pushed: set[int]) -> None:
    unpushed = folds.keys() - pushed
    if unpushed:
        names = sorted(name for name, param in model.named_parameters() if id(param) in unpushed)
        raise ValueError(
            f"PEFT LoRA adapts {names}, which the weight sync does not send through its dense push, the "
            f"only path that folds PEFT adapters: the served weights would miss their delta. EP expert "
            f"weights take native expert LoRA (list the expert projections in lora_target_modules)."
        )


def _reject_adapted_tied_embeddings(model: torch.nn.Module) -> None:
    adapted = adapted_tied_embeddings(model)
    if adapted:
        leaves = sorted({path.rpartition(".")[2] for path in adapted})
        raise ValueError(
            f"PEFT adapts the {' and '.join(adapted.values())} ({', '.join(adapted)}) of a tied embedding "
            f"pair (tie_word_embeddings): training computes the two halves with different weights, while a rollout "
            f"server launched from this checkpoint holds them as one tensor, so no weight sync can serve the trained "
            f"policy. Remove {', '.join(leaves)} from lora_target_modules and lora_modules_to_save."
        )


def _reject_model_state(model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]) -> None:
    _reject_adapted_tied_embeddings(model)
    if has_packed_quantized_params(model):
        raise ValueError(
            "QLoRA (quantized base weights) is not supported with rollout-engine weight sync: the sync forwards "
            "raw parameter storage under base-weight names, and bnb-packed non-floating-point tensors "
            "corrupt the served policy. Use plain LoRA (use_peft without load_in_4bit/load_in_8bit) "
            "or full fine-tuning."
        )
    _reject_unpushed_folds(
        model, lora_fold_targets(model), {id(param) for _name, param in _dense_params(model, ep_layers)}
    )
    # Refused rather than repaired: every checkpoint writer re-emits neutralized sinks, but this sync
    # forwards named_parameters and has no such seam.
    if neutralized_gpt_oss_sinks(model):
        raise ValueError(
            "GptOss weight sync with sinks removed by the flash_attention_2 reset_sinks reset: the "
            "sync sends named_parameters only, so the removed sinks are never pushed and the rollout "
            "engine keeps generating with the pretrained sinks while the trainer runs without them — "
            "permanently off-policy with no error at sync time. On-policy RL for GptOss requires "
            "reset_sinks: false with a sink-carrying attention implementation (flash_attention_4 / "
            "eager), which is what the shipped GRPO configs set."
        )
    if stamped_sinks_policy(model) is SinksPolicy.TRAINABLE:
        raise ValueError(
            "train_sinks: true is SFT-only: no rollout engine has a validated end-to-end sync for sinks "
            "that change every step, so the trainer would drift from its generator with no error at sync "
            "time. On-policy GptOss RL keeps the pretrained sinks live and frozen (reset_sinks: false)."
        )


def _engine_loaded_buffer_attrs(layer: EPMoELayerBase, config) -> tuple[str, ...]:
    buffers = layer.FAMILY.engine_loaded_buffers
    return buffers.attrs if buffers is not None and get_config_field(config, buffers.config_flag, False) else ()


def _engine_loaded_buffer(layer: EPMoELayerBase, attr: str) -> torch.Tensor:
    """Read through the owner: ``lora_modules_to_save`` may wrap it, and the wrapper answers with the copy that routes.
    A parameter is refused, as the dense push already sends it."""
    owner, _, leaf = attr.rpartition(".")
    buffer = getattr(layer.get_submodule(owner), leaf)
    if not isinstance(buffer, torch.Tensor) or isinstance(buffer, torch.nn.Parameter):
        raise AttributeError(f"{attr!r} is {type(buffer).__name__}, not a buffer")
    return buffer


_TRAIN_OFFLINE = (
    "Online and environmental GRPO cannot train it. Train it offline: offline GRPO needs no server "
    "(agent-docs/training-methods/grpo/offline.md)."
)
_PUSH_THE_BASE = "Set rollout_adapter_sync: false: a full-weight sync into it is validated on both engines."


def _synced_dense_tower(config) -> bool:
    """A dense text tower its composite's family lists in ``MoEFamilySpec.synced_dense_towers``."""
    tower = text_config(config)
    spec = find_moe_family_spec(getattr(config, "model_type", None))
    return tower is not config and spec is not None and getattr(tower, "model_type", None) in spec.synced_dense_towers


def dense_tower_refusal(config, *, adapter_sync: bool = False) -> str | None:
    """Why no weight sync takes ``config``, read off the config alone: a dense model under a spelling a MoE family
    claims, other than a tower its family lists in ``synced_dense_towers`` (``ministral3`` under ``mistral3``: Ministral
    3, run, and Devstral Small 2, admitted by type), which ``adapter_sync`` still refuses. ``None`` for any other config. The caller adds the
    remedy that fits it (:func:`dense_tower_remedy` for a GRPO run)."""
    spellings = moe_family_spellings(config)
    if not spellings or has_routed_experts(config):
        return None
    synced = _synced_dense_tower(config)
    if synced and not adapter_sync:
        return None
    family_layers = sorted(cls.__name__ for cls in ep_layer_classes() if vars(cls).get("FAMILY") in spellings)
    tower = text_config(config)
    dense = f"its {getattr(tower, 'model_type', None)} text tower is dense" if tower is not config else "it is dense"
    route = "no rollout_adapter_sync" if synced else "no weight sync"
    return (
        f"model_type {sorted(config_model_types(config))} is a spelling of the MoE family {', '.join(family_layers)}, "
        f"but this checkpoint has no routed experts: {dense}, and {route} into a dense model under that "
        f"spelling has been validated (agent-docs/infrastructure/rollout-servers.md#construction-gates)."
    )


def dense_tower_remedy(config) -> str:
    """What a GRPO run :func:`dense_tower_refusal` refuses can do instead."""
    return _PUSH_THE_BASE if _synced_dense_tower(config) else _TRAIN_OFFLINE


def _reject_dense_tower_of_a_family_spelling(config, *, adapter_sync: bool) -> None:
    """Ahead of the load :func:`_reject_stock_tree` would refuse after."""
    if (reason := dense_tower_refusal(config, adapter_sync=adapter_sync)) is not None:
        raise ValueError(f"{reason} {dense_tower_remedy(config)}")


def _reject_stock_tree(config, family_layers: list[str], client_cls, *, adapter_sync: bool) -> None:
    """A model with no live EP layer forwards its stock module tree, whose expert names no validated sync reads. Only a
    dense model passes, under no MoE family's spelling or a composite one validated for it
    (:func:`dense_tower_refusal`)."""
    model_types = sorted(config_model_types(config))
    routed = has_routed_experts(config)
    if family_layers and routed:
        raise ValueError(
            f"{', '.join(family_layers)} resolves for model_type {model_types}, but the model carries no live EP "
            f"layer (expert_parallel_size 1 with use_grouped_gemm: false): weight sync ships experts in the layout "
            f"the family's gather_expert_state_dict emits, and without an EP layer it would forward the stock "
            f"module tree's fused expert tensors under module names, which {client_cls.ENGINE_RELEASE}'s loader drops "
            f"with no error, so attention, norms and routers would sync while the experts keep serving launch "
            f"weights. Set use_grouped_gemm: true (the torchrun default), which installs the EP layers at "
            f"expert_parallel_size 1 too."
        )
    if (reason := dense_tower_refusal(config, adapter_sync=adapter_sync)) is not None:
        raise ValueError(f"{reason} {dense_tower_remedy(config)}")
    if routed:
        raise ValueError(
            f"model_type {model_types} is a MoE with no Halo EP family, so no expert layout has been validated against "
            f"{client_cls.ENGINE_RELEASE}: SGLang's loaders drop the stock tree's fused experts with no error, vLLM takes "
            f"them only where the checkpoint spells gate_proj/up_proj and drops w1/w3 names, and no sync into such a "
            f"family has run, so experts could keep serving launch weights while the rest syncs. Train it offline "
            f"(offline GRPO needs no server), or add the family (agent-docs/models/adding-a-model.md)."
        )


def _reject_unservable_model_types(config, backend: str, client_cls) -> None:
    unservable = sorted(client_cls.UNSERVABLE_MODEL_TYPES.keys() & config_model_types(config))
    if unservable:
        facts = "; ".join(
            f"{model_type}: {client_cls.UNSERVABLE_MODEL_TYPES[model_type]}" for model_type in unservable
        )
        raise ValueError(
            f"rollout_backend={backend!r} cannot serve model_type {unservable}, so the weight sync has "
            f"no served model to land in — {facts}. See {client_cls.__name__}.UNSERVABLE_MODEL_TYPES."
        )


def _reject_refused_families(
    families: list[tuple[str, type[EPMoELayerBase]]], client_cls, *, adapter_sync: bool = False
) -> None:
    """Refuses a family with a ``weight_sync_refusal``. Under ``adapter_sync`` no base is pushed, so a family validated
    as an adapter on this engine (``adapter_sync_backends``) passes."""
    for where, cls in families:
        if cls.FAMILY.weight_sync_refusal is None:
            continue
        if adapter_sync and client_cls.BACKEND_KEY in cls.FAMILY.adapter_sync_backends:
            continue
        validated = ", ".join(cls.FAMILY.adapter_sync_backends)
        adapter_route = (
            f" rollout_adapter_sync serves its LoRA adapters beside the launch base on rollout_backend: {validated}."
            if validated
            else ""
        )
        raise ValueError(
            f"{cls.__name__} (at {where!r}) does not support weight sync, which feeds "
            f"{client_cls.ENGINE_RELEASE}'s model.load_weights directly: {cls.FAMILY.weight_sync_refusal}."
            f"{adapter_route} Online and environmental GRPO cannot train this model otherwise. Train it offline: "
            f"offline GRPO needs no server (agent-docs/training-methods/grpo/offline.md)."
        )


def serves_family_as_adapter(config, backend: str) -> bool:
    """Whether ``config`` is a family an engine run validated ``rollout_adapter_sync`` on for ``backend``."""
    if config is None:
        return False
    return any(backend in cls.FAMILY.adapter_sync_backends for cls in ep_layer_classes_for_config(config))


def _named_families(
    model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]
) -> list[tuple[str, type[EPMoELayerBase]]]:
    """Each live EP layer's class by its path; without live layers (the stock module tree), the registry's classes for
    the model's config, which carry the same contract."""
    if ep_layers:
        return [(name, type(module)) for name, module in ep_layers.items()]
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    return [(f"model_type registry for {type(model).__name__}", cls) for cls in ep_layer_classes_for_config(config)]


def base_push_refusal(model: torch.nn.Module) -> str | None:
    """Why no engine takes this model's full weights (its family's ``weight_sync_refusal``), ``None`` where they push."""
    families = _named_families(model, dict(named_ep_layers(model)))
    return next((cls.FAMILY.weight_sync_refusal for _where, cls in families if cls.FAMILY.weight_sync_refusal), None)


def pushes_base(model: torch.nn.Module, *, adapter_sync: bool) -> bool:
    """Whether a sync writes the served base. ``False`` for an adapter-synced policy over a base no push carries: its
    servers keep the launch base and form no weight-sync group."""
    return not (adapter_sync and base_push_refusal(model) is not None)


def _reject_unquantizable_rollout(config, backend: str, precision: RolloutWeightPrecision) -> None:
    """Refuses ``rollout_weight_precision: fp8_block`` on a family no GPU row has validated it for."""
    if precision == "bf16":
        return
    if (reason := fp8_rollout_refusal(config)) is not None:
        raise ValueError(
            f"rollout_weight_precision={precision!r} with rollout_backend={backend!r} and model_type "
            f"{sorted(config_model_types(config))} is refused: {reason}. Set rollout_weight_precision: bf16."
        )


def reject_unsyncable_config(
    config, backend: str, precision: RolloutWeightPrecision = "bf16", *, adapter_sync: bool = False
) -> None:
    """What ``config`` alone settles, for a script to raise before the load and the server preflights a refused family
    would pay for first. ``None`` for a config no rank could read, which the trainer's gate still sees as a model.
    ``adapter_sync`` pushes no base, so a refused family validated as an adapter on ``backend`` passes."""
    if config is None:
        return
    client_cls = resolve_weight_sync_client(backend)
    _reject_unservable_model_types(config, backend, client_cls)
    registry = f"model_type registry for {config.model_type}"
    _reject_refused_families(
        [(registry, cls) for cls in ep_layer_classes_for_config(config)], client_cls, adapter_sync=adapter_sync
    )
    _reject_dense_tower_of_a_family_spelling(config, adapter_sync=adapter_sync)
    _reject_unquantizable_rollout(config, backend, precision)


def _reject_engine_fit(
    model: torch.nn.Module, backend: str, ep_layers: dict[str, EPMoELayerBase], *, adapter_sync: bool
) -> None:
    """Refuses an unservable family, one with a ``weight_sync_refusal``, a stock tree whose experts or spelling no engine
    layout covers (:func:`_reject_stock_tree`), and one missing a buffer the push must carry."""
    client_cls = resolve_weight_sync_client(backend)
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    _reject_unservable_model_types(config, backend, client_cls)
    families = _named_families(model, ep_layers)
    _reject_refused_families(families, client_cls, adapter_sync=adapter_sync)
    if not ep_layers:
        _reject_stock_tree(
            config, sorted({cls.__name__ for _where, cls in families}), client_cls, adapter_sync=adapter_sync
        )
    for where, layer in ep_layers.items():
        for attr in _engine_loaded_buffer_attrs(layer, config):
            try:
                _engine_loaded_buffer(layer, attr)
            except AttributeError as missing:
                raise ValueError(
                    f"{type(layer).__name__} (at {where!r}) declares the buffer {attr!r} the weight sync must carry, "
                    f"but the layer holds none: the family moved or renamed it upstream, and {client_cls.ENGINE_RELEASE} "
                    f"would keep a value the trainer does not route with. Update {layer.FAMILY.model_types[0]}'s "
                    f"engine_loaded_buffers."
                ) from missing
    _warn_on_a_bias_the_engine_drops(ep_layers, client_cls, config)


def _warn_on_a_bias_the_engine_drops(ep_layers: dict[str, EPMoELayerBase], client_cls, config) -> None:
    """COLLECTIVE for a sharded slot. A checkpoint trained with bias balancing routes on its bias here while this engine
    never loads it, a systematic difference on every prompt. A warning, since ``routing_replay: rollout`` closes it."""
    if not client_cls.DROPPED_BALANCING_BIAS_MODEL_TYPES & set(config_model_types(config)):
        return
    carrying = 0
    for layer in ep_layers.values():
        slots = (resolve_balancing_slot(layer, attr) for attr in layer.FAMILY.balancing_slot.attrs)
        slot = next((slot for slot in slots if slot is not None), None)
        carrying += slot is not None and bool(materialize_dtensor(getattr(*slot)).any())
    if carrying and is_global_main_process():
        logger.warning(
            f"{carrying} MoE layers of this checkpoint hold a nonzero router bias, and {client_cls.ENGINE_RELEASE}'s "
            f"loader drops it: the trainer routes on the bias and the engine does not, a systematic gap on every "
            f"prompt rather than rounding noise. Set routing_replay: rollout, so the update trains through the "
            f"engine's selection."
        )


def _reject_balancing_state(model: torch.nn.Module) -> None:
    """Refuse enabled bias-update balancing state: the payload is parameters, plus the buffers a family declares at
    the value they loaded with, and no bias that moves between pushes."""
    # Enabled state, not the mode string, which the shipped scripts downgrade first; Zaya's native buffer is
    # neither adopted nor transient.
    balancing = sorted(
        {
            type(m).__name__
            for m in iter_balancing_routers(model)
            if getattr(m, NATIVE_BALANCING_BIAS_ADOPTED_ATTR, False) or is_transient_balancing_router(m)
        }
    )
    if balancing:
        raise ValueError(
            f"router bias-update balancing is enabled on {', '.join(balancing)} while weight sync to an "
            f"external rollout engine is configured: the sync payload carries no bias that moves (an adopted "
            f"buffer or a transient side-buffer), so trainer routing drifts from the generator producing the "
            f"trajectories. Run weight-sync RL with "
            f"moe_balancing: none — the shipped GRPO scripts downgrade it automatically."
        )


def reject_unsyncable_model(
    model: torch.nn.Module, backend: str, precision: RolloutWeightPrecision = "bf16", *, adapter_sync: bool = False
) -> None:
    """Refuses at construction; structural, so every rank raises alike. ``adapter_sync`` pushes no base, so a refused
    family validated as an adapter on ``backend`` passes; :func:`pushes_base` holds it to its launch base."""
    ep_layers = dict(named_ep_layers(model))
    _reject_model_state(model, ep_layers)
    _reject_engine_fit(model, backend, ep_layers, adapter_sync=adapter_sync)
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    _reject_unquantizable_rollout(config, backend, precision)
    _reject_balancing_state(model)


class _HubForwarder:
    """The engine skips an unknown name silently, hence the hub keys. A tensor a reverse ``WeightConverter`` claims is
    held until :meth:`flush`, as a many-to-one revert needs all its sources."""

    def __init__(
        self,
        client: WeightSyncSender,
        model: torch.nn.Module,
        ep_layers: dict[str, EPMoELayerBase],
        peft_prefix: str | None,
        guard: DeferredRankFailure,
        fp8_plan: Fp8RolloutPlan | None = None,
        *,
        base_model: torch.nn.Module | None = None,
        conversions=None,
        renamings=None,
        converters=None,
    ):
        self._client = client
        self._guard = guard
        self._fp8_plan = fp8_plan
        self._ep_layers = ep_layers
        self._peft_prefix = peft_prefix
        self._held: dict[str, torch.Tensor] = {}
        self._held_bytes = 0
        self._model = base_transformers_model(model) if base_model is None else base_model
        if conversions is None:
            self._conversions = export_conversions(self._model)
            self._renamings, self._converters = reversed_export_transforms(self._conversions)
        else:
            self._conversions = conversions
            self._renamings, self._converters = renamings, converters
        client_cls = type(client)
        supports_owned = _client_supports_owned_cache.get(client_cls)
        if supports_owned is None:
            supports_owned = "owned" in inspect.signature(client.update_named_param).parameters
            _client_supports_owned_cache[client_cls] = supports_owned
        self._supports_owned = supports_owned
        self._streaming = False

    @property
    def has_conversions(self) -> bool:
        return bool(self._conversions)

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    def enable_streaming(self) -> None:
        self._streaming = True

    def send(self, name: str, tensor: torch.Tensor, *, bounded: bool = True, owned: bool = False) -> None:
        """``bounded=False`` for a tensor the caller keeps alive and flushes itself, whose hold adds no bytes."""
        self._guard.run(partial(self._forward, name, tensor, bounded, owned))

    def flush(self) -> None:
        self._guard.run(self._revert_held)

    def _forward(self, name: str, tensor: torch.Tensor, bounded: bool, owned: bool) -> None:
        for layer_name, layer in self._ep_layers.items():
            prefix = f"{layer_name}."
            if name.startswith(prefix):
                name = prefix + layer.FAMILY.to_hub_key(name[len(prefix) :])
                break
        if self._peft_prefix is not None:
            name = plain_peft_param_name(name, self._peft_prefix)
            if name is None:
                return
        if not self._conversions:
            self._emit(name, tensor, owned=owned)
            return
        renamed, claimed_by = rename_source_key(name, self._renamings, self._converters, reverse=True)
        if claimed_by is None:
            self._emit(renamed, tensor, owned=owned)
            return
        self._held[name] = tensor
        if not bounded:
            return
        self._held_bytes += tensor.nbytes
        if self._held_bytes > WEIGHT_SYNC_CHUNK_BYTES:
            raise RuntimeError(
                f"weight sync is holding {self._held_bytes / 2**30:.2f} GiB on the forwarding rank: "
                f"{len(self._held)} tensors up to {name!r} are claimed by a reverse WeightConverter of "
                f"{type(self._model).__name__} and cannot be sent until their sources are complete. The "
                f"held set lives on that one rank's GPU beside the gather, so it is bounded at "
                f"{WEIGHT_SYNC_CHUNK_BYTES / 2**30:.2f} GiB (HALO_WEIGHT_SYNC_CHUNK_MB) — a converter claiming "
                f"per-decoder-layer tensors needs a flush per layer, not one per gather phase."
            )

    def _revert_held(self) -> None:
        if not self._held:
            return
        held, self._held, self._held_bytes = self._held, {}, 0
        for hub_name, hub_tensor in revert_conversions(self._model, held, self._conversions).items():
            self._emit(hub_name, hub_tensor, owned=True)

    def _emit(self, hub_name: str, tensor: torch.Tensor, *, owned: bool = False) -> None:
        """Under block-FP8 rollouts a selected weight goes out as the fp8 values and scales the server stores."""
        if self._fp8_plan is None:
            if self._streaming:
                self._client.stream_named_param(hub_name, tensor, owned=owned)
            elif self._supports_owned:
                self._client.update_named_param(hub_name, tensor, owned=owned)
            else:
                self._client.update_named_param(hub_name, tensor)
            return
        for sent_name, sent in self._fp8_plan.expand(hub_name, tensor):
            # A tensor the plan made is nobody else's; one it passed through still aliases the live weight.
            is_owned = owned or (sent is not tensor)
            self._client.update_named_param(sent_name, sent, owned=is_owned)


def _send_ep_expert_weights(
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    guard: DeferredRankFailure,
    *,
    forwarding_rank: int = FORWARDING_RANK,
    compute_ready: torch.cuda.Event | None = None,
) -> None:
    """COLLECTIVE. Each layer is delivered to ``forwarding_rank`` alone, and layer k+1's gather is issued before layer k
    is forwarded (``HALO_WEIGHT_SYNC_GATHER_AHEAD`` layers ahead, 0 for strictly in turn), in one order on every rank.
    The retained assembly is the sync's largest rank-local allocation, so it runs under ``guard`` and retaining stops
    after a failure. The gather stays in step through a failed retained receive
    (:meth:`~halo.distributed.expert_parallel.moe_layer.gather.EPGatherMixin.gather_expert_tensors`)."""
    ahead = weight_sync_gather_ahead()
    layers = list(ep_layers.items())
    stream = collective_side_stream() if ahead else None
    issued: deque = deque()
    accepts_owned = isinstance(forwarder, _HubForwarder)

    def issue(index: int) -> None:
        # Only the forwarding rank needs the assembled layer, and only while it can still send it.
        retain = forwarder is not None and guard.reason is None
        layer = layers[index][1]
        # The native expert LoRA is folded here; the PEFT adapters, never on experts, fold in the dense push.
        if supports_fast_ep_gather(layer):
            gather = partial(
                start_fast_ep_gather,
                layer,
                device="cuda",
                merge_lora=True,
                retain=retain,
                dst=forwarding_rank,
                stream=stream,
                compute_ready=compute_ready,
            )
            fast = True
        else:
            gather = partial(
                layer.start_gather_expert_state_dict,
                device="cuda",
                merge_lora=True,
                retain=retain,
                dst=forwarding_rank,
                stream=stream,
            )
            fast = False
        # Guarded only where it retains: elsewhere a raise is a group-wide failure, not this rank's own.
        issued.append((fast, guard.run(gather) if retain else gather()))

    for index in range(min(ahead, len(layers))):
        issue(index)
    for index, (layer_name, _) in enumerate(layers):
        if index + ahead < len(layers):
            issue(index + ahead)
        fast, pending = issued.popleft()
        if forwarder is not None and pending is not None:
            finished = guard.run(pending.finish)
            if finished is None:
                gathered, owned_keys = None, frozenset()
            elif fast:
                gathered, owned_keys = finished
            else:
                gathered, owned_keys = finished, frozenset()
        else:
            if fast and pending is not None:
                # Order the caller stream after the side stream's reads of live param storage on non-forwarding ranks.
                pending.finish()
            gathered, owned_keys = None, frozenset()
        del pending
        if gathered:
            for param_name, param_data in gathered.items():
                # Alive in ``gathered`` until the flush below, so a hub split's hold costs nothing here; Step-3.7's
                # fused bank alone is 5.6 GiB per layer at its release shape.
                if accepts_owned:
                    forwarder.send(
                        f"{layer_name}.{param_name}", param_data, bounded=False, owned=param_name in owned_keys
                    )
                else:
                    forwarder.send(f"{layer_name}.{param_name}", param_data, bounded=False)
            # Per layer, so a hub split of these experts never outlives the next gather.
            forwarder.flush()
            del param_data  # the loop's last binding would hold one tensor through the next gather
        # Released before the next layer's gather finishes, so only the issued-ahead assemblies are alive beside it.
        del gathered


def _send_engine_loaded_buffers(
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    config,
    *,
    buffer_entries: list[tuple[str, EPMoELayerBase, str]] | None = None,
) -> None:
    """COLLECTIVE for a sharded buffer, so every rank walks them. Run before the dense push, whose flush ends the
    forwarder's holding."""
    entries = (
        buffer_entries
        if buffer_entries is not None
        else [
            (layer_name, layer, attr)
            for layer_name, layer in ep_layers.items()
            for attr in _engine_loaded_buffer_attrs(layer, config)
        ]
    )
    for layer_name, layer, attr in entries:
        buf = _engine_loaded_buffer(layer, attr)
        live_ptr = to_local(buf).untyped_storage().data_ptr()
        data = materialize_dtensor(buf)
        if forwarder is not None:
            forwarder.send(f"{layer_name}.{attr}", data, owned=(data.untyped_storage().data_ptr() != live_ptr))


def _send_dense_weights(
    model: torch.nn.Module,
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    folds: LoraFolds,
    *,
    dense_items: list[tuple[str, torch.nn.Parameter]] | None = None,
    all_dense_ids: set[int] | None = None,
    forwarding_rank: int = FORWARDING_RANK,
    guard: DeferredRankFailure | None = None,
    packed_cuts: bool = False,
    compute_ready: torch.cuda.Event | None = None,
) -> None:
    """COLLECTIVE. Coalesced ``Shard(0)`` gathers over FSDP2 DP, falling back to ``full_tensor()``, plus hand-sliced
    TP shards through their own drain; refuses a PEFT fold target the push did not send. ``packed_cuts`` (rank-uniform)
    closes the gathers where the packed vLLM buffers close."""
    items = dense_items if dense_items is not None else list(_dense_params(model, ep_layers))
    folded: set[int] = (
        all_dense_ids if all_dense_ids is not None else {id(param) for _, param in items if id(param) in folds}
    )
    stream = collective_side_stream()
    group_ends = packed_dense_cuts(items, folds) if packed_cuts else None
    for name, data, is_owned in iter_gathered_dense_weights(
        items,
        folds,
        dst=forwarding_rank,
        retain=(forwarder is not None),
        stream=stream,
        guard=guard,
        group_ends=group_ends,
        compute_ready=compute_ready,
    ):
        if forwarder is not None and data is not None:
            forwarder.send(name, data, owned=is_owned)
        del data
    _reject_unpushed_folds(model, folds, folded)

    for name, full_tensor in iter_hand_sliced_full(model):
        if forwarder is not None:
            forwarder.send(name, full_tensor, owned=True)
    if forwarder is not None:
        forwarder.flush()


def packed_dense_cuts(items: list[tuple[str, torch.nn.Parameter]], folds: LoraFolds) -> set[int] | None:
    """Where the packed vLLM buffers close over a manifest of these dense parameters alone, from their global sizes,
    so every rank cuts its gathers the same; ``None`` under LoRA folds, which the manifest may not list one to one."""
    if folds:
        return None
    return packed_group_ends([param.numel() * param.element_size() for _, param in items])


@dataclass(frozen=True)
class _StaticModelSyncTopology:
    """Per-model static weight-sync topology cached across steady-state incremental pushes (non-PEFT, no LoRA folds)
    to avoid walking thousands of submodules 6+ times per step under the Python GIL."""

    top_children_len: int
    base_model: torch.nn.Module
    model_config: object
    fsdp2_mods: tuple[torch.nn.Module, ...]
    ep_layers: dict[str, EPMoELayerBase]
    dense_items: list[tuple[str, torch.nn.Parameter]]
    has_hand_sliced: bool
    conversions: object
    renamings: object
    converters: object


_client_supports_owned_cache: dict[type, bool] = {}
_model_sync_topology_cache: weakref.WeakKeyDictionary[torch.nn.Module, _StaticModelSyncTopology] = (
    weakref.WeakKeyDictionary()
)
_streaming_manifest_cache: weakref.WeakKeyDictionary[
    torch.nn.Module, tuple[tuple[object, ...], list[tuple[str, torch.dtype, tuple[int, ...]]]]
] = weakref.WeakKeyDictionary()


def _invalidate_model_sync_caches(model: torch.nn.Module) -> None:
    _model_sync_topology_cache.pop(model, None)
    _streaming_manifest_cache.pop(model, None)


def _get_or_build_sync_topology(
    model: torch.nn.Module, *, peft: bool, fold_adapters: bool, incremental: bool
) -> tuple[_StaticModelSyncTopology | None, LoraFolds]:
    """Return cached static topology on confirmed steady-state non-PEFT incremental pushes; otherwise compute fresh."""
    if incremental and not peft and has_confirmed_sync_state(model):
        cached = _model_sync_topology_cache.get(model)
        if cached is not None and cached.top_children_len == len(model._modules):
            return cached, {}
    return None, {}


def _try_begin_streaming_update(
    sender: WeightSyncSender,
    forwarder: _HubForwarder,
    ep_layers: dict[str, EPMoELayerBase],
    dense_items: list[tuple[str, torch.nn.Parameter]],
    model: torch.nn.Module,
    model_config,
    peft_prefix: str | None,
    *,
    all_ep_layers: dict[str, EPMoELayerBase] | None = None,
    buffer_entries: list[tuple[str, EPMoELayerBase, str]] | None = None,
    has_hand_sliced: bool | None = None,
) -> None:
    """Enable overlapped multi-buffer vLLM streaming when the sender supports it and the manifest is static."""
    if forwarder.has_conversions or (hand_sliced_suffixes(model) if has_hand_sliced is None else has_hand_sliced):
        return
    checker = getattr(sender, "supports_streaming_manifest", None)
    if not (callable(checker) and checker()):
        return
    sync_device = getattr(sender, "sync_device", None)
    manifest_key: tuple[object, ...] = (
        tuple((name, id(param), tuple(param.shape), param.dtype) for name, param in dense_items),
        tuple(ep_layers.keys()),
        tuple((layer_name, attr) for layer_name, _, attr in (buffer_entries or ())),
        peft_prefix,
        sync_device,
    )
    cached_manifest = _streaming_manifest_cache.get(model)
    if cached_manifest is not None and cached_manifest[0] == manifest_key:
        manifest = cached_manifest[1]
    else:
        manifest = plan_streaming_manifest(
            ep_layers,
            dense_items,
            model_config,
            peft_prefix=peft_prefix,
            sync_device=sync_device,
            all_ep_layers=all_ep_layers,
            buffer_entries=buffer_entries,
        )
        _streaming_manifest_cache[model] = (manifest_key, manifest)
    if manifest:
        sender.begin_streaming_update(manifest)
        forwarder.enable_streaming()


def _meta_stream_context(device: torch.device | None = None):
    """Run tiny CPU-built control verdicts on ``collective_meta_stream`` so they never wait behind trailing GPU work."""
    resolved = collective_device() if device is None else device
    stream = collective_meta_stream() if resolved.type == "cuda" else None
    return torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()


def gather_and_send_weights(
    model: torch.nn.Module,
    sender: WeightSyncSender | None,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    incremental: bool = False,
) -> IncrementalSyncPlan | None:
    """COLLECTIVE. A send can fail on the forwarding rank alone, so each runs under a deferred failure: a rank raising
    mid-loop would leave every peer blocked in the next gather until the watchdog fires. The caller closes the
    update. ``fold_adapters=False`` sends the frozen base alone, for an engine that serves the adapters apart.
    ``precision="fp8_block"`` quantizes the selected weights after the adapters are folded. When ``incremental=True``
    and the same live engine session already received a confirmed push, skips parameters guaranteed unchanged."""
    peft = is_peft_model(model)
    peft_prefix = model.prefix if peft else None
    topo, folds = _get_or_build_sync_topology(model, peft=peft, fold_adapters=fold_adapters, incremental=incremental)
    # Read the shards the optimizer steps, not the unsharded copies a forward can leave registered.
    if topo is not None:
        for mod in topo.fsdp2_mods:
            mod.reshard()
    else:
        reshard_fsdp2_modules(model)
    # Record one explicit event on the compute stream right after the trailing optimizer step so the side-stream
    # gather cannot read any parameter byte before AdamW finishes, while allowing the CPU dirty-vote to run off-stream.
    compute_ready: torch.cuda.Event | None = None
    if torch.cuda.is_available():
        compute_ready = torch.cuda.Event()
        compute_ready.record(torch.cuda.current_stream())
    guard = DeferredRankFailure("weight-sync push to the rollout engine")
    if topo is not None:
        ep_layers = topo.ep_layers
        model_config = topo.model_config
        dense_items = topo.dense_items
        has_hand_sliced = topo.has_hand_sliced
        fp8_plan = Fp8RolloutPlan.for_config(model_config) if precision == "fp8_block" else None
        forwarder = (
            guard.run(
                partial(
                    _HubForwarder,
                    sender,
                    model,
                    ep_layers,
                    peft_prefix,
                    guard,
                    fp8_plan,
                    base_model=topo.base_model,
                    conversions=topo.conversions,
                    renamings=topo.renamings,
                    converters=topo.converters,
                )
            )
            if sender
            else None
        )
    else:
        # Live EP layers, not has_ep_group: ep_size==1 is still EP-wrapped.
        ep_layers = dict(named_ep_layers(model))
        base_model = base_transformers_model(model)
        model_config = getattr(base_model, "config", None)
        fp8_plan = Fp8RolloutPlan.for_config(model_config) if precision == "fp8_block" else None
        conversions = export_conversions(base_model)
        renamings, converters = reversed_export_transforms(conversions)
        forwarder = (
            guard.run(
                partial(
                    _HubForwarder,
                    sender,
                    model,
                    ep_layers,
                    peft_prefix,
                    guard,
                    fp8_plan,
                    base_model=base_model,
                    conversions=conversions,
                    renamings=renamings,
                    converters=converters,
                )
            )
            if sender
            else None
        )
        dense_items = list(_dense_params(model, ep_layers))
        # Out of place, not PEFT's merge/unmerge, whose bf16 unmerge misses the frozen base by a rounding step.
        folds = lora_fold_targets(model) if fold_adapters else {}
        has_hand_sliced = bool(hand_sliced_suffixes(model))
        if incremental and not peft and not folds:
            _model_sync_topology_cache[model] = _StaticModelSyncTopology(
                top_children_len=len(model._modules),
                base_model=base_model,
                model_config=model_config,
                fsdp2_mods=tuple(fsdp2_modules(model)),
                ep_layers=ep_layers,
                dense_items=dense_items,
                has_hand_sliced=has_hand_sliced,
                conversions=conversions,
                renamings=renamings,
                converters=converters,
            )
    all_dense_ids = {id(param) for _, param in dense_items if id(param) in folds} if folds else set()

    plan: IncrementalSyncPlan | None = None
    active_ep = ep_layers
    active_dense = dense_items
    active_buffers: list[tuple[str, EPMoELayerBase, str]] | None = None
    if incremental:
        can_incremental_on_sender = (
            fold_adapters
            and fp8_plan is None
            and not has_hand_sliced
            and forwarder is not None
            and not forwarder.has_conversions
        )
        plan = plan_incremental_sync(
            model,
            sender,
            ep_layers,
            dense_items,
            folds,
            model_config=model_config,
            peft_prefix=peft_prefix,
            incremental=fold_adapters and fp8_plan is None and not has_hand_sliced,
            can_incremental_on_sender=can_incremental_on_sender,
            forwarding_rank=FORWARDING_RANK,
        )
        active_ep = plan.dirty_ep
        active_dense = plan.dirty_dense
        active_buffers = plan.dirty_buffers
        if plan.incremental and (plan.skipped_dense or plan.skipped_ep) and is_global_main_process():
            logger.info(
                f"Incremental weight sync: sending {len(active_dense)}/{len(dense_items)} dense params "
                f"(skipped {plan.skipped_dense} unchanged) and {len(active_ep)}/{len(ep_layers)} EP layers"
            )
        if plan.incremental and not active_dense and not active_ep and not active_buffers:
            _reject_unpushed_folds(model, folds, all_dense_ids)
            with _meta_stream_context():
                guard.reject()
            return plan

    if forwarder is not None and sender is not None and fp8_plan is None:
        guard.run(
            partial(
                _try_begin_streaming_update,
                sender,
                forwarder,
                active_ep,
                active_dense,
                model,
                model_config,
                peft_prefix,
                all_ep_layers=ep_layers,
                buffer_entries=active_buffers,
                has_hand_sliced=has_hand_sliced,
            )
        )
    if sender is not None and (forwarder is None or not forwarder.is_streaming):
        # A buffered push opens on its first chunk, which must find a pre-opened update open, not mid-flight.
        join_pre_open = getattr(sender, "join_pre_open", None)
        if callable(join_pre_open):
            guard.run(join_pre_open)
    _send_ep_expert_weights(active_ep, forwarder, guard, compute_ready=compute_ready)
    _send_engine_loaded_buffers(active_ep, forwarder, model_config, buffer_entries=active_buffers)
    _send_dense_weights(
        model,
        active_ep,
        forwarder,
        folds,
        dense_items=active_dense,
        all_dense_ids=all_dense_ids,
        guard=guard,
        # The dense parameters open the streamed manifest only with no expert or engine-loaded tensor ahead of them;
        # both are rank-agreed, so every rank cuts the same.
        packed_cuts=fp8_plan is None and not active_ep and not active_buffers and not has_hand_sliced,
        compute_ready=compute_ready,
    )
    with _meta_stream_context():
        guard.reject()
    return plan


def _finish_and_close(sender: WeightSyncSender) -> None:
    """Send the tail chunk and close the engine's update, aborting it if that raises before the close."""
    try:
        sender.finish_weight_update()
    except BaseException:
        sender.abort_weight_update()
        raise


def _reject_missing_client() -> None:
    raise RuntimeError(
        "The weight-sync push reached its forwarding rank with no engine client: the gather would run and "
        "send nothing, leaving the engine serving the old weights. The client must be formed before a push "
        "(the environmental trainer's _form_weight_sync_group; online GRPO's TRL vllm_client)."
    )


def _start_early_open(sender: object) -> bool:
    """Start the client's update open ahead of the push (``start_early_open``), which group senders and other backends
    may lack; returns whether it started."""
    hook = getattr(sender, "start_early_open", None)
    return bool(hook()) if callable(hook) else False


def _sender_needs_co_load_scope(sender: WeightSyncSender) -> bool:
    """Whether ``sender`` declares any co-load groups that need narrowing over ``model.named_modules()``."""
    clients = getattr(sender, "_clients", None)
    if clients:
        return any(getattr(client, "CO_LOADED_PARAM_GROUPS", ()) for client in clients)
    if hasattr(sender, "CO_LOADED_PARAM_GROUPS"):
        return bool(sender.CO_LOADED_PARAM_GROUPS)
    return True


def _identity_read(sender: object, method: str) -> None:
    """Call a client's identity-read hook (``prefetch_engine_identity`` or ``clear_prefetched_identity``), which
    group senders and other backends may lack."""
    hook = getattr(sender, method, None)
    if callable(hook):
        hook()


def sync_weights_to_client(
    model: torch.nn.Module,
    client: WeightSyncSender | None,
    is_main: bool,
    is_tp_main: bool,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    incremental: bool = False,
    early_open: bool = False,
    _allow_rotated_retry: bool = True,
    _joined_by_caller: bool = False,
) -> None:
    """COLLECTIVE. Only the forwarding rank (global main, TP rank 0) sends; its missing ``client`` is refused on every
    rank at the close's verdict. ``early_open`` pauses the engine and opens its update while the push still plans, for
    an engine with no rollouts to pause; an update the push then sends nothing into is closed and resumed."""
    forwarding = is_main and is_tp_main
    sender = client if forwarding else None
    flush = DeferredRankFailure("weight-sync flush to the rollout engine")
    if forwarding and client is None:
        flush.run(_reject_missing_client)
    opened_early = False
    if sender is not None:
        has_pre_open = bool(getattr(sender, "has_pending_pre_open", False))
        if not has_pre_open:
            # When opening early on an idle engine, run identity verification + pause + session open on ONE background
            # thread instead of spawning a second prefetch thread that hops the GIL before the open starts.
            opened_early = early_open and _start_early_open(sender)
            if not opened_early:
                # Otherwise overlap just the engine identity read with the dirty-skip snapshot and vote.
                _identity_read(sender, "prefetch_engine_identity")
        if _sender_needs_co_load_scope(sender):
            sender.scope_co_load_groups(name for name, _ in model.named_modules())
    if not fold_adapters or precision != "bf16":
        # Non-folded base pushes or quantized pushes replace engine state outside the bf16 folded incremental baseline.
        clear_confirmed_sync_state(model)
        _invalidate_model_sync_caches(model)
    try:
        plan = gather_and_send_weights(
            model, sender, fold_adapters=fold_adapters, precision=precision, incremental=incremental
        )
    except BaseException:
        clear_confirmed_sync_state(model)
        _invalidate_model_sync_caches(model)
        # The push opened an update mid-gather, which only the forwarding rank can close.
        if sender is not None:
            _identity_read(sender, "clear_prefetched_identity")
            sender.abort_weight_update()
        raise
    # After every gather, so no peer waits in a collective, but a peer must not roll out against a paused engine.
    sent_any = plan is None or not plan.incremental or bool(plan.dirty_dense or plan.dirty_ep or plan.dirty_buffers)
    if sender is not None and (sent_any or opened_early):
        # An all-clean push into an early-opened update closes it empty: the engine keeps its weights and resumes.
        flush.run(partial(_finish_and_close, sender))
    elif sender is not None and getattr(sender, "has_pending_pre_open", False):
        # An all-clean push adopted no pre-opened update: close it so the engine serves again.
        cancel_pre_open = getattr(sender, "cancel_pre_open", None)
        if callable(cancel_pre_open):
            flush.run(cancel_pre_open)
    if sender is not None:
        # A read this sync left unconsumed is stale for the next one.
        _identity_read(sender, "clear_prefetched_identity")
    check_rotated = (
        _allow_rotated_retry and plan is not None and plan.incremental and bool(plan.skipped_dense or plan.skipped_ep)
    )
    rotated = False
    try:
        if check_rotated and dist.is_initialized() and dist.get_world_size() > 1:
            # Collapse flush error check + session rotation check into one off-stream pinned collective.
            local_failed = 1 if flush.reason is not None else 0
            local_rotated = (
                1 if (sender is not None and getattr(sender, "sync_session_id", None) != plan.start_session_id) else 0
            )
            any_failed, any_rotated = meta_stream_all_reduce_uint8([local_failed, local_rotated], op=dist.ReduceOp.MAX)
            if any_failed:
                with _meta_stream_context():
                    flush.reject()
            rotated = bool(any_rotated)
            if not rotated:
                mark_exit_barrier_joined()
        elif _joined_by_caller and not check_rotated:
            # Caller wraps this push in ``barrier_on_exit``, which joins any local flush failure in one collective.
            if flush.reason is not None:
                raise flush.exc_type(flush.reason)
        else:
            with _meta_stream_context():
                flush.reject()
            if check_rotated:
                rotated = session_rotated_during_sync(sender, plan.start_session_id)
            if not rotated:
                mark_exit_barrier_joined()
    except BaseException:
        clear_confirmed_sync_state(model)
        _invalidate_model_sync_caches(model)
        raise

    if rotated:
        if is_global_main_process():
            logger.warning(
                "Weight-sync session changed during incremental push (server restarted/reconnected); "
                "pushing full weights to bring the new engine session up to date."
            )
        clear_confirmed_sync_state(model)
        _invalidate_model_sync_caches(model)
        sync_weights_to_client(
            model,
            client,
            is_main,
            is_tp_main,
            fold_adapters=fold_adapters,
            precision=precision,
            incremental=True,
            early_open=early_open,
            _allow_rotated_retry=False,
            _joined_by_caller=_joined_by_caller,
        )
        return

    if plan is not None and fold_adapters and precision == "bf16":
        commit_session_id = getattr(sender, "sync_session_id", None) if sender is not None else "_peer"
        if commit_session_id is not None:
            record_confirmed_sync_state(model, plan.snapshot, session_id=commit_session_id)
        else:
            clear_confirmed_sync_state(model)
            _invalidate_model_sync_caches(model)


def sync_trainer_weights(
    trainer,
    client: WeightSyncSender | None,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    incremental: bool | None = None,
    idle_engine: bool = False,
) -> None:
    """COLLECTIVE. ``client`` is the caller's handle on the main process. ``idle_engine`` says no rollouts run through
    the push, so its update opens early (``HALO_WEIGHT_SYNC_EARLY_OPEN``) at no cost in generation."""
    model = unwrap_framework_wrappers(trainer.model)
    config = trainer.parallelism_config
    is_main = trainer.accelerator.is_main_process
    is_tp_main = (trainer._get_tp_rank() == 0) if config.is_tp_mode else True
    use_incremental = (fold_adapters and precision == "bf16") if incremental is None else incremental

    log_memory = env_flag("HALO_WEIGHT_SYNC_MEM_LOG")
    if log_memory:
        log_cuda_memory("weight-sync pre")

    # Every rank waits for the push to land, and a raise must not skip the barrier the peers block in.
    with barrier_on_exit(f"Weight sync at step {trainer.state.global_step}"):
        sync_weights_to_client(
            model,
            client,
            is_main,
            is_tp_main,
            fold_adapters=fold_adapters,
            precision=precision,
            incremental=use_incremental,
            early_open=idle_engine and EARLY_OPEN,
            _joined_by_caller=True,
        )

    if log_memory:
        log_cuda_memory("weight-sync post")

    logger.debug(
        f"Synced distributed weights to the rollout engine at step {trainer.state.global_step} "
        f"(ep={config.has_ep_group}, tp={config.is_tp_mode}, "
        f"expert_tp={config.is_expert_tp_mode}, peft={is_peft_model(model)})"
    )
