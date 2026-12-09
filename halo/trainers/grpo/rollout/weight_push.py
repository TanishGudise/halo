"""The trainer side of the rollout-engine weight sync: every rank gathers the EP experts, the buffers a family declares
and the dense shards, and the forwarding rank streams them under hub names, PEFT folded out of place."""

from __future__ import annotations

import inspect
import logging
import time
from collections import deque
from collections.abc import Iterable, Iterator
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
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.distributed.tensor_parallel.plain_params import hand_sliced_suffixes, iter_hand_sliced_full
from halo.env import env_flag, weight_sync_gather_ahead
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
from halo.runtime.collectives import collective_device, collective_side_stream
from halo.runtime.consensus import DeferredRankFailure, barrier_on_exit
from halo.runtime.dtensor import materialize_dtensor, to_local
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.rollout.weight_dirty_tracker import (
    IncrementalSyncPlan,
    clear_confirmed_sync_state,
    plan_incremental_sync,
    record_confirmed_sync_state,
    session_rotated_during_sync,
)
from halo.trainers.grpo.rollout.weight_gather import (
    _DENSE_GATHER_BATCH_BYTES,
    _PackedBufferSlabCursor,
    gather_layer_dense_buckets,
    globals_close_cleanly,
    iter_gathered_dense_weights,
    packed_buffer_sizes_for_manifest,
    partition_dense_by_ep_layer,
    plan_streaming_manifest,
    start_fast_ep_gather,
    supports_fast_ep_gather,
)
from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES
from halo.weight_sync.registry import resolve_weight_sync_client
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES, packed_group_ends

logger = logging.getLogger(__name__)

# The rank the push sends from: accelerate's main process, which `sync_weights_to_client` takes as the forwarding rank.
FORWARDING_RANK = 0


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
    ep_prefixes = tuple((f"{root}.", len(root) + 1, layer) for root, layer in ep_layers.items())
    for name, param in model.named_parameters():
        expert = any(
            name.startswith(prefix) and layer.is_expert_param(name[prefix_len:])
            for prefix, prefix_len, layer in ep_prefixes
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
    ):
        self._client = client
        self._guard = guard
        self._fp8_plan = fp8_plan
        self._ep_layers = ep_layers
        self._peft_prefix = peft_prefix
        self._held: dict[str, torch.Tensor] = {}
        self._held_bytes = 0
        self._model = base_transformers_model(model)
        self._conversions = export_conversions(self._model)
        self._renamings, self._converters = reversed_export_transforms(self._conversions)
        self._supports_owned = "owned" in inspect.signature(client.update_named_param).parameters
        self._streaming = False

    @property
    def has_conversions(self) -> bool:
        return bool(self._conversions)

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


def packed_dense_cuts(items: list[tuple[str, torch.nn.Parameter]], folds: LoraFolds) -> set[int] | None:
    """Rank-uniform packed buffer cut indices for a dense-only manifest; ``None`` under LoRA folds."""
    if folds:
        return None
    return packed_group_ends([param.numel() * param.element_size() for _, param in items])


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
) -> None:
    """COLLECTIVE. Coalesced ``Shard(0)`` gathers over FSDP2 DP, falling back to ``full_tensor()``, plus hand-sliced
    TP shards through their own drain; refuses a PEFT fold target the push did not send. ``packed_cuts`` (rank-uniform)
    aligns gather cuts with packed vLLM buffer boundaries for zero-copy packing."""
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


def _send_interleaved_ep_and_dense(
    model: torch.nn.Module,
    ep_layers: dict[str, EPMoELayerBase],
    dense_items: list[tuple[str, torch.nn.Parameter]],
    forwarder: _HubForwarder | None,
    folds: LoraFolds,
    model_config,
    guard: DeferredRankFailure,
    *,
    all_ep_layers: dict[str, EPMoELayerBase],
    all_dense_ids: set[int],
    peft_prefix: str | None,
    buffer_entries: list[tuple[str, EPMoELayerBase, str]] | None = None,
    forwarding_rank: int = FORWARDING_RANK,
    streaming_manifest: list[tuple[str, torch.dtype, tuple[int, ...]]] | None = None,
    packed_budget: int | None = None,
) -> None:
    """COLLECTIVE. Layer-interleaved streaming schedule aligned 1:1 to vLLM 0.32.0's packed buffer boundaries across
    all ``HALO_WEIGHT_SYNC_PACKED_MB`` values (1–4 GiB): places large global dense params first when they close
    cleanly before EP layer 0 (or at the tail otherwise so EP layers stay whole-layer aligned), coalesces per-chunk
    ``Shard(0)`` dense weights across replicated ``sinks``, and writes EP + dense tensors directly into shared
    per-buffer slabs via ``_PackedBufferSlabCursor`` for zero ``torch.cat`` copies."""
    budget = PACKED_BUFFER_BYTES if packed_budget is None else packed_budget
    resolved_buffers = (
        buffer_entries
        if buffer_entries is not None
        else [
            (layer_name, layer, attr)
            for layer_name, layer in ep_layers.items()
            for attr in _engine_loaded_buffer_attrs(layer, model_config)
        ]
    )
    partition = partition_dense_by_ep_layer(ep_layers, dense_items, resolved_buffers)
    put_globals_first = globals_close_cleanly(partition.large_global_dense, partition.extra_buffers, budget=budget)
    stream = collective_side_stream()

    slab_cursor: _PackedBufferSlabCursor | None = None
    if forwarder is not None and streaming_manifest:
        first_layer = next(iter(ep_layers.values()))
        sync_dev = next((p.device for p in first_layer.parameters()), torch.device("cuda"))
        buf_sizes = packed_buffer_sizes_for_manifest(streaming_manifest, budget=budget)
        slab_cursor = _PackedBufferSlabCursor(buf_sizes, device=sync_dev)

    def send_globals() -> None:
        if partition.large_global_dense:
            open_buf = slab_cursor is not None and slab_cursor.has_open_buffer()
            global_cuts = (
                packed_group_ends(
                    [p.numel() * p.element_size() for _, p in partition.large_global_dense], budget=budget
                )
                if not folds and not open_buf
                else None
            )
            for name, data, is_owned in iter_gathered_dense_weights(
                partition.large_global_dense,
                folds,
                dst=forwarding_rank,
                retain=(forwarder is not None),
                stream=stream,
                guard=guard,
                group_ends=global_cuts,
            ):
                if forwarder is not None and data is not None:
                    if slab_cursor is not None:
                        if slab_cursor.has_open_buffer():
                            data = slab_cursor.copy_tensor(data)
                            is_owned = True
                        else:
                            slab_cursor.skip_bytes(data.nbytes)
                    forwarder.send(name, data, owned=is_owned)
                del data

        if partition.extra_buffers:
            for layer_name, layer, attr in partition.extra_buffers:
                buf = _engine_loaded_buffer(layer, attr)
                live_ptr = to_local(buf).untyped_storage().data_ptr()
                data = materialize_dtensor(buf)
                if forwarder is not None:
                    is_owned = data.untyped_storage().data_ptr() != live_ptr
                    if slab_cursor is not None:
                        if slab_cursor.has_open_buffer():
                            data = slab_cursor.copy_tensor(data)
                            is_owned = True
                        else:
                            slab_cursor.skip_bytes(data.nbytes)
                    forwarder.send(f"{layer_name}.{attr}", data, owned=is_owned)
                del data

    if put_globals_first:
        send_globals()

    # Chunk EP layers deterministically across all ranks so pre-gathered dense buckets stay <= 1 GiB peak VRAM.
    layer_list = list(ep_layers.items())
    layer_chunks: list[list[tuple[str, EPMoELayerBase]]] = []
    cur_chunk: list[tuple[str, EPMoELayerBase]] = []
    cur_bytes = 0
    for layer_name, layer in layer_list:
        l_bytes = sum(
            param.numel() * param.dtype.itemsize
            if not hasattr(param.data, "_local_tensor")
            else int(torch.Size(param.shape).numel()) * param.dtype.itemsize
            for _, param in partition.layer_dense[layer_name]
        )
        if cur_chunk and cur_bytes + l_bytes > _DENSE_GATHER_BATCH_BYTES:
            layer_chunks.append(cur_chunk)
            cur_chunk, cur_bytes = [], 0
        cur_chunk.append((layer_name, layer))
        cur_bytes += l_bytes
    if cur_chunk:
        layer_chunks.append(cur_chunk)

    ahead = weight_sync_gather_ahead()
    ep_stream = stream if ahead else None

    for chunk in layer_chunks:
        retain_dense = forwarder is not None and guard.reason is None
        dense_buckets = gather_layer_dense_buckets(
            [(lname, partition.layer_dense[lname]) for lname, _ in chunk],
            folds,
            dst=forwarding_rank,
            retain=retain_dense,
            stream=stream,
            guard=guard,
            peft_prefix=peft_prefix,
            ep_layers=all_ep_layers,
        )
        # Materialize any per-layer engine-loaded buffers collectively and append after layer dense weights.
        for lname, _ in chunk:
            for buf_layer_name, buf_layer, attr in partition.layer_buffers[lname]:
                buf = _engine_loaded_buffer(buf_layer, attr)
                data = materialize_dtensor(buf)
                if retain_dense:
                    full_name = f"{buf_layer_name}.{attr}"
                    keep = True
                    if peft_prefix is not None:
                        hub_name = f"{buf_layer_name}.{buf_layer.FAMILY.to_hub_key(attr)}"
                        keep = plain_peft_param_name(hub_name, peft_prefix) is not None
                    if keep:
                        dense_buckets[lname].append((full_name, data))
                del data

        issued: deque = deque()

        def issue_layer(idx: int, _chunk=chunk, _buckets=dense_buckets, _issued=issued) -> None:
            retain = forwarder is not None and guard.reason is None
            lname, layer = _chunk[idx]
            prefix = _buckets.pop(lname, []) if retain else []
            layer_device = next((p.device for p in layer.parameters()), torch.device("cuda"))
            gather = partial(
                start_fast_ep_gather,
                layer,
                device=layer_device,
                merge_lora=True,
                retain=retain,
                dst=forwarding_rank,
                stream=ep_stream,
                prefix_tensors=prefix,
                slab_cursor=slab_cursor,
            )
            _issued.append(guard.run(gather) if retain else gather())
            del prefix

        for idx in range(min(ahead, len(chunk))):
            issue_layer(idx)
        for idx, (layer_name, _) in enumerate(chunk):
            if idx + ahead < len(chunk):
                issue_layer(idx + ahead)
            pending = issued.popleft()
            if forwarder is not None and pending is not None:
                finished = guard.run(pending.finish_with_prefix)
                if finished is None:
                    prefix_views, gathered, owned_keys = [], None, frozenset()
                else:
                    prefix_views, gathered, owned_keys = finished
            else:
                if pending is not None:
                    pending.finish()
                prefix_views, gathered, owned_keys = [], None, frozenset()
            del pending
            if forwarder is not None and (prefix_views or gathered):
                for pname, pview in prefix_views:
                    forwarder.send(pname, pview, bounded=False, owned=True)
                if gathered:
                    for param_name, param_data in gathered.items():
                        forwarder.send(
                            f"{layer_name}.{param_name}",
                            param_data,
                            bounded=False,
                            owned=param_name in owned_keys,
                        )
                forwarder.flush()
            del prefix_views, gathered
        dense_buckets.clear()

    if not put_globals_first:
        send_globals()

    _reject_unpushed_folds(model, folds, all_dense_ids)
    if forwarder is not None:
        forwarder.flush()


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
    interleave_dense: bool = False,
) -> list[tuple[str, torch.dtype, tuple[int, ...]]] | None:
    """Enable overlapped multi-buffer vLLM streaming when the sender supports it and the manifest is static."""
    if forwarder.has_conversions or hand_sliced_suffixes(model):
        return None
    checker = getattr(sender, "supports_streaming_manifest", None)
    if not (callable(checker) and checker()):
        return None
    manifest = plan_streaming_manifest(
        ep_layers,
        dense_items,
        model_config,
        peft_prefix=peft_prefix,
        sync_device=getattr(sender, "sync_device", None),
        all_ep_layers=all_ep_layers,
        buffer_entries=buffer_entries,
        interleave_dense=interleave_dense,
    )
    if manifest:
        sender.begin_streaming_update(manifest)
        forwarder.enable_streaming()
        return manifest
    return None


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
    # Read the shards the optimizer steps, not the unsharded copies a forward can leave registered.
    reshard_fsdp2_modules(model)
    guard = DeferredRankFailure("weight-sync push to the rollout engine")
    peft = is_peft_model(model)
    peft_prefix = model.prefix if peft else None
    # Live EP layers, not has_ep_group: ep_size==1 is still EP-wrapped.
    ep_layers = dict(named_ep_layers(model))
    model_config = getattr(base_transformers_model(model), "config", None)
    fp8_plan = Fp8RolloutPlan.for_config(model_config) if precision == "fp8_block" else None
    forwarder = (
        guard.run(partial(_HubForwarder, sender, model, ep_layers, peft_prefix, guard, fp8_plan)) if sender else None
    )
    dense_items = list(_dense_params(model, ep_layers))
    # Out of place, not PEFT's merge/unmerge, whose bf16 unmerge misses the frozen base by a rounding step.
    folds = lora_fold_targets(model) if fold_adapters else {}
    all_dense_ids = {id(param) for _, param in dense_items if id(param) in folds}

    plan: IncrementalSyncPlan | None = None
    active_ep = ep_layers
    active_dense = dense_items
    active_buffers: list[tuple[str, EPMoELayerBase, str]] | None = None
    if incremental:
        can_incremental_on_sender = (
            fold_adapters
            and fp8_plan is None
            and not hand_sliced_suffixes(model)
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
            incremental=fold_adapters and fp8_plan is None and not hand_sliced_suffixes(model),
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
            guard.reject()
            return plan

    can_interleave = bool(active_ep) and fp8_plan is None and not hand_sliced_suffixes(model)
    interleaved_streaming = False
    streaming_manifest: list[tuple[str, torch.dtype, tuple[int, ...]]] | None = None
    if forwarder is not None and sender is not None and fp8_plan is None:
        streaming_manifest = guard.run(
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
                interleave_dense=can_interleave,
            )
        )
        interleaved_streaming = bool(streaming_manifest) and can_interleave
    if sender is not None and streaming_manifest is None:
        # A buffered push opens on its first chunk, which must find a pre-opened update open, not mid-flight.
        join_pre_open = getattr(sender, "join_pre_open", None)
        if callable(join_pre_open):
            guard.run(join_pre_open)

    if can_interleave and dist.is_initialized() and dist.get_world_size() > 1:
        flag = torch.tensor([1 if interleaved_streaming else 0], dtype=torch.uint8, device=collective_device())
        dist.broadcast(flag, src=FORWARDING_RANK)
        interleaved_streaming = bool(flag.item())

    if interleaved_streaming:
        _send_interleaved_ep_and_dense(
            model,
            active_ep,
            active_dense,
            forwarder,
            folds,
            model_config,
            guard,
            all_ep_layers=ep_layers,
            all_dense_ids=all_dense_ids,
            peft_prefix=peft_prefix,
            buffer_entries=active_buffers,
            streaming_manifest=streaming_manifest,
        )
    else:
        _send_ep_expert_weights(active_ep, forwarder, guard)
        _send_engine_loaded_buffers(active_ep, forwarder, model_config, buffer_entries=active_buffers)
        _send_dense_weights(
            model,
            active_ep,
            forwarder,
            folds,
            dense_items=active_dense,
            all_dense_ids=all_dense_ids,
            guard=guard,
            # Align dense FSDP2 gathers to packed vLLM buffer cuts when dense params open the manifest.
            packed_cuts=fp8_plan is None and not active_ep and not active_buffers and not hand_sliced_suffixes(model),
        )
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


def _sender_needs_co_load_scope(sender: object) -> bool:
    clients = getattr(sender, "_clients", None)
    if clients is not None:
        return any(_sender_needs_co_load_scope(client) for client in clients)
    members = getattr(sender, "_members", None)
    if members is not None:
        return any(_sender_needs_co_load_scope(member) for member in members)
    return bool(getattr(sender, "CO_LOADED_PARAM_GROUPS", ()))


def sync_weights_to_client(
    model: torch.nn.Module,
    client: WeightSyncSender | None,
    is_main: bool,
    is_tp_main: bool,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    incremental: bool = False,
    _allow_rotated_retry: bool = True,
) -> None:
    """COLLECTIVE. Only the forwarding rank (global main, TP rank 0) sends; its missing ``client`` is refused on every
    rank at the close's verdict."""
    forwarding = is_main and is_tp_main
    sender = client if forwarding else None
    flush = DeferredRankFailure("weight-sync flush to the rollout engine")
    if forwarding and client is None:
        flush.run(_reject_missing_client)
    clear_prefetched = getattr(sender, "clear_prefetched_identity", None) if sender is not None else None
    if sender is not None:
        # Overlap a fresh engine identity HTTP probe (GET /server_info) with FSDP2 reshard + dirty snapshot + consensus.
        prefetch = getattr(sender, "prefetch_engine_identity", None)
        # A pre-opened update already read the engine's identity before its pause.
        if callable(prefetch) and not getattr(sender, "has_pending_pre_open", False):
            prefetch()
        if _sender_needs_co_load_scope(sender):
            sender.scope_co_load_groups(name for name, _ in model.named_modules())
    if not fold_adapters or precision != "bf16":
        # Non-folded base pushes or quantized pushes replace engine state outside the bf16 folded incremental baseline.
        clear_confirmed_sync_state(model)
    t_sync_start = time.perf_counter()
    try:
        try:
            plan = gather_and_send_weights(
                model, sender, fold_adapters=fold_adapters, precision=precision, incremental=incremental
            )
        except BaseException:
            clear_confirmed_sync_state(model)
            # The push opened an update mid-gather, which only the forwarding rank can close.
            if sender is not None:
                sender.abort_weight_update()
            raise
        trainer_gather_ms = (time.perf_counter() - t_sync_start) * 1000.0
        # After every gather, so no peer waits in a collective, but a peer must not roll out against a paused engine.
        sent_any = (
            plan is None or not plan.incremental or bool(plan.dirty_dense or plan.dirty_ep or plan.dirty_buffers)
        )
        if sender is not None and sent_any:
            t_finish_start = time.perf_counter()
            flush.run(partial(_finish_and_close, sender))
            finish_wall_ms = (time.perf_counter() - t_finish_start) * 1000.0
        else:
            finish_wall_ms = 0.0
            # A push that sent nothing adopted no pre-opened update: close it so the engine serves again.
            cancel_pre_open = getattr(sender, "cancel_pre_open", None)
            if callable(cancel_pre_open):
                flush.run(cancel_pre_open)
        try:
            flush.reject()
        except BaseException:
            clear_confirmed_sync_state(model)
            raise
    finally:
        # Discard any unconsumed identity prefetch so a later push can never read a stale launch id across a restart.
        if callable(clear_prefetched):
            clear_prefetched()

    if sender is not None and sent_any:
        total_ms = (time.perf_counter() - t_sync_start) * 1000.0
        timings = getattr(sender, "last_push_timings", None)
        if isinstance(timings, dict):
            server_load_ms = timings.get("server_load_ms", 0.0)
            open_ms = timings.get("open_ms", 0.0)
            open_wait_ms = timings.get("open_wait_ms", 0.0)
            pre_opened = bool(timings.get("pre_opened", 0.0))
            overlap_rpc_ms = timings.get("overlap_rpc_ms", 0.0)
            producer_wait_ms = timings.get("producer_wait_ms", 0.0)
            sender_wait_ms = timings.get("sender_wait_ms", 0.0)
            session_close_ms = timings.get("session_close_ms", 0.0)
            resume_ms = timings.get("resume_ms", 0.0)
            logger.info(
                f"Weight sync phases (total={total_ms:.1f}ms): "
                f"trainer_gather={trainer_gather_ms:.1f}ms (producer_wait={producer_wait_ms:.1f}ms), "
                f"server_load={server_load_ms:.1f}ms (open={open_ms:.1f}ms{' pre-opened' if pre_opened else ''}, "
                f"open_wait={open_wait_ms:.1f}ms, overlap_rpc={overlap_rpc_ms:.1f}ms, "
                f"sender_wait={sender_wait_ms:.1f}ms), "
                f"session_close={session_close_ms:.1f}ms, "
                f"resume={resume_ms:.1f}ms"
            )
        else:
            logger.info(
                f"Weight sync phases (total={total_ms:.1f}ms): "
                f"trainer_gather={trainer_gather_ms:.1f}ms, "
                f"server_load=0.0ms, session_close={finish_wall_ms:.1f}ms, resume=0.0ms"
            )

    if (
        _allow_rotated_retry
        and plan is not None
        and plan.incremental
        and (plan.skipped_dense or plan.skipped_ep)
        and session_rotated_during_sync(sender, plan.start_session_id)
    ):
        if is_global_main_process():
            logger.warning(
                "Weight-sync session changed during incremental push (server restarted/reconnected); "
                "pushing full weights to bring the new engine session up to date."
            )
        clear_confirmed_sync_state(model)
        sync_weights_to_client(
            model,
            client,
            is_main,
            is_tp_main,
            fold_adapters=fold_adapters,
            precision=precision,
            incremental=True,
            _allow_rotated_retry=False,
        )
        return

    if plan is not None and fold_adapters and precision == "bf16":
        commit_session_id = getattr(sender, "sync_session_id", None) if sender is not None else "_peer"
        if commit_session_id is not None:
            record_confirmed_sync_state(model, plan.snapshot, session_id=commit_session_id)
        else:
            clear_confirmed_sync_state(model)


def sync_trainer_weights(
    trainer,
    client: WeightSyncSender | None,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    incremental: bool | None = None,
) -> None:
    """COLLECTIVE. ``client`` is the caller's handle on the main process."""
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
        )

    if log_memory:
        log_cuda_memory("weight-sync post")

    logger.debug(
        f"Synced distributed weights to the rollout engine at step {trainer.state.global_step} "
        f"(ep={config.has_ep_group}, tp={config.is_tp_mode}, "
        f"expert_tp={config.is_expert_tp_mode}, peft={is_peft_model(model)})"
    )
