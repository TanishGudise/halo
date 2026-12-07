"""Model-agnostic incremental weight-sync tracking: detects parameters unchanged since the last confirmed push to the
same live engine session so untouched sub-towers (e.g. vision towers during text-only RL) are skipped bit-identically.
Assumes in-place updates advance ``_version`` (all optimizers/ATen ops do); call ``clear_confirmed_sync_state`` after
any out-of-band ``.data`` write."""

from __future__ import annotations

import logging
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model, plain_peft_param_name
from halo.models.peft_adapters import LoraFolds
from halo.runtime.collectives import collective_device
from halo.runtime.dtensor import to_local
from halo.weight_sync.clients.base import GroupMembershipLost

logger = logging.getLogger(__name__)

TensorFingerprint = tuple[int, int, int, tuple[int, ...], torch.dtype]
BufferEntry = tuple[str, EPMoELayerBase, str]


@dataclass(frozen=True)
class ModelWeightSnapshot:
    """Rank-local version/storage fingerprints of every parameter, PEFT adapter, and EP buffer a sync covers."""

    dense_keys: tuple[str, ...]
    ep_keys: tuple[str, ...]
    buffer_keys: tuple[tuple[str, str], ...]
    dense: dict[str, TensorFingerprint]
    folds: dict[str, tuple[object, ...]]
    ep_layers: dict[str, tuple[object, ...] | None]
    buffers: dict[tuple[str, str], TensorFingerprint]


@dataclass(frozen=True)
class _ConfirmedSyncState:
    session_id: object
    snapshot: ModelWeightSnapshot


@dataclass(frozen=True)
class IncrementalSyncPlan:
    """Agreed across all ranks before gathering: which dense params, EP layers, and EP buffers must be pushed."""

    incremental: bool
    dirty_dense: list[tuple[str, torch.nn.Parameter]]
    dirty_ep: dict[str, EPMoELayerBase]
    dirty_buffers: list[BufferEntry]
    skipped_dense: int
    skipped_ep: int
    snapshot: ModelWeightSnapshot
    start_session_id: object


@dataclass(frozen=True)
class _StaticSyncLayout:
    """Cached per-model hub naming and atomic-reload-group layout; invalidated if parameter structure changes."""

    key: tuple[tuple[str, ...], tuple[str, ...], tuple[tuple[str, str], ...], str | None]
    combined_hub_names: tuple[str | None, ...]
    combined_group_keys: tuple[str | None, ...]
    emitted_dense_total: int
    coload_key: tuple[tuple[str, ...], ...] = ()
    members_by_coload: tuple[tuple[int, ...], ...] = ()


# Lowercase mutable module state: model -> last confirmed sync state / static layout cache on this rank.
_confirmed_sync_state: weakref.WeakKeyDictionary[torch.nn.Module, _ConfirmedSyncState] = weakref.WeakKeyDictionary()
_static_sync_layout: weakref.WeakKeyDictionary[torch.nn.Module, _StaticSyncLayout] = weakref.WeakKeyDictionary()


def clear_confirmed_sync_state(model: torch.nn.Module) -> None:
    """Drop any confirmed incremental sync state for ``model``, forcing a 100% full push on the next sync."""
    _confirmed_sync_state.pop(model, None)
    _static_sync_layout.pop(model, None)


def record_confirmed_sync_state(model: torch.nn.Module, snapshot: ModelWeightSnapshot, *, session_id: object) -> None:
    """Commit ``snapshot`` for ``model`` after the engine confirmed closing the update for ``session_id``."""
    _confirmed_sync_state[model] = _ConfirmedSyncState(session_id=session_id, snapshot=snapshot)


def _tensor_fingerprint(tensor: torch.Tensor) -> TensorFingerprint:
    local = to_local(tensor.detach())
    return (tensor._version, local._version, local.data_ptr(), tuple(tensor.shape), tensor.dtype)


def _fold_fingerprint(layers: Sequence[object]) -> tuple[object, ...]:
    """Fingerprint every non-base adapter tensor and active/merged/scaling config feeding a PEFT fold target."""
    entries: list[object] = []
    for layer in layers:
        base_ids = {id(param) for param in layer.get_base_layer().parameters()}
        adapter_fps = tuple(
            (name, _tensor_fingerprint(param), param.grad is not None)
            for name, param in layer.named_parameters()
            if id(param) not in base_ids
        )
        active = tuple(layer.active_adapters)
        merged = tuple(layer.merged_adapters)
        scalings = tuple((name, layer.scaling.get(name)) for name in active)
        entries.append((adapter_fps, active, merged, scalings))
    return tuple(entries)


def _ep_buffer_attrs(layer: EPMoELayerBase, config) -> tuple[str, ...]:
    family = getattr(layer, "FAMILY", None)
    buffers = getattr(family, "engine_loaded_buffers", None)
    return buffers.attrs if buffers is not None and get_config_field(config, buffers.config_flag, False) else ()


def _ep_buffer_tensor(layer: EPMoELayerBase, attr: str) -> torch.Tensor:
    owner, _, leaf = attr.rpartition(".")
    buffer = getattr(layer.get_submodule(owner), leaf)
    if not isinstance(buffer, torch.Tensor) or isinstance(buffer, torch.nn.Parameter):
        raise AttributeError(f"{attr!r} is {type(buffer).__name__}, not a buffer")
    return buffer


def _ep_layer_fingerprint(layer: EPMoELayerBase) -> tuple[object, ...] | None:
    if not hasattr(layer, "expert_named_params") or getattr(layer, "FAMILY", None) is None:
        return None
    return tuple(
        (attr, _tensor_fingerprint(param), param.grad is not None) for attr, param in layer.expert_named_params()
    )


def _all_buffer_entries(ep_layers: Mapping[str, EPMoELayerBase], model_config) -> list[BufferEntry]:
    return [
        (layer_name, layer, attr)
        for layer_name, layer in ep_layers.items()
        for attr in _ep_buffer_attrs(layer, model_config)
    ]


def capture_model_snapshot(
    ep_layers: Mapping[str, EPMoELayerBase],
    dense_items: Sequence[tuple[str, torch.nn.Parameter]],
    folds: LoraFolds,
    model_config,
) -> tuple[ModelWeightSnapshot, list[BufferEntry]]:
    """Capture rank-local fingerprints of every dense param, active PEFT fold, EP layer, and EP buffer."""
    dense_keys = tuple(name for name, _ in dense_items)
    ep_keys = tuple(ep_layers.keys())
    buffer_entries = _all_buffer_entries(ep_layers, model_config)
    buffer_keys = tuple((layer_name, attr) for layer_name, _, attr in buffer_entries)
    dense_fps = {name: _tensor_fingerprint(param) for name, param in dense_items}
    fold_fps = {name: _fold_fingerprint(folds[id(param)]) for name, param in dense_items if id(param) in folds}
    ep_fps = {layer_name: _ep_layer_fingerprint(layer) for layer_name, layer in ep_layers.items()}
    buf_fps = {
        (layer_name, attr): _tensor_fingerprint(_ep_buffer_tensor(layer, attr))
        for layer_name, layer, attr in buffer_entries
    }
    return (
        ModelWeightSnapshot(
            dense_keys=dense_keys,
            ep_keys=ep_keys,
            buffer_keys=buffer_keys,
            dense=dense_fps,
            folds=fold_fps,
            ep_layers=ep_fps,
            buffers=buf_fps,
        ),
        buffer_entries,
    )


def _hub_dense_name(
    name: str,
    ep_layers: Mapping[str, EPMoELayerBase],
    peft_prefix: str | None,
) -> str | None:
    """Resolve ``name`` to the hub key ``_HubForwarder`` emits, or ``None`` for dropped PEFT adapter tensors."""
    hub_name = name
    for layer_name, layer in ep_layers.items():
        prefix = f"{layer_name}."
        if hub_name.startswith(prefix):
            family = getattr(layer, "FAMILY", None)
            if family is not None:
                hub_name = prefix + family.to_hub_key(hub_name[len(prefix) :])
            break
    if peft_prefix is not None:
        return plain_peft_param_name(hub_name, peft_prefix)
    return hub_name


def _hub_buffer_name(layer_name: str, layer: EPMoELayerBase, attr: str, peft_prefix: str | None) -> str | None:
    family = getattr(layer, "FAMILY", None)
    rel = family.to_hub_key(attr) if family is not None else attr
    hub_name = f"{layer_name}.{rel}"
    if peft_prefix is not None:
        return plain_peft_param_name(hub_name, peft_prefix)
    return hub_name


def _module_list_ancestors(model: torch.nn.Module) -> set[str]:
    """Every module path in ``model`` that is or contains a ``ModuleList`` (e.g. ``model``, ``model.language_model``).
    Prevents top-level containers from collapsing unrelated siblings like ``embed_tokens`` and ``norm``."""
    ancestors: set[str] = {"", "model"}
    for path, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList):
            ancestors.add(path)
            parts = path.split(".")
            for depth in range(1, len(parts)):
                ancestors.add(".".join(parts[:depth]))
    return ancestors


def _atomic_reload_group_key(hub_name: str, container_paths: set[str]) -> str:
    """Reload unit so vLLM's layerwise reload never sees a partial fused layer (e.g. ``q_proj`` without ``k_proj``
    in ``qkv_proj``, ``gate_proj`` without ``up_proj`` in ``gate_up_proj``, 3-level attention projections, or a subset
    of unfused routed experts)."""
    parts = hub_name.split(".")
    if len(parts) <= 1:
        return hub_name
    for idx, part in enumerate(parts[:-1]):
        if part == "experts":
            return ".".join(parts[: idx + 1])
    # Inside any numbered layer block (``...layers.<N>.<subblock>.*``), group by ``...layers.<N>.<subblock>`` so
    # both 2-level (``self_attn.q_proj.weight``) and 3-level (``self_attn.q_proj.linear.weight``) projections stay
    # atomic while keeping direct layer children (``input_layernorm.weight``) independent.
    for idx in range(len(parts) - 3, -1, -1):
        if parts[idx].isdigit():
            return ".".join(parts[: idx + 2])
    if len(parts) >= 3:
        grandparent = ".".join(parts[:-2])
        if grandparent not in container_paths:
            return grandparent
    return ".".join(parts[:-1])


def _build_members_by_coload(
    hub_names: Sequence[str | None],
    co_load_groups: Sequence[Sequence[str]],
) -> tuple[tuple[int, ...], ...]:
    if not co_load_groups:
        return ()
    members: dict[tuple[int, str], list[int]] = {}
    for idx, hub_name in enumerate(hub_names):
        if hub_name is None:
            continue
        for group_idx, suffixes in enumerate(co_load_groups):
            for suffix in suffixes:
                if hub_name == suffix or hub_name.endswith("." + suffix):
                    prefix = hub_name[: len(hub_name) - len(suffix)]
                    members.setdefault((group_idx, prefix), []).append(idx)
                    break
    return tuple(tuple(indices) for indices in members.values() if len(indices) > 1)


def _get_static_sync_layout(
    model: torch.nn.Module,
    ep_layers: Mapping[str, EPMoELayerBase],
    dense_items: Sequence[tuple[str, torch.nn.Parameter]],
    buffer_entries: Sequence[BufferEntry],
    snapshot: ModelWeightSnapshot,
    peft_prefix: str | None,
    co_load_groups: tuple[tuple[str, ...], ...],
) -> _StaticSyncLayout:
    key = (snapshot.dense_keys, snapshot.ep_keys, snapshot.buffer_keys, peft_prefix)
    cached = _static_sync_layout.get(model)
    if cached is not None and cached.key == key:
        if cached.coload_key == co_load_groups:
            return cached
        updated = _StaticSyncLayout(
            key=cached.key,
            combined_hub_names=cached.combined_hub_names,
            combined_group_keys=cached.combined_group_keys,
            emitted_dense_total=cached.emitted_dense_total,
            coload_key=co_load_groups,
            members_by_coload=_build_members_by_coload(cached.combined_hub_names, co_load_groups),
        )
        _static_sync_layout[model] = updated
        return updated

    base = base_transformers_model(model)
    containers = _module_list_ancestors(base)
    dense_hub_names = [_hub_dense_name(name, ep_layers, peft_prefix) for name, _ in dense_items]
    buf_hub_names = [
        _hub_buffer_name(layer_name, layer, attr, peft_prefix) for layer_name, layer, attr in buffer_entries
    ]
    combined_hub_names = (*dense_hub_names, *buf_hub_names)
    combined_group_keys = tuple(
        _atomic_reload_group_key(hub_name, containers) if hub_name is not None else None
        for hub_name in combined_hub_names
    )
    layout = _StaticSyncLayout(
        key=key,
        combined_hub_names=combined_hub_names,
        combined_group_keys=combined_group_keys,
        emitted_dense_total=sum(1 for hub_name in dense_hub_names if hub_name is not None),
        coload_key=co_load_groups,
        members_by_coload=_build_members_by_coload(combined_hub_names, co_load_groups),
    )
    _static_sync_layout[model] = layout
    return layout


def _expand_dirty_closure(
    hub_names: Sequence[str | None],
    group_keys: Sequence[str | None],
    dirty: list[int],
    co_load_groups: Sequence[Sequence[str]],
    *,
    members_by_coload: Sequence[Sequence[int]] | None = None,
) -> list[int]:
    """Run atomic-reload-group and ``CO_LOADED_PARAM_GROUPS`` dirty propagation to a fixed point."""
    coload_sets = (
        members_by_coload if members_by_coload is not None else _build_members_by_coload(hub_names, co_load_groups)
    )
    expanded = [flag if hub_name is not None else 0 for flag, hub_name in zip(dirty, hub_names, strict=True)]
    while True:
        changed = False
        dirty_groups = {key for key, flag in zip(group_keys, expanded, strict=True) if flag and key is not None}
        for idx, key in enumerate(group_keys):
            if not expanded[idx] and key is not None and key in dirty_groups:
                expanded[idx] = 1
                changed = True
        for indices in coload_sets:
            if any(expanded[i] for i in indices):
                for i in indices:
                    if not expanded[i]:
                        expanded[i] = 1
                        changed = True
        if not changed:
            return expanded


def _sender_co_load_groups(sender: object | None) -> tuple[tuple[str, ...], ...]:
    if sender is None:
        return ()
    groups = getattr(sender, "_co_load_groups", None)
    if groups:
        return tuple(groups)
    # WeightSyncPool holds its clients in ``_clients``; inspect the first client when present.
    clients = getattr(sender, "_clients", None)
    if clients:
        first_groups = getattr(clients[0], "_co_load_groups", None) or getattr(
            clients[0], "CO_LOADED_PARAM_GROUPS", ()
        )
        if first_groups:
            return tuple(first_groups)
    return tuple(getattr(sender, "CO_LOADED_PARAM_GROUPS", ()) or ())


def _sender_session_is_verified_live(sender: object) -> bool:
    """Check whether an all-clean push can safely skip opening an engine update without missing a silent restart."""
    clients = getattr(sender, "_clients", None)
    if clients is not None:
        return bool(clients) and all(_sender_session_is_verified_live(client) for client in clients)
    members = getattr(sender, "_members", None)
    if members is not None:
        return bool(members) and all(_sender_session_is_verified_live(member) for member in members)
    if getattr(sender, "PROBES_GROUP_MEMBERSHIP", False) and not getattr(sender, "REPORTS_INSTANCE_ID", False):
        # Engines without an instance id only reveal a restart once an update session opens.
        return False
    if (
        getattr(sender, "REPORTS_INSTANCE_ID", False)
        and hasattr(sender, "_group_instance")
        and sender._group_instance is None
    ):
        # Unread instance id makes verify_engine_identity() a no-op, so it cannot rule out a silent restart.
        return False
    verify = getattr(sender, "verify_engine_identity", None)
    if callable(verify):
        try:
            verify()
        except (GroupMembershipLost, Exception):
            # Never raise rank-locally ahead of the collective noop vote; fall back to the guarded full sync.
            return False
    return True


def plan_incremental_sync(
    model: torch.nn.Module,
    sender: object | None,
    ep_layers: dict[str, EPMoELayerBase],
    dense_items: list[tuple[str, torch.nn.Parameter]],
    folds: LoraFolds,
    *,
    model_config,
    peft_prefix: str | None,
    incremental: bool,
    can_incremental_on_sender: bool,
    forwarding_rank: int,
) -> IncrementalSyncPlan:
    """COLLECTIVE. Compute a rank-identical incremental sync plan; falls back to 100% full push on initial sync,
    session change, restart, non-bf16/unfolded push, conversions, or any rank mismatch."""
    snapshot, buffer_entries = capture_model_snapshot(ep_layers, dense_items, folds, model_config)
    start_session_id = getattr(sender, "sync_session_id", None) if sender is not None else None
    prev = _confirmed_sync_state.get(model)
    local_ready = (
        incremental
        and prev is not None
        and prev.snapshot.dense_keys == snapshot.dense_keys
        and prev.snapshot.ep_keys == snapshot.ep_keys
        and prev.snapshot.buffer_keys == snapshot.buffer_keys
    )
    if sender is not None:
        local_ready = (
            local_ready
            and can_incremental_on_sender
            and start_session_id is not None
            and prev is not None
            and prev.session_id == start_session_id
        )

    co_load_groups = _sender_co_load_groups(sender)
    # flags[0]: any rank requires full push; flags[1]: forwarding rank carries CO_LOADED_PARAM_GROUPS.
    flags: list[int] = [0 if local_ready else 1, 1 if co_load_groups else 0]
    if local_ready and prev is not None:
        prev_dense = prev.snapshot.dense
        prev_folds = prev.snapshot.folds
        for name, param in dense_items:
            dirty = (
                param.grad is not None
                or snapshot.dense[name] != prev_dense[name]
                or snapshot.folds.get(name) != prev_folds.get(name)
            )
            flags.append(1 if dirty else 0)
        prev_ep = prev.snapshot.ep_layers
        for layer_name in snapshot.ep_keys:
            current_ep = snapshot.ep_layers[layer_name]
            dirty = current_ep is None or current_ep != prev_ep[layer_name]
            flags.append(1 if dirty else 0)
        prev_bufs = prev.snapshot.buffers
        for buf_key in snapshot.buffer_keys:
            flags.append(1 if snapshot.buffers[buf_key] != prev_bufs[buf_key] else 0)
    else:
        flags.extend([1] * (len(dense_items) + len(ep_layers) + len(buffer_entries)))

    distributed = dist.is_initialized() and dist.get_world_size() > 1
    if distributed:
        flag_tensor = torch.tensor(flags, dtype=torch.uint8, device=collective_device())
        dist.all_reduce(flag_tensor, op=dist.ReduceOp.MAX)
        flags = flag_tensor.tolist()

    if flags[0] != 0:
        return IncrementalSyncPlan(
            incremental=False,
            dirty_dense=dense_items,
            dirty_ep=ep_layers,
            dirty_buffers=buffer_entries,
            skipped_dense=0,
            skipped_ep=0,
            snapshot=snapshot,
            start_session_id=start_session_id,
        )

    has_coload = flags[1] != 0
    dense_end = 2 + len(dense_items)
    ep_end = dense_end + len(ep_layers)
    dense_dirty = flags[2:dense_end]
    ep_dirty = flags[dense_end:ep_end]
    buf_dirty = flags[ep_end:]

    # Any dirty EP layer also marks its engine-loaded buffers dirty so layerwise reload never sees partial buffers.
    ep_dirty_names = {layer_name for layer_name, flag in zip(snapshot.ep_keys, ep_dirty, strict=True) if flag}
    buf_dirty = [
        1 if (flag or layer_name in ep_dirty_names) else 0
        for (layer_name, _, _), flag in zip(buffer_entries, buf_dirty, strict=True)
    ]

    # Run atomic-group + co-load fixed-point closure jointly over dense params and EP buffers so co-located pairs
    # (such as ``gate.weight`` beside ``gate.expert_bias`` on vLLM's ``GateLinear``) always push together.
    # When no sender declares ``CO_LOADED_PARAM_GROUPS`` (e.g. vLLM), every rank holds identical inputs and computes
    # the exact closure locally without a second collective.
    layout = _get_static_sync_layout(
        model,
        ep_layers,
        dense_items,
        buffer_entries,
        snapshot,
        peft_prefix,
        co_load_groups if (sender is not None or not distributed) else (),
    )
    combined_dirty = [*dense_dirty, *buf_dirty]
    if not has_coload:
        combined_dirty = _expand_dirty_closure(
            layout.combined_hub_names,
            layout.combined_group_keys,
            combined_dirty,
            (),
            members_by_coload=(),
        )
    else:
        if sender is not None or not distributed:
            combined_dirty = _expand_dirty_closure(
                layout.combined_hub_names,
                layout.combined_group_keys,
                combined_dirty,
                co_load_groups,
                members_by_coload=layout.members_by_coload,
            )
        if distributed and combined_dirty:
            combined_tensor = torch.tensor(combined_dirty, dtype=torch.uint8, device=collective_device())
            dist.broadcast(combined_tensor, src=forwarding_rank)
            combined_dirty = combined_tensor.tolist()

    n_dense = len(dense_items)
    dense_dirty = combined_dirty[:n_dense]
    buf_dirty = combined_dirty[n_dense:]

    dirty_dense = [item for item, flag in zip(dense_items, dense_dirty, strict=True) if flag]
    dirty_ep = {name: layer for (name, layer), flag in zip(ep_layers.items(), ep_dirty, strict=True) if flag}
    dirty_buffers = [entry for entry, flag in zip(buffer_entries, buf_dirty, strict=True) if flag]

    if not dirty_dense and not dirty_ep and not dirty_buffers:
        noop_ok = 1 if (sender is None or _sender_session_is_verified_live(sender)) else 0
        if distributed:
            noop_tensor = torch.tensor([noop_ok], dtype=torch.uint8, device=collective_device())
            dist.all_reduce(noop_tensor, op=dist.ReduceOp.MIN)
            noop_ok = int(noop_tensor.item())
        if not noop_ok:
            return IncrementalSyncPlan(
                incremental=False,
                dirty_dense=dense_items,
                dirty_ep=ep_layers,
                dirty_buffers=buffer_entries,
                skipped_dense=0,
                skipped_ep=0,
                snapshot=snapshot,
                start_session_id=start_session_id,
            )

    return IncrementalSyncPlan(
        incremental=True,
        dirty_dense=dirty_dense,
        dirty_ep=dirty_ep,
        dirty_buffers=dirty_buffers,
        skipped_dense=max(0, layout.emitted_dense_total - len(dirty_dense)),
        skipped_ep=len(ep_layers) - len(dirty_ep),
        snapshot=snapshot,
        start_session_id=start_session_id,
    )


def session_rotated_during_sync(sender: object | None, start_session_id: object) -> bool:
    """COLLECTIVE. Whether the forwarding rank's session token changed mid-sync (e.g. an auto-reconnect or group
    re-form recovered a silently restarted server while a partial push was opening)."""
    local_rotated = 1 if (sender is not None and getattr(sender, "sync_session_id", None) != start_session_id) else 0
    if dist.is_initialized() and dist.get_world_size() > 1:
        flag = torch.tensor([local_rotated], dtype=torch.uint8, device=collective_device())
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        local_rotated = int(flag.item())
    return bool(local_rotated)
