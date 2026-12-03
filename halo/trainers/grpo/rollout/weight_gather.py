"""Fast distributed weight gathers and upfront manifest planning for rollout-engine weight sync: parallel local
expert pre-transforms, broadcast-based gather-to-dst over existing ring groups, and batched Shard(0) FSDP2 gathers."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from typing import NamedTuple, NoReturn

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.lora_fold import lora_folded_data
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import plain_peft_param_name
from halo.models.moe.expert_layout import ExpertLayout, ExpertLayoutKind, to_hub_expert_tensors
from halo.models.moe.expert_lora_spec import expert_lora_delta
from halo.models.peft_adapters import LoraFolds
from halo.runtime.collectives import group_holds_rank, nccl_safe_broadcast
from halo.runtime.consensus import DeferredRankFailure
from halo.runtime.dtensor import materialize_dtensor, to_local
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

# Cap per coalesced FSDP2 Shard(0) dense gather batch so temporary device memory stays bounded on rank 0.
_DENSE_GATHER_BATCH_BYTES = 256 * 1024 * 1024

_INTERLEAVED_GLU_KEYS = frozenset(
    {
        "gate_proj",
        "up_proj",
        "gate_proj_gmm",
        "up_proj_gmm",
        "gate_up_proj",
        "down_proj",
        "gate_proj_bias",
        "up_proj_bias",
        "gate_proj_gmm_bias",
        "up_proj_gmm_bias",
        "gate_up_proj_bias",
        "down_proj_bias",
    }
)
_FUSED_KEYS = frozenset({"gate_proj", "up_proj", "gate_up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias"})


class _FastExpertGather:
    """An issued EP expert gather whose collectives ran on ``stream``; :meth:`finish` returns hub-layout tensors."""

    def __init__(
        self,
        layout: ExpertLayout,
        gathered: dict[str, torch.Tensor],
        *,
        device: torch.device | str,
        ready: torch.cuda.Event | None,
        already_hub_layout: bool,
        owned_keys: frozenset[str],
    ):
        self._layout = layout
        self._gathered = gathered
        self._device = device
        self._ready = ready
        self._already_hub_layout = already_hub_layout
        self._owned_keys = owned_keys

    def finish(self) -> tuple[dict[str, torch.Tensor], frozenset[str]]:
        """``(hub_tensors, owned_keys)`` on ``device``; ``({}, frozenset())`` when nothing was retained."""
        gathered, self._gathered = self._gathered, {}
        if self._ready is not None:
            stream = torch.cuda.current_stream()
            stream.wait_event(self._ready)
            for tensor in gathered.values():
                tensor.record_stream(stream)
        if not gathered:
            return {}, frozenset()
        if self._already_hub_layout:
            target = torch.device(self._device)
            result = {}
            owned = set()
            for key, tensor in gathered.items():
                moved = tensor.to(target)
                result[key] = moved
                if key in self._owned_keys or moved is not tensor:
                    owned.add(key)
            return result, frozenset(owned)
        hub = to_hub_expert_tensors(self._layout, gathered, device=self._device)
        return hub, frozenset(hub)


class _DenseBatchItem(NamedTuple):
    name: str
    param: torch.nn.Parameter
    local_bytes: int


def _interleave_coalesced(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Bit-identical to ``interleave_gate_up`` with a single coalesced write instead of two strided writes."""
    return torch.stack((gate, up), dim=-1).flatten(-2)


def broadcast_cat_to_rank(
    tensor: torch.Tensor,
    group: dist.ProcessGroup | None,
    world_size: int,
    *,
    dst: int,
    receive: bool = True,
) -> torch.Tensor | None:
    """COLLECTIVE over ``group``, which must hold global rank ``dst``: concatenate every rank's equal-shaped
    ``tensor`` along dim 0 on ``dst`` only (``None`` elsewhere, or when ``receive=False``). Uses ``dist.broadcast``
    over the existing ring group, skipping ``dst``'s own shard (local copy only) so wire bytes drop to
    ``(world_size - 1) / world_size`` with zero ``zero_()`` memsets and no new P2P channels."""
    if world_size <= 1:
        if receive and (not dist.is_initialized() or get_global_rank() == dst):
            return tensor
        return None
    tensor = tensor.contiguous()
    group_ranks = dist.get_process_group_ranks(group) if group is not None else list(range(world_size))
    my_pos = dist.get_rank(group)
    dst_pos = group_ranks.index(dst)
    local_rows = tensor.shape[0]

    result: torch.Tensor | None = None
    if receive and get_global_rank() == dst:
        # Allocate before any collective so an OOM lets the caller drop retained tensors and re-enter in step.
        result = torch.empty((local_rows * world_size, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
        result[dst_pos * local_rows : (dst_pos + 1) * local_rows].copy_(tensor)

    scratch: torch.Tensor | None = None
    for src_pos, src_global in enumerate(group_ranks):
        if src_pos == dst_pos:
            continue
        if my_pos == src_pos:
            buf = tensor
        elif result is not None:
            buf = result[src_pos * local_rows : (src_pos + 1) * local_rows]
        else:
            if scratch is None:
                scratch = torch.empty_like(tensor)
            buf = scratch
        nccl_safe_broadcast(buf, src=src_global, group=group)
    return result


def supports_fast_ep_gather(layer: torch.nn.Module) -> bool:
    """Whether ``layer`` is a live CUDA ``EPMoELayerBase`` with ``expert_tp_size == 1`` using the stock gather path."""
    return (
        torch.cuda.is_available()
        and isinstance(layer, EPMoELayerBase)
        and getattr(layer, "ep_config", None) is not None
        and getattr(layer, "expert_tp_size", 1) == 1
        and type(layer).start_gather_expert_state_dict is EPMoELayerBase.start_gather_expert_state_dict
        and type(layer).gather_expert_state_dict is EPMoELayerBase.gather_expert_state_dict
        and any(param.is_cuda for param in layer.parameters())
    )


def _pre_transform_local_experts(
    layout: ExpertLayout, local: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], bool]:
    """Transform each rank's local ``[E_local, ...]`` expert slice into hub layout before EP gather when the layout
    commutes with dim-0 concatenation (``INTERLEAVED_GLU`` and ``FUSED``)."""
    prefix = layout.key_prefix
    if layout.kind is ExpertLayoutKind.INTERLEAVED_GLU:
        if unexpected := set(local) - _INTERLEAVED_GLU_KEYS:
            raise ValueError(
                f"The INTERLEAVED_GLU expert layout found unexpected expert params {sorted(unexpected)}: "
                f"refusing to drop them."
            )
        gate = next((name for name in ("gate_proj_gmm", "gate_proj") if name in local), None)
        if gate is None:
            gate_up = local["gate_up_proj"]
            gate_up_bias = local.get("gate_up_proj_bias")
        else:
            up = gate.replace("gate", "up", 1)
            gate_up = _interleave_coalesced(local[gate], local[up])
            gate_up_bias = (
                _interleave_coalesced(local[f"{gate}_bias"], local[f"{up}_bias"]) if f"{gate}_bias" in local else None
            )
        down = local["down_proj"]
        down_bias = local.get("down_proj_bias")
        hub = {
            "gate_up_proj": gate_up,
            "down_proj": down,
            "gate_up_proj_bias": gate_up_bias,
            "down_proj_bias": down_bias,
        }
        return {f"{prefix}{name}": tensor for name, tensor in hub.items() if tensor is not None}, True

    if layout.kind is ExpertLayoutKind.FUSED:
        if unexpected := set(local) - _FUSED_KEYS:
            raise ValueError(
                f"The FUSED expert layout found unexpected expert params {sorted(unexpected)}: refusing to drop them."
            )
        gate_up = (
            local["gate_up_proj"].transpose(1, 2).contiguous()
            if "gate_up_proj" in local
            else torch.cat((local["gate_proj"].transpose(1, 2), local["up_proj"].transpose(1, 2)), dim=1).contiguous()
        )
        down = local["down_proj"].transpose(1, 2).contiguous()
        hub = {
            "gate_up_proj": gate_up,
            "down_proj": down,
            "gate_up_proj_bias": local.get("gate_up_proj_bias"),
            "down_proj_bias": local.get("down_proj_bias"),
        }
        return {f"{prefix}{name}": tensor for name, tensor in hub.items() if tensor is not None}, True

    return local, False


def _gather_ep_dict_to_rank(
    layer: EPMoELayerBase,
    tensors: Mapping[str, torch.Tensor],
    *,
    retain: bool,
    dst: int,
) -> dict[str, torch.Tensor]:
    """COLLECTIVE over ``dispatch_ep_group`` with the same OOM-recovery protocol as ``gather_expert_tensors``."""
    group, ep_size = layer.ep_config.dispatch_ep_group, layer.ep_config.ep_size
    if ep_size > 1 and not group_holds_rank(group, dst):
        return {}
    gathered: dict[str, torch.Tensor] = {}
    failure: torch.cuda.OutOfMemoryError | None = None

    def in_step(collective: Callable[[bool], torch.Tensor | None]) -> torch.Tensor | None:
        nonlocal failure
        try:
            return collective(retain and failure is None)
        except torch.cuda.OutOfMemoryError as oom:
            if not gathered:
                raise
            failure = failure or oom
            gathered.clear()
            return collective(False)

    for key, tensor in tensors.items():
        if ep_size > 1:
            result = in_step(
                lambda receive, t=tensor: broadcast_cat_to_rank(t, group, ep_size, dst=dst, receive=receive)
            )
        elif get_global_rank() != dst:
            result = None
        else:
            result = tensor if (retain and failure is None) else None
        if retain and failure is None and result is not None:
            gathered[key] = result
    if failure is not None:
        raise failure
    return gathered


def start_fast_ep_gather(
    layer: EPMoELayerBase,
    *,
    device: torch.device | str,
    merge_lora: bool,
    retain: bool,
    dst: int,
    stream: torch.cuda.Stream | None,
) -> _FastExpertGather:
    """COLLECTIVE. Pre-transform each rank's local experts in parallel and gather to ``dst`` via
    :func:`broadcast_cat_to_rank`, overlapping layer k+1 on ``stream``."""
    if merge_lora and layer.has_expert_lora and layer.expert_tp_size > 1:
        raise NotImplementedError(
            f"{type(layer).__name__}: merge_lora is not implemented for the expert-TP gather "
            f"(expert_tensor_parallel_size={layer.expert_tp_size}) — the export would carry "
            f"the FROZEN base experts. Gather with expert_tensor_parallel_size=1, or "
            f"implement the fold for the sharded layout."
        )
    layout = layer.FAMILY.expert_layout
    if not group_holds_rank(layer.ep_config.process_group, dst) or (
        layer.ep_config.ep_size > 1 and not group_holds_rank(layer.ep_config.dispatch_ep_group, dst)
    ):
        return _FastExpertGather(
            layout, {}, device=device, ready=None, already_hub_layout=True, owned_keys=frozenset()
        )
    caller = torch.cuda.current_stream() if stream is not None else None
    with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
        if stream is not None:
            stream.wait_stream(caller)
        local: dict[str, torch.Tensor] = {}
        live_ptrs: set[int] = set()
        for attr, param in layer._base_expert_named_params():
            live_ptrs.add(to_local(param.data).untyped_storage().data_ptr())
            tensor = materialize_dtensor(param.data)
            if merge_lora and attr in layer._expert_lora_attrs:
                lora_a = materialize_dtensor(getattr(layer, f"{attr}_lora_A").data)
                lora_b = materialize_dtensor(getattr(layer, f"{attr}_lora_B").data)
                delta = expert_lora_delta(lora_a, lora_b, layer.expert_lora_scaling)
                tensor = (tensor.float() + delta).to(tensor.dtype)
            local[attr] = tensor
        to_gather, already_hub_layout = _pre_transform_local_experts(layout, local)
        del local
        gathered = _gather_ep_dict_to_rank(layer, to_gather, retain=retain, dst=dst)
        del to_gather
        owned_keys = frozenset(
            key
            for key, tensor in gathered.items()
            if layer.ep_config.ep_size > 1 or tensor.untyped_storage().data_ptr() not in live_ptrs
        )
        ready = None
        if stream is not None:
            ready = torch.cuda.Event()
            ready.record(stream)
    return _FastExpertGather(
        layout,
        gathered,
        device=device,
        ready=ready,
        already_hub_layout=already_hub_layout,
        owned_keys=owned_keys,
    )


def _is_batchable_shard0_dtensor(param: torch.nn.Parameter, folds: LoraFolds, dst: int) -> bool:
    """Whether ``param`` is a 1D-mesh ``Shard(0)`` DTensor with even dim-0 split and no LoRA fold."""
    if id(param) in folds or not isinstance(param.data, DTensor):
        return False
    dtensor = param.data
    placements = dtensor.placements
    if len(placements) != 1 or not isinstance(placements[0], Shard) or placements[0].dim != 0:
        return False
    mesh = dtensor.device_mesh
    if mesh.ndim != 1 or param.ndim == 0:
        return False
    group = mesh.get_group(0)
    dp_size = dist.get_world_size(group)
    if dp_size <= 1 or param.shape[0] % dp_size != 0 or not group_holds_rank(group, dst):
        return False
    return dtensor._local_tensor.shape[0] == param.shape[0] // dp_size


def _slice_dense_tensor(gathered: torch.Tensor, offset: int, end: int, param: torch.nn.Parameter) -> torch.Tensor:
    return gathered[:, offset:end].contiguous().view(param.dtype).view(param.shape)


def _reraise(error: BaseException) -> NoReturn:
    raise error


def _emit_shard0_batch(
    batch: list[_DenseBatchItem],
    *,
    dst: int,
    retain: bool,
    stream: torch.cuda.Stream | None,
    guard: DeferredRankFailure | None,
) -> Iterator[tuple[str, torch.Tensor | None, bool]]:
    """COLLECTIVE over the batch's 1D FSDP2 group: pack local shards, gather once to ``dst``, and unpack. Recovers
    from a rank-0 receive OOM by re-entering with ``receive=False`` so peers never hang."""
    first = batch[0].param.data
    group = first.device_mesh.get_group(0)
    dp_size = dist.get_world_size(group)
    receive = retain and (guard is None or guard.reason is None)
    caller = torch.cuda.current_stream() if stream is not None and first.device.type == "cuda" else None
    use_stream = stream if caller is not None else None
    with torch.cuda.stream(use_stream) if use_stream is not None else contextlib.nullcontext():
        if use_stream is not None:
            use_stream.wait_stream(caller)
        locals_flat = [item.param.data._local_tensor.contiguous().view(torch.uint8).view(-1) for item in batch]
        local_pack = (locals_flat[0] if len(locals_flat) == 1 else torch.cat(locals_flat, dim=0)).unsqueeze(0)
        del locals_flat
        try:
            gathered = broadcast_cat_to_rank(local_pack, group, dp_size, dst=dst, receive=receive)
        except torch.cuda.OutOfMemoryError as oom:
            if not receive or guard is None:
                raise
            guard.run(partial(_reraise, oom))
            gathered = broadcast_cat_to_rank(local_pack, group, dp_size, dst=dst, receive=False)
        del local_pack
        ready = None
        if use_stream is not None:
            ready = torch.cuda.Event()
            ready.record(use_stream)
    if ready is not None and caller is not None:
        caller.wait_event(ready)
        if gathered is not None:
            gathered.record_stream(caller)
    if gathered is None:
        for item in batch:
            yield item.name, None, False
        return
    offset = 0
    for item in batch:
        end = offset + item.local_bytes
        if guard is not None and guard.reason is not None:
            yield item.name, None, False
            offset = end
            continue
        if guard is not None:
            full = guard.run(partial(_slice_dense_tensor, gathered, offset, end, item.param))
        else:
            full = _slice_dense_tensor(gathered, offset, end, item.param)
        offset = end
        yield item.name, full, True
    del gathered


def iter_gathered_dense_weights(
    dense_items: list[tuple[str, torch.nn.Parameter]],
    folds: LoraFolds,
    *,
    dst: int,
    retain: bool,
    stream: torch.cuda.Stream | None,
    guard: DeferredRankFailure | None = None,
) -> Iterator[tuple[str, torch.Tensor | None, bool]]:
    """COLLECTIVE. Gather dense parameters in coalesced ``Shard(0)`` batches via :func:`broadcast_cat_to_rank`,
    falling back to ``materialize_dtensor`` for non-matching placements, odd dim-0 shapes, or LoRA-folded weights.
    Yields ``(name, full_tensor_or_None, owned)`` in exact ``dense_items`` order."""
    batch: list[_DenseBatchItem] = []
    batch_group: dist.ProcessGroup | None = None
    batch_device: torch.device | None = None
    batch_full_bytes = 0

    def flush_batch() -> Iterator[tuple[str, torch.Tensor | None, bool]]:
        nonlocal batch, batch_group, batch_device, batch_full_bytes
        if not batch:
            return
        current = batch
        batch, batch_group, batch_device, batch_full_bytes = [], None, None, 0
        yield from _emit_shard0_batch(current, dst=dst, retain=retain, stream=stream, guard=guard)

    for name, param in dense_items:
        if _is_batchable_shard0_dtensor(param, folds, dst):
            dtensor = param.data
            group = dtensor.device_mesh.get_group(0)
            dp_size = dist.get_world_size(group)
            local_bytes = dtensor._local_tensor.nbytes
            full_bytes = local_bytes * dp_size
            same_bucket = batch_group is group and batch_device == dtensor.device
            if batch and (not same_bucket or batch_full_bytes + full_bytes > _DENSE_GATHER_BATCH_BYTES):
                yield from flush_batch()
            batch.append(_DenseBatchItem(name, param, local_bytes))
            batch_group = group
            batch_device = dtensor.device
            batch_full_bytes += full_bytes
            continue
        yield from flush_batch()
        live_ptr = to_local(param.data).untyped_storage().data_ptr()
        data = materialize_dtensor(lora_folded_data(param, folds))
        owned = data.untyped_storage().data_ptr() != live_ptr
        yield name, (data if retain else None), owned
        del data
    yield from flush_batch()


def _predict_ep_layer_manifest(
    layer_name: str,
    layer: EPMoELayerBase,
    peft_prefix: str | None,
    sync_device: torch.device,
) -> list[tuple[str, torch.dtype, tuple[int, ...]]] | None:
    """Exact ``(hub_name, dtype, shape)`` entries that ``start_fast_ep_gather`` emits for ``layer``, or ``None``."""
    layout = layer.FAMILY.expert_layout
    if layout.kind not in (ExpertLayoutKind.INTERLEAVED_GLU, ExpertLayoutKind.FUSED):
        return None
    ep_size = layer.ep_config.ep_size
    etp_size = layer.expert_tp_size
    base_params: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}
    for attr, param in layer._base_expert_named_params():
        if param.device != sync_device or param.ndim == 0:
            return None
        shape = list(param.shape)
        if etp_size > 1 and attr in layer.EXPERT_TP_SHARD_DIMS:
            shape[layer.EXPERT_TP_SHARD_DIMS[attr]] *= etp_size
        shape[0] *= ep_size
        base_params[attr] = (param.dtype, tuple(shape))

    specs: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
    prefix = layout.key_prefix
    if layout.kind is ExpertLayoutKind.INTERLEAVED_GLU:
        gate = next((name for name in ("gate_proj_gmm", "gate_proj") if name in base_params), None)
        if gate is None:
            specs.append((f"{prefix}gate_up_proj", *base_params["gate_up_proj"]))
            gate_up_bias = base_params.get("gate_up_proj_bias")
        else:
            dtype, g_shape = base_params[gate]
            specs.append((f"{prefix}gate_up_proj", dtype, (*g_shape[:-1], 2 * g_shape[-1])))
            if f"{gate}_bias" in base_params:
                b_dtype, b_shape = base_params[f"{gate}_bias"]
                gate_up_bias = (b_dtype, (*b_shape[:-1], 2 * b_shape[-1]))
            else:
                gate_up_bias = None
        specs.append((f"{prefix}down_proj", *base_params["down_proj"]))
        if gate_up_bias is not None:
            specs.append((f"{prefix}gate_up_proj_bias", *gate_up_bias))
        if "down_proj_bias" in base_params:
            specs.append((f"{prefix}down_proj_bias", *base_params["down_proj_bias"]))
    else:
        if "gate_up_proj" in base_params:
            dtype, shape = base_params["gate_up_proj"]
            specs.append((f"{prefix}gate_up_proj", dtype, (shape[0], shape[2], shape[1])))
        else:
            dtype, g_shape = base_params["gate_proj"]
            _, u_shape = base_params["up_proj"]
            specs.append((f"{prefix}gate_up_proj", dtype, (g_shape[0], g_shape[2] + u_shape[2], g_shape[1])))
        d_dtype, d_shape = base_params["down_proj"]
        specs.append((f"{prefix}down_proj", d_dtype, (d_shape[0], d_shape[2], d_shape[1])))
        if "gate_up_proj_bias" in base_params:
            specs.append((f"{prefix}gate_up_proj_bias", *base_params["gate_up_proj_bias"]))
        if "down_proj_bias" in base_params:
            specs.append((f"{prefix}down_proj_bias", *base_params["down_proj_bias"]))

    resolved: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
    for rel_key, dtype, shape in specs:
        full_name = f"{layer_name}.{layer.FAMILY.to_hub_key(rel_key)}"
        if peft_prefix is not None:
            full_name = plain_peft_param_name(full_name, peft_prefix)
            if full_name is None:
                continue
        resolved.append((full_name, dtype, shape))
    return resolved


def plan_streaming_manifest(
    ep_layers: dict[str, EPMoELayerBase],
    dense_items: list[tuple[str, torch.nn.Parameter]],
    config,
    *,
    peft_prefix: str | None,
    sync_device: torch.device | None,
    all_ep_layers: Mapping[str, EPMoELayerBase] | None = None,
    buffer_entries: list[tuple[str, EPMoELayerBase, str]] | None = None,
) -> list[tuple[str, torch.dtype, tuple[int, ...]]] | None:
    """Predict the exact ordered ``(hub_name, dtype, shape)`` manifest for a BF16 push with no reverse converters or
    hand-sliced TP params, or ``None`` when any parameter cannot be predicted statically."""
    if sync_device is None or sync_device.type != "cuda":
        return None
    rename_ep_layers = all_ep_layers if all_ep_layers is not None else ep_layers
    manifest: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
    for layer_name, layer in ep_layers.items():
        if not supports_fast_ep_gather(layer):
            return None
        layer_entries = _predict_ep_layer_manifest(layer_name, layer, peft_prefix, sync_device)
        if layer_entries is None:
            return None
        manifest.extend(layer_entries)

    if buffer_entries is None:
        resolved_buffers = [
            (layer_name, layer, attr)
            for layer_name, layer in ep_layers.items()
            for attr in (
                layer.FAMILY.engine_loaded_buffers.attrs
                if layer.FAMILY.engine_loaded_buffers is not None
                and get_config_field(config, layer.FAMILY.engine_loaded_buffers.config_flag, False)
                else ()
            )
        ]
    else:
        resolved_buffers = buffer_entries

    for layer_name, layer, attr in resolved_buffers:
        owner, _, leaf = attr.rpartition(".")
        buf = getattr(layer.get_submodule(owner), leaf)
        if buf.device != sync_device or buf.ndim == 0:
            return None
        full_name = f"{layer_name}.{layer.FAMILY.to_hub_key(attr)}"
        if peft_prefix is not None:
            full_name = plain_peft_param_name(full_name, peft_prefix)
            if full_name is None:
                continue
        manifest.append((full_name, buf.dtype, tuple(buf.shape)))

    for name, param in dense_items:
        if param.device != sync_device or param.ndim == 0:
            return None
        hub_name = name
        for layer_name, layer in rename_ep_layers.items():
            prefix = f"{layer_name}."
            if hub_name.startswith(prefix):
                hub_name = prefix + layer.FAMILY.to_hub_key(hub_name[len(prefix) :])
                break
        if peft_prefix is not None:
            hub_name = plain_peft_param_name(hub_name, peft_prefix)
            if hub_name is None:
                continue
        manifest.append((hub_name, param.dtype, tuple(param.shape)))
    return manifest
