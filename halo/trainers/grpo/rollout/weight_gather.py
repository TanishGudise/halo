"""Fast distributed weight gathers and upfront manifest planning for rollout-engine weight sync: parallel local
expert pre-transforms, broadcast-based gather-to-dst over existing ring groups, and batched Shard(0) FSDP2 gathers."""

from __future__ import annotations

import contextlib
import logging
import weakref
from collections import deque
from collections.abc import Iterator, Mapping
from functools import partial
from typing import NamedTuple, NoReturn

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.lora_fold import lora_folded_data
from halo.env import env_positive_int, weight_sync_direct_gather, weight_sync_gather_ahead
from halo.kernels.weight_pack import (
    BatchPackPlan,
    build_batch_pack_plan,
    pack_tensors_to_slab,
    scatter_interleave_to_packed,
)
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

# Without packed cuts to follow: about one default packed buffer per gather collective.
_DENSE_GATHER_BATCH_BYTES = 1024 * 1024 * 1024
# Pipeline 2 dense FSDP2 batches ahead on collective_side_stream so gather overlaps rank-0 unpack + vLLM broadcast.
_DENSE_GATHER_AHEAD = 2
# Gathered bytes the dense pipeline may hold issued beyond the batch being handed off; one batch always runs ahead.
# Two 4 GiB packed buffers (with a tensor's overshoot) fit, so larger buffers run one ahead.
DENSE_GATHER_AHEAD_BYTES = env_positive_int("HALO_WEIGHT_SYNC_DENSE_AHEAD_MB", 8704) << 20
# Receive each peer's shard straight into its slot of the packed send buffer, one grouped P2P exchange per batch,
# instead of a coalesced broadcast and a reorder copy. Rank-uniform: it picks the collective every rank issues.
DIRECT_DENSE_GATHER = weight_sync_direct_gather()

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


def _unpack_coalesced_to_packed(
    gathered: torch.Tensor,
    entries: list[tuple[str, torch.dtype, tuple[int, ...], int]],
    world_size: int,
) -> list[tuple[str, torch.Tensor]]:
    """Unpack ``[world_size, total_local_bytes]`` uint8 bytes into one contiguous packed buffer so every returned
    tensor is a zero-copy adjacent slice (eliminating per-tensor mallocs and downstream ``torch.cat``)."""
    total_local = gathered.shape[1]
    packed_out = torch.empty(world_size * total_local, dtype=torch.uint8, device=gathered.device)
    result: list[tuple[str, torch.Tensor]] = []
    src_off = 0
    dst_off = 0
    for key, dtype, full_shape, local_bytes in entries:
        full_bytes = world_size * local_bytes
        dst_slice = packed_out[dst_off : dst_off + full_bytes]
        if full_bytes:
            dst_slice.view(world_size, local_bytes).copy_(gathered[:, src_off : src_off + local_bytes])
        result.append((key, dst_slice.view(dtype).view(full_shape)))
        src_off += local_bytes
        dst_off += full_bytes
    return result


def _gather_ep_dict_to_rank(
    layer: EPMoELayerBase,
    tensors: Mapping[str, torch.Tensor],
    *,
    retain: bool,
    dst: int,
) -> dict[str, torch.Tensor]:
    """COLLECTIVE over ``dispatch_ep_group`` with the same OOM-recovery protocol as ``gather_expert_tensors``.
    Coalesces all tensors of the layer into one ``broadcast_cat_to_rank`` collective and unpacks them into one
    contiguous buffer so vLLM's packed broadcast can zero-copy view the whole layer."""
    group, ep_size = layer.ep_config.dispatch_ep_group, layer.ep_config.ep_size
    if ep_size > 1 and not group_holds_rank(group, dst):
        return {}
    items = list(tensors.items())
    if not items:
        return {}
    if ep_size <= 1:
        if not retain or get_global_rank() != dst:
            return {}
        return dict(items)

    # Single-tensor layer needs no packing/unpacking indirection.
    if len(items) == 1:
        key, tensor = items[0]
        try:
            result = broadcast_cat_to_rank(tensor, group, ep_size, dst=dst, receive=retain)
        except torch.cuda.OutOfMemoryError:
            if not retain:
                raise
            broadcast_cat_to_rank(tensor, group, ep_size, dst=dst, receive=False)
            raise
        return {key: result} if (retain and result is not None) else {}

    # Multi-tensor layer: coalesce into 1 collective (4x fewer NCCL launches) and unpack into one contiguous buffer.
    entries: list[tuple[str, torch.dtype, tuple[int, ...], int]] = []
    locals_flat: list[torch.Tensor] = []
    for key, tensor in items:
        contig = tensor.contiguous()
        full_shape = (contig.shape[0] * ep_size, *contig.shape[1:])
        flat = contig.view(torch.uint8).view(-1)
        entries.append((key, contig.dtype, full_shape, flat.numel()))
        locals_flat.append(flat)
    local_pack = torch.cat(locals_flat, dim=0).unsqueeze(0)
    del locals_flat
    try:
        gathered = broadcast_cat_to_rank(local_pack, group, ep_size, dst=dst, receive=retain)
    except torch.cuda.OutOfMemoryError:
        if not retain:
            raise
        broadcast_cat_to_rank(local_pack, group, ep_size, dst=dst, receive=False)
        raise
    finally:
        del local_pack
    if not retain or gathered is None:
        return {}
    try:
        unpacked = _unpack_coalesced_to_packed(gathered, entries, ep_size)
    finally:
        del gathered
    return dict(unpacked)


def start_fast_ep_gather(
    layer: EPMoELayerBase,
    *,
    device: torch.device | str,
    merge_lora: bool,
    retain: bool,
    dst: int,
    stream: torch.cuda.Stream | None,
    compute_ready: torch.cuda.Event | None = None,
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
            if compute_ready is not None:
                stream.wait_event(compute_ready)
            else:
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


# Static per-batch pointer/offset/tile descriptor cache (id-keyed with weakref validation + finalizer eviction;
# ``WeakKeyDictionary`` cannot hold ``torch.Tensor`` keys because ``weakref.ref(t) == weakref.ref(t)`` runs
# ``Tensor.__eq__``). Reused across steps 2..N while live shard ``data_ptr`` addresses stay unchanged.
_batch_pack_plan_cache: dict[int, tuple[weakref.ref[torch.nn.Parameter], tuple[int, ...], BatchPackPlan]] = {}
# Static dense-stage partition cache (same id-keyed weakref eviction), avoiding repeated per-param
# ``get_process_group_ranks`` and placement checks when the same dirty parameter list repeats across steps 2..N.
_dense_stage_cache: dict[
    int, tuple[weakref.ref[torch.nn.Parameter], tuple[object, ...], list[tuple[str, object]]]
] = {}


def _evict_cache_entry(cache: dict, param_id: int, expected_ref: weakref.ref) -> None:
    entry = cache.get(param_id)
    if entry is not None and entry[0] is expected_ref:
        cache.pop(param_id, None)


def _get_or_build_batch_pack_plan(batch: list[_DenseBatchItem], shards: list[torch.Tensor]) -> BatchPackPlan:
    """Return the cached GPU pointer/offset table for ``batch``, rebuilding only if any shard address changed."""
    first_param = batch[0].param
    param_id = id(first_param)
    ptr_key = tuple(shard.data_ptr() for shard in shards if shard.numel())
    cached = _batch_pack_plan_cache.get(param_id)
    if cached is not None and cached[0]() is first_param and cached[1] == ptr_key:
        return cached[2]
    plan = build_batch_pack_plan(shards)
    ref = weakref.ref(first_param)
    _batch_pack_plan_cache[param_id] = (ref, ptr_key, plan)
    weakref.finalize(first_param, _evict_cache_entry, _batch_pack_plan_cache, param_id, ref)
    return plan


def _is_batchable_shard0_dtensor(param: torch.nn.Parameter, folds: LoraFolds, dst: int) -> bool:
    """Whether ``param`` is a 1D-mesh ``Shard(0)`` DTensor with even dim-0 split and no LoRA fold."""
    # An FSDP2 parameter is itself the DTensor; ``param.data`` would run a DTensor detach dispatch on every read.
    if id(param) in folds or not isinstance(param, DTensor):
        return False
    placements = param.placements
    if len(placements) != 1 or not isinstance(placements[0], Shard) or placements[0].dim != 0:
        return False
    mesh = param.device_mesh
    if mesh.ndim != 1 or param.ndim == 0:
        return False
    group = mesh.get_group(0)
    dp_size = dist.get_world_size(group)
    if dp_size <= 1 or param.shape[0] % dp_size != 0 or not group_holds_rank(group, dst):
        return False
    return param._local_tensor.shape[0] == param.shape[0] // dp_size


class _PendingDenseBatch(NamedTuple):
    batch: list[_DenseBatchItem]
    dp_size: int
    gathered: torch.Tensor | None
    ready: torch.cuda.Event | None
    # The direct gather's per-tensor views of ``gathered``, already in packed layout; ``None`` on the coalesced path.
    views: list[tuple[str, torch.Tensor]] | None = None


# Active per-push FIFO scratch slab on ``collective_side_stream`` (set by ``iter_gathered_dense_weights``, cleared on
# exit so zero extra HBM persists during training or rollout; keeps ``_gather_shard0_into_packed``'s signature intact).
_active_slab_scratch: list[torch.Tensor | None] | None = None


def _get_slab_scratch(
    slab_scratch: list[torch.Tensor | None] | None, nbytes: int, device: torch.device
) -> torch.Tensor:
    """Return a contiguous uint8 view of ``nbytes`` on ``device``, reusing a single per-push FIFO scratch slab on
    ``collective_side_stream`` so consecutive packed batches avoid ~17 GiB/step of caching-allocator churn."""
    if slab_scratch is None:
        return torch.empty(nbytes, dtype=torch.uint8, device=device)
    buf = slab_scratch[0]
    if buf is None or buf.device != device or buf.numel() < nbytes:
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        slab_scratch[0] = buf
    return buf.narrow(0, 0, nbytes)


def _gather_shard0_into_packed(
    batch: list[_DenseBatchItem],
    group: dist.ProcessGroup,
    dp_size: int,
    *,
    dst: int,
    receive: bool,
) -> tuple[torch.Tensor | None, list[tuple[str, torch.Tensor]] | None]:
    """COLLECTIVE (coalesced single-slab P2P over ``group``, which holds global rank ``dst``): for multi-tensor
    batches, each non-``dst`` rank packs its local shards in one 128-bit ``v4.b32`` Triton launch into a single
    contiguous slab and issues ONE ``P2POp(isend)``; ``dst`` issues ONE ``P2POp(irecv)`` per peer and interleaves its
    own shards plus all received slabs directly into the packed vLLM send buffer in one 128-bit Triton launch.
    Single-tensor batches receive straight into ``packed`` with zero intermediate slab."""
    group_ranks = dist.get_process_group_ranks(group)
    dst_pos = group_ranks.index(dst)
    shards = [item.param._local_tensor.detach().contiguous().view(torch.uint8).view(-1) for item in batch]

    # Single-tensor batch: zero intermediate slab, direct 1-op P2P straight into packed.
    if len(batch) == 1:
        item, shard = batch[0], shards[0]
        local = item.local_bytes
        if get_global_rank() != dst:
            if local:
                _exchange([dist.P2POp(dist.isend, shard, dst, group)])
            return None, None
        device = shard.device
        if not receive:
            if local:
                scratch = torch.empty(local, dtype=torch.uint8, device=device)
                _exchange(
                    [
                        dist.P2POp(dist.irecv, scratch, src, group)
                        for src_pos, src in enumerate(group_ranks)
                        if src_pos != dst_pos
                    ]
                )
            return None, None
        packed = torch.empty(local * dp_size, dtype=torch.uint8, device=device)
        if local:
            packed[dst_pos * local : (dst_pos + 1) * local].copy_(shard)
            _exchange(
                [
                    dist.P2POp(dist.irecv, packed[src_pos * local : (src_pos + 1) * local], src, group)
                    for src_pos, src in enumerate(group_ranks)
                    if src_pos != dst_pos
                ]
            )
        views = [(item.name, packed.view(item.param.dtype).view(tuple(item.param.shape)))]
        return packed, views

    # Multi-tensor batch: coalesced single-slab P2P + 1-launch 128-bit v4.b32 pack / scatter-interleave.
    pack_plan = _get_or_build_batch_pack_plan(batch, shards)
    total_local = pack_plan.total_local_bytes
    device = shards[0].device
    slab_scratch = _active_slab_scratch
    if get_global_rank() != dst:
        if total_local:
            send_slab = _get_slab_scratch(slab_scratch, total_local, device)
            pack_tensors_to_slab(shards, send_slab, plan=pack_plan)
            _exchange([dist.P2POp(dist.isend, send_slab, dst, group)])
        return None, None
    if not receive:
        if total_local:
            scratch = _get_slab_scratch(slab_scratch, total_local, device)
            _exchange(
                [
                    dist.P2POp(dist.irecv, scratch, src, group)
                    for src_pos, src in enumerate(group_ranks)
                    if src_pos != dst_pos
                ]
            )
        return None, None

    # Allocate both packed and recv_all BEFORE entering P2P so an OOM lets the caller recover cleanly in step.
    packed = torch.empty(total_local * dp_size, dtype=torch.uint8, device=device)
    if total_local:
        recv_all = _get_slab_scratch(slab_scratch, (dp_size - 1) * total_local, device)
        ops: list[dist.P2POp] = []
        peer_idx = 0
        for src_pos, src in enumerate(group_ranks):
            if src_pos == dst_pos:
                continue
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    recv_all[peer_idx * total_local : (peer_idx + 1) * total_local],
                    src,
                    group,
                )
            )
            peer_idx += 1
        _exchange(ops)
        scatter_interleave_to_packed(
            shards,
            recv_all,
            packed,
            dp_size=dp_size,
            dst_pos=dst_pos,
            plan=pack_plan,
        )

    views: list[tuple[str, torch.Tensor]] = []
    offset = 0
    for item in batch:
        full_bytes = item.local_bytes * dp_size
        full = packed[offset : offset + full_bytes]
        views.append((item.name, full.view(item.param.dtype).view(tuple(item.param.shape))))
        offset += full_bytes
    return packed, views


def _exchange(ops: list[dist.P2POp]) -> None:
    """Issue ``ops`` as one grouped P2P launch and order the current stream after it (a host wait on gloo)."""
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()


def _pipeline_batches(batches: list, sizes: list[int], start, finish, *, ahead: int, ahead_bytes: int) -> Iterator:
    """``finish(start(batch))`` for each of ``batches`` in order, with up to ``ahead`` batches issued beyond the one
    being finished while their ``sizes`` stay within ``ahead_bytes``; one always runs ahead when ``ahead`` allows.
    Collectives are issued in batch order on every rank, whatever each rank's look-ahead."""
    issued: deque = deque()
    next_pos = 0
    for pos in range(len(batches)):
        while next_pos < len(batches) and next_pos - pos <= ahead:
            if next_pos - pos >= 2 and sum(sizes[pos + 1 : next_pos + 1]) > ahead_bytes:
                break
            issued.append(start(batches[next_pos]))
            next_pos += 1
        yield from finish(issued.popleft())


def _reraise(error: BaseException) -> NoReturn:
    raise error


def _start_shard0_batch(
    batch: list[_DenseBatchItem],
    *,
    dst: int,
    retain: bool,
    stream: torch.cuda.Stream | None,
    guard: DeferredRankFailure | None,
    compute_ready: torch.cuda.Event | None = None,
) -> _PendingDenseBatch:
    """COLLECTIVE over the batch's 1D FSDP2 group: pack local shards and issue ``broadcast_cat_to_rank`` on
    ``stream`` without stalling ``caller`` so batch k+1 overlaps batch k's unpack and vLLM broadcast."""
    first = batch[0].param
    group = first.device_mesh.get_group(0)
    dp_size = dist.get_world_size(group)
    receive = retain and (guard is None or guard.reason is None)
    caller = torch.cuda.current_stream() if stream is not None and first.device.type == "cuda" else None
    use_stream = stream if caller is not None else None
    with torch.cuda.stream(use_stream) if use_stream is not None else contextlib.nullcontext():
        if use_stream is not None:
            if compute_ready is not None:
                use_stream.wait_event(compute_ready)
            else:
                use_stream.wait_stream(caller)
        views = None
        if DIRECT_DENSE_GATHER:
            try:
                gathered, views = _gather_shard0_into_packed(batch, group, dp_size, dst=dst, receive=receive)
            except torch.cuda.OutOfMemoryError as oom:
                if _active_slab_scratch is not None:
                    _active_slab_scratch[0] = None
                if not receive or guard is None:
                    raise
                guard.run(partial(_reraise, oom))
                gathered, views = _gather_shard0_into_packed(batch, group, dp_size, dst=dst, receive=False)
        else:
            locals_flat = [item.param._local_tensor.detach().contiguous().view(torch.uint8).view(-1) for item in batch]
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
    return _PendingDenseBatch(batch=batch, dp_size=dp_size, gathered=gathered, ready=ready, views=views)


def _finish_shard0_batch(
    pending: _PendingDenseBatch,
    *,
    guard: DeferredRankFailure | None,
) -> Iterator[tuple[str, torch.Tensor | None, bool]]:
    """Order ``caller`` after ``pending.ready`` and unpack all tensors directly into one contiguous packed buffer
    so ``materialize_packed_group`` broadcasts the whole batch with zero ``torch.cat`` copies."""
    batch, dp_size, gathered, ready, views = pending
    if ready is not None and gathered is not None and gathered.is_cuda:
        caller = torch.cuda.current_stream(gathered.device)
        caller.wait_event(ready)
        gathered.record_stream(caller)
    elif ready is not None and torch.cuda.is_available():
        torch.cuda.current_stream().wait_event(ready)
    if gathered is None or (guard is not None and guard.reason is not None):
        del gathered
        for item in batch:
            yield item.name, None, False
        return
    if views is not None:
        # Already in packed layout: each tensor is a slice of ``gathered``, which the caller's stream now holds.
        del gathered
        for name, full in views:
            yield name, full, True
        return
    entries = [(item.name, item.param.dtype, tuple(item.param.shape), item.local_bytes) for item in batch]
    if guard is not None:
        unpacked = guard.run(partial(_unpack_coalesced_to_packed, gathered, entries, dp_size))
    else:
        unpacked = _unpack_coalesced_to_packed(gathered, entries, dp_size)
    del gathered
    if unpacked is None:
        for item in batch:
            yield item.name, None, False
        return
    for name, full in unpacked:
        yield name, full, True


def _build_or_get_dense_stages(
    dense_items: list[tuple[str, torch.nn.Parameter]],
    folds: LoraFolds,
    *,
    dst: int,
    group_ends: set[int] | None,
) -> list[tuple[str, object]]:
    """Partition ``dense_items`` into ordered FSDP2 Shard(0) batches and single fallbacks, caching the static plan
    across steps 2..N when the dirty parameter list, shapes, folds, and packed cuts match."""
    if not dense_items:
        return []
    first_param = dense_items[0][1]
    param_id = id(first_param)
    cache_key: tuple[object, ...] = (
        tuple(
            (
                name,
                id(param),
                type(param),
                tuple(param.shape),
                param._local_tensor.nbytes if isinstance(param, DTensor) else param.nbytes,
                param.device,
            )
            for name, param in dense_items
        ),
        frozenset(folds.keys()),
        dst,
        frozenset(group_ends) if group_ends is not None else None,
    )
    cached = _dense_stage_cache.get(param_id)
    if cached is not None and cached[0]() is first_param and cached[1] == cache_key:
        return cached[2]

    stages: list[tuple[str, object]] = []
    batch: list[_DenseBatchItem] = []
    batch_group: dist.ProcessGroup | None = None
    batch_device: torch.device | None = None
    batch_full_bytes = 0

    def close_batch() -> None:
        nonlocal batch, batch_group, batch_device, batch_full_bytes
        if batch:
            stages.append(("batch", (batch, batch_full_bytes)))
            batch, batch_group, batch_device, batch_full_bytes = [], None, None, 0

    for index, (name, param) in enumerate(dense_items):
        if _is_batchable_shard0_dtensor(param, folds, dst):
            group = param.device_mesh.get_group(0)
            dp_size = dist.get_world_size(group)
            local_bytes = param._local_tensor.nbytes
            full_bytes = local_bytes * dp_size
            same_bucket = batch_group is group and batch_device == param.device
            over = group_ends is None and batch_full_bytes + full_bytes > _DENSE_GATHER_BATCH_BYTES
            if batch and (not same_bucket or over):
                close_batch()
            batch.append(_DenseBatchItem(name, param, local_bytes))
            batch_group = group
            batch_device = param.device
            batch_full_bytes += full_bytes
            if group_ends is not None and index in group_ends:
                close_batch()
            continue
        close_batch()
        stages.append(("single", (name, param)))
    close_batch()
    ref = weakref.ref(first_param)
    _dense_stage_cache[param_id] = (ref, cache_key, stages)
    weakref.finalize(first_param, _evict_cache_entry, _dense_stage_cache, param_id, ref)
    return stages


def iter_gathered_dense_weights(
    dense_items: list[tuple[str, torch.nn.Parameter]],
    folds: LoraFolds,
    *,
    dst: int,
    retain: bool,
    stream: torch.cuda.Stream | None,
    guard: DeferredRankFailure | None = None,
    group_ends: set[int] | None = None,
    compute_ready: torch.cuda.Event | None = None,
) -> Iterator[tuple[str, torch.Tensor | None, bool]]:
    """COLLECTIVE. Gather dense parameters in pipelined ``Shard(0)`` batches via coalesced single-slab P2P or
    :func:`broadcast_cat_to_rank`, falling back to ``materialize_dtensor`` for non-matching placements, odd dim-0
    shapes, or LoRA-folded weights. A batch closes after each index in ``group_ends`` (the packed buffers' cuts,
    rank-uniform), so each buffer is one batch's storage and packs with no copy; without them, before it would pass
    1 GiB. Yields ``(name, full_tensor_or_None, owned)`` in exact ``dense_items`` order."""
    stages = _build_or_get_dense_stages(dense_items, folds, dst=dst, group_ends=group_ends)

    global _active_slab_scratch
    ahead = _DENSE_GATHER_AHEAD if (stream is not None and weight_sync_gather_ahead() > 0) else 0
    prev_scratch = _active_slab_scratch
    slab_scratch: list[torch.Tensor | None] = [None]
    _active_slab_scratch = slab_scratch
    idx = 0
    try:
        while idx < len(stages):
            kind, payload = stages[idx]
            if kind == "single":
                name, param = payload
                live_ptr = to_local(param).untyped_storage().data_ptr()
                data = materialize_dtensor(lora_folded_data(param, folds))
                owned = data.untyped_storage().data_ptr() != live_ptr
                yield name, (data if retain else None), owned
                del data
                idx += 1
                continue

            # Pipeline a contiguous run of FSDP2 Shard(0) batches up to ``ahead`` deep on ``stream``, bytes permitting.
            run_end = idx
            while run_end < len(stages) and stages[run_end][0] == "batch":
                run_end += 1
            batch_run = [stages[pos][1][0] for pos in range(idx, run_end)]
            yield from _pipeline_batches(
                batch_run,
                [stages[pos][1][1] for pos in range(idx, run_end)],
                partial(
                    _start_shard0_batch,
                    dst=dst,
                    retain=retain,
                    stream=stream,
                    guard=guard,
                    compute_ready=compute_ready,
                ),
                partial(_finish_shard0_batch, guard=guard),
                ahead=ahead,
                ahead_bytes=DENSE_GATHER_AHEAD_BYTES,
            )
            idx = run_end
    finally:
        # Release the per-push FIFO scratch slab immediately so zero extra HBM persists during training or rollout.
        slab_scratch[0] = None
        _active_slab_scratch = prev_scratch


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
