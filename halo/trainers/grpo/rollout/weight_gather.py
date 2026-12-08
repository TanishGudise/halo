"""Fast distributed weight gathers and upfront manifest planning for rollout-engine weight sync: direct-to-slab EP
broadcast gathers with zero-copy packing, coalesced pipelined Shard(0) FSDP2 dense gathers, and layer-interleaved
streaming manifest planning."""

from __future__ import annotations

import contextlib
import logging
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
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
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_BUFFER_BYTES,
    STREAM_SLICE_BYTES,
    packed_group_ends,
)

logger = logging.getLogger(__name__)

# Cap per coalesced FSDP2 Shard(0) dense gather batch (1 GiB matches the packed-broadcast slab budget) and pipeline
# two batches ahead so the next FSDP2 collective overlaps unpacking and streaming of the current batch.
_DENSE_GATHER_BATCH_BYTES = 1024 * 1024 * 1024
_DENSE_GATHER_AHEAD = 2

# Coalesce tiny EP tensors (e.g. expert biases, <4 MiB) into a single broadcast per peer rank.
_SMALL_EP_COALESCE_BYTES = 4 * 1024 * 1024

# Standalone non-block dense modules at or above 64 MiB (e.g. embed_tokens, lm_head) stream first zero-copy; smaller
# global modules (e.g. final norm) ride at the front of the first EP layer's slab so large globals never torch.cat.
_LARGE_GLOBAL_DENSE_BYTES = 64 * 1024 * 1024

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
        prefix_views: list[tuple[str, torch.Tensor]] | None = None,
    ):
        self._layout = layout
        self._gathered = gathered
        self._device = device
        self._ready = ready
        self._already_hub_layout = already_hub_layout
        self._owned_keys = owned_keys
        self._prefix_views = prefix_views if prefix_views is not None else []

    def finish_with_prefix(self) -> tuple[list[tuple[str, torch.Tensor]], dict[str, torch.Tensor], frozenset[str]]:
        """``(prefix_views, hub_tensors, owned_keys)`` on ``device``; views share one contiguous slab when packed."""
        gathered, self._gathered = self._gathered, {}
        prefix_views, self._prefix_views = self._prefix_views, []
        if self._ready is not None:
            stream = torch.cuda.current_stream()
            stream.wait_event(self._ready)
            for _, tensor in prefix_views:
                tensor.record_stream(stream)
            for tensor in gathered.values():
                tensor.record_stream(stream)
        target = torch.device(self._device)
        moved_prefix = [(name, tensor.to(target)) for name, tensor in prefix_views]
        if not gathered:
            return moved_prefix, {}, frozenset()
        if self._already_hub_layout:
            result = {}
            owned = set()
            for key, tensor in gathered.items():
                moved = tensor.to(target)
                result[key] = moved
                if key in self._owned_keys or moved is not tensor:
                    owned.add(key)
            return moved_prefix, result, frozenset(owned)
        hub = to_hub_expert_tensors(self._layout, gathered, device=self._device)
        return moved_prefix, hub, frozenset(hub)

    def finish(self) -> tuple[dict[str, torch.Tensor], frozenset[str]]:
        """``(hub_tensors, owned_keys)`` on ``device``; ``({}, frozenset())`` when nothing was retained."""
        _prefix, hub, owned = self.finish_with_prefix()
        return hub, owned


class _DenseBatchItem(NamedTuple):
    name: str
    param: torch.nn.Parameter
    local_bytes: int


class _PendingShard0Batch(NamedTuple):
    batch: list[_DenseBatchItem]
    dp_size: int
    gathered: torch.Tensor | None
    ready: torch.cuda.Event | None


class _EPSlabSpec(NamedTuple):
    hub_key: str
    kind: str  # "interleave", "transpose", "fused_cat", "direct"
    src_keys: tuple[str, ...]
    dtype: torch.dtype
    local_shape: tuple[int, ...]
    full_shape: tuple[int, ...]
    local_nbytes: int
    full_nbytes: int


class InterleavedDensePartition(NamedTuple):
    """Dense parameters and engine-loaded buffers partitioned across EP decoder layers for interleaved streaming."""

    large_global_dense: list[tuple[str, torch.nn.Parameter]]
    extra_buffers: list[tuple[str, EPMoELayerBase, str]]
    layer_dense: dict[str, list[tuple[str, torch.nn.Parameter]]]
    layer_buffers: dict[str, list[tuple[str, EPMoELayerBase, str]]]


def _interleave_coalesced(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Bit-identical to ``interleave_gate_up`` with a single coalesced write instead of two strided writes."""
    return torch.stack((gate, up), dim=-1).flatten(-2)


def _write_interleaved_into(gate: torch.Tensor, up: torch.Tensor, dst: torch.Tensor) -> None:
    """Write ``_interleave_coalesced(gate, up)`` directly into contiguous ``dst`` with zero intermediate tensor."""
    torch.stack((gate, up), dim=-1, out=dst.view(*gate.shape, 2))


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


def _build_ep_slab_specs(
    layout: ExpertLayout, local: Mapping[str, torch.Tensor], ep_size: int
) -> list[_EPSlabSpec] | None:
    """Build biases-first slab layout specs for ``INTERLEAVED_GLU`` and ``FUSED`` layouts. Emitting small biases
    before the >1 GiB weight matrices ensures every layer flushes cleanly at the layer boundary with zero
    cross-layer straddling ``torch.cat``."""
    prefix = layout.key_prefix

    def make_spec(
        hub_name: str, kind: str, src_keys: tuple[str, ...], dtype: torch.dtype, local_shape: tuple[int, ...]
    ):
        full_shape = (local_shape[0] * ep_size, *local_shape[1:])
        numel_local = 1
        for dim in local_shape:
            numel_local *= dim
        local_nbytes = numel_local * dtype.itemsize
        return _EPSlabSpec(
            hub_key=f"{prefix}{hub_name}",
            kind=kind,
            src_keys=src_keys,
            dtype=dtype,
            local_shape=local_shape,
            full_shape=full_shape,
            local_nbytes=local_nbytes,
            full_nbytes=local_nbytes * ep_size,
        )

    if layout.kind is ExpertLayoutKind.INTERLEAVED_GLU:
        if unexpected := set(local) - _INTERLEAVED_GLU_KEYS:
            raise ValueError(
                f"The INTERLEAVED_GLU expert layout found unexpected expert params {sorted(unexpected)}: "
                f"refusing to drop them."
            )
        specs: list[_EPSlabSpec] = []
        gate = next((name for name in ("gate_proj_gmm", "gate_proj") if name in local), None)
        d = local["down_proj"]
        down_spec = make_spec("down_proj", "direct", ("down_proj",), d.dtype, tuple(d.shape))
        if gate is None:
            if "gate_up_proj_bias" in local:
                b = local["gate_up_proj_bias"]
                specs.append(make_spec("gate_up_proj_bias", "direct", ("gate_up_proj_bias",), b.dtype, tuple(b.shape)))
            if "down_proj_bias" in local:
                b = local["down_proj_bias"]
                specs.append(make_spec("down_proj_bias", "direct", ("down_proj_bias",), b.dtype, tuple(b.shape)))
            # Emit down_proj before the 2x larger gate_up_proj so cumulative bytes stay <=1 GiB until the last
            # tensor of the layer, guaranteeing an exact layer-boundary flush with zero cross-layer torch.cat.
            specs.append(down_spec)
            gu = local["gate_up_proj"]
            specs.append(make_spec("gate_up_proj", "direct", ("gate_up_proj",), gu.dtype, tuple(gu.shape)))
        else:
            up = gate.replace("gate", "up", 1)
            if f"{gate}_bias" in local:
                gb = local[f"{gate}_bias"]
                specs.append(
                    make_spec(
                        "gate_up_proj_bias",
                        "interleave",
                        (f"{gate}_bias", f"{up}_bias"),
                        gb.dtype,
                        (*gb.shape[:-1], 2 * gb.shape[-1]),
                    )
                )
            if "down_proj_bias" in local:
                b = local["down_proj_bias"]
                specs.append(make_spec("down_proj_bias", "direct", ("down_proj_bias",), b.dtype, tuple(b.shape)))
            specs.append(down_spec)
            g = local[gate]
            specs.append(
                make_spec(
                    "gate_up_proj",
                    "interleave",
                    (gate, up),
                    g.dtype,
                    (*g.shape[:-1], 2 * g.shape[-1]),
                )
            )
        return specs

    if layout.kind is ExpertLayoutKind.FUSED:
        if unexpected := set(local) - _FUSED_KEYS:
            raise ValueError(
                f"The FUSED expert layout found unexpected expert params {sorted(unexpected)}: refusing to drop them."
            )
        specs = []
        if "gate_up_proj_bias" in local:
            b = local["gate_up_proj_bias"]
            specs.append(make_spec("gate_up_proj_bias", "direct", ("gate_up_proj_bias",), b.dtype, tuple(b.shape)))
        if "down_proj_bias" in local:
            b = local["down_proj_bias"]
            specs.append(make_spec("down_proj_bias", "direct", ("down_proj_bias",), b.dtype, tuple(b.shape)))
        d = local["down_proj"]
        specs.append(
            make_spec("down_proj", "transpose", ("down_proj",), d.dtype, (d.shape[0], d.shape[2], d.shape[1]))
        )
        if "gate_up_proj" in local:
            gu = local["gate_up_proj"]
            specs.append(
                make_spec(
                    "gate_up_proj", "transpose", ("gate_up_proj",), gu.dtype, (gu.shape[0], gu.shape[2], gu.shape[1])
                )
            )
        else:
            g, u = local["gate_proj"], local["up_proj"]
            specs.append(
                make_spec(
                    "gate_up_proj",
                    "fused_cat",
                    ("gate_proj", "up_proj"),
                    g.dtype,
                    (g.shape[0], g.shape[2] + u.shape[2], g.shape[1]),
                )
            )
        return specs

    return None


def _write_local_spec_into(spec: _EPSlabSpec, local: Mapping[str, torch.Tensor], dst: torch.Tensor) -> None:
    """Write this rank's local shard for ``spec`` directly into contiguous ``dst`` with zero intermediate copy."""
    if spec.kind == "interleave":
        _write_interleaved_into(local[spec.src_keys[0]], local[spec.src_keys[1]], dst)
    elif spec.kind == "direct":
        dst.copy_(local[spec.src_keys[0]])
    elif spec.kind == "transpose":
        dst.copy_(local[spec.src_keys[0]].transpose(1, 2))
    elif spec.kind == "fused_cat":
        g_t = local[spec.src_keys[0]].transpose(1, 2)
        u_t = local[spec.src_keys[1]].transpose(1, 2)
        g_dim = g_t.shape[1]
        dst[:, :g_dim].copy_(g_t)
        dst[:, g_dim:].copy_(u_t)
    else:
        raise AssertionError(f"Unknown EP slab spec kind {spec.kind!r}")


def _materialize_local_spec_for_send(spec: _EPSlabSpec, local: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Produce a contiguous local tensor to broadcast from a non-dst EP rank (zero-copy for ``direct``)."""
    if spec.kind == "direct":
        return local[spec.src_keys[0]].contiguous()
    if spec.kind == "interleave":
        return _interleave_coalesced(local[spec.src_keys[0]], local[spec.src_keys[1]])
    if spec.kind == "transpose":
        return local[spec.src_keys[0]].transpose(1, 2).contiguous()
    if spec.kind == "fused_cat":
        return torch.cat(
            (local[spec.src_keys[0]].transpose(1, 2), local[spec.src_keys[1]].transpose(1, 2)), dim=1
        ).contiguous()
    raise AssertionError(f"Unknown EP slab spec kind {spec.kind!r}")


def _copy_prefix_into_slab(
    slab: torch.Tensor, prefix_tensors: Sequence[tuple[str, torch.Tensor]]
) -> tuple[list[tuple[str, torch.Tensor]], int]:
    """Copy ``prefix_tensors`` into ``slab[0:prefix_bytes]``, coalescing adjacent same-storage contiguous slices
    (e.g. from ``gather_layer_dense_buckets``) into a single D2D copy per contiguous run."""
    prefix_views: list[tuple[str, torch.Tensor]] = []
    offset = 0
    idx = 0
    count = len(prefix_tensors)
    while idx < count:
        pname, ptensor = prefix_tensors[idx]
        nbytes = ptensor.nbytes
        if not ptensor.is_contiguous() or nbytes == 0:
            end = offset + nbytes
            pview = slab[offset:end].view(ptensor.dtype).view(ptensor.shape)
            if nbytes:
                pview.copy_(ptensor)
            prefix_views.append((pname, pview))
            offset = end
            idx += 1
            continue

        # Collapse contiguous adjacent slices of the same underlying storage into one D2D copy.
        run_storage = ptensor.untyped_storage()
        run_storage_ptr = run_storage.data_ptr()
        run_src_start = ptensor.data_ptr()
        run_src_end = run_src_start + nbytes
        run_dst_start = offset
        end = offset + nbytes
        prefix_views.append((pname, slab[offset:end].view(ptensor.dtype).view(ptensor.shape)))
        offset = end
        idx += 1
        while idx < count:
            next_name, next_t = prefix_tensors[idx]
            next_bytes = next_t.nbytes
            if (
                next_bytes > 0
                and next_t.is_contiguous()
                and next_t.untyped_storage().data_ptr() == run_storage_ptr
                and next_t.data_ptr() == run_src_end
            ):
                next_end = offset + next_bytes
                prefix_views.append((next_name, slab[offset:next_end].view(next_t.dtype).view(next_t.shape)))
                offset = next_end
                run_src_end += next_bytes
                idx += 1
            else:
                break

        run_bytes = offset - run_dst_start
        src_view = torch.empty(0, dtype=torch.uint8, device=ptensor.device)
        src_view.set_(run_storage, run_src_start - run_storage_ptr, (run_bytes,))
        slab[run_dst_start:offset].copy_(src_view)
    return prefix_views, offset


def _packed_buffer_sizes(
    sizes: Sequence[int], budget: int = PACKED_BUFFER_BYTES, slice_bytes: int = STREAM_SLICE_BYTES
) -> list[int]:
    """Exact byte size of each packed buffer produced by ``sizes`` under vLLM 0.32.0's consumer cut rule."""
    if not sizes:
        return []
    ends = packed_group_ends(sizes, budget=budget, slice_bytes=slice_bytes)
    buf_sizes: list[int] = []
    acc = 0
    for idx, nbytes in enumerate(sizes):
        acc += nbytes
        if idx in ends:
            buf_sizes.append(acc)
            acc = 0
    return buf_sizes


def packed_buffer_sizes_for_manifest(
    manifest: Sequence[tuple[str, torch.dtype, tuple[int, ...]]],
    *,
    budget: int = PACKED_BUFFER_BYTES,
    slice_bytes: int = STREAM_SLICE_BYTES,
) -> list[int]:
    """Exact packed buffer byte sizes for a declared streaming ``manifest``."""
    sizes: list[int] = []
    for _, dtype, shape in manifest:
        numel = 1
        for dim in shape:
            numel *= dim
        sizes.append(numel * dtype.itemsize)
    return _packed_buffer_sizes(sizes, budget=budget, slice_bytes=slice_bytes)


class _PackedBufferSlabCursor:
    """Rank-0 slab allocator aligned 1:1 to vLLM 0.32.0's packed buffer boundaries so multi-layer buffers (e.g.
    2 layers at ``HALO_WEIGHT_SYNC_PACKED_MB=2176`` or 3 layers at ``4096``) share one contiguous byte buffer and
    pack with zero ``torch.cat`` copies."""

    def __init__(self, buf_sizes: Sequence[int], device: torch.device | str):
        self._buf_sizes = list(buf_sizes)
        self._device = torch.device(device)
        self._buf_idx = 0
        self._offset = 0
        self._cur_slab: torch.Tensor | None = None

    def skip_bytes(self, total_bytes: int) -> None:
        """Advance past leading buffers already produced by another path (e.g. ``large_global_dense``)."""
        remaining = total_bytes
        while remaining > 0:
            if self._buf_idx >= len(self._buf_sizes):
                raise RuntimeError("Packed buffer slab cursor exhausted while skipping leading tensors.")
            avail = self._buf_sizes[self._buf_idx] - self._offset
            if remaining < avail:
                self._offset += remaining
                return
            remaining -= avail
            self._cur_slab = None
            self._offset = 0
            self._buf_idx += 1

    def has_open_buffer(self) -> bool:
        return self._cur_slab is not None and self._offset > 0

    def remaining_in_current_buffer(self) -> int:
        if self._buf_idx >= len(self._buf_sizes):
            return 0
        return self._buf_sizes[self._buf_idx] - self._offset

    def abandon(self) -> None:
        self._cur_slab = None

    def _ensure_slab(self) -> torch.Tensor:
        if self._cur_slab is None:
            if self._buf_idx >= len(self._buf_sizes):
                raise RuntimeError("Packed buffer slab cursor ran past declared buffer count.")
            self._cur_slab = torch.empty(self._buf_sizes[self._buf_idx], dtype=torch.uint8, device=self._device)
            self._offset = 0
        return self._cur_slab

    def _advance(self, nbytes: int) -> None:
        self._offset += nbytes
        if self._offset == self._buf_sizes[self._buf_idx]:
            self._cur_slab = None
            self._offset = 0
            self._buf_idx += 1
        elif self._offset > self._buf_sizes[self._buf_idx]:
            raise RuntimeError(
                f"Tensor ({nbytes} B) overran packed buffer {self._buf_idx} "
                f"(offset={self._offset} > size={self._buf_sizes[self._buf_idx]})."
            )

    def next_slice(self, nbytes: int, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        slab = self._ensure_slab()
        start = self._offset
        end = start + nbytes
        self._advance(nbytes)
        return slab[start:end].view(dtype).view(shape)

    def copy_prefix(self, prefix_tensors: Sequence[tuple[str, torch.Tensor]]) -> list[tuple[str, torch.Tensor]]:
        if not prefix_tensors:
            return []
        prefix_bytes = sum(t.nbytes for _, t in prefix_tensors)
        if prefix_bytes <= self.remaining_in_current_buffer():
            slab = self._ensure_slab()
            start = self._offset
            views, copied = _copy_prefix_into_slab(slab[start : start + prefix_bytes], prefix_tensors)
            self._advance(copied)
            return views
        views = []
        for pname, ptensor in prefix_tensors:
            pview = self.next_slice(ptensor.nbytes, ptensor.dtype, tuple(ptensor.shape))
            if ptensor.nbytes:
                pview.copy_(ptensor)
            views.append((pname, pview))
        return views

    def copy_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        dst = self.next_slice(tensor.nbytes, tensor.dtype, tuple(tensor.shape))
        if tensor.nbytes:
            dst.copy_(tensor)
        return dst


def _gather_ep_direct_to_slab(
    layer: EPMoELayerBase,
    layout: ExpertLayout,
    local: Mapping[str, torch.Tensor],
    *,
    retain: bool,
    dst: int,
    prefix_tensors: Sequence[tuple[str, torch.Tensor]] = (),
    slab_cursor: _PackedBufferSlabCursor | None = None,
) -> tuple[list[tuple[str, torch.Tensor]], dict[str, torch.Tensor]] | None:
    """COLLECTIVE over ``dispatch_ep_group``. Allocate one contiguous wire slab on ``dst`` (or draw aligned slices
    from ``slab_cursor`` when multiple layers share one packed buffer) covering ``prefix_tensors`` plus all
    hub-layout EP tensors in ascending size order, write ``dst``'s own shards directly into the slab (via
    ``torch.stack(..., out=...)``), coalesce small biases into one broadcast, and receive remote ranks' large shards
    straight into their final slab slices with zero intermediate copies. Returns ``None`` for unsupported layouts."""
    group, ep_size = layer.ep_config.dispatch_ep_group, layer.ep_config.ep_size
    specs = _build_ep_slab_specs(layout, local, ep_size)
    if specs is None:
        return None
    if ep_size > 1 and not group_holds_rank(group, dst):
        return [], {}

    device = next(iter(local.values())).device
    is_dst = (not dist.is_initialized() and dst == 0) or (dist.is_initialized() and get_global_rank() == dst)
    want_slab = retain and is_dst

    if ep_size > 1:
        group_ranks = dist.get_process_group_ranks(group) if group is not None else list(range(ep_size))
        my_pos = dist.get_rank(group)
        dst_pos = group_ranks.index(dst)
    else:
        group_ranks = [dst]
        my_pos = 0
        dst_pos = 0

    slab_ok = False
    failure: torch.cuda.OutOfMemoryError | None = None
    prefix_views: list[tuple[str, torch.Tensor]] = []
    full_views: dict[str, torch.Tensor] = {}

    if want_slab:
        try:
            if slab_cursor is not None:
                prefix_views = slab_cursor.copy_prefix(prefix_tensors)
                for spec in specs:
                    view = slab_cursor.next_slice(spec.full_nbytes, spec.dtype, spec.full_shape)
                    full_views[spec.hub_key] = view
                    e_local = spec.local_shape[0]
                    _write_local_spec_into(spec, local, view[dst_pos * e_local : (dst_pos + 1) * e_local])
            else:
                prefix_bytes = sum(t.nbytes for _, t in prefix_tensors)
                total_bytes = prefix_bytes + sum(spec.full_nbytes for spec in specs)
                slab = torch.empty(total_bytes, dtype=torch.uint8, device=device)
                prefix_views, offset = _copy_prefix_into_slab(slab, prefix_tensors)
                for spec in specs:
                    end = offset + spec.full_nbytes
                    view = slab[offset:end].view(spec.dtype).view(spec.full_shape)
                    full_views[spec.hub_key] = view
                    e_local = spec.local_shape[0]
                    _write_local_spec_into(spec, local, view[dst_pos * e_local : (dst_pos + 1) * e_local])
                    offset = end
            slab_ok = True
        except torch.cuda.OutOfMemoryError as oom:
            # Stay in step with remote ranks' collectives before re-raising on dst.
            if slab_cursor is not None:
                slab_cursor.abandon()
            prefix_views = []
            full_views = {}
            if ep_size <= 1:
                raise
            failure = oom
            slab_ok = False

    if ep_size > 1:
        small_specs = [spec for spec in specs if spec.local_nbytes < _SMALL_EP_COALESCE_BYTES]
        large_specs = [spec for spec in specs if spec.local_nbytes >= _SMALL_EP_COALESCE_BYTES]

        # Coalesce all small EP tensors (e.g. expert biases) into 1 tiny broadcast per non-dst rank.
        if small_specs:
            small_total = sum(spec.local_nbytes for spec in small_specs)
            small_buf: torch.Tensor | None = None
            for src_pos, src_global in enumerate(group_ranks):
                if src_pos == dst_pos:
                    continue
                if small_buf is None:
                    small_buf = torch.empty(small_total, dtype=torch.uint8, device=device)
                if my_pos == src_pos:
                    off = 0
                    for spec in small_specs:
                        end = off + spec.local_nbytes
                        _write_local_spec_into(spec, local, small_buf[off:end].view(spec.dtype).view(spec.local_shape))
                        off = end
                nccl_safe_broadcast(small_buf, src=src_global, group=group)
                if slab_ok:
                    off = 0
                    for spec in small_specs:
                        end = off + spec.local_nbytes
                        e_local = spec.local_shape[0]
                        src_view = small_buf[off:end].view(spec.dtype).view(spec.local_shape)
                        full_views[spec.hub_key][src_pos * e_local : (src_pos + 1) * e_local].copy_(src_view)
                        off = end
            del small_buf

        # Receive each large tensor straight into its final slice in ``slab`` on ``dst`` (zero-copy receive, and
        # zero-copy send for ``down_proj`` on non-dst ranks).
        for spec in large_specs:
            e_local = spec.local_shape[0]
            scratch: torch.Tensor | None = None
            for src_pos, src_global in enumerate(group_ranks):
                if src_pos == dst_pos:
                    continue
                if my_pos == src_pos:
                    buf = _materialize_local_spec_for_send(spec, local)
                elif slab_ok:
                    buf = full_views[spec.hub_key][src_pos * e_local : (src_pos + 1) * e_local]
                else:
                    if scratch is None:
                        scratch = torch.empty(spec.local_shape, dtype=spec.dtype, device=device)
                    buf = scratch
                nccl_safe_broadcast(buf, src=src_global, group=group)
                if my_pos == src_pos:
                    del buf
            del scratch

    if failure is not None:
        raise failure
    return prefix_views, full_views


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
    prefix_tensors: Sequence[tuple[str, torch.Tensor]] = (),
    slab_cursor: _PackedBufferSlabCursor | None = None,
) -> _FastExpertGather:
    """COLLECTIVE. Pre-transform each rank's local experts in parallel and gather directly into one contiguous wire
    slab on ``dst`` (carrying optional ``prefix_tensors`` such as the layer's dense weights at the front), overlapping
    layer k+1 on ``stream``."""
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
            layout,
            {},
            device=device,
            ready=None,
            already_hub_layout=True,
            owned_keys=frozenset(),
            prefix_views=list(prefix_tensors) if retain else [],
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

        direct = _gather_ep_direct_to_slab(
            layer,
            layout,
            local,
            retain=retain,
            dst=dst,
            prefix_tensors=prefix_tensors if retain else (),
            slab_cursor=slab_cursor if retain else None,
        )
        if stream is not None and retain:
            for _, ptensor in prefix_tensors:
                if ptensor.is_cuda:
                    ptensor.record_stream(stream)
        if direct is not None:
            prefix_views, gathered = direct
            already_hub_layout = True
            owned_keys = frozenset(gathered)
            del local
        else:
            prefix_views = list(prefix_tensors) if retain else []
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
        prefix_views=prefix_views,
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


def _reraise(error: BaseException) -> NoReturn:
    raise error


def _unpack_coalesced_to_packed(
    batch: list[_DenseBatchItem], gathered: torch.Tensor, dp_size: int
) -> list[torch.Tensor]:
    """Unpack ``gathered`` ``[dp_size, sum(local_bytes)]`` into views over one contiguous byte buffer so downstream
    ``materialize_packed_group`` coalesces them zero-copy. Single-tensor batches (e.g. ``embed_tokens``, ``lm_head``)
    return a direct zero-copy view of ``gathered``."""
    if len(batch) == 1:
        item = batch[0]
        return [gathered.view(item.param.dtype).view(item.param.shape)]
    total_bytes = sum(item.local_bytes for item in batch) * dp_size
    packed = torch.empty(total_bytes, dtype=torch.uint8, device=gathered.device)
    src_off = 0
    dst_off = 0
    views: list[torch.Tensor] = []
    for item in batch:
        src_end = src_off + item.local_bytes
        full_bytes = item.local_bytes * dp_size
        dst_end = dst_off + full_bytes
        dst_slice = packed[dst_off:dst_end].view(dp_size, item.local_bytes)
        dst_slice.copy_(gathered[:, src_off:src_end])
        views.append(packed[dst_off:dst_end].view(item.param.dtype).view(item.param.shape))
        src_off = src_end
        dst_off = dst_end
    return views


def _start_shard0_batch(
    batch: list[_DenseBatchItem],
    *,
    dst: int,
    retain: bool,
    stream: torch.cuda.Stream | None,
    guard: DeferredRankFailure | None,
) -> _PendingShard0Batch:
    """COLLECTIVE over the batch's 1D FSDP2 group: pack local shards and launch ``broadcast_cat_to_rank`` on
    ``stream`` so the next batch can overlap unpacking and streaming."""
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
    return _PendingShard0Batch(batch=batch, dp_size=dp_size, gathered=gathered, ready=ready)


def _finish_shard0_batch(
    pending: _PendingShard0Batch,
    *,
    guard: DeferredRankFailure | None,
) -> Iterator[tuple[str, torch.Tensor | None, bool]]:
    batch, dp_size, gathered, ready = pending
    if ready is not None:
        caller = torch.cuda.current_stream()
        caller.wait_event(ready)
        if gathered is not None:
            gathered.record_stream(caller)
    if gathered is None or (guard is not None and guard.reason is not None):
        for item in batch:
            yield item.name, None, False
        return
    if guard is not None:
        views = guard.run(partial(_unpack_coalesced_to_packed, batch, gathered, dp_size))
    else:
        views = _unpack_coalesced_to_packed(batch, gathered, dp_size)
    del gathered
    if views is None:
        for item in batch:
            yield item.name, None, False
        return
    for item, full in zip(batch, views, strict=True):
        yield item.name, full, True


def _build_shard0_batches(
    items: Sequence[tuple[str, torch.nn.Parameter]],
    folds: LoraFolds,
    *,
    dst: int,
    max_batch_bytes: int = _DENSE_GATHER_BATCH_BYTES,
) -> list[list[_DenseBatchItem]]:
    """Group ``Shard(0)`` items into coalesced batches by ``(process_group, device)`` up to ``max_batch_bytes``."""
    batches: list[list[_DenseBatchItem]] = []
    batch: list[_DenseBatchItem] = []
    batch_group: dist.ProcessGroup | None = None
    batch_device: torch.device | None = None
    batch_full_bytes = 0
    for name, param in items:
        if not _is_batchable_shard0_dtensor(param, folds, dst):
            continue
        dtensor = param.data
        group = dtensor.device_mesh.get_group(0)
        dp_size = dist.get_world_size(group)
        local_bytes = dtensor._local_tensor.nbytes
        full_bytes = local_bytes * dp_size
        same_bucket = batch_group is group and batch_device == dtensor.device
        if batch and (not same_bucket or batch_full_bytes + full_bytes > max_batch_bytes):
            batches.append(batch)
            batch, batch_full_bytes = [], 0
        batch.append(_DenseBatchItem(name, param, local_bytes))
        batch_group = group
        batch_device = dtensor.device
        batch_full_bytes += full_bytes
    if batch:
        batches.append(batch)
    return batches


def iter_gathered_dense_weights(
    dense_items: list[tuple[str, torch.nn.Parameter]],
    folds: LoraFolds,
    *,
    dst: int,
    retain: bool,
    stream: torch.cuda.Stream | None,
    guard: DeferredRankFailure | None = None,
    group_ends: set[int] | None = None,
) -> Iterator[tuple[str, torch.Tensor | None, bool]]:
    """COLLECTIVE. Gather dense parameters in pipelined coalesced ``Shard(0)`` batches via
    :func:`broadcast_cat_to_rank`, falling back to ``materialize_dtensor`` for non-matching placements, odd dim-0
    shapes, or LoRA-folded weights. When ``group_ends`` (rank-uniform packed buffer boundaries) is provided, each
    batch closes on those indices so every packed buffer spans one gather storage with zero ``torch.cat`` copies.
    Yields ``(name, full_tensor_or_None, owned)`` in exact ``dense_items`` order."""
    # Partition dense_items into ordered segments: runs of batchable Shard(0) items vs single fallback items.
    segments: list[tuple[str, object]] = []
    current_batch: list[_DenseBatchItem] = []
    batch_group: dist.ProcessGroup | None = None
    batch_device: torch.device | None = None
    batch_full_bytes = 0

    def close_batch() -> None:
        nonlocal current_batch, batch_group, batch_device, batch_full_bytes
        if current_batch:
            segments.append(("batch", current_batch))
            current_batch, batch_group, batch_device, batch_full_bytes = [], None, None, 0

    for index, (name, param) in enumerate(dense_items):
        if _is_batchable_shard0_dtensor(param, folds, dst):
            dtensor = param.data
            group = dtensor.device_mesh.get_group(0)
            dp_size = dist.get_world_size(group)
            local_bytes = dtensor._local_tensor.nbytes
            full_bytes = local_bytes * dp_size
            same_bucket = batch_group is group and batch_device == dtensor.device
            over = group_ends is None and batch_full_bytes + full_bytes > _DENSE_GATHER_BATCH_BYTES
            if current_batch and (not same_bucket or over):
                close_batch()
            current_batch.append(_DenseBatchItem(name, param, local_bytes))
            batch_group = group
            batch_device = dtensor.device
            batch_full_bytes += full_bytes
            if group_ends is not None and index in group_ends:
                close_batch()
        else:
            close_batch()
            segments.append(("fallback", (name, param)))
    close_batch()

    # Pipeline consecutive Shard(0) batches up to _DENSE_GATHER_AHEAD deep while preserving exact segment order.
    idx = 0
    while idx < len(segments):
        kind, payload = segments[idx]
        if kind == "fallback":
            name, param = payload  # type: ignore[misc]
            live_ptr = to_local(param.data).untyped_storage().data_ptr()
            data = materialize_dtensor(lora_folded_data(param, folds))
            owned = data.untyped_storage().data_ptr() != live_ptr
            yield name, (data if retain else None), owned
            del data
            idx += 1
            continue

        run_batches: list[list[_DenseBatchItem]] = []
        while idx < len(segments) and segments[idx][0] == "batch":
            run_batches.append(segments[idx][1])  # type: ignore[arg-type]
            idx += 1

        ahead = _DENSE_GATHER_AHEAD if stream is not None else 1
        pending_q: deque[_PendingShard0Batch] = deque()
        for b_idx in range(min(ahead, len(run_batches))):
            pending_q.append(
                _start_shard0_batch(run_batches[b_idx], dst=dst, retain=retain, stream=stream, guard=guard)
            )
        for b_idx in range(len(run_batches)):
            if b_idx + ahead < len(run_batches):
                pending_q.append(
                    _start_shard0_batch(run_batches[b_idx + ahead], dst=dst, retain=retain, stream=stream, guard=guard)
                )
            yield from _finish_shard0_batch(pending_q.popleft(), guard=guard)


def gather_layer_dense_buckets(
    layer_items: Sequence[tuple[str, Sequence[tuple[str, torch.nn.Parameter]]]],
    folds: LoraFolds,
    *,
    dst: int,
    retain: bool,
    stream: torch.cuda.Stream | None,
    guard: DeferredRankFailure | None = None,
    peft_prefix: str | None = None,
    ep_layers: Mapping[str, EPMoELayerBase] | None = None,
) -> dict[str, list[tuple[str, torch.Tensor]]]:
    """COLLECTIVE. Gather dense parameters for multiple EP layers at once, coalescing ALL ``Shard(0)`` tensors across
    layers without breaking batches on replicated parameters (such as GPT-OSS ``self_attn.sinks``). Returns
    ``{layer_name: [(param_name, full_tensor), ...]}`` in exact per-layer order on ``dst`` (empty lists elsewhere)."""
    shard0_flat: list[tuple[str, torch.nn.Parameter]] = []
    fallback_flat: list[tuple[str, torch.nn.Parameter]] = []

    for _layer_name, items in layer_items:
        for name, param in items:
            if _is_batchable_shard0_dtensor(param, folds, dst):
                shard0_flat.append((name, param))
            else:
                fallback_flat.append((name, param))

    gathered_by_name: dict[str, torch.Tensor] = {}
    batches = _build_shard0_batches(shard0_flat, folds, dst=dst)
    ahead = _DENSE_GATHER_AHEAD if stream is not None else 1
    pending_q: deque[_PendingShard0Batch] = deque()
    for b_idx in range(min(ahead, len(batches))):
        pending_q.append(_start_shard0_batch(batches[b_idx], dst=dst, retain=retain, stream=stream, guard=guard))
    for b_idx in range(len(batches)):
        if b_idx + ahead < len(batches):
            pending_q.append(
                _start_shard0_batch(batches[b_idx + ahead], dst=dst, retain=retain, stream=stream, guard=guard)
            )
        for name, tensor, _owned in _finish_shard0_batch(pending_q.popleft(), guard=guard):
            if tensor is not None:
                gathered_by_name[name] = tensor

    for name, param in fallback_flat:
        data = materialize_dtensor(lora_folded_data(param, folds))
        if retain and (guard is None or guard.reason is None):
            gathered_by_name[name] = data
        del data

    buckets: dict[str, list[tuple[str, torch.Tensor]]] = {}
    for layer_name, items in layer_items:
        layer_list: list[tuple[str, torch.Tensor]] = []
        if retain:
            for name, _param in items:
                if peft_prefix is not None:
                    hub_name = name
                    if ep_layers:
                        for ep_name, ep_layer in ep_layers.items():
                            prefix = f"{ep_name}."
                            if hub_name.startswith(prefix):
                                hub_name = prefix + ep_layer.FAMILY.to_hub_key(hub_name[len(prefix) :])
                                break
                    if plain_peft_param_name(hub_name, peft_prefix) is None:
                        gathered_by_name.pop(name, None)
                        continue
                tensor = gathered_by_name.pop(name, None)
                if tensor is not None:
                    layer_list.append((name, tensor))
        buckets[layer_name] = layer_list
    return buckets


def _param_full_bytes(param: torch.nn.Parameter) -> int:
    numel = 1
    for dim in param.shape:
        numel *= dim
    return numel * param.dtype.itemsize


def partition_dense_by_ep_layer(
    ep_layers: Mapping[str, EPMoELayerBase],
    dense_items: Sequence[tuple[str, torch.nn.Parameter]],
    buffer_entries: Sequence[tuple[str, EPMoELayerBase, str]] = (),
) -> InterleavedDensePartition:
    """Assign each dense parameter and engine-loaded buffer to its parent EP decoder block so layer ``L``'s dense
    weights pack at the front of layer ``L``'s expert slab (hiding vLLM's layerwise reload CPU work inside the expert
    NVLink broadcast). Standalone non-block modules >=64 MiB (e.g. ``embed_tokens``, ``lm_head``) stay in
    ``large_global_dense`` (streaming first zero-copy); small global modules (e.g. final ``norm``) prepend to the
    first EP layer's slab so large globals never ``torch.cat``."""
    layer_dense: dict[str, list[tuple[str, torch.nn.Parameter]]] = {name: [] for name in ep_layers}
    layer_buffers: dict[str, list[tuple[str, EPMoELayerBase, str]]] = {name: [] for name in ep_layers}
    extra_buffers: list[tuple[str, EPMoELayerBase, str]] = []

    if not ep_layers:
        return InterleavedDensePartition(
            large_global_dense=list(dense_items),
            extra_buffers=list(buffer_entries),
            layer_dense=layer_dense,
            layer_buffers=layer_buffers,
        )

    # Map unique decoder-block prefixes (e.g. "model.layers.0.") -> EP layer name ("model.layers.0.mlp").
    prefix_counts: dict[str, int] = {}
    layer_prefixes: list[tuple[str, str]] = []
    for layer_name in ep_layers:
        parent = layer_name.rpartition(".")[0]
        if parent:
            prefix = f"{parent}."
            prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
            layer_prefixes.append((prefix, layer_name))
    unique_prefixes = [(prefix, lname) for prefix, lname in layer_prefixes if prefix_counts[prefix] == 1]
    # Longest prefix first in case of nested prefixes.
    unique_prefixes.sort(key=lambda item: len(item[0]), reverse=True)

    non_block_dense: list[tuple[str, torch.nn.Parameter]] = []
    for name, param in dense_items:
        assigned = False
        for prefix, layer_name in unique_prefixes:
            if name.startswith(prefix):
                layer_dense[layer_name].append((name, param))
                assigned = True
                break
        if not assigned:
            non_block_dense.append((name, param))

    # Keep all parameters of a non-block module (e.g. weight + bias) together when splitting large vs small globals.
    module_bytes: dict[str, int] = {}
    for name, param in non_block_dense:
        parent = name.rpartition(".")[0]
        module_bytes[parent] = module_bytes.get(parent, 0) + _param_full_bytes(param)

    large_global_dense: list[tuple[str, torch.nn.Parameter]] = []
    small_global_dense: list[tuple[str, torch.nn.Parameter]] = []
    for name, param in non_block_dense:
        parent = name.rpartition(".")[0]
        if module_bytes[parent] >= _LARGE_GLOBAL_DENSE_BYTES:
            large_global_dense.append((name, param))
        else:
            small_global_dense.append((name, param))

    if small_global_dense:
        first_layer = next(iter(ep_layers))
        layer_dense[first_layer] = [*small_global_dense, *layer_dense[first_layer]]

    for entry in buffer_entries:
        layer_name = entry[0]
        if layer_name in layer_buffers:
            layer_buffers[layer_name].append(entry)
        else:
            extra_buffers.append(entry)

    return InterleavedDensePartition(
        large_global_dense=large_global_dense,
        extra_buffers=extra_buffers,
        layer_dense=layer_dense,
        layer_buffers=layer_buffers,
    )


def _predict_ep_layer_manifest(
    layer_name: str,
    layer: EPMoELayerBase,
    peft_prefix: str | None,
    sync_device: torch.device,
) -> list[tuple[str, torch.dtype, tuple[int, ...]]] | None:
    """Exact ``(hub_name, dtype, shape)`` entries that ``start_fast_ep_gather`` emits for ``layer`` (biases first to
    guarantee clean per-layer slab flushes), or ``None``."""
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
            gate_up_entry = (f"{prefix}gate_up_proj", *base_params["gate_up_proj"])
            gate_up_bias = base_params.get("gate_up_proj_bias")
        else:
            dtype, g_shape = base_params[gate]
            gate_up_entry = (f"{prefix}gate_up_proj", dtype, (*g_shape[:-1], 2 * g_shape[-1]))
            if f"{gate}_bias" in base_params:
                b_dtype, b_shape = base_params[f"{gate}_bias"]
                gate_up_bias = (b_dtype, (*b_shape[:-1], 2 * b_shape[-1]))
            else:
                gate_up_bias = None
        if gate_up_bias is not None:
            specs.append((f"{prefix}gate_up_proj_bias", *gate_up_bias))
        if "down_proj_bias" in base_params:
            specs.append((f"{prefix}down_proj_bias", *base_params["down_proj_bias"]))
        specs.append((f"{prefix}down_proj", *base_params["down_proj"]))
        specs.append(gate_up_entry)
    else:
        if "gate_up_proj_bias" in base_params:
            specs.append((f"{prefix}gate_up_proj_bias", *base_params["gate_up_proj_bias"]))
        if "down_proj_bias" in base_params:
            specs.append((f"{prefix}down_proj_bias", *base_params["down_proj_bias"]))
        d_dtype, d_shape = base_params["down_proj"]
        specs.append((f"{prefix}down_proj", d_dtype, (d_shape[0], d_shape[2], d_shape[1])))
        if "gate_up_proj" in base_params:
            dtype, shape = base_params["gate_up_proj"]
            specs.append((f"{prefix}gate_up_proj", dtype, (shape[0], shape[2], shape[1])))
        else:
            dtype, g_shape = base_params["gate_proj"]
            _, u_shape = base_params["up_proj"]
            specs.append((f"{prefix}gate_up_proj", dtype, (g_shape[0], g_shape[2] + u_shape[2], g_shape[1])))

    resolved: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
    for rel_key, dtype, shape in specs:
        full_name = f"{layer_name}.{layer.FAMILY.to_hub_key(rel_key)}"
        if peft_prefix is not None:
            full_name = plain_peft_param_name(full_name, peft_prefix)
            if full_name is None:
                continue
        resolved.append((full_name, dtype, shape))
    return resolved


def _predict_dense_entry(
    name: str,
    param: torch.nn.Parameter,
    rename_ep_layers: Mapping[str, EPMoELayerBase],
    peft_prefix: str | None,
    sync_device: torch.device,
) -> tuple[str, torch.dtype, tuple[int, ...]] | None | bool:
    """Return ``(hub_name, dtype, shape)``, ``False`` when dropped by PEFT filter, or ``None`` if unplannable."""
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
            return False
    return (hub_name, param.dtype, tuple(param.shape))


def _predict_buffer_entry(
    layer_name: str,
    layer: EPMoELayerBase,
    attr: str,
    peft_prefix: str | None,
    sync_device: torch.device,
) -> tuple[str, torch.dtype, tuple[int, ...]] | None | bool:
    owner, _, leaf = attr.rpartition(".")
    buf = getattr(layer.get_submodule(owner), leaf)
    if buf.device != sync_device or buf.ndim == 0:
        return None
    full_name = f"{layer_name}.{layer.FAMILY.to_hub_key(attr)}"
    if peft_prefix is not None:
        full_name = plain_peft_param_name(full_name, peft_prefix)
        if full_name is None:
            return False
    return (full_name, buf.dtype, tuple(buf.shape))


def globals_close_cleanly(
    large_global_dense: Sequence[tuple[str, torch.nn.Parameter]],
    extra_buffers: Sequence[tuple[str, EPMoELayerBase, str]],
    *,
    budget: int = PACKED_BUFFER_BYTES,
) -> bool:
    """Whether ``large_global_dense`` + ``extra_buffers`` close a packed buffer with zero residual bytes entering EP
    layer 0 (rank-uniform via ``HALO_WEIGHT_SYNC_PACKED_MB``). When ``False`` (e.g. ``PACKED_MB=4096`` where
    ``embed_tokens + lm_head = 2.16 GiB <= 4 GiB``), placing globals at the tail lets EP layers start at offset 0 and
    flush cleanly on exact whole-layer boundaries."""
    if not large_global_dense and not extra_buffers:
        return True
    group = 0
    for _, param in large_global_dense:
        group += _param_full_bytes(param)
        if group > budget:
            group = 0
    for _, layer, attr in extra_buffers:
        owner, _, leaf = attr.rpartition(".")
        buf = getattr(layer.get_submodule(owner), leaf)
        group += buf.numel() * buf.element_size()
        if group > budget:
            group = 0
    return group == 0


def plan_streaming_manifest(
    ep_layers: dict[str, EPMoELayerBase],
    dense_items: list[tuple[str, torch.nn.Parameter]],
    config,
    *,
    peft_prefix: str | None,
    sync_device: torch.device | None,
    all_ep_layers: Mapping[str, EPMoELayerBase] | None = None,
    buffer_entries: list[tuple[str, EPMoELayerBase, str]] | None = None,
    interleave_dense: bool = False,
    packed_budget: int | None = None,
) -> list[tuple[str, torch.dtype, tuple[int, ...]]] | None:
    """Predict the exact ordered ``(hub_name, dtype, shape)`` manifest for a BF16 push with no reverse converters or
    hand-sliced TP params, or ``None`` when any parameter cannot be predicted statically."""
    if sync_device is None or sync_device.type != "cuda":
        return None
    rename_ep_layers = all_ep_layers if all_ep_layers is not None else ep_layers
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

    manifest: list[tuple[str, torch.dtype, tuple[int, ...]]] = []

    if interleave_dense and ep_layers:
        budget = PACKED_BUFFER_BYTES if packed_budget is None else packed_budget
        partition = partition_dense_by_ep_layer(ep_layers, dense_items, resolved_buffers)
        put_globals_first = globals_close_cleanly(partition.large_global_dense, partition.extra_buffers, budget=budget)
        global_entries: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
        for name, param in partition.large_global_dense:
            entry = _predict_dense_entry(name, param, rename_ep_layers, peft_prefix, sync_device)
            if entry is None:
                return None
            if entry is not False:
                global_entries.append(entry)
        for layer_name, layer, attr in partition.extra_buffers:
            entry = _predict_buffer_entry(layer_name, layer, attr, peft_prefix, sync_device)
            if entry is None:
                return None
            if entry is not False:
                global_entries.append(entry)
        if put_globals_first:
            manifest.extend(global_entries)
        for layer_name, layer in ep_layers.items():
            if not supports_fast_ep_gather(layer):
                return None
            for name, param in partition.layer_dense[layer_name]:
                entry = _predict_dense_entry(name, param, rename_ep_layers, peft_prefix, sync_device)
                if entry is None:
                    return None
                if entry is not False:
                    manifest.append(entry)
            for buf_layer_name, buf_layer, attr in partition.layer_buffers[layer_name]:
                entry = _predict_buffer_entry(buf_layer_name, buf_layer, attr, peft_prefix, sync_device)
                if entry is None:
                    return None
                if entry is not False:
                    manifest.append(entry)
            layer_entries = _predict_ep_layer_manifest(layer_name, layer, peft_prefix, sync_device)
            if layer_entries is None:
                return None
            manifest.extend(layer_entries)
        if not put_globals_first:
            manifest.extend(global_entries)
        return manifest

    for layer_name, layer in ep_layers.items():
        if not supports_fast_ep_gather(layer):
            return None
        layer_entries = _predict_ep_layer_manifest(layer_name, layer, peft_prefix, sync_device)
        if layer_entries is None:
            return None
        manifest.extend(layer_entries)

    for layer_name, layer, attr in resolved_buffers:
        entry = _predict_buffer_entry(layer_name, layer, attr, peft_prefix, sync_device)
        if entry is None:
            return None
        if entry is not False:
            manifest.append(entry)

    for name, param in dense_items:
        entry = _predict_dense_entry(name, param, rename_ep_layers, peft_prefix, sync_device)
        if entry is None:
            return None
        if entry is not False:
            manifest.append(entry)
    return manifest
