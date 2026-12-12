"""Single-launch 128-bit (``v4.b32`` / ``uint4``) multi-tensor pack and scatter-interleave kernels for FSDP2
coalesced single-slab P2P weight sync, with cached static pointer/offset tables and byte-exact unaligned fallbacks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only host without triton
    triton = None
    tl = None
    _HAS_TRITON = False

# 16 KiB per CTA (4096 uint32 words) in 4 unrolled 1024-word steps -> 2x v4.b32 per thread at num_warps=4, 0 spills.
PACK_TILE_BYTES = 16384
_PACK_STEP_U32 = 1024
_PACK_STEP_U8 = 1024


@dataclass(frozen=True)
class BatchPackPlan:
    """Static pointer, offset, byte-length, and cumulative-tile descriptor table for one dense FSDP2 batch.
    Built once on sync #1 and reused across steps 2..N while every shard's ``data_ptr`` stays unchanged."""

    src_ptr_tuple: tuple[int, ...]
    slab_offsets_host: tuple[int, ...]
    nbytes_host: tuple[int, ...]
    total_local_bytes: int
    total_tiles: int
    num_active: int
    src_ptrs_dev: torch.Tensor | None
    slab_offsets_dev: torch.Tensor | None
    nbytes_dev: torch.Tensor | None
    cum_tiles_dev: torch.Tensor | None


def _build_tile_metadata(shards: Sequence[torch.Tensor]) -> tuple[list[int], list[int], list[int], list[int], int]:
    src_ptrs: list[int] = []
    slab_offsets: list[int] = []
    nbytes_list: list[int] = []
    cum_tiles: list[int] = []
    offset = 0
    total_tiles = 0
    for shard in shards:
        nbytes = shard.numel() * shard.element_size()
        if nbytes == 0:
            continue
        src_ptrs.append(shard.data_ptr())
        slab_offsets.append(offset)
        nbytes_list.append(nbytes)
        tiles = (nbytes + PACK_TILE_BYTES - 1) // PACK_TILE_BYTES
        total_tiles += tiles
        cum_tiles.append(total_tiles)
        offset += nbytes
    return src_ptrs, slab_offsets, nbytes_list, cum_tiles, offset


def build_batch_pack_plan(shards: Sequence[torch.Tensor], *, force_device_tables: bool = False) -> BatchPackPlan:
    """Build a reusable :class:`BatchPackPlan` for contiguous 1D byte views (or arbitrary contiguous tensors)."""
    src_ptrs, slab_offsets, nbytes_list, cum_tiles, total_local_bytes = _build_tile_metadata(shards)
    total_tiles = cum_tiles[-1] if cum_tiles else 0
    device = shards[0].device if shards else torch.device("cpu")
    need_dev = len(src_ptrs) > 0 and (device.type == "cuda" or force_device_tables)
    if need_dev:
        src_ptrs_dev = torch.tensor(src_ptrs, dtype=torch.int64, device=device)
        slab_offsets_dev = torch.tensor(slab_offsets, dtype=torch.int64, device=device)
        nbytes_dev = torch.tensor(nbytes_list, dtype=torch.int64, device=device)
        cum_tiles_dev = torch.tensor(cum_tiles, dtype=torch.int32, device=device)
    else:
        src_ptrs_dev = slab_offsets_dev = nbytes_dev = cum_tiles_dev = None
    return BatchPackPlan(
        src_ptr_tuple=tuple(src_ptrs),
        slab_offsets_host=tuple(slab_offsets),
        nbytes_host=tuple(nbytes_list),
        total_local_bytes=total_local_bytes,
        total_tiles=total_tiles,
        num_active=len(src_ptrs),
        src_ptrs_dev=src_ptrs_dev,
        slab_offsets_dev=slab_offsets_dev,
        nbytes_dev=nbytes_dev,
        cum_tiles_dev=cum_tiles_dev,
    )


if _HAS_TRITON:

    @triton.jit
    def _find_tensor_index(cum_tiles_ptr, pid, num_tensors):
        """Binary search ``cum_tiles_ptr[0..num_tensors-1]`` for the first entry strictly greater than ``pid``."""
        lo = 0
        hi = num_tensors - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if tl.load(cum_tiles_ptr + mid) > pid:
                hi = mid
            else:
                lo = mid + 1
        return lo

    @triton.jit
    def _copy_tile_v4(
        anchor_u32_ptr,
        src_addr,
        dst_addr,
        tile_bytes,
        BLOCK_BYTES: tl.constexpr,
        STEP_U32: tl.constexpr,
        STEP_U8: tl.constexpr,
    ):
        """Copy ``tile_bytes`` bytes from ``src_addr`` to ``dst_addr`` using 128-bit ``v4.b32`` vector loads/stores
        on 16-byte aligned spans, with a byte-exact fallback for unaligned offsets or odd byte tails."""
        BLOCK_U32: tl.constexpr = BLOCK_BYTES // 4
        anchor_addr = anchor_u32_ptr.to(tl.int64)
        aligned16 = ((anchor_addr & 15) == 0) & ((src_addr & 15) == 0) & ((dst_addr & 15) == 0)
        if aligned16:
            # Derive both aligned pointers from the 16B-aligned kernel-arg anchor so Triton's AxisInfo preserves
            # 16-byte divisibility and lowers every interior load/store to 128-bit ``v4.b32`` (LDG.128 / STG.128).
            src_u32 = anchor_u32_ptr + tl.multiple_of((src_addr - anchor_addr) >> 2, 4)
            dst_u32 = anchor_u32_ptr + tl.multiple_of((dst_addr - anchor_addr) >> 2, 4)
            if tile_bytes == BLOCK_BYTES:
                for step in tl.static_range(0, BLOCK_U32, STEP_U32):
                    offs = step + tl.arange(0, STEP_U32)
                    offs = tl.max_contiguous(tl.multiple_of(offs, 4), STEP_U32)
                    val = tl.load(src_u32 + offs, eviction_policy="evict_first")
                    tl.store(dst_u32 + offs, val)
            else:
                n_u32 = tile_bytes >> 2
                for step in tl.static_range(0, BLOCK_U32, STEP_U32):
                    offs = step + tl.arange(0, STEP_U32)
                    offs = tl.max_contiguous(tl.multiple_of(offs, 4), STEP_U32)
                    mask = offs < n_u32
                    val = tl.load(src_u32 + offs, mask=mask, eviction_policy="evict_first")
                    tl.store(dst_u32 + offs, val, mask=mask)
                rem_start = n_u32 << 2
                if rem_start < tile_bytes:
                    tail_offs = tl.arange(0, 4)
                    tail_mask = (rem_start + tail_offs) < tile_bytes
                    src_u8 = src_addr.to(tl.pointer_type(tl.uint8))
                    dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
                    tail_val = tl.load(src_u8 + rem_start + tail_offs, mask=tail_mask)
                    tl.store(dst_u8 + rem_start + tail_offs, tail_val, mask=tail_mask)
        else:
            src_u8 = src_addr.to(tl.pointer_type(tl.uint8))
            dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
            for step in tl.static_range(0, BLOCK_BYTES, STEP_U8):
                offs = step + tl.arange(0, STEP_U8)
                mask = offs < tile_bytes
                b = tl.load(src_u8 + offs, mask=mask, eviction_policy="evict_first")
                tl.store(dst_u8 + offs, b, mask=mask)

    @triton.jit
    def _pack_tensors_v4_kernel(
        src_ptrs_ptr,
        dst_offsets_ptr,
        nbytes_ptr,
        cum_tiles_ptr,
        dst_base_u32_ptr,
        num_tensors,
        BLOCK_BYTES: tl.constexpr,
        STEP_U32: tl.constexpr,
        STEP_U8: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_idx = _find_tensor_index(cum_tiles_ptr, pid, num_tensors)
        prev_tiles = tl.where(t_idx > 0, tl.load(cum_tiles_ptr + t_idx - 1, mask=t_idx > 0, other=0), 0)
        byte_off = (pid - prev_tiles).to(tl.int64) * BLOCK_BYTES
        tensor_nbytes = tl.load(nbytes_ptr + t_idx)
        tile_bytes = tl.minimum(BLOCK_BYTES, tensor_nbytes - byte_off)
        src_addr = tl.load(src_ptrs_ptr + t_idx) + byte_off
        dst_addr = dst_base_u32_ptr.to(tl.int64) + tl.load(dst_offsets_ptr + t_idx) + byte_off
        _copy_tile_v4(dst_base_u32_ptr, src_addr, dst_addr, tile_bytes, BLOCK_BYTES, STEP_U32, STEP_U8)

    @triton.jit
    def _scatter_interleave_v4_kernel(
        local_ptrs_ptr,
        slab_offsets_ptr,
        nbytes_ptr,
        cum_tiles_ptr,
        recv_all_ptr,
        packed_u32_ptr,
        total_local_bytes,
        num_tensors,
        dp_size,
        dst_pos,
        BLOCK_BYTES: tl.constexpr,
        STEP_U32: tl.constexpr,
        STEP_U8: tl.constexpr,
    ):
        pid_tile = tl.program_id(0)
        rank_pos = tl.program_id(1)
        t_idx = _find_tensor_index(cum_tiles_ptr, pid_tile, num_tensors)
        prev_tiles = tl.where(t_idx > 0, tl.load(cum_tiles_ptr + t_idx - 1, mask=t_idx > 0, other=0), 0)
        byte_off = (pid_tile - prev_tiles).to(tl.int64) * BLOCK_BYTES
        tensor_nbytes = tl.load(nbytes_ptr + t_idx)
        tile_bytes = tl.minimum(BLOCK_BYTES, tensor_nbytes - byte_off)
        slab_off = tl.load(slab_offsets_ptr + t_idx)

        if rank_pos == dst_pos:
            src_addr = tl.load(local_ptrs_ptr + t_idx) + byte_off
        else:
            peer_idx = tl.where(rank_pos < dst_pos, rank_pos, rank_pos - 1)
            src_addr = recv_all_ptr.to(tl.int64) + peer_idx.to(tl.int64) * total_local_bytes + slab_off + byte_off

        dst_addr = (
            packed_u32_ptr.to(tl.int64)
            + dp_size.to(tl.int64) * slab_off
            + rank_pos.to(tl.int64) * tensor_nbytes
            + byte_off
        )
        _copy_tile_v4(packed_u32_ptr, src_addr, dst_addr, tile_bytes, BLOCK_BYTES, STEP_U32, STEP_U8)


def _u32_anchor(buf: torch.Tensor) -> torch.Tensor:
    """Zero-copy ``uint32`` view of ``buf``'s aligned prefix (or ``uint8`` fallback for tiny ``<4B`` buffers)."""
    n_u32 = buf.numel() // 4
    if n_u32 > 0:
        return buf[: n_u32 * 4].view(torch.uint32)
    return buf


def pack_tensors_to_slab(
    shards: Sequence[torch.Tensor],
    dst_slab: torch.Tensor,
    plan: BatchPackPlan | None = None,
    *,
    force_triton: bool = False,
) -> None:
    """Pack contiguous 1D ``uint8`` views ``shards`` back-to-back into ``dst_slab`` in one Triton launch on CUDA
    (or slice-copy fallback on CPU, with zero ``torch.cat`` allocations)."""
    resolved = plan if plan is not None else build_batch_pack_plan(shards, force_device_tables=force_triton)
    if resolved.total_local_bytes == 0:
        return
    if _HAS_TRITON and (dst_slab.is_cuda or force_triton) and dst_slab.numel() >= 4:
        if resolved.src_ptrs_dev is None:
            resolved = build_batch_pack_plan(shards, force_device_tables=True)
        _pack_tensors_v4_kernel[(resolved.total_tiles,)](
            resolved.src_ptrs_dev,
            resolved.slab_offsets_dev,
            resolved.nbytes_dev,
            resolved.cum_tiles_dev,
            _u32_anchor(dst_slab),
            resolved.num_active,
            BLOCK_BYTES=PACK_TILE_BYTES,
            STEP_U32=_PACK_STEP_U32,
            STEP_U8=_PACK_STEP_U8,
            num_warps=4,
        )
        return
    offset = 0
    for shard in shards:
        nbytes = shard.numel()
        if nbytes:
            dst_slab[offset : offset + nbytes].copy_(shard)
            offset += nbytes


def scatter_interleave_to_packed(
    local_shards: Sequence[torch.Tensor],
    recv_all: torch.Tensor,
    packed: torch.Tensor,
    *,
    dp_size: int,
    dst_pos: int,
    plan: BatchPackPlan | None = None,
    force_triton: bool = False,
) -> None:
    """Interleave ``dst``'s ``local_shards`` and ``dp_size - 1`` contiguous peer slabs in ``recv_all`` directly into
    ``packed`` (exact vLLM wire layout ``[t0_r0, t0_r1, ..., t1_r0, t1_r1, ...]``) in one Triton launch on CUDA."""
    resolved = plan if plan is not None else build_batch_pack_plan(local_shards, force_device_tables=force_triton)
    if resolved.total_local_bytes == 0:
        return
    if _HAS_TRITON and (packed.is_cuda or force_triton) and packed.numel() >= 4:
        if resolved.src_ptrs_dev is None:
            resolved = build_batch_pack_plan(local_shards, force_device_tables=True)
        _scatter_interleave_v4_kernel[(resolved.total_tiles, dp_size)](
            resolved.src_ptrs_dev,
            resolved.slab_offsets_dev,
            resolved.nbytes_dev,
            resolved.cum_tiles_dev,
            recv_all,
            _u32_anchor(packed),
            resolved.total_local_bytes,
            resolved.num_active,
            dp_size,
            dst_pos,
            BLOCK_BYTES=PACK_TILE_BYTES,
            STEP_U32=_PACK_STEP_U32,
            STEP_U8=_PACK_STEP_U8,
            num_warps=4,
        )
        return
    total_local = resolved.total_local_bytes
    peer_slabs = recv_all.view(dp_size - 1, total_local)
    slab_off = 0
    for shard in local_shards:
        nbytes = shard.numel()
        if not nbytes:
            continue
        base = dp_size * slab_off
        packed[base + dst_pos * nbytes : base + (dst_pos + 1) * nbytes].copy_(shard)
        peer_idx = 0
        for rank_pos in range(dp_size):
            if rank_pos == dst_pos:
                continue
            packed[base + rank_pos * nbytes : base + (rank_pos + 1) * nbytes].copy_(
                peer_slabs[peer_idx, slab_off : slab_off + nbytes]
            )
            peer_idx += 1
        slab_off += nbytes
