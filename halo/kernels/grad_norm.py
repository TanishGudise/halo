"""The sum of squares of many gradient shards, fp32-accumulated, in one Triton launch per dtype for up to
:data:`_MAX_TENSORS_PER_LAUNCH` shards, for the clip's global L2 norm, where ``torch._foreach_norm`` launches about a
kernel per shard. Not bit for bit ``_foreach_norm`` (another summation order, no per-shard root), so the norm can move
in its last bits; the partition follows the shapes, so it repeats run to run."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_FUSED_GRAD_NORM=0`` keeps ``torch._foreach_norm`` for the clip's norm.
_FUSED_GRAD_NORM_ENABLED = env_flag("HALO_FUSED_GRAD_NORM", True)

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLOCK_SIZE = 2048
# A program reads this many blocks of one shard: 32K elements, so a 13B-element rank takes ~400K programs.
_BLOCKS_PER_PROGRAM = 16
# Each program binary-searches its shard in the launch's first-program row: 10 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 1024
# Rows of the int64 index table: first program, element count, element offset from the launch's base shard.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_OFFSET = tl.constexpr(2)
_INDEX_ROWS = 3


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit(do_not_specialize=["num_tensors"])
def _sum_squares_kernel(
    base_ptr,
    index_table,
    num_tensors,
    partials_ptr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Program ``pid`` writes the fp32 sum of squares of its ``BLOCKS_PER_PROGRAM`` blocks of one shard to
    ``partials_ptr[pid]``. The shard is binary-searched in the sorted first-program row; a probe past ``num_tensors``
    reads the last shard's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    offset = tl.load(index_table + _ROW_OFFSET * num_tensors + tensor)
    first = (pid - tl.load(index_table + _ROW_FIRST_PROGRAM * num_tensors + tensor)) * (
        BLOCKS_PER_PROGRAM * BLOCK_SIZE
    )
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    # Fast path (~99.9% of programs): 16-byte aligned shard offset and full program span in bounds ->
    # unmasked 128-bit v4.b32 streaming loads instead of scalar ld.global.b16 (bit-identical summation order).
    if ((offset & 7) == 0) and (first + BLOCKS_PER_PROGRAM * BLOCK_SIZE <= n_elements):
        aligned_offset = (offset >> 3) * 8
        for block in tl.static_range(BLOCKS_PER_PROGRAM):
            idx = first + block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            x = tl.load(base_ptr + aligned_offset + idx, eviction_policy="evict_first").to(tl.float32)
            acc += x * x
    else:
        for block in range(BLOCKS_PER_PROGRAM):
            idx = first + block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            x = tl.load(base_ptr + offset + idx, mask=idx < n_elements, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            acc += x * x
    tl.store(partials_ptr + pid, tl.sum(acc, axis=0))


def _table_size(count: int) -> int:
    return triton.next_power_of_2(max(count, 1))


def _index_table(shards: list[torch.Tensor]) -> tuple[torch.Tensor, int] | None:
    """The launch's index table and its program count; ``None`` when a shard is not element-aligned to the first."""
    base, size = shards[0].data_ptr(), shards[0].element_size()
    per_program = _BLOCKS_PER_PROGRAM * _BLOCK_SIZE
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    programs = 0
    for shard in shards:
        byte_offset = shard.data_ptr() - base
        if byte_offset % size:
            return None
        rows[_ROW_FIRST_PROGRAM.value].append(programs)
        rows[_ROW_NUMEL.value].append(shard.numel())
        rows[_ROW_OFFSET.value].append(byte_offset // size)
        programs += -(-shard.numel() // per_program)
    return torch.tensor(rows, dtype=torch.int64), programs


def fusable(shards: list[torch.Tensor]) -> bool:
    """One device, contiguous shards of a supported dtype."""
    return bool(shards) and all(
        shard.is_contiguous() and shard.dtype in _DTYPES and shard.device == shards[0].device for shard in shards
    )


_RING_SLOTS = 16
_INDEX_RING: dict[
    tuple[torch.device, int], tuple[list[torch.Tensor], list[torch.Tensor], list[torch.cuda.Event | None], int]
] = {}


def _stage_index(index: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy contiguous ``(_INDEX_ROWS, cols)`` ``index`` through a reusable 1D-flat pinned host+device ring buffer.

    Returns a strictly C-contiguous ``(_INDEX_ROWS, cols)`` view on ``device`` (zero per-step ``cudaHostAlloc``)
    with per-slot CUDA event guards so slot reuse never races an in-flight H2D copy.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return index
    rows, cols = index.shape
    cap = max(64, 1 << (max(cols, 1) - 1).bit_length())
    key = (device, cap)
    entry = _INDEX_RING.get(key)
    if entry is None:
        flat_cap = rows * cap
        hosts = [torch.empty(flat_cap, dtype=torch.int64, pin_memory=True) for _ in range(_RING_SLOTS)]
        devs = [torch.empty(flat_cap, dtype=torch.int64, device=device) for _ in range(_RING_SLOTS)]
        events: list[torch.cuda.Event | None] = [None] * _RING_SLOTS
        slot = 0
    else:
        hosts, devs, events, slot = entry
    ev = events[slot]
    if ev is not None and not ev.query():
        ev.synchronize()
    n = rows * cols
    h = hosts[slot][:n].view(rows, cols)
    d = devs[slot][:n].view(rows, cols)
    h.copy_(index)
    d.copy_(h, non_blocking=True)
    if ev is None:
        ev = torch.cuda.Event()
        events[slot] = ev
    ev.record(torch.cuda.current_stream(device))
    _INDEX_RING[key] = (hosts, devs, events, (slot + 1) % _RING_SLOTS)
    return d


def sum_of_squares(shards: list[torch.Tensor]) -> torch.Tensor | None:
    """The fp32 sum of every element squared over ``shards``, 0-dim on their device; ``None`` where the kernel cannot
    take them (:func:`fusable`, or a shard not element-aligned to its launch's first), for the caller's fallback."""
    if not fusable(shards):
        return None
    device = shards[0].device
    launches: list[tuple[list[torch.Tensor], torch.Tensor, int]] = []
    total_programs = 0
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    for shard in shards:
        if shard.numel():
            by_dtype.setdefault(shard.dtype, []).append(shard)
    for group in by_dtype.values():
        for start in range(0, len(group), _MAX_TENSORS_PER_LAUNCH):
            chunk = group[start : start + _MAX_TENSORS_PER_LAUNCH]
            table = _index_table(chunk)
            if table is None:
                return None
            index, programs = table
            launches.append((chunk, index, programs))
            total_programs += programs
    if not total_programs:
        return torch.zeros((), dtype=torch.float32, device=device)
    partials = torch.empty(total_programs, dtype=torch.float32, device=device)
    written = 0
    for chunk, index, programs in launches:
        index = _stage_index(index, device)
        _sum_squares_kernel[(programs,)](
            chunk[0],
            index,
            len(chunk),
            partials[written:],
            TABLE_SIZE=_table_size(len(chunk)),
            BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
            BLOCK_SIZE=_BLOCK_SIZE,
        )
        written += programs
    return partials.sum()


def fused_grad_norm_enabled() -> bool:
    return _FUSED_GRAD_NORM_ENABLED
