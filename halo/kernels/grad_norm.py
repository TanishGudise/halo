"""The sum of squares of many gradient shards, fp32-accumulated, in one Triton launch per dtype for up to
:data:`_MAX_TENSORS_PER_LAUNCH` shards, for the clip's global L2 norm, where ``torch._foreach_norm`` launches about a
kernel per shard. Not bit for bit ``_foreach_norm`` (another summation order, no per-shard root), so the norm can move
in its last bits; the partition follows the shapes, so it repeats run to run."""

from __future__ import annotations

from collections import OrderedDict

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_FUSED_GRAD_NORM=0`` keeps ``torch._foreach_norm`` for the clip's norm.
_FUSED_GRAD_NORM_ENABLED = env_flag("HALO_FUSED_GRAD_NORM", True)
# Bounded LRU cache of device-resident index tables keyed by (device, dtype, (data_ptr, numel)...).
# Eliminates per-step ``pin_memory()`` / ``cudaHostAlloc`` and makes ``sum_of_squares`` CUDA-graph-capturable.
_DEVICE_INDEX_CACHE: OrderedDict[tuple, tuple[torch.Tensor, int]] = OrderedDict()
_DEVICE_INDEX_CACHE_MAX = 32
# Reusable 1D-flat pinned host staging ring for cache misses (e.g. eager backward newly allocated grads),
# avoiding per-miss ``cudaHostAlloc`` / ``cudaFreeHost`` while keeping cached device tables independent.
_PINNED_HOST_RING_SLOTS = 16
_PINNED_HOST_RING: dict[int, tuple[list[torch.Tensor], int]] = {}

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


def _stage_index_to_device(index: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Async H2D copy through a reusable 1D-flat pinned host ring, returning an independent device tensor."""
    if not torch.cuda.is_available():
        return index.pin_memory().to(device, non_blocking=True)
    rows, cols = index.shape
    cap = max(64, 1 << (max(cols, 1) - 1).bit_length())
    entry = _PINNED_HOST_RING.get(cap)
    if entry is None:
        flat_cap = rows * cap
        hosts = [torch.empty(flat_cap, dtype=torch.int64, pin_memory=True) for _ in range(_PINNED_HOST_RING_SLOTS)]
        idx = 0
    else:
        hosts, idx = entry
    n = rows * cols
    host_view = hosts[idx][:n].view(rows, cols)
    host_view.copy_(index)
    dev = torch.empty((rows, cols), dtype=torch.int64, device=device)
    dev.copy_(host_view, non_blocking=True)
    _PINNED_HOST_RING[cap] = (hosts, (idx + 1) % _PINNED_HOST_RING_SLOTS)
    return dev


def _cached_index_table(chunk: list[torch.Tensor], device: torch.device) -> tuple[torch.Tensor, int] | None:
    """Return a cached device-resident ``(index_table, programs)`` for ``chunk``.

    The table is a pure function of ``(device, dtype, (data_ptr, numel)...)`` so steady-state steps and CUDA-graph
    captures reuse it with zero host allocations or H2D copies.
    """
    key = (device, chunk[0].dtype, tuple((shard.data_ptr(), shard.numel()) for shard in chunk))
    cached = _DEVICE_INDEX_CACHE.get(key)
    if cached is not None:
        _DEVICE_INDEX_CACHE.move_to_end(key)
        return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    table = _index_table(chunk)
    if table is None:
        return None
    index, programs = table
    # A pageable copy would synchronize the stream.
    if device.type == "cuda":
        index = _stage_index_to_device(index, device)
    _DEVICE_INDEX_CACHE[key] = (index, programs)
    while len(_DEVICE_INDEX_CACHE) > _DEVICE_INDEX_CACHE_MAX:
        _DEVICE_INDEX_CACHE.popitem(last=False)
    return index, programs


def clear_grad_norm_cache() -> None:
    """Release cached device index tables (e.g., at teardown or in tests)."""
    _DEVICE_INDEX_CACHE.clear()


def fusable(shards: list[torch.Tensor]) -> bool:
    """One device, contiguous shards of a supported dtype."""
    return bool(shards) and all(
        shard.is_contiguous() and shard.dtype in _DTYPES and shard.device == shards[0].device for shard in shards
    )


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
            table = _cached_index_table(chunk, device)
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
