"""Pack weights into buffers (1 GiB by default) and broadcast each as one NCCL op, rotating CUDA streams (the wire
format is vendored from vLLM v0.18.0, Apache-2.0), and the send-buffer bookkeeping the staging shares: the caching
allocator reuses a block only for the stream that allocated it and knows another stream's reads only once recorded."""

import weakref
from collections import deque
from collections.abc import Callable, Sequence

import torch

from halo.env import env_positive_int
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S, bounded_event_sync, bounded_stream_sync
from halo.weight_sync.transport.pynccl import PyNcclCommunicator

# Wire parameters, read once at import. vLLM's engine takes both from the trainer at /init_weight_transfer_engine, so
# the two ends cannot disagree; each buffer in flight costs its size on the sync GPU and on the engine's GPU.
# 3 buffers keep vLLM's load_weights overlapped across two queued broadcasts without 2-buffer bimodal serialization
# (+~1-3 GiB on GPU 0; 253.2 GiB peak <= 255 GiB <= 256 GiB B300 bar).
PACKED_BUFFER_BYTES = env_positive_int("HALO_WEIGHT_SYNC_PACKED_MB", 1024) << 20
PACKED_NUM_BUFFERS = env_positive_int("HALO_WEIGHT_SYNC_PACKED_BUFFERS", 3)
# Cap on one streamed /update_weights declaration; the engine packs each declaration on its own.
STREAM_SLICE_BYTES = 64 * PACKED_BUFFER_BYTES

# Per-communicator ring of in-flight broadcast completion events (weakref-evicted on communicator GC).
_packed_ring_events: dict[int, tuple[weakref.ref, deque[torch.cuda.Event]]] = {}


def packed_group_ends(
    sizes: Sequence[int], budget: int = PACKED_BUFFER_BYTES, slice_bytes: int = STREAM_SLICE_BYTES
) -> set[int]:
    """Indices of the tensors that close a packed buffer when tensors of ``sizes`` bytes stream as one manifest, as
    the vLLM client and vLLM 0.32.0's consumer both cut them: a declaration ends before it would pass ``slice_bytes``,
    and a buffer ends on the tensor that passes ``budget`` or at its declaration's end."""
    ends: set[int] = set()
    group = in_slice = slice_total = 0
    for index, nbytes in enumerate(sizes):
        if in_slice and slice_total + nbytes > slice_bytes:
            ends.add(index - 1)
            group = in_slice = slice_total = 0
        in_slice += 1
        slice_total += nbytes
        group += nbytes
        if group > budget:
            ends.add(index)
            group = 0
    if sizes:
        ends.add(len(sizes) - 1)
    return ends


def allocate_send_buffer(
    nbytes: int,
    device: torch.device | None,
    *,
    pool_stream: torch.cuda.Stream,
    send_stream: torch.cuda.Stream,
) -> torch.Tensor:
    """A ``uint8`` send buffer drawn from ``pool_stream``'s pool and held for ``send_stream``, which must already wait
    on ``pool_stream``. Drawn from the caller's stream, it returns to the pool the next client and the training step
    use instead of stranding one per reconnect."""
    with torch.cuda.stream(pool_stream):
        buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
    buffer.record_stream(send_stream)
    return buffer


def hold_for_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """Keep a CUDA ``tensor`` from reuse until ``stream``'s queued reads retire, as the caller drops a chunk's
    snapshots on the engine's reply, possibly before the send stream read them."""
    if tensor.is_cuda:
        tensor.record_stream(stream)


def _view_storage_span(first: torch.Tensor, total_bytes: int) -> torch.Tensor:
    """Zero-copy 1D uint8 view covering ``total_bytes`` starting at ``first`` within its storage."""
    storage = first.untyped_storage()
    offset = first.data_ptr() - storage.data_ptr()
    view = torch.empty(0, dtype=torch.uint8, device=first.device)
    view.set_(storage, offset, (total_bytes,))
    return view


def materialize_packed_group(group: Sequence[torch.Tensor]) -> torch.Tensor:
    """Concatenate 1D uint8 tensors into one packed buffer, collapsing contiguous adjacent slices of the same
    underlying storage into zero-copy views (so a whole pre-packed group copies zero bytes)."""
    if len(group) == 1:
        return group[0]
    runs: list[torch.Tensor] = []
    run_start = group[0]
    run_storage_ptr = run_start.untyped_storage().data_ptr()
    run_end_ptr = run_start.data_ptr() + run_start.numel()
    run_count = 1
    for tensor in group[1:]:
        same_run = tensor.untyped_storage().data_ptr() == run_storage_ptr and tensor.data_ptr() == run_end_ptr
        if same_run:
            run_end_ptr += tensor.numel()
            run_count += 1
            continue
        runs.append(run_start if run_count == 1 else _view_storage_span(run_start, run_end_ptr - run_start.data_ptr()))
        run_start = tensor
        run_storage_ptr = tensor.untyped_storage().data_ptr()
        run_end_ptr = tensor.data_ptr() + tensor.numel()
        run_count = 1
    runs.append(run_start if run_count == 1 else _view_storage_span(run_start, run_end_ptr - run_start.data_ptr()))
    return runs[0] if len(runs) == 1 else torch.cat(runs, dim=0)


def pack_tensors(tensors: Sequence[torch.Tensor], buffer_size_bytes: int = PACKED_BUFFER_BYTES) -> list[torch.Tensor]:
    """``tensors`` concatenated as bytes on the current stream, into buffers that each close once past
    ``buffer_size_bytes``. ``buffer_size_bytes`` and :data:`PACKED_NUM_BUFFERS` are wire parameters the consumer
    unpacks with."""
    groups: list[list[torch.Tensor]] = [[]]
    size = 0
    for tensor in tensors:
        flat = tensor.contiguous().view(torch.uint8).view(-1)
        groups[-1].append(flat)
        size += flat.numel()
        if size > buffer_size_bytes:
            groups.append([])
            size = 0
    return [materialize_packed_group(group) for group in groups if group]


def _evict_ring(group_id: int, expected_ref: weakref.ref) -> None:
    entry = _packed_ring_events.get(group_id)
    if entry is not None and entry[0] is expected_ref:
        _packed_ring_events.pop(group_id, None)


def _ring_for_group(group: object) -> deque[torch.cuda.Event]:
    group_id = id(group)
    entry = _packed_ring_events.get(group_id)
    if entry is not None and entry[0]() is group:
        return entry[1]
    ring: deque[torch.cuda.Event] = deque()
    try:
        ref = weakref.ref(group)
    except TypeError:
        return ring
    _packed_ring_events[group_id] = (ref, ring)
    weakref.finalize(group, _evict_ring, group_id, ref)
    return ring


def clear_packed_ring(group: object | None) -> None:
    """Drop tracked in-flight ring events for ``group`` after a slice completes or transport closes."""
    if group is None:
        return
    entry = _packed_ring_events.get(id(group))
    if entry is not None and entry[0]() is group:
        entry[1].clear()


def broadcast_packed_buffer(
    buffer: torch.Tensor,
    index: int,
    *,
    group: PyNcclCommunicator,
    streams: list[torch.cuda.Stream],
    ready: torch.cuda.Event | None,
    cancel: Callable[[], bool] | None = None,
) -> None:
    """Broadcast one packed byte buffer on ``streams[index % PACKED_NUM_BUFFERS]`` once ``ready`` has passed, using
    non-blocking CUDA event ring backpressure (depth ``len(streams)``) so the host never stalls on steady-state ring
    slots while matching the engine's receive ring and detecting a dead peer within :data:`CHUNK_SYNC_TIMEOUT_S`."""
    if len(streams) != PACKED_NUM_BUFFERS:
        raise ValueError(f"streams must match PACKED_NUM_BUFFERS ({PACKED_NUM_BUFFERS}), got {len(streams)}")
    if cancel is not None and cancel():
        group.abort()
        raise RuntimeError("NCCL weight-sync packed weight broadcast aborted because the server rejected the update")
    ring = _ring_for_group(group)
    if index == 0:
        ring.clear()
    # Match the engine's active receive ring depth so GPU 0 stays free of extra in-flight buffer contention.
    max_inflight = len(streams)
    while len(ring) >= max_inflight:
        oldest = ring.popleft()
        if not oldest.query():
            bounded_event_sync(
                oldest,
                timeout_s=CHUNK_SYNC_TIMEOUT_S,
                what="packed weight broadcast",
                abort=group.abort,
                cancel=cancel,
            )
    stream = streams[index % PACKED_NUM_BUFFERS]
    track_events = buffer.is_cuda or getattr(group, "device", torch.device("cpu")).type == "cuda"
    with torch.cuda.stream(stream):
        if ready is not None:
            stream.wait_event(ready)
        hold_for_stream(buffer, stream)
        group.broadcast(buffer)
        if track_events:
            done = torch.cuda.Event()
            done.record(stream)
            ring.append(done)


def broadcast_packed(
    buffers: Sequence[torch.Tensor],
    group: PyNcclCommunicator,
    streams: list[torch.cuda.Stream],
    *,
    ready: torch.cuda.Event | None,
) -> None:
    """Broadcast each of ``buffers`` as one NCCL op, on one of ``streams`` per buffer in turn, once ``ready`` (recorded
    by the packing) has passed. The buffers are only read, so any number of communicators may send the same ones."""
    if len(streams) != PACKED_NUM_BUFFERS:
        raise ValueError(f"streams must match PACKED_NUM_BUFFERS ({PACKED_NUM_BUFFERS}), got {len(streams)}")
    for index, buffer in enumerate(buffers):
        stream = streams[index % PACKED_NUM_BUFFERS]
        bounded_stream_sync(stream, timeout_s=CHUNK_SYNC_TIMEOUT_S, what="packed weight broadcast", abort=group.abort)
        with torch.cuda.stream(stream):
            if ready is not None:
                stream.wait_event(ready)
            hold_for_stream(buffer, stream)
            group.broadcast(buffer)
