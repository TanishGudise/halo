#!/usr/bin/env python
"""Multi-buffer vLLM streaming weight sync, zero-copy single-tensor packing, condition-based call waits, and
double-buffered SGLang arena staging."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
import torch

import halo.weight_sync.clients.vllm as vllm_module
from halo.weight_sync.clients.server_calls import AsyncCall, wait_for_calls
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.staging import ArenaChunkStager, DoubleArenaChunkStager
from halo.weight_sync.transport.packed_broadcast import PACKED_NUM_BUFFERS, materialize_packed_group, pack_tensors
from tests.common.weight_sync import Wire, offline_client


class _FakeStream:
    device = torch.device("cpu")


class _FakeCommunicator:
    def __init__(self):
        self.device = torch.device("cpu")
        self.aborted = False
        self.broadcasts: list[tuple[int, torch.Tensor]] = []

    def abort(self) -> None:
        self.aborted = True


def _streaming_vllm_client(
    monkeypatch, *, packed_budget: int = 16
) -> tuple[VLLMWeightSyncClient, _FakeCommunicator, list[dict]]:
    client = offline_client(VLLMWeightSyncClient)
    comm = _FakeCommunicator()
    client._transport = comm
    client._sync_device = torch.device("cpu")
    client._packed_streams = [_FakeStream() for _ in range(PACKED_NUM_BUFFERS)]
    declared_bodies: list[dict] = []

    monkeypatch.setattr(vllm_module, "PACKED_BUFFER_BYTES", packed_budget)
    monkeypatch.setattr(vllm_module, "WEIGHT_SYNC_CHUNK_BYTES", packed_budget)
    monkeypatch.setattr(vllm_module, "_STREAM_MAX_DECLARED_BYTES", 1024 * packed_budget)

    def fake_broadcast(buffer, index, *, group, streams, ready, cancel=None):
        group.broadcasts.append((index, buffer.clone()))

    monkeypatch.setattr(vllm_module, "broadcast_packed_buffer", fake_broadcast)

    def fake_open():
        client._paused = True
        client._update_session_open = True
        client._update_session_confirmed = True

    def fake_end(*, flushed: bool):
        client._update_session_open = False
        client._update_session_confirmed = False

    def fake_lift(timeout, context):
        client._paused = False

    def fake_declare(entries):
        body = {
            "names": [name for name, _, _ in entries],
            "dtype_names": [str(dtype).split(".")[-1] for _, dtype, _ in entries],
            "shapes": [list(shape) for _, _, shape in entries],
        }
        declared_bodies.append(body)
        return AsyncCall(lambda: None, name="/update_weights")

    monkeypatch.setattr(client, "_start_engine_update", fake_open)
    monkeypatch.setattr(client, "end_engine_update", fake_end)
    monkeypatch.setattr(client, "_lift_pause", fake_lift)
    monkeypatch.setattr(client, "_declare_manifest_slice", fake_declare)
    return client, comm, declared_bodies


def test_pack_tensors_is_zero_copy_for_a_single_tensor_group():
    solo = torch.arange(16, dtype=torch.bfloat16)
    [packed] = pack_tensors([solo], buffer_size_bytes=1024)
    assert packed.data_ptr() == solo.data_ptr(), "a single-tensor group must return a zero-copy uint8 view"

    pair = [torch.arange(4, dtype=torch.bfloat16), torch.arange(4, 8, dtype=torch.bfloat16)]
    [joined] = pack_tensors(pair, buffer_size_bytes=1024)
    assert torch.equal(joined, torch.cat([t.view(torch.uint8).view(-1) for t in pair]))


def test_streaming_update_declares_once_and_alternates_packed_buffers(monkeypatch):
    client, comm, declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    tensors = [
        ("layers.0.gate_up_proj", torch.arange(10, dtype=torch.bfloat16)),  # 20 B > 16 -> buf 0
        ("layers.0.down_proj", torch.arange(6, dtype=torch.bfloat16)),  # 12 B <= 16
        ("layers.1.gate_up_proj", torch.arange(6, dtype=torch.bfloat16)),  # 24 B > 16 -> buf 1
        ("layers.1.down_proj", torch.arange(4, dtype=torch.bfloat16)),  # 8 B tail -> buf 2
    ]
    manifest = [(name, t.dtype, tuple(t.shape)) for name, t in tensors]

    assert client.supports_streaming_manifest()
    client.begin_streaming_update(manifest)
    for name, tensor in tensors:
        client.stream_named_param(name, tensor, owned=True)
    client.finish_weight_update()

    assert len(declared) == 1, f"expected 1 /update_weights RPC for the whole manifest, got {len(declared)}"
    assert declared[0]["names"] == [name for name, _ in tensors]
    assert [idx for idx, _ in comm.broadcasts] == [0, 1, 2], (
        "buffer indices did not advance across double-buffer slots"
    )
    expected_buffers = pack_tensors([t for _, t in tensors], buffer_size_bytes=16)
    assert len(comm.broadcasts) == len(expected_buffers)
    for (_, got), want in zip(comm.broadcasts, expected_buffers, strict=True):
        assert torch.equal(got, want), "streamed packed buffer bytes differed from pack_tensors"
    assert client._paused is False and client._update_open is False and client._chunks_sent == 0


def test_streaming_manifest_mismatch_fails_loud(monkeypatch):
    client, _comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    manifest = [("w0", torch.bfloat16, (4,))]
    client.begin_streaming_update(manifest)

    with pytest.raises(RuntimeError, match="manifest mismatch"):
        client.stream_named_param("w_wrong", torch.zeros(4, dtype=torch.bfloat16), owned=True)
    client.abort_weight_update()
    assert client._paused is False, "abort before first declare must leave the engine resumed and replayable"
    assert client.can_replay_sync is True


def test_streaming_abort_after_declare_aborts_transport_and_marks_unusable(monkeypatch):
    client, comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    manifest = [("w0", torch.bfloat16, (4,)), ("w1", torch.bfloat16, (4,))]
    client.begin_streaming_update(manifest)
    client.stream_named_param("w0", torch.zeros(4, dtype=torch.bfloat16), owned=True)

    client.abort_weight_update()

    assert comm.aborted is True, "aborting mid-stream did not abort the NCCL communicator"
    assert client._unusable_reason is not None, "mid-stream abort did not mark the server unusable"
    assert client._paused is True, "a partly updated server must stay paused"


def test_streaming_early_finish_fails_loud(monkeypatch):
    client, comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    manifest = [("w0", torch.bfloat16, (4,)), ("w1", torch.bfloat16, (4,))]
    client.begin_streaming_update(manifest)
    client.stream_named_param("w0", torch.zeros(4, dtype=torch.bfloat16), owned=True)

    with pytest.raises(RuntimeError, match="ended early"):
        client.finish_weight_update()
    assert comm.aborted is True, "early finish after declare must abort the communicator"
    assert client._unusable_reason is not None


def test_streaming_early_finish_before_declare_closes_session_and_resumes(monkeypatch):
    client, comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    abandoned = []
    monkeypatch.setattr(client, "abandon_update_session", lambda: abandoned.append(True))
    client.begin_streaming_update([("w0", torch.bfloat16, (4,))])

    with pytest.raises(RuntimeError, match="ended early"):
        client.finish_weight_update()
    assert abandoned == [True], "early finish before declare must close the unloaded session before resuming"
    assert client._paused is False and client._unusable_reason is None and comm.aborted is False


def test_wait_for_calls_wakes_on_condition_without_fixed_poll_delay():
    calls = [AsyncCall(lambda: "ok", name="fast") for _ in range(4)]
    started = time.monotonic()
    wait_for_calls(calls, timeout=5.0)
    elapsed = time.monotonic() - started
    assert elapsed < 0.02, f"wait_for_calls took {elapsed * 1000:.1f} ms for instant calls"

    gate = threading.Event()
    blocked = AsyncCall(gate.wait, name="blocked")
    failing = AsyncCall(lambda: (_ for _ in ()).throw(RuntimeError("boom")), name="failing")
    try:
        with pytest.raises(RuntimeError, match="boom"):
            wait_for_calls([blocked, failing], timeout=5.0)
    finally:
        gate.set()
        blocked.join(1.0)


def test_flush_chunk_skips_host_snapshot_sync_after_update_opens(monkeypatch):
    client = offline_client(VLLMWeightSyncClient)
    wire = Wire()
    wire.attach(client)
    monkeypatch.setattr("halo.weight_sync.clients.base.WEIGHT_SYNC_CHUNK_BYTES", 16)
    sync_calls = 0
    order_calls = 0

    def count_sync():
        nonlocal sync_calls
        sync_calls += 1

    def count_order():
        nonlocal order_calls
        order_calls += 1

    monkeypatch.setattr(client, "complete_snapshots", count_sync)
    monkeypatch.setattr(client, "_order_snapshots_on_device", count_order)
    client._snapshot_event = SimpleNamespace(synchronize=count_sync)

    for index in range(4):
        client.update_named_param(f"w{index}", torch.zeros(4, dtype=torch.float32))
    client.finish_weight_update()

    # Once before opening chunk 0, and once inside _close_update; middle chunks use device ordering.
    assert sync_calls == 2, f"expected 2 host snapshot syncs (open + close), got {sync_calls}"
    assert order_calls >= 2, f"expected GPU-side snapshot ordering on open chunks, got {order_calls}"


def test_double_arena_stager_tracks_two_slots_and_releases_cleanly():
    single = ArenaChunkStager()
    double = DoubleArenaChunkStager()
    assert single._num_arenas == 1 and double._num_arenas == 2
    staged = double.stage([("w", torch.arange(4, dtype=torch.bfloat16))])
    assert torch.equal(staged.wire[0], torch.arange(4, dtype=torch.bfloat16))
    double.release()
    assert double.staged_bytes == 0


def test_materialize_packed_group_is_zero_copy_for_adjacent_views_and_coalesces_runs():
    backing = torch.arange(32, dtype=torch.uint8)
    slices = [backing[0:12], backing[12:20], backing[20:32]]
    packed = materialize_packed_group(slices)
    assert packed.data_ptr() == backing.data_ptr()
    assert torch.equal(packed, backing)

    other = torch.arange(100, 108, dtype=torch.uint8)
    mixed = materialize_packed_group([backing[0:12], backing[12:20], other])
    assert torch.equal(mixed, torch.cat([backing[0:20], other]))


def test_streaming_defers_open_wait_so_stream_named_param_overlaps_slow_open(monkeypatch):
    client, comm, declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    open_gate = threading.Event()
    open_started = threading.Event()

    def slow_open():
        open_started.set()
        assert open_gate.wait(timeout=5.0), "slow_open was never released"
        client._paused = True
        client._update_session_open = True
        client._update_session_confirmed = True

    monkeypatch.setattr(client, "_start_engine_update", slow_open)
    tensors = [
        ("w0", torch.arange(4, dtype=torch.bfloat16)),
        ("w1", torch.arange(4, 8, dtype=torch.bfloat16)),
    ]
    manifest = [(name, t.dtype, tuple(t.shape)) for name, t in tensors]
    client.begin_streaming_update(manifest)
    assert open_started.wait(timeout=2.0)

    # Producer streams tensors without blocking on slow_open; worker holds the open/declare/broadcast until released.
    for name, tensor in tensors:
        client.stream_named_param(name, tensor, owned=True)
    open_gate.set()
    client.finish_weight_update()

    assert len(declared) == 1
    assert len(comm.broadcasts) == 1
    assert client._stream_worker is None
    assert client._paused is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
