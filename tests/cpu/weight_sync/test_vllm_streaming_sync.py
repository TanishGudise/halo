#!/usr/bin/env python
"""Multi-buffer vLLM streaming weight sync, its per-phase timing line and env-set packed geometry, zero-copy
single-tensor packing, condition-based call waits, and double-buffered SGLang arena staging."""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch

import halo.weight_sync.clients.vllm as vllm_module
from halo.weight_sync.clients.server_calls import AsyncCall, wait_for_calls
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.staging import ArenaChunkStager, DoubleArenaChunkStager
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_NUM_BUFFERS,
    materialize_packed_group,
    pack_tensors,
    packed_group_ends,
)
from tests.common.repo import REPO_ROOT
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


def test_a_streamed_sync_logs_its_four_phases(monkeypatch, caplog):
    client, _, _ = _streaming_vllm_client(monkeypatch, packed_budget=16)
    tensors = [("w0", torch.arange(10, dtype=torch.bfloat16)), ("w1", torch.arange(4, dtype=torch.bfloat16))]
    client.begin_streaming_update([(name, t.dtype, tuple(t.shape)) for name, t in tensors])
    for name, tensor in tensors:
        client.stream_named_param(name, tensor, owned=True)
    with caplog.at_level(logging.INFO, logger=vllm_module.__name__):
        client.finish_weight_update()
    [line] = [r.getMessage() for r in caplog.records if "weight sync phases" in r.getMessage()]
    phases, waits = line.split(": ", 1)[1].split("; ")
    assert [part.split()[0] for part in phases.split(", ")] == ["produce", "drain", "close", "resume"]
    assert [part.split()[0] for part in waits.split(", ")] == ["producer_wait", "sender_wait", "open_wait", "queue"]
    values = [float(part.split()[1]) for part in (*phases.split(", "), *waits.split(", "))]
    assert len(values) == 8 and all(value >= 0 for value in values), line
    assert client._stream_started_at is None, "the start stamp must not outlive its sync"


def _captured_waits(monkeypatch) -> list:
    seen: list = []
    real = vllm_module.log_stream_phases
    monkeypatch.setattr(vllm_module, "log_stream_phases", lambda *args: seen.append(args[-1]) or real(*args))
    return seen


def test_a_slow_sender_shows_as_the_producer_waiting_on_a_full_queue(monkeypatch):
    """The engine (here, a 20 ms broadcast) sets the pace: the trainer waits on the queue, the sender on nothing."""
    client, comm, _ = _streaming_vllm_client(monkeypatch, packed_budget=16)
    seen = _captured_waits(monkeypatch)
    real_broadcast = vllm_module.broadcast_packed_buffer

    def slow_broadcast(*args, **kwargs):
        time.sleep(0.02)
        return real_broadcast(*args, **kwargs)

    monkeypatch.setattr(vllm_module, "broadcast_packed_buffer", slow_broadcast)
    # Twelve 20-byte tensors over a 16-byte budget: twelve buffers through a queue of two plus the control slots.
    tensors = [(f"w{i}", torch.arange(10, dtype=torch.bfloat16)) for i in range(12)]
    client.begin_streaming_update([(name, t.dtype, tuple(t.shape)) for name, t in tensors])
    for name, tensor in tensors:
        client.stream_named_param(name, tensor, owned=True)
    client.finish_weight_update()
    [waits] = seen
    assert waits.queue_buffers == PACKED_NUM_BUFFERS
    assert waits.producer > 0.05 and waits.producer > 4 * waits.sender, waits
    assert len(comm.broadcasts) == 12


def test_a_slow_trainer_shows_as_the_sender_waiting_on_an_empty_queue(monkeypatch):
    """The trainer (here, 20 ms per gathered tensor) sets the pace: the sender waits, the trainer never does."""
    client, _, _ = _streaming_vllm_client(monkeypatch, packed_budget=16)
    seen = _captured_waits(monkeypatch)
    tensors = [(f"w{i}", torch.arange(10, dtype=torch.bfloat16)) for i in range(8)]
    client.begin_streaming_update([(name, t.dtype, tuple(t.shape)) for name, t in tensors])
    for name, tensor in tensors:
        time.sleep(0.02)
        client.stream_named_param(name, tensor, owned=True)
    client.finish_weight_update()
    [waits] = seen
    assert waits.producer == 0.0, waits
    assert waits.sender > 0.1, waits


def test_an_early_finish_logs_no_phase_line(monkeypatch, caplog):
    client, _, _ = _streaming_vllm_client(monkeypatch, packed_budget=16)
    tensors = [("w0", torch.arange(4, dtype=torch.bfloat16)), ("w1", torch.arange(4, dtype=torch.bfloat16))]
    client.begin_streaming_update([(name, t.dtype, tuple(t.shape)) for name, t in tensors])
    client.stream_named_param(*tensors[0], owned=True)
    with caplog.at_level(logging.INFO, logger=vllm_module.__name__), pytest.raises(RuntimeError, match="ended early"):
        client.finish_weight_update()
    assert not [r for r in caplog.records if "weight sync phases" in r.getMessage()]


def test_the_packed_geometry_env_reaches_the_engine_join_and_the_streams():
    """Both wire parameters ride ``/init_weight_transfer_engine``, so the engine packs as the trainer does."""
    probe = """
import json
from unittest.mock import patch
import halo.weight_sync.clients.vllm as vllm_module
from halo.weight_sync.transport import packed_broadcast
from tests.common.weight_sync import offline_client
client = offline_client(vllm_module.VLLMWeightSyncClient)
sent = {}
with patch.object(client, "_start_collective_rpc", lambda endpoint, timeout, json: sent.update(json)):
    client.request_engine_join("127.0.0.1", 1234, 2, 1, None)
print(json.dumps({"bytes": packed_broadcast.PACKED_BUFFER_BYTES, "buffers": packed_broadcast.PACKED_NUM_BUFFERS,
                  "chunk": vllm_module.WEIGHT_SYNC_CHUNK_BYTES, "init": sent["init_info"]}))
"""
    env = {**os.environ, "HALO_WEIGHT_SYNC_PACKED_MB": "2048", "HALO_WEIGHT_SYNC_PACKED_BUFFERS": "3"}
    env.pop("HALO_WEIGHT_SYNC_CHUNK_MB", None)
    done = subprocess.run([sys.executable, "-c", probe], env=env, cwd=REPO_ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["bytes"] == 2048 << 20 and got["buffers"] == 3
    assert got["chunk"] == got["bytes"], "the chunk budget must follow the packed buffer, or streaming turns off"
    assert got["init"]["packed_buffer_size_bytes"] == 2048 << 20 and got["init"]["packed_num_buffers"] == 3


def test_off_cuda_the_stream_queue_holds_one_buffer_per_packed_stream_and_the_control_slots(monkeypatch):
    monkeypatch.setattr(vllm_module, "PACKED_NUM_BUFFERS", 3)
    client, _, _ = _streaming_vllm_client(monkeypatch, packed_budget=16)
    tensor = torch.arange(4, dtype=torch.bfloat16)
    client.begin_streaming_update([("w0", tensor.dtype, tuple(tensor.shape))])
    assert client._stream_queue.maxsize == 3 + vllm_module._STREAM_QUEUE_CONTROL_SLOTS
    client.stream_named_param("w0", tensor, owned=True)
    client.finish_weight_update()


@pytest.mark.parametrize(
    ("free", "reserved", "allocated", "depth"),
    [
        (0, 0, 0, 3),  # nothing to spare: one buffer per packed stream
        (1024, 512, 512, 4),  # a quarter of 1024 free over 64-byte buffers
        (1024, 2048, 1024, 8),  # the allocator's unused cache counts as free
        (1 << 40, 0, 0, 16),  # capped
    ],
)
def test_on_cuda_the_stream_queue_deepens_with_what_the_sync_gpu_has_free(
    monkeypatch, free, reserved, allocated, depth
):
    """Gathering runs ahead through the engine's identity read, pause and session open, as far as a quarter of the
    sync GPU's free memory holds the manifest's mean packed buffer."""
    monkeypatch.setattr(vllm_module, "PACKED_NUM_BUFFERS", 3)
    client, _, _ = _streaming_vllm_client(monkeypatch, packed_budget=16)
    client._sync_device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 1 << 41))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: allocated)
    # Eight 64-byte tensors over a 16-byte budget: eight buffers, 64 bytes each.
    manifest = [(f"w{i}", torch.bfloat16, (32,)) for i in range(8)]
    assert client._stream_queue_depth(manifest) == depth


def _declared_update_info(entries) -> dict:
    return {
        "update_info": {
            "names": [name for name, _, _ in entries],
            "dtype_names": [str(dtype).split(".")[-1] for _, dtype, _ in entries],
            "shapes": [list(shape) for _, _, shape in entries],
        }
    }


def test_a_declaration_is_compact_json_encoded_once_per_manifest_and_posted_as_is(monkeypatch):
    """Dirty-skip declares the same manifest every push, so its body is encoded once, while the update opens, and
    posted verbatim; the engine reads the same JSON the dict form sent."""
    client = offline_client(VLLMWeightSyncClient)
    entries = [(f"layers.{i}.w", torch.bfloat16, (4, 8)) for i in range(3)]
    client._stream_slices = [list(entries)]
    client._warm_declare_cache()
    body = client._declare_cache[0][1]
    assert json.loads(body) == _declared_update_info(entries)
    assert body == json.dumps(_declared_update_info(entries), separators=(",", ":")).encode()

    client._stream_slices = [[(name, dtype, tuple(shape)) for name, dtype, shape in entries]]
    client._warm_declare_cache()
    assert client._declare_cache[0][1] is body, "an equal manifest reuses the encoded body"

    changed = [*entries[:2], ("layers.2.w", torch.bfloat16, (4, 16))]
    client._stream_slices = [changed]
    client._warm_declare_cache()
    assert json.loads(client._declare_cache[0][1]) == _declared_update_info(changed)

    posted = []
    monkeypatch.setattr(client, "request", lambda method, path, **kwargs: posted.append((method, path, kwargs)))
    client._declare_manifest_slice(changed).wait(timeout=5)
    [(method, path, kwargs)] = posted
    assert (method, path) == ("POST", "/update_weights") and "json" not in kwargs
    assert kwargs["data"] is client._declare_cache[0][1]
    assert kwargs["headers"] == {"Content-Type": "application/json"}


def _engine_unpack(buffers: list[torch.Tensor], manifest, budget: int) -> list[tuple[str, torch.Tensor]]:
    """vLLM 0.32.0's ``packed_nccl_broadcast_consumer`` without the wire: it groups the declared manifest by the same
    budget (a buffer closes on the tensor that passes it), takes the next broadcast buffer for each group, and splits it
    into the declared tensors in order."""
    received, entries, index = [], iter(manifest), 0
    pending = next(entries, None)
    while pending is not None:
        group, size = [], 0
        while pending is not None:
            name, dtype, shape = pending
            nbytes = math.prod(shape) * dtype.itemsize
            group.append((name, dtype, shape, nbytes))
            size += nbytes
            pending = next(entries, None)
            if size > budget:
                break
        buffer = buffers[index]
        assert buffer.numel() == size, f"buffer {index} holds {buffer.numel()} B, the engine expects {size}"
        # unpack_tensor's own split and view, which needs each tensor's offset aligned to its dtype.
        parts = buffer.split([nbytes for *_, nbytes in group])
        received += [
            (name, part.contiguous().view(dtype).view(shape))
            for (name, dtype, shape, _), part in zip(group, parts, strict=True)
        ]
        index += 1
    assert index == len(buffers), "the trainer sent buffers the engine never reads"
    return received


@pytest.mark.parametrize("budget", [16, 24, 64, 1 << 20])
@pytest.mark.parametrize("buffers", [2, 3, 4])
def test_the_engine_unpacks_every_streamed_tensor_bit_for_bit(monkeypatch, budget, buffers):
    """At any packed geometry the env can set, the bytes the trainer streams are the tensors the engine loads."""
    monkeypatch.setattr(vllm_module, "PACKED_NUM_BUFFERS", buffers)
    client, comm, declared = _streaming_vllm_client(monkeypatch, packed_budget=budget)
    generator = torch.Generator().manual_seed(budget * buffers)
    tensors = [
        # Byte sizes that keep every offset aligned to the next tensor's dtype, as the engine's view requires.
        ("embed", torch.randn(7, 4, generator=generator).to(torch.bfloat16)),
        ("layers.0.q", torch.randn(5, generator=generator)),
        ("layers.0.norm", torch.randn(2, 2, generator=generator).to(torch.bfloat16)),
        ("layers.1.q", torch.randn(10, generator=generator).to(torch.float16)),
        ("layers.1.bias", torch.randint(-5, 5, (3,), generator=generator, dtype=torch.int32)),
        ("lm_head", torch.randn(4, 6, generator=generator).to(torch.bfloat16)),
    ]
    manifest = [(name, t.dtype, tuple(t.shape)) for name, t in tensors]
    client.begin_streaming_update(manifest)
    for name, tensor in tensors:
        client.stream_named_param(name, tensor, owned=False)
    client.finish_weight_update()

    assert [body["names"] for body in declared] == [[name for name, _ in tensors]]
    indices = [index for index, _ in comm.broadcasts]
    assert indices == list(range(len(indices))), "each buffer takes the next slot, as the engine reads them in turn"
    received = _engine_unpack([buffer for _, buffer in comm.broadcasts], manifest, budget)
    for (name, want), (got_name, got) in zip(tensors, received, strict=True):
        assert (
            got_name == name and got.dtype == want.dtype and torch.equal(got.view(torch.uint8), want.view(torch.uint8))
        )


@pytest.mark.parametrize(("budget", "slice_bytes"), [(16, 1 << 20), (40, 1 << 20), (16, 64), (64, 100)])
def test_the_packed_cuts_the_gathers_follow_are_where_the_client_cuts(monkeypatch, budget, slice_bytes):
    """``packed_group_ends``, which every rank's dense gathers follow, names the tensor each streamed buffer ends on."""
    client, comm, _ = _streaming_vllm_client(monkeypatch, packed_budget=budget)
    monkeypatch.setattr(vllm_module, "_STREAM_MAX_DECLARED_BYTES", slice_bytes)
    generator = torch.Generator().manual_seed(budget + slice_bytes)
    tensors = [
        (f"w{i}", torch.zeros(int(n), dtype=torch.bfloat16))
        for i, n in enumerate(torch.randint(1, 30, (40,), generator=generator))
    ]
    client.begin_streaming_update([(name, t.dtype, tuple(t.shape)) for name, t in tensors])
    for name, tensor in tensors:
        client.stream_named_param(name, tensor, owned=True)
    client.finish_weight_update()

    sizes = [t.numel() * t.element_size() for _, t in tensors]
    ends, total, cumulative = [], 0, list(itertools.accumulate(sizes))
    for _, buffer in comm.broadcasts:
        total += buffer.numel()
        ends.append(cumulative.index(total))
    assert set(ends) == packed_group_ends(sizes, budget, slice_bytes)


def test_a_released_transport_drops_every_packed_stream_and_no_worker_outlives_the_sync(monkeypatch):
    monkeypatch.setattr(vllm_module, "PACKED_NUM_BUFFERS", 3)
    client, comm, _ = _streaming_vllm_client(monkeypatch, packed_budget=16)
    client._packed_streams = [_FakeStream() for _ in range(3)]
    tensors = [(f"w{i}", torch.arange(12, dtype=torch.bfloat16) + i) for i in range(5)]
    client.begin_streaming_update([(name, t.dtype, tuple(t.shape)) for name, t in tensors])
    for name, tensor in tensors:
        client.stream_named_param(name, tensor, owned=True)
    client.finish_weight_update()
    assert client._stream_worker is None and client._stream_queue is None
    assert not [t for t in threading.enumerate() if t.name == "vllm-weight-stream-broadcast"]
    client._release_transport(at_exit=True)
    assert comm.aborted and client._packed_streams is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
