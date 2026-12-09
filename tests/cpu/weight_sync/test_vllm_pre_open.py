#!/usr/bin/env python
"""The vLLM client's pre-opened update: opened before the push on the forwarding rank, adopted by the next streaming
push without a second open, closed with the engine resumed when no push adopts it, and the same bytes on the wire."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

import halo.weight_sync.clients.vllm as vllm_module
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.weight_sync.clients.server_calls import AsyncCall
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.transport.packed_broadcast import PACKED_NUM_BUFFERS
from tests.common.weight_sync import offline_client

TENSORS = [
    ("layers.0.gate_up_proj", torch.arange(10, dtype=torch.bfloat16)),
    ("layers.0.down_proj", torch.arange(6, dtype=torch.bfloat16)),
    ("layers.1.gate_up_proj", torch.arange(6, dtype=torch.bfloat16)),
    ("layers.1.down_proj", torch.arange(4, dtype=torch.bfloat16)),
]
MANIFEST = [(name, t.dtype, tuple(t.shape)) for name, t in TENSORS]


class _FakeStream:
    device = torch.device("cpu")


class _FakeCommunicator:
    def __init__(self):
        self.device = torch.device("cpu")
        self.aborted = False
        self.broadcasts: list[tuple[int, torch.Tensor]] = []

    def abort(self) -> None:
        self.aborted = True


def _client(monkeypatch, client_class=VLLMWeightSyncClient, *, open_gate: threading.Event | None = None):
    """A streaming client over a fake wire; ``events`` records the engine calls in order."""
    client = offline_client(client_class)
    comm = _FakeCommunicator()
    client._transport = comm
    client._sync_device = torch.device("cpu")
    client._packed_streams = [_FakeStream() for _ in range(PACKED_NUM_BUFFERS)]
    # As after the run's first push, which streamed.
    client._last_push_streamed = True
    events: list[str] = []
    monkeypatch.setattr(vllm_module, "PACKED_BUFFER_BYTES", 16)
    monkeypatch.setattr(vllm_module, "WEIGHT_SYNC_CHUNK_BYTES", 16)
    monkeypatch.setattr(vllm_module, "_STREAM_MAX_DECLARED_BYTES", 1024 * 16)

    def fake_broadcast(buffer, index, *, group, streams, ready, cancel=None, skip_sync=False):
        group.broadcasts.append((index, buffer.clone()))

    monkeypatch.setattr(vllm_module, "broadcast_packed_buffer", fake_broadcast)
    monkeypatch.setattr(vllm_module, "_STOCK_BROADCAST_PACKED_BUFFER", fake_broadcast)

    def fake_open():
        if open_gate is not None:
            assert open_gate.wait(timeout=10), "the test never released the open"
        events.append("open")
        client._paused = True
        client._update_session_open = True
        client._update_session_confirmed = True

    def fake_end(*, flushed: bool):
        events.append("close")
        client._update_session_open = False
        client._update_session_confirmed = False

    def fake_lift(timeout, context):
        events.append("resume")
        client._paused = False

    def fake_declare(entries):
        events.append("declare")
        return AsyncCall(lambda: None, name="/update_weights")

    monkeypatch.setattr(client, "_start_engine_update", fake_open)
    monkeypatch.setattr(client, "end_engine_update", fake_end)
    monkeypatch.setattr(client, "_lift_pause", fake_lift)
    monkeypatch.setattr(client, "_declare_manifest_slice", fake_declare)
    return client, comm, events


def _push(client) -> None:
    client.begin_streaming_update(MANIFEST)
    for name, tensor in TENSORS:
        client.stream_named_param(name, tensor, owned=True)
    client.finish_weight_update()


def _join_pre_open(client) -> None:
    client._stream_pending_open.join(10)


def test_push_adopts_the_pre_open_and_sends_the_same_bytes(monkeypatch):
    plain, plain_comm, plain_events = _client(monkeypatch)
    _push(plain)

    client, comm, events = _client(monkeypatch)
    assert client.pre_open_update() is True
    _join_pre_open(client)
    assert events == ["open"] and client._paused is True and client.has_pending_pre_open
    _push(client)

    assert events == plain_events == ["open", "declare", "close", "resume"], "the push must not open a second time"
    assert [i for i, _ in comm.broadcasts] == [i for i, _ in plain_comm.broadcasts]
    for (_, got), (_, want) in zip(comm.broadcasts, plain_comm.broadcasts, strict=True):
        assert torch.equal(got, want), "a pre-opened push must put the same bytes on the wire"
    timings = client.last_push_timings
    assert timings["pre_opened"] == 1.0 and plain.last_push_timings["pre_opened"] == 0.0
    assert timings["open_wait_ms"] < 1000.0
    assert client._paused is False and client._update_open is False and not client.has_pending_pre_open


def test_first_declare_waits_for_a_pre_open_still_in_flight(monkeypatch):
    gate = threading.Event()
    client, _comm, events = _client(monkeypatch, open_gate=gate)
    assert client.pre_open_update() is True
    client.begin_streaming_update(MANIFEST)
    for name, tensor in TENSORS:
        client.stream_named_param(name, tensor, owned=True)
    assert "declare" not in events, "no declare may reach the engine before its update is open"
    gate.set()
    client.finish_weight_update()
    assert events == ["open", "declare", "close", "resume"]
    assert client.last_push_timings["pre_opened"] == 1.0


def test_abort_after_a_failed_training_step_closes_the_pre_open_and_resumes(monkeypatch):
    client, comm, events = _client(monkeypatch)
    client.pre_open_update()
    _join_pre_open(client)
    # The training step raised before any push: the run's teardown aborts the update.
    client.abort_weight_update()
    assert events == ["open", "close", "resume"]
    assert client._paused is False and client._update_open is False and client._unusable_reason is None
    assert client.can_replay_sync and not comm.aborted and not client.has_pending_pre_open
    _push(client)
    assert events[-4:] == ["open", "declare", "close", "resume"], "a later push must open its own update"


def test_cancel_pre_open_closes_and_close_communicator_covers_exit(monkeypatch):
    client, _comm, events = _client(monkeypatch)
    client.pre_open_update()
    _join_pre_open(client)
    client.cancel_pre_open()
    assert events == ["open", "close", "resume"] and client._paused is False
    client.cancel_pre_open()
    assert events == ["open", "close", "resume"], "cancelling with nothing pending must touch nothing"

    client.pre_open_update()
    _join_pre_open(client)
    client.close_communicator()
    assert events[-3:] == ["open", "close", "resume"] and client._paused is False


def test_pre_open_refused_when_it_cannot_be_adopted(monkeypatch):
    client, _comm, events = _client(monkeypatch)
    client.pre_open_update()
    assert client.pre_open_update() is False, "a second pre-open must not open twice"
    _join_pre_open(client)
    client.cancel_pre_open()

    client._last_push_streamed = False
    assert client.pre_open_update() is False, "a client whose last push did not stream must not pre-open"
    client._last_push_streamed = True
    monkeypatch.setattr(vllm_module, "WEIGHT_SYNC_CHUNK_BYTES", 8)
    assert client.supports_streaming_manifest() is False
    assert client.pre_open_update() is False, "no streaming push would adopt it"
    assert events == ["open", "close", "resume"]


def test_a_buffered_push_joins_the_pre_open_before_its_first_chunk(monkeypatch):
    gate = threading.Event()
    client, _comm, events = _client(monkeypatch, open_gate=gate)
    client.pre_open_update()
    threading.Timer(0.2, gate.set).start()
    client.join_pre_open()
    assert events == ["open"] and client._update_open is True and not client.has_pending_pre_open
    client.abort_weight_update()
    assert events == ["open", "close", "resume"] and client._paused is False


def test_failed_pre_open_falls_back_to_an_open_in_the_push(monkeypatch):
    client, _comm, events = _client(monkeypatch)
    real_open = client._start_engine_update
    calls = []

    def flaky_open():
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("engine busy")
        real_open()

    monkeypatch.setattr(client, "_start_engine_update", flaky_open)
    client.pre_open_update()
    _join_pre_open(client)
    _push(client)
    assert len(calls) == 2 and events == ["open", "declare", "close", "resume"]
    assert client.last_push_timings["pre_opened"] == 0.0


def test_generation_closes_an_unadopted_pre_open_before_it_reaches_the_engine(monkeypatch):
    client, _comm, events = _client(monkeypatch, TrlVLLMClient)
    seen_paused = []

    def fake_request(method, path, **kwargs):
        seen_paused.append((path, client._paused))
        return SimpleNamespace(json=lambda: {"choices": []})

    monkeypatch.setattr(client, "request", fake_request)
    monkeypatch.setattr(client, "_parse_choices", lambda choices: {"completion_ids": []})
    client.pre_open_update()
    _join_pre_open(client)
    client.generate([[1, 2, 3]])
    assert events == ["open", "close", "resume"]
    assert seen_paused == [("/v1/completions", False)], "the generation must reach a resumed engine"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
