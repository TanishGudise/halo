#!/usr/bin/env python
"""Unit tests for VLLMWeightSyncClient pre-open lifecycle, early_open non-collision, cancellation, and buffered join."""

from __future__ import annotations

import sys
import threading

import pytest
import torch

from halo.trainers.grpo.rollout import weight_push as weight_push_module
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync.clients import vllm as vllm_module
from halo.weight_sync.clients.vllm import StreamWaits, VLLMWeightSyncClient
from tests.cpu.weight_sync.test_vllm_streaming_sync import _streaming_vllm_client


def _cpu_streaming_manifest(
    ep_layers,
    dense_items,
    model_config,
    *,
    peft_prefix=None,
    sync_device=None,
    all_ep_layers=None,
    buffer_entries=None,
):
    return [(name, param.dtype, tuple(param.shape)) for name, param in dense_items]


def _complete_one_stream(client: VLLMWeightSyncClient, name: str = "w0", value: float = 1.0) -> None:
    tensor = torch.full((4,), value, dtype=torch.bfloat16)
    client.begin_streaming_update([(name, tensor.dtype, tuple(tensor.shape))])
    client.stream_named_param(name, tensor, owned=True)
    client.finish_weight_update()


def test_pre_open_refused_until_a_streaming_push_succeeds(monkeypatch):
    client, _comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    assert client.pre_open_update() is False
    assert client.has_pending_pre_open is False

    _complete_one_stream(client)
    assert client.pre_open_update() is True
    assert client.has_pending_pre_open is True
    # Duplicate pre_open and early_open are both refused while pre_open is pending.
    assert client.pre_open_update() is False
    assert client.start_early_open() is False

    client.cancel_pre_open()
    assert client.has_pending_pre_open is False
    assert client._paused is False
    assert client._update_open is False


def test_pre_open_adopted_by_next_streaming_push_with_single_open(monkeypatch):
    client, comm, declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    waits_seen: list[StreamWaits] = []
    real_log = vllm_module.log_stream_phases
    monkeypatch.setattr(vllm_module, "log_stream_phases", lambda *args: waits_seen.append(args[-1]) or real_log(*args))

    open_calls = 0
    orig_open = client._open_update

    def _counting_open() -> None:
        nonlocal open_calls
        open_calls += 1
        orig_open()

    monkeypatch.setattr(client, "_open_update", _counting_open)

    _complete_one_stream(client, value=1.0)
    assert open_calls == 1
    assert waits_seen[-1].pre_opened is False

    assert client.pre_open_update() is True
    # Wait for the pre-open background thread to complete before the next push begins.
    assert client._stream_pending_open is not None
    client._stream_pending_open.wait(timeout=5.0)
    assert open_calls == 2
    assert client._update_open is True

    _complete_one_stream(client, value=2.5)
    # Adopted without re-opening.
    assert open_calls == 2
    assert waits_seen[-1].pre_opened is True
    assert client.has_pending_pre_open is False
    assert client._paused is False
    assert len(declared) == 2
    expected = torch.full((4,), 2.5, dtype=torch.bfloat16).view(torch.uint8)
    _idx, payload = comm.broadcasts[-1]
    assert torch.equal(payload, expected)


def test_failed_pre_open_unwinds_and_next_push_opens_fresh(monkeypatch):
    client, _comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    _complete_one_stream(client)

    attempts = 0
    orig_open = client._open_update

    def _flaky_open() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient open failure")
        orig_open()

    monkeypatch.setattr(client, "_open_update", _flaky_open)

    assert client.pre_open_update() is True
    pending = client._stream_pending_open
    assert pending is not None
    pending.join(5.0)
    assert pending.error is not None

    _complete_one_stream(client, value=3.0)
    assert attempts == 2
    assert client._paused is False


def test_join_pre_open_waits_for_buffered_push(monkeypatch):
    client, _comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    _complete_one_stream(client)

    gate = threading.Event()
    orig_open = client._open_update

    def _gated_open() -> None:
        gate.wait(timeout=5.0)
        orig_open()

    monkeypatch.setattr(client, "_open_update", _gated_open)
    assert client.pre_open_update() is True
    gate.set()
    client.join_pre_open()
    assert client.has_pending_pre_open is False
    assert client._update_open is True
    client.abort_weight_update()
    assert client._paused is False


def test_trl_generate_cancels_unadopted_pre_open(monkeypatch):
    client = TrlVLLMClient.__new__(TrlVLLMClient)
    cancelled = []
    client._stream_active = False
    client._stream_pending_open = object()
    monkeypatch.setattr(client, "cancel_pre_open", lambda: cancelled.append(True))

    out = client.generate(prompts=[])
    assert cancelled == [True]
    assert out["prompt_ids"] == []


def test_all_clean_incremental_push_cancels_pre_open(monkeypatch):
    client, _comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=64)
    client._sync_session_id = "sess-1"
    monkeypatch.setattr(weight_push_module, "plan_streaming_manifest", _cpu_streaming_manifest)
    model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    # Initial push populates incremental baseline and sets _last_push_streamed = True.
    sync_weights_to_client(model, client, is_main=True, is_tp_main=True, incremental=True, early_open=True)
    assert client._last_push_streamed is True

    # Pre-open next update, wait for it to open the server.
    assert client.pre_open_update() is True
    assert client._stream_pending_open is not None
    client._stream_pending_open.wait(timeout=5.0)
    assert client._paused is True

    # Push with zero dirty parameters must cancel pre-open and resume the engine without crashing.
    sync_weights_to_client(model, client, is_main=True, is_tp_main=True, incremental=True, early_open=True)
    assert client.has_pending_pre_open is False
    assert client._paused is False
    assert client._update_open is False


def test_close_communicator_cleans_up_pending_pre_open(monkeypatch):
    client, _comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    monkeypatch.setattr(client, "destroy_remote_group", lambda: None)
    _complete_one_stream(client)
    assert client.pre_open_update() is True
    assert client._stream_pending_open is not None
    client._stream_pending_open.wait(timeout=5.0)
    assert client._paused is True

    client.close_communicator()
    assert client.has_pending_pre_open is False
    assert client._paused is False
    assert client._update_open is False


def test_stream_switch_interval_restored_on_finish_and_abort(monkeypatch):
    client, _comm, _declared = _streaming_vllm_client(monkeypatch, packed_budget=16)
    orig = sys.getswitchinterval()
    tensor = torch.full((4,), 1.0, dtype=torch.bfloat16)

    client.begin_streaming_update([("w0", tensor.dtype, tuple(tensor.shape))])
    assert sys.getswitchinterval() <= 0.0005
    client.stream_named_param("w0", tensor, owned=True)
    client.finish_weight_update()
    assert sys.getswitchinterval() == orig

    client.begin_streaming_update([("w0", tensor.dtype, tuple(tensor.shape))])
    assert sys.getswitchinterval() <= 0.0005
    client.abort_weight_update()
    assert sys.getswitchinterval() == orig


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
