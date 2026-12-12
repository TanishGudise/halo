#!/usr/bin/env python
"""End-to-end 0-ULP bit-exact parity and scratch-slab reuse tests for opt-meta Wave 2."""

from __future__ import annotations

import contextlib

import pytest
import torch

import halo.weight_sync.clients.vllm as vllm_module
from halo.trainers.grpo.rollout import weight_push as weight_push_module
from halo.trainers.grpo.rollout.weight_gather import _get_slab_scratch
from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync.transport import packed_broadcast
from tests.common.weight_sync import offline_client
from tests.cpu.weight_sync.test_vllm_streaming_sync import _streaming_vllm_client

_DTYPE_BY_NAME = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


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


def _decode_streamed_tensors(
    declared_bodies: list[dict],
    broadcasts: list[tuple[int, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Reconstruct exact tensor payloads from packed uint8 NCCL broadcast buffers."""
    raw = torch.cat([buf.view(torch.uint8).view(-1) for _idx, buf in broadcasts], dim=0)
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for body in declared_bodies:
        for name, dtype_name, shape in zip(body["names"], body["dtype_names"], body["shapes"], strict=True):
            dtype = _DTYPE_BY_NAME[dtype_name]
            numel = 1
            for dim in shape:
                numel *= dim
            nbytes = numel * dtype.itemsize
            out[name] = raw[offset : offset + nbytes].clone().view(dtype).view(tuple(shape))
            offset += nbytes
    assert offset == raw.numel()
    return out


def test_slab_scratch_reuses_buffer_and_grows_safely():
    pool: list[torch.Tensor | None] = [None]
    dev = torch.device("cpu")

    s1 = _get_slab_scratch(pool, 64, dev)
    assert s1.shape == (64,) and s1.dtype == torch.uint8
    ptr1 = s1.data_ptr()

    # Smaller request reuses the exact same backing storage (zero reallocation).
    s2 = _get_slab_scratch(pool, 32, dev)
    assert s2.shape == (32,) and s2.data_ptr() == ptr1

    # Larger request reallocates cleanly and replaces the pool slot.
    s3 = _get_slab_scratch(pool, 128, dev)
    assert s3.shape == (128,) and pool[0] is not None and pool[0].numel() == 128

    # Direct call with slab_scratch=None falls back to fresh allocation.
    s4 = _get_slab_scratch(None, 48, dev)
    assert s4.shape == (48,) and s4.data_ptr() != s3.data_ptr()


def test_twenty_step_pre_open_incremental_push_is_bit_exact(monkeypatch):
    """Simulate 20 real optimizer steps with alternating active/zero-grad momentum updates and frozen sub-tower params
    under pre_open_update() + incremental streaming: every single parameter served by vLLM must match the trainer's live
    weights bit-for-bit (0-ULP torch.equal) on every step 0..20."""
    torch.manual_seed(42)
    client, comm, declared = _streaming_vllm_client(monkeypatch, packed_budget=128)
    client._sync_session_id = "sess-1"
    monkeypatch.setattr(weight_push_module, "plan_streaming_manifest", _cpu_streaming_manifest)

    class _ToyVLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Frozen vision tower (never updated after step 0 -> skipped on steps 1..20).
            self.vision_proj = torch.nn.Linear(12, 12, bias=True, dtype=torch.bfloat16)
            # Language tower with mixed aligned + odd shapes.
            self.q_proj = torch.nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)
            self.o_proj = torch.nn.Linear(24, 16, bias=True, dtype=torch.bfloat16)
            self.norm = torch.nn.Parameter(torch.ones(17, dtype=torch.bfloat16))
            self.lm_head = torch.nn.Linear(16, 13, bias=False, dtype=torch.bfloat16)

    model = _ToyVLM()
    lang_params = [
        model.q_proj.weight,
        model.o_proj.weight,
        model.o_proj.bias,
        model.norm,
        model.lm_head.weight,
    ]
    opt = torch.optim.AdamW(lang_params, lr=1e-2)
    served: dict[str, torch.Tensor] = {}

    for step in range(21):
        if step > 0:
            # Pre-open next update before optimizer step (matching DistributedOnlineGRPOTrainer).
            assert client.pre_open_update() is True
            assert client._stream_pending_open is not None
            client._stream_pending_open.wait(timeout=5.0)
            # Steps 1, 2, 10, 16 have non-zero grads; remaining steps run pure AdamW momentum (just like GSM8K).
            if step in (1, 2, 10, 16):
                x = torch.randn(2, 16, dtype=torch.bfloat16)
                y = model.lm_head(model.o_proj(model.q_proj(x)))
                loss = y.float().pow(2).mean() + model.norm.float().sum() * 0.01
                opt.zero_grad(set_to_none=False)
                loss.backward()
            else:
                for p in lang_params:
                    p.grad = torch.zeros_like(p)
            opt.step()

        before_decl = len(declared)
        before_bc = len(comm.broadcasts)
        sync_weights_to_client(model, client, is_main=True, is_tp_main=True, incremental=True, early_open=True)
        new_decl = declared[before_decl:]
        new_bc = comm.broadcasts[before_bc:]
        if new_decl:
            served.update(_decode_streamed_tensors(new_decl, new_bc))

        # Incremental skip on steps 1..20 must skip the frozen vision tower while keeping every served tensor 0-ULP exact.
        if step > 0:
            sent_names = {name for body in new_decl for name in body["names"]}
            assert "vision_proj.weight" not in sent_names
            assert "vision_proj.bias" not in sent_names
        assert set(served.keys()) == {name for name, _ in model.named_parameters()}
        for name, param in model.named_parameters():
            assert torch.equal(served[name], param.detach()), f"Step {step} mismatch on {name}"
        assert client._paused is False
        assert client._update_open is False


def test_packed_streams_use_default_priority_and_three_buffers(monkeypatch):
    """Wave-2b bimodal-drain fix: packed streams use default priority (0) and PACKED_NUM_BUFFERS == 3."""
    assert packed_broadcast.PACKED_NUM_BUFFERS == 3
    assert vllm_module.PACKED_NUM_BUFFERS == 3

    stream_kwargs: list[dict] = []

    class _RecordingStream:
        def __init__(self, **kwargs):
            stream_kwargs.append(dict(kwargs))

    class _FakeComm:
        device = torch.device("cuda", 0)
        aborted = False

    monkeypatch.setattr(torch.cuda, "Stream", _RecordingStream)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())

    # 1. Streaming path (_ensure_packed_streams).
    client = offline_client(vllm_module.VLLMWeightSyncClient)
    client._transport = _FakeComm()
    client._ensure_packed_streams()
    assert client._packed_streams is not None and len(client._packed_streams) == 3
    assert all(kw.get("priority", 0) == 0 for kw in stream_kwargs), stream_kwargs

    # 2. Chunked path (prepare_chunk_send).
    stream_kwargs.clear()
    client2 = offline_client(vllm_module.VLLMWeightSyncClient)
    client2._transport = _FakeComm()
    client2.prepare_chunk_send([])
    assert client2._packed_streams is not None and len(client2._packed_streams) == 3
    assert all(kw.get("priority", 0) == 0 for kw in stream_kwargs), stream_kwargs


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
