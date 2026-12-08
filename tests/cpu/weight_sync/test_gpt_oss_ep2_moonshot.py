#!/usr/bin/env python
"""Strict CPU/mock unit tests for Swarm 5 GPT-OSS-20B EP2 weight-sync optimizations:
- Bit-exact direct-to-slab EP2 gather with biases-first wire order and zero-copy slab packing
- Coalesced Shard(0) dense gather across replicated attention sinks (no collective fragmentation)
- Zero-copy single-tensor Shard(0) unpack (embed_tokens / lm_head)
- Layer-interleaved streaming manifest 1:1 parity end-to-end across multi-rank Gloo
- Triple-buffered (PACKED_NUM_BUFFERS == 3) streaming client, cached compact JSON declare,
  overlapped prefetch_engine_identity(), static dirty layout cache (0 dist.broadcast on vLLM),
  and clean worker teardown / mid-stream abort without hangs."""

from __future__ import annotations

import datetime
import importlib
import json
import os
import time
import types

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import Replicate, Shard, distribute_tensor, init_device_mesh

import halo.trainers.grpo.rollout.weight_gather as weight_gather
import halo.trainers.grpo.rollout.weight_push as weight_push
import halo.weight_sync.clients.vllm as vllm_module
import halo.weight_sync.transport.packed_broadcast as packed_broadcast
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.models.moe.expert_layout import ExpertLayout, ExpertLayoutKind, to_hub_expert_tensors
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime.collectives import gather_cat_to_rank
from halo.runtime.dtensor import materialize_dtensor
from halo.trainers.grpo.rollout.weight_dirty_tracker import (
    _static_sync_layout,
    clear_confirmed_sync_state,
    plan_incremental_sync,
    record_confirmed_sync_state,
)
from halo.trainers.grpo.rollout.weight_gather import (
    _gather_ep_direct_to_slab,
    _unpack_coalesced_to_packed,
    gather_layer_dense_buckets,
    partition_dense_by_ep_layer,
)
from halo.weight_sync.clients.base import GroupMembershipLost, ServerFlags
from halo.weight_sync.clients.server_calls import AsyncCall
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_NUM_BUFFERS,
    materialize_packed_group,
    packed_group_ends,
)
from tests.common.gloo import new_groups, run_gloo_ranks
from tests.common.weight_sync import offline_client

PG_TIMEOUT = datetime.timedelta(seconds=90)


class _FakeStream:
    device = torch.device("cpu")


class _FakeCommunicator:
    def __init__(self):
        self.device = torch.device("cpu")
        self.aborted = False
        self.broadcasts: list[tuple[int, torch.Tensor]] = []

    def abort(self) -> None:
        self.aborted = True


def _make_streaming_client(monkeypatch, *, packed_budget: int = 128, open_delay_s: float = 0.0):
    client = offline_client(VLLMWeightSyncClient)
    comm = _FakeCommunicator()
    client._transport = comm
    client._sync_device = torch.device("cpu")
    client._packed_streams = [_FakeStream() for _ in range(PACKED_NUM_BUFFERS)]
    declared_bodies: list[dict] = []

    monkeypatch.setattr(vllm_module, "PACKED_BUFFER_BYTES", packed_budget)
    monkeypatch.setattr(vllm_module, "WEIGHT_SYNC_CHUNK_BYTES", packed_budget)
    monkeypatch.setattr(vllm_module, "_STREAM_MAX_DECLARED_BYTES", 1024 * packed_budget)

    def fake_broadcast(buffer, index, *, group, streams, ready, cancel=None, skip_sync=False):
        group.broadcasts.append((index, buffer.clone()))

    monkeypatch.setattr(vllm_module, "broadcast_packed_buffer", fake_broadcast)

    def fake_open():
        if open_delay_s > 0:
            time.sleep(open_delay_s)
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


def _direct_slab_ep2_worker(rank: int, out_dir: str, kind_name: str, with_biases: bool) -> None:
    group = new_groups(rank, [[0, 1]], PG_TIMEOUT)
    kind = ExpertLayoutKind[kind_name]
    layout = ExpertLayout(kind, key_prefix="experts.")
    layer = types.SimpleNamespace(ep_config=types.SimpleNamespace(dispatch_ep_group=group, ep_size=2))

    torch.manual_seed(200 + rank)
    if kind is ExpertLayoutKind.INTERLEAVED_GLU:
        local = {
            "gate_proj_gmm": torch.randn(4, 6, 8, dtype=torch.bfloat16),
            "up_proj_gmm": torch.randn(4, 6, 8, dtype=torch.bfloat16),
            "down_proj": torch.randn(4, 8, 6, dtype=torch.bfloat16),
        }
        if with_biases:
            local["gate_proj_gmm_bias"] = torch.randn(4, 8, dtype=torch.bfloat16)
            local["up_proj_gmm_bias"] = torch.randn(4, 8, dtype=torch.bfloat16)
            local["down_proj_bias"] = torch.randn(4, 6, dtype=torch.bfloat16)
    else:
        local = {
            "gate_proj": torch.randn(4, 6, 8, dtype=torch.bfloat16),
            "up_proj": torch.randn(4, 6, 8, dtype=torch.bfloat16),
            "down_proj": torch.randn(4, 8, 6, dtype=torch.bfloat16),
        }
        if with_biases:
            local["gate_up_proj_bias"] = torch.randn(4, 16, dtype=torch.bfloat16)
            local["down_proj_bias"] = torch.randn(4, 6, dtype=torch.bfloat16)

    prefix_tensors = [("model.layers.0.self_attn.q_proj.weight", torch.randn(4, 6, dtype=torch.bfloat16))]
    # Force small/large split on tiny test tensors: biases (128 B, 48 B < 200 B) coalesce; down (384 B) and
    # gate_up (768 B) >= 200 B broadcast direct into the slab.
    orig_threshold = weight_gather._SMALL_EP_COALESCE_BYTES
    weight_gather._SMALL_EP_COALESCE_BYTES = 200

    bcast_calls = 0
    real_bcast = weight_gather.nccl_safe_broadcast

    def counting_bcast(tensor, src, group=None):
        nonlocal bcast_calls
        bcast_calls += 1
        real_bcast(tensor, src=src, group=group)

    weight_gather.nccl_safe_broadcast = counting_bcast
    try:
        res = _gather_ep_direct_to_slab(
            layer, layout, local, retain=(rank == 0), dst=0, prefix_tensors=prefix_tensors if rank == 0 else ()
        )
    finally:
        weight_gather.nccl_safe_broadcast = real_bcast
        weight_gather._SMALL_EP_COALESCE_BYTES = orig_threshold

    assert res is not None
    prefix_views, gathered = res

    # Reference: gather raw local tensors via gather_cat_to_rank, then convert with to_hub_expert_tensors.
    ref_local = {k: gather_cat_to_rank(v, group, 2, dst=0, receive=(rank == 0)) for k, v in local.items()}
    if rank == 0:
        expected = to_hub_expert_tensors(layout, ref_local, device="cpu")
        assert set(gathered) == set(expected)
        # Verify ascending-size wire order (biases -> down_proj -> gate_up_proj) so 1 GiB flush lands at layer end.
        if with_biases:
            assert list(gathered) == [
                "experts.gate_up_proj_bias",
                "experts.down_proj_bias",
                "experts.down_proj",
                "experts.gate_up_proj",
            ]
        else:
            assert list(gathered) == ["experts.down_proj", "experts.gate_up_proj"]
        for key, ref_tensor in expected.items():
            assert torch.equal(gathered[key], ref_tensor), f"direct-to-slab mismatch on {key}"
        assert len(prefix_views) == 1
        assert torch.equal(prefix_views[0][1], prefix_tensors[0][1])

        # Verify ZERO-COPY materialize_packed_group across linearized 1D uint8 views of prefix_views + gathered.
        all_views = [t for _, t in prefix_views] + list(gathered.values())
        flat_views = [t.contiguous().view(torch.uint8).view(-1) for t in all_views]
        cat_calls = 0
        orig_cat = torch.cat

        def forbidden_cat(*args, **kwargs):
            nonlocal cat_calls
            cat_calls += 1
            return orig_cat(*args, **kwargs)

        torch.cat = forbidden_cat
        try:
            packed = materialize_packed_group(flat_views)
        finally:
            torch.cat = orig_cat
        assert cat_calls == 0, f"expected 0 torch.cat copies for direct-to-slab group, got {cat_calls}"
        assert packed.untyped_storage().data_ptr() == all_views[0].untyped_storage().data_ptr()
        expected_bytes = torch.cat(flat_views)
        assert torch.equal(packed, expected_bytes)
    else:
        assert prefix_views == [] and gathered == {}

    with open(os.path.join(out_dir, f"bcasts_{rank}.txt"), "w") as fh:
        fh.write(str(bcast_calls))


@pytest.mark.parametrize(
    ("kind_name", "with_biases", "expected_bcasts"),
    [
        ("INTERLEAVED_GLU", True, 3),  # 1 coalesced bias bcast + gate_up_proj + down_proj
        ("INTERLEAVED_GLU", False, 2),  # gate_up_proj + down_proj
        ("FUSED", True, 3),
        ("FUSED", False, 2),
    ],
)
def test_direct_to_slab_ep2_gather_is_bit_exact_and_zero_copy(tmp_path, kind_name, with_biases, expected_bcasts):
    run_gloo_ranks(_direct_slab_ep2_worker, 2, str(tmp_path), kind_name, with_biases, pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        assert int((tmp_path / f"bcasts_{rank}.txt").read_text()) == expected_bcasts


def _direct_slab_oom_worker(rank: int, out_dir: str) -> None:
    group = new_groups(rank, [[0, 1]], PG_TIMEOUT)
    layout = ExpertLayout(ExpertLayoutKind.INTERLEAVED_GLU, key_prefix="experts.")
    layer = types.SimpleNamespace(ep_config=types.SimpleNamespace(dispatch_ep_group=group, ep_size=2))
    local = {
        "gate_proj_gmm": torch.randn(2, 4, 4, dtype=torch.bfloat16),
        "up_proj_gmm": torch.randn(2, 4, 4, dtype=torch.bfloat16),
        "down_proj": torch.randn(2, 4, 4, dtype=torch.bfloat16),
        "gate_proj_gmm_bias": torch.randn(2, 4, dtype=torch.bfloat16),
        "up_proj_gmm_bias": torch.randn(2, 4, dtype=torch.bfloat16),
        "down_proj_bias": torch.randn(2, 4, dtype=torch.bfloat16),
    }
    orig_empty = torch.empty
    injected = {"done": False}

    def oom_first_slab(*args, **kwargs):
        if rank == 0 and not injected["done"] and kwargs.get("dtype") == torch.uint8:
            injected["done"] = True
            raise torch.cuda.OutOfMemoryError("injected slab OOM on rank 0")
        return orig_empty(*args, **kwargs)

    torch.empty = oom_first_slab
    try:
        try:
            _gather_ep_direct_to_slab(layer, layout, local, retain=(rank == 0), dst=0)
            outcome = "NO RAISE"
        except torch.cuda.OutOfMemoryError:
            outcome = "OOM"
    finally:
        torch.empty = orig_empty
    dist.barrier(group=group)
    with open(os.path.join(out_dir, f"outcome_{rank}.txt"), "w") as fh:
        fh.write(outcome)


def test_direct_to_slab_oom_keeps_ep_peers_in_lockstep(tmp_path):
    run_gloo_ranks(_direct_slab_oom_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    assert (tmp_path / "outcome_0.txt").read_text() == "OOM"
    assert (tmp_path / "outcome_1.txt").read_text() == "NO RAISE"


def test_triple_buffered_streaming_zero_cross_layer_cat_and_cached_declare(monkeypatch):
    assert PACKED_NUM_BUFFERS == 3
    client, comm, declared = _make_streaming_client(monkeypatch, packed_budget=100)

    # Build 4 contiguous layer slabs mimicking GPT-OSS proportions at 100 B packed budget:
    # dense (6 B) + bias0 (2 B) + bias1 (2 B) + down_proj (48 B) = 58 B <= 100 B, then + gate_up_proj (96 B) = 154 B > 100 B!
    layers = []
    manifest = []
    for layer_idx in range(4):
        slab = torch.arange(layer_idx * 154, (layer_idx + 1) * 154, dtype=torch.int64).remainder(251).to(torch.uint8)
        entries = [
            (f"model.layers.{layer_idx}.self_attn.q_proj.weight", slab[0:6].view(torch.bfloat16).view(1, 3)),
            (f"model.layers.{layer_idx}.mlp.experts.gate_up_proj_bias", slab[6:8].view(torch.bfloat16).view(1, 1)),
            (f"model.layers.{layer_idx}.mlp.experts.down_proj_bias", slab[8:10].view(torch.bfloat16).view(1, 1)),
            (f"model.layers.{layer_idx}.mlp.experts.down_proj", slab[10:58].view(torch.bfloat16).view(2, 3, 4)),
            (f"model.layers.{layer_idx}.mlp.experts.gate_up_proj", slab[58:154].view(torch.bfloat16).view(2, 3, 8)),
        ]
        layers.append((slab, entries))
        for name, t in entries:
            manifest.append((name, t.dtype, tuple(t.shape)))

    cat_calls = 0
    orig_cat = torch.cat

    def counting_cat(*args, **kwargs):
        nonlocal cat_calls
        cat_calls += 1
        return orig_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", counting_cat)
    client.begin_streaming_update(manifest)
    for _slab, entries in layers:
        for name, t in entries:
            client.stream_named_param(name, t, owned=True)
    client.finish_weight_update()

    assert cat_calls == 0, f"biases-first per-layer slabs should require 0 torch.cat calls, got {cat_calls}"
    assert len(declared) == 1
    assert [idx for idx, _ in comm.broadcasts] == [0, 1, 2, 3]
    for idx, (slab, _) in enumerate(layers):
        assert torch.equal(comm.broadcasts[idx][1], slab), f"layer {idx} streamed slab differed"
    assert client._stream_worker is None


def test_cached_compact_json_declare_reuses_encoded_bytes(monkeypatch):
    client = offline_client(VLLMWeightSyncClient)
    sent_payloads: list[tuple[bytes | None, dict | None]] = []

    def fake_request(self, method, path, *, retry=False, timeout=None, data=None, headers=None, json=None, **kwargs):
        sent_payloads.append((data, json))
        return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(vllm_module.WeightSyncClientBase, "request", fake_request)
    dumps_calls = 0
    orig_dumps = vllm_module.json.dumps

    def counting_dumps(*args, **kwargs):
        nonlocal dumps_calls
        dumps_calls += 1
        return orig_dumps(*args, **kwargs)

    monkeypatch.setattr(vllm_module.json, "dumps", counting_dumps)

    entries = [
        ("model.embed_tokens.weight", torch.bfloat16, (16, 8)),
        ("model.layers.0.mlp.experts.gate_up_proj", torch.bfloat16, (4, 8, 16)),
    ]
    c1 = client._declare_manifest_slice(entries)
    c1.wait(timeout=5.0)
    c2 = client._declare_manifest_slice(entries)
    c2.wait(timeout=5.0)

    assert dumps_calls == 1, f"expected 1 JSON serialization across identical steps, got {dumps_calls}"
    assert len(sent_payloads) == 2
    assert sent_payloads[0][0] == sent_payloads[1][0]
    assert sent_payloads[0][0] is not None
    parsed = json.loads(sent_payloads[0][0].decode("utf-8"))
    assert parsed["update_info"]["names"] == ["model.embed_tokens.weight", "model.layers.0.mlp.experts.gate_up_proj"]


def test_prefetch_engine_identity_overlaps_probe_and_detects_restart(monkeypatch):
    client = offline_client(VLLMWeightSyncClient)
    client._transport = _FakeCommunicator()
    client._group_instance = "inst-1"
    probe_calls = 0
    current_instance = {"id": "inst-1"}

    def fake_flags():
        nonlocal probe_calls
        probe_calls += 1
        time.sleep(0.01)
        return ServerFlags(
            toolkit_image=True,
            engine_build="build-1",
            moe_backend="triton",
            reasoning_parser=None,
            strict_tool_calling=None,
            captures_routing=False,
            dtype="bfloat16",
            quantization=None,
            instance_id=current_instance["id"],
            pipeline_stages=1,
            scales_llama_4_queries=None,
            extras={},
        )

    monkeypatch.setattr(client, "read_server_flags", fake_flags)

    # Matching instance: prefetch runs once, verify_engine_identity consumes it without a second probe.
    client.prefetch_engine_identity()
    client.verify_engine_identity()
    assert probe_calls == 1

    # Stale-prefetch safety: an unconsumed prefetch followed by a server restart between pushes MUST NOT be reused;
    # the next push's prefetch_engine_identity() starts a fresh probe and catches the restart.
    client.prefetch_engine_identity()
    assert client._prefetched_identity is not None
    client._prefetched_identity.wait(timeout=5.0)
    assert probe_calls == 2

    current_instance["id"] = "inst-2"
    client.prefetch_engine_identity()
    with pytest.raises(GroupMembershipLost):
        client.verify_engine_identity()
    assert probe_calls == 3

    # sync_weights_to_client always discards any unconsumed prefetch when a push finishes.
    clear_calls = 0

    class _NoVerifySender:
        CO_LOADED_PARAM_GROUPS = ()

        def prefetch_engine_identity(self) -> None:
            return None

        def clear_prefetched_identity(self) -> None:
            nonlocal clear_calls
            clear_calls += 1

        def scope_co_load_groups(self, module_names) -> None:
            return None

        def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
            return None

        def finish_weight_update(self) -> None:
            return None

        def abort_weight_update(self) -> None:
            return None

    weight_push.sync_weights_to_client(
        nn.Sequential(nn.Linear(2, 2, dtype=torch.bfloat16)),
        _NoVerifySender(),
        is_main=True,
        is_tp_main=True,
        incremental=False,
    )
    assert clear_calls == 1


def test_single_tensor_shard0_unpack_is_zero_copy():
    param = nn.Parameter(torch.empty(8, 4, dtype=torch.bfloat16))
    raw = torch.arange(8 * 4 * 2, dtype=torch.uint8).view(2, 4 * 4 * 2)
    item = weight_gather._DenseBatchItem("lm_head.weight", param, 4 * 4 * 2)
    [unpacked] = _unpack_coalesced_to_packed([item], raw, dp_size=2)
    assert unpacked.data_ptr() == raw.data_ptr()
    assert unpacked.shape == (8, 4) and unpacked.dtype == torch.bfloat16


def _sinks_coalescing_worker(rank: int, out_dir: str) -> None:
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(77)
    layer_items = []
    expected = {}
    for layer_idx in range(3):
        items = []
        # Replicated sinks between Shard(0) weights — previously fragmented 1 collective into 3!
        sinks = torch.randn(8, dtype=torch.bfloat16)
        sinks_param = nn.Parameter(distribute_tensor(sinks, mesh, [Replicate()]))
        q = torch.randn(8, 4, dtype=torch.bfloat16)
        q_param = nn.Parameter(distribute_tensor(q, mesh, [Shard(0)]))
        o = torch.randn(4, 4, dtype=torch.bfloat16)
        o_param = nn.Parameter(distribute_tensor(o, mesh, [Shard(0)]))
        items.append((f"model.layers.{layer_idx}.self_attn.sinks", sinks_param))
        items.append((f"model.layers.{layer_idx}.self_attn.q_proj.weight", q_param))
        items.append((f"model.layers.{layer_idx}.self_attn.o_proj.weight", o_param))
        for name, p in items:
            expected[name] = materialize_dtensor(p.data).clone()
        layer_items.append((f"model.layers.{layer_idx}.mlp", items))

    bcasts = 0
    real_bcast = weight_gather.broadcast_cat_to_rank

    def counting_bcast(*args, **kwargs):
        nonlocal bcasts
        bcasts += 1
        return real_bcast(*args, **kwargs)

    weight_gather.broadcast_cat_to_rank = counting_bcast
    try:
        buckets = gather_layer_dense_buckets(layer_items, {}, dst=0, retain=(rank == 0), stream=None)
    finally:
        weight_gather.broadcast_cat_to_rank = real_bcast

    if rank == 0:
        for layer_idx in range(3):
            lname = f"model.layers.{layer_idx}.mlp"
            names = [n for n, _ in buckets[lname]]
            assert names == [
                f"model.layers.{layer_idx}.self_attn.sinks",
                f"model.layers.{layer_idx}.self_attn.q_proj.weight",
                f"model.layers.{layer_idx}.self_attn.o_proj.weight",
            ]
            for name, tensor in buckets[lname]:
                assert torch.equal(tensor, expected[name]), f"mismatch on {name}"
    else:
        assert all(v == [] for v in buckets.values())
    with open(os.path.join(out_dir, f"bcasts_{rank}.txt"), "w") as fh:
        fh.write(str(bcasts))


def test_gather_layer_dense_buckets_coalesces_across_replicated_sinks(tmp_path):
    run_gloo_ranks(_sinks_coalescing_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        assert int((tmp_path / f"bcasts_{rank}.txt").read_text()) == 1


class _ToyGptOssEPBlock(EPMoELayerBase):
    FAMILY = MoEFamilySpec(
        model_types=("gpt_oss",),
        expert_layout=ExpertLayout(ExpertLayoutKind.INTERLEAVED_GLU, key_prefix="experts."),
    )

    def __init__(self, ep_group, seed: int):
        nn.Module.__init__(self)
        self.ep_config = types.SimpleNamespace(process_group=ep_group, dispatch_ep_group=ep_group, ep_size=2)
        self.expert_tp_size = 1
        self._expert_lora_attrs = frozenset()
        torch.manual_seed(seed)
        self.router = nn.Linear(4, 4, bias=True, dtype=torch.bfloat16)
        self.gate_proj_gmm = nn.Parameter(torch.randn(2, 4, 4, dtype=torch.bfloat16))
        self.up_proj_gmm = nn.Parameter(torch.randn(2, 4, 4, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.randn(2, 4, 4, dtype=torch.bfloat16))
        self.gate_proj_gmm_bias = nn.Parameter(torch.randn(2, 4, dtype=torch.bfloat16))
        self.up_proj_gmm_bias = nn.Parameter(torch.randn(2, 4, dtype=torch.bfloat16))
        self.down_proj_bias = nn.Parameter(torch.randn(2, 4, dtype=torch.bfloat16))

    def is_expert_param(self, rel_name: str) -> bool:
        return rel_name in {
            "gate_proj_gmm",
            "up_proj_gmm",
            "down_proj",
            "gate_proj_gmm_bias",
            "up_proj_gmm_bias",
            "down_proj_bias",
        }

    def _base_expert_named_params(self):
        return [
            ("gate_proj_gmm", self.gate_proj_gmm),
            ("up_proj_gmm", self.up_proj_gmm),
            ("down_proj", self.down_proj),
            ("gate_proj_gmm_bias", self.gate_proj_gmm_bias),
            ("up_proj_gmm_bias", self.up_proj_gmm_bias),
            ("down_proj_bias", self.down_proj_bias),
        ]

    def expert_named_params(self):
        return self._base_expert_named_params()

    def forward(self, hidden_states, **kwargs):  # pragma: no cover
        return hidden_states


class _ToyGptOssModel(nn.Module):
    def __init__(self, ep_group, dp_mesh, rank: int):
        super().__init__()
        torch.manual_seed(123)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Module()
        self.model.embed_tokens.weight = nn.Parameter(
            distribute_tensor(torch.randn(32, 4, dtype=torch.bfloat16), dp_mesh, [Shard(0)])
        )
        layers = []
        for idx in range(2):
            block = nn.Module()
            block.input_layernorm = nn.Module()
            block.input_layernorm.weight = nn.Parameter(
                distribute_tensor(torch.randn(4, dtype=torch.bfloat16), dp_mesh, [Shard(0)])
            )
            block.self_attn = nn.Module()
            block.self_attn.sinks = nn.Parameter(
                distribute_tensor(torch.randn(4, dtype=torch.bfloat16), dp_mesh, [Replicate()])
            )
            block.self_attn.q_proj = nn.Module()
            block.self_attn.q_proj.weight = nn.Parameter(
                distribute_tensor(torch.randn(4, 4, dtype=torch.bfloat16), dp_mesh, [Shard(0)])
            )
            block.mlp = _ToyGptOssEPBlock(ep_group, seed=500 + idx * 10 + rank)
            layers.append(block)
        self.model.layers = nn.ModuleList(layers)
        self.model.norm = nn.Module()
        self.model.norm.weight = nn.Parameter(
            distribute_tensor(torch.randn(4, dtype=torch.bfloat16), dp_mesh, [Shard(0)])
        )
        self.lm_head = nn.Module()
        self.lm_head.weight = nn.Parameter(
            distribute_tensor(torch.randn(32, 4, dtype=torch.bfloat16), dp_mesh, [Shard(0)])
        )


def _interleaved_e2e_worker(rank: int, out_dir: str) -> None:
    ep_group = new_groups(rank, [[0, 1]], PG_TIMEOUT)
    dp_mesh = init_device_mesh("cpu", (2,))
    model = _ToyGptOssModel(ep_group, dp_mesh, rank)
    ep_layers = {f"model.layers.{i}.mlp": model.model.layers[i].mlp for i in range(2)}
    dense_items = list(weight_push._dense_params(model, ep_layers))

    # Lower large-global threshold so embed_tokens (256 B) and lm_head (256 B) are large_global while model.norm (8 B)
    # prepends to Layer 0!
    orig_large = weight_gather._LARGE_GLOBAL_DENSE_BYTES
    weight_gather._LARGE_GLOBAL_DENSE_BYTES = 128
    orig_supports = weight_gather.supports_fast_ep_gather
    weight_gather.supports_fast_ep_gather = lambda layer: True
    weight_push.supports_fast_ep_gather = lambda layer: True

    # Verify manifest planning matches emitted order 1:1 on CPU by allowing cpu sync_device temporarily.
    partition = partition_dense_by_ep_layer(ep_layers, dense_items)
    assert [n for n, _ in partition.large_global_dense] == ["model.embed_tokens.weight", "lm_head.weight"]
    assert partition.layer_dense["model.layers.0.mlp"][0][0] == "model.norm.weight"

    emitted: list[tuple[str, torch.dtype, tuple[int, ...], torch.Tensor]] = []

    class _CaptureForwarder:
        def send(self, name: str, tensor: torch.Tensor, *, bounded: bool = True, owned: bool = False) -> None:
            emitted.append((name, tensor.dtype, tuple(tensor.shape), tensor.clone()))

        def flush(self) -> None:
            pass

    guard = weight_push.DeferredRankFailure("interleaved e2e test")
    try:
        # Compute predicted manifest order (packed_budget=200 so embed_tokens/lm_head 256 B > 200 B close cleanly first).
        test_budget = 200
        expected_manifest: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
        for n, p in partition.large_global_dense:
            expected_manifest.append((n, p.dtype, tuple(p.shape)))
        for lname, layer in ep_layers.items():
            for n, p in partition.layer_dense[lname]:
                expected_manifest.append((n, p.dtype, tuple(p.shape)))
            expected_manifest.extend(
                weight_gather._predict_ep_layer_manifest(
                    lname, layer, peft_prefix=None, sync_device=torch.device("cpu")
                )
            )

        weight_push._send_interleaved_ep_and_dense(
            model,
            ep_layers,
            dense_items,
            _CaptureForwarder() if rank == 0 else None,
            {},
            None,
            guard,
            all_ep_layers=ep_layers,
            all_dense_ids=set(),
            peft_prefix=None,
            streaming_manifest=expected_manifest if rank == 0 else None,
            packed_budget=test_budget,
        )
        guard.reject()
    finally:
        weight_gather._LARGE_GLOBAL_DENSE_BYTES = orig_large
        weight_gather.supports_fast_ep_gather = orig_supports
        weight_push.supports_fast_ep_gather = orig_supports

    if rank == 0:
        got_manifest = [(n, d, s) for n, d, s, _ in emitted]
        assert got_manifest == expected_manifest, f"manifest mismatch:\ngot={got_manifest}\nwant={expected_manifest}"
        with open(os.path.join(out_dir, "count.txt"), "w") as fh:
            fh.write(str(len(emitted)))


def test_interleaved_ep2_manifest_matches_emitted_stream_1_to_1(tmp_path):
    run_gloo_ranks(_interleaved_e2e_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    assert int((tmp_path / "count.txt").read_text()) > 10


def _vllm_zero_broadcast_dirty_worker(rank: int, out_dir: str) -> None:
    torch.manual_seed(9)
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    clear_confirmed_sync_state(model)
    sender = (
        types.SimpleNamespace(sync_session_id="s1", CO_LOADED_PARAM_GROUPS=(), _co_load_groups=())
        if rank == 0
        else None
    )
    dense_items = list(model.named_parameters())

    plan1 = plan_incremental_sync(
        model,
        sender,
        {},
        dense_items,
        {},
        model_config=None,
        peft_prefix=None,
        incremental=True,
        can_incremental_on_sender=True,
        forwarding_rank=0,
    )
    record_confirmed_sync_state(model, plan1.snapshot, session_id="s1" if rank == 0 else "_peer")

    with torch.no_grad():
        model[0].weight.add_(0.1)

    bcast_calls = 0
    real_bcast = dist.broadcast

    def counting_bcast(*args, **kwargs):
        nonlocal bcast_calls
        bcast_calls += 1
        return real_bcast(*args, **kwargs)

    dist.broadcast = counting_bcast
    try:
        plan2 = plan_incremental_sync(
            model,
            sender,
            {},
            dense_items,
            {},
            model_config=None,
            peft_prefix=None,
            incremental=True,
            can_incremental_on_sender=True,
            forwarding_rank=0,
        )
    finally:
        dist.broadcast = real_bcast

    assert plan2.incremental is True
    assert [n for n, _ in plan2.dirty_dense] == ["0.weight", "0.bias"]
    assert model in _static_sync_layout
    clear_confirmed_sync_state(model)
    assert model not in _static_sync_layout
    with open(os.path.join(out_dir, f"bcasts_{rank}.txt"), "w") as fh:
        fh.write(str(bcast_calls))


def test_vllm_incremental_dirty_plan_skips_second_broadcast_collective(tmp_path):
    run_gloo_ranks(_vllm_zero_broadcast_dirty_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        assert int((tmp_path / f"bcasts_{rank}.txt").read_text()) == 0


def test_streaming_deep_queue_overlaps_slow_open_and_tears_down_cleanly(monkeypatch):
    client, comm, _declared = _make_streaming_client(monkeypatch, packed_budget=16, open_delay_s=0.08)
    manifest = [(f"w{i}", torch.bfloat16, (10,)) for i in range(3)]
    client.begin_streaming_update(manifest)

    # Enqueue all 3 slabs while _open_update() is still sleeping 80 ms: producer must NOT block!
    t0 = time.monotonic()
    for name, dtype, shape in manifest:
        client.stream_named_param(name, torch.ones(shape, dtype=dtype), owned=True)
    enqueue_s = time.monotonic() - t0
    assert enqueue_s < 0.04, f"producer blocked on slow _open_update ({enqueue_s * 1000:.1f} ms)"

    worker = client._stream_worker
    assert worker is not None
    client.finish_weight_update()
    assert not worker.is_alive(), "stream worker thread remained alive after finish_weight_update"
    assert len(comm.broadcasts) == 3
    assert comm.aborted is False and client._paused is False
    assert client.last_push_timings is not None
    assert set(client.last_push_timings) >= {
        "server_load_ms",
        "open_ms",
        "overlap_rpc_ms",
        "session_close_ms",
        "resume_ms",
    }
    assert client.last_push_timings["open_ms"] >= 50.0


def test_packed_env_knobs_and_mock_vllm_032_unpack_parity(monkeypatch):
    # Verify HALO_WEIGHT_SYNC_PACKED_MB and HALO_WEIGHT_SYNC_PACKED_BUFFERS configure wire constants cleanly.
    try:
        monkeypatch.setenv("HALO_WEIGHT_SYNC_PACKED_MB", "2048")
        monkeypatch.setenv("HALO_WEIGHT_SYNC_PACKED_BUFFERS", "4")
        reloaded = importlib.reload(packed_broadcast)
        assert reloaded.PACKED_BUFFER_BYTES == 2048 << 20
        assert reloaded.PACKED_NUM_BUFFERS == 4

        monkeypatch.setenv("HALO_WEIGHT_SYNC_PACKED_MB", "0")
        monkeypatch.setenv("HALO_WEIGHT_SYNC_PACKED_BUFFERS", "-1")
        reloaded = importlib.reload(packed_broadcast)
        assert reloaded.PACKED_BUFFER_BYTES == 1024 << 20
        assert reloaded.PACKED_NUM_BUFFERS == 3
    finally:
        monkeypatch.delenv("HALO_WEIGHT_SYNC_PACKED_MB", raising=False)
        monkeypatch.delenv("HALO_WEIGHT_SYNC_PACKED_BUFFERS", raising=False)
        importlib.reload(packed_broadcast)

    # Mirror vLLM v0.32.0 packed_nccl_broadcast_consumer unpack logic bit-for-bit against streamed buffers.
    packed_budget = 100
    client, comm, declared = _make_streaming_client(monkeypatch, packed_budget=packed_budget)
    torch.manual_seed(314)
    originals = [
        ("model.embed_tokens.weight", torch.randn(10, 6, dtype=torch.bfloat16)),  # 120 B > 100 B -> buf 0
        ("model.layers.0.self_attn.q_proj.weight", torch.randn(2, 4, dtype=torch.bfloat16)),  # 16 B
        ("model.layers.0.mlp.experts.gate_up_proj_bias", torch.randn(2, 2, dtype=torch.bfloat16)),  # 8 B
        ("model.layers.0.mlp.experts.down_proj", torch.randn(2, 3, 4, dtype=torch.bfloat16)),  # 48 B (sum=72<=100)
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            torch.randn(2, 3, 8, dtype=torch.bfloat16),
        ),  # 96 B (sum=168>100) -> buf 1
    ]
    manifest = [(n, t.dtype, tuple(t.shape)) for n, t in originals]
    client.begin_streaming_update(manifest)
    for n, t in originals:
        client.stream_named_param(n, t, owned=True)
    client.finish_weight_update()

    # Run vLLM 0.32.0 consumer grouping & unpack_tensor over declared metadata + received packed buffers.
    assert len(declared) == 1
    meta_names = declared[0]["names"]
    meta_dtypes = [getattr(torch, d) for d in declared[0]["dtype_names"]]
    meta_shapes = declared[0]["shapes"]
    buf_iter = iter(buf for _, buf in comm.broadcasts)
    unpacked: dict[str, torch.Tensor] = {}
    grp_names: list[str] = []
    grp_shapes: list[list[int]] = []
    grp_dtypes: list[torch.dtype] = []
    grp_sizes: list[int] = []
    grp_bytes = 0

    def consume_group() -> None:
        nonlocal grp_names, grp_shapes, grp_dtypes, grp_sizes, grp_bytes
        if not grp_names:
            return
        raw = next(buf_iter)
        assert raw.numel() == grp_bytes
        for n, shape, dt, sl in zip(grp_names, grp_shapes, grp_dtypes, raw.split(grp_sizes), strict=True):
            unpacked[n] = sl.contiguous().view(dt).view(shape)
        grp_names, grp_shapes, grp_dtypes, grp_sizes, grp_bytes = [], [], [], [], 0

    for n, dt, shape in zip(meta_names, meta_dtypes, meta_shapes, strict=True):
        sz = int(torch.Size(shape).numel()) * dt.itemsize
        grp_names.append(n)
        grp_shapes.append(shape)
        grp_dtypes.append(dt)
        grp_sizes.append(sz)
        grp_bytes += sz
        if grp_bytes > packed_budget:
            consume_group()
    consume_group()
    assert next(buf_iter, None) is None

    assert list(unpacked) == [n for n, _ in originals]
    for n, ref in originals:
        assert torch.equal(unpacked[n], ref), f"mock vLLM 0.32.0 unpack mismatch on {n}"


def test_sync_weights_to_client_logs_per_phase_timing_line(caplog):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4, dtype=torch.bfloat16))

    class _TimedSender:
        CO_LOADED_PARAM_GROUPS = ()

        def __init__(self):
            self.last_push_timings = None

        def scope_co_load_groups(self, module_names) -> None:
            return None

        def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
            return None

        def finish_weight_update(self) -> None:
            self.last_push_timings = {
                "server_load_ms": 12.3,
                "open_ms": 21.0,
                "overlap_rpc_ms": 65.4,
                "producer_wait_ms": 3.4,
                "sender_wait_ms": 5.6,
                "session_close_ms": 4.5,
                "resume_ms": 1.2,
            }

        def abort_weight_update(self) -> None:
            return None

    sender = _TimedSender()
    with caplog.at_level("INFO", logger="halo.trainers.grpo.rollout.weight_push"):
        weight_push.sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=False)
    phase_lines = [rec.message for rec in caplog.records if "Weight sync phases" in rec.message]
    assert len(phase_lines) == 1
    line = phase_lines[0]
    for field in (
        "trainer_gather=",
        "producer_wait=3.4ms",
        "server_load=12.3ms",
        "sender_wait=5.6ms",
        "session_close=4.5ms",
        "resume=1.2ms",
    ):
        assert field in line, f"missing {field!r} in phase timing line: {line!r}"


def test_stream_queue_timers_isolate_producer_vs_sender_bottlenecks(monkeypatch):
    # Case 1: slow producer -> sender_wait_ms captures worker starvation while producer_wait_ms stays near 0.
    client, _comm, _declared = _make_streaming_client(monkeypatch, packed_budget=16)
    manifest = [(f"w{i}", torch.bfloat16, (10,)) for i in range(3)]
    client.begin_streaming_update(manifest)
    for idx, (name, dtype, shape) in enumerate(manifest):
        if idx > 0:
            time.sleep(0.03)
        client.stream_named_param(name, torch.ones(shape, dtype=dtype), owned=True)
    client.finish_weight_update()
    assert client.last_push_timings is not None
    assert client.last_push_timings["sender_wait_ms"] >= 40.0
    assert client.last_push_timings["producer_wait_ms"] < 20.0

    # Case 2: slow consumer filling queue -> producer_wait_ms captures backpressure on the trainer thread.
    client2, _comm2, _declared2 = _make_streaming_client(monkeypatch, packed_budget=16)
    monkeypatch.setattr(client2, "_stream_queue_depth", lambda: 1)

    def slow_broadcast(buffer, index, *, group, streams, ready, cancel=None, skip_sync=False):
        time.sleep(0.03)
        group.broadcasts.append((index, buffer.clone()))

    monkeypatch.setattr(vllm_module, "broadcast_packed_buffer", slow_broadcast)
    manifest2 = [(f"w{i}", torch.bfloat16, (10,)) for i in range(8)]
    client2.begin_streaming_update(manifest2)
    for name, dtype, shape in manifest2:
        client2.stream_named_param(name, torch.ones(shape, dtype=dtype), owned=True)
    client2.finish_weight_update()
    assert client2.last_push_timings is not None
    assert client2.last_push_timings["producer_wait_ms"] >= 40.0


def test_copy_prefix_into_slab_coalesces_adjacent_packed_runs(monkeypatch):
    # 4 contiguous slices of one packed buffer + 1 separate tensor (sinks) + 3 contiguous slices -> 3 copies, not 8!
    packed = torch.arange(7 * 16, dtype=torch.uint8)
    sinks = torch.arange(100, 108, dtype=torch.uint8).view(torch.bfloat16)
    prefix = [
        ("a0", packed[0:16].view(torch.bfloat16).view(2, 4)),
        ("a1", packed[16:32].view(torch.bfloat16).view(2, 4)),
        ("a2", packed[32:48].view(torch.bfloat16).view(2, 4)),
        ("a3", packed[48:64].view(torch.bfloat16).view(2, 4)),
        ("sinks", sinks),
        ("b0", packed[64:80].view(torch.bfloat16).view(2, 4)),
        ("b1", packed[80:96].view(torch.bfloat16).view(2, 4)),
        ("b2", packed[96:112].view(torch.bfloat16).view(2, 4)),
    ]
    total_bytes = sum(t.nbytes for _, t in prefix)
    slab = torch.empty(total_bytes, dtype=torch.uint8)

    copy_calls = 0
    orig_copy = torch.Tensor.copy_

    def counting_copy(self, src, *args, **kwargs):
        nonlocal copy_calls
        copy_calls += 1
        return orig_copy(self, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", counting_copy)
    views, end_off = weight_gather._copy_prefix_into_slab(slab, prefix)

    assert end_off == total_bytes
    assert copy_calls == 3, f"expected 3 coalesced D2D copies across 8 prefix tensors, got {copy_calls}"
    for (name, ref), (got_name, got_t) in zip(prefix, views, strict=True):
        assert got_name == name
        assert torch.equal(got_t, ref)


def test_stream_queue_depth_vram_safety_across_b300_and_tight_gpus(monkeypatch):
    client = offline_client(VLLMWeightSyncClient)
    client._sync_device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    gib = 1024**3
    # Each tuple is free_gib, packed_mib, expected_depth.
    cases = [
        (200, 1024, 16),  # B300 weight-sync-ep2 -> full 16-slab pre-gather overlap
        (140, 1024, 16),  # B300 online-grpo-ep2 -> full 16-slab pre-gather overlap
        (200, 2048, 11),  # B300 at HALO_WEIGHT_SYNC_PACKED_MB=2048 -> ~34 GiB cap
        (200, 4096, 5),  # B300 at HALO_WEIGHT_SYNC_PACKED_MB=4096 -> ~24 GiB cap
        (10, 1024, 1),  # Tight 80 GB GPU -> degrades safely to 1 slab (zero OOM risk)
    ]
    for free_gib, packed_mib, expected in cases:
        monkeypatch.setattr(vllm_module, "PACKED_BUFFER_BYTES", packed_mib << 20)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev, fg=free_gib: (fg * gib, 288 * gib))
        assert client._stream_queue_depth() == expected, (
            f"unexpected queue depth for free={free_gib} GiB, packed={packed_mib} MiB"
        )


def test_packed_group_ends_and_rank_uniform_packed_mb():
    # Verify rank_uniform_settings tracks HALO_WEIGHT_SYNC_PACKED_MB.
    settings = rank_uniform_settings()
    assert settings["HALO_WEIGHT_SYNC_PACKED_MB"] == packed_broadcast.PACKED_BUFFER_BYTES >> 20

    # Verify packed_group_ends matches vLLM 0.32.0 buffer cuts including slice boundaries.
    sizes = [40, 40, 40, 40, 40]  # budget=60 -> cuts at idx 1 (80>60), 3 (80>60), 4 (tail)
    assert packed_group_ends(sizes, budget=60, slice_bytes=1024) == {1, 3, 4}
    # With slice_bytes=100 -> slice 0 closes before idx 2 (40+40+40=120>100), so cuts at {1, 3, 4}.
    assert packed_group_ends(sizes, budget=1000, slice_bytes=100) == {1, 3, 4}


def _packed_cuts_zero_cat_worker(rank: int, out_dir: str) -> None:
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(99)
    # 6 tensors of 32 bytes each (4x4 bf16); budget=50 B -> packed_group_ends cuts at {1, 3, 5} (2 tensors = 64 B/buf).
    params = [
        (
            f"layers.{i}.weight",
            nn.Parameter(distribute_tensor(torch.randn(4, 4, dtype=torch.bfloat16), mesh, [Shard(0)])),
        )
        for i in range(6)
    ]
    cuts = packed_group_ends([p.numel() * p.element_size() for _, p in params], budget=50, slice_bytes=1024)
    assert cuts == {1, 3, 5}
    gathered = [
        (name, t)
        for name, t, _owned in weight_gather.iter_gathered_dense_weights(
            params, {}, dst=0, retain=(rank == 0), stream=None, group_ends=cuts
        )
        if t is not None
    ]
    if rank == 0:
        cat_calls = 0
        orig_cat = torch.cat

        def counting_cat(*args, **kwargs):
            nonlocal cat_calls
            cat_calls += 1
            return orig_cat(*args, **kwargs)

        torch.cat = counting_cat
        try:
            for start in (0, 2, 4):
                pair = [
                    gathered[start][1].view(torch.uint8).view(-1),
                    gathered[start + 1][1].view(torch.uint8).view(-1),
                ]
                buf = materialize_packed_group(pair)
                assert buf.numel() == 64
        finally:
            torch.cat = orig_cat
        with open(os.path.join(out_dir, "cats.txt"), "w") as fh:
            fh.write(str(cat_calls))


def test_dense_gather_cut_at_packed_group_ends_packs_with_zero_cat(tmp_path):
    run_gloo_ranks(_packed_cuts_zero_cat_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    assert int((tmp_path / "cats.txt").read_text()) == 0


@pytest.mark.parametrize(
    ("packed_mb", "expect_whole_layer_bounds", "expected_buffers"),
    [
        (1024, True, 26),  # 1 whole layer/buf: embed + lm_head + 24 layers
        (2048, False, 17),  # 0 torch.cat & 0 split dense modules even in dead-zone 2048 MiB
        (2176, True, 13),  # 2 whole layers/buf sweet spot: (embed+lm_head) + 12 pairs (2x fewer params_dict rebuilds)
        (3200, False, 11),  # 0 torch.cat & 0 split dense modules at 3200 MiB (globals moved to tail)
        (4096, True, 9),  # 3 whole layers/buf sweet spot: 8 triples + (embed+lm_head) tail (3x fewer rebuilds)
    ],
)
def test_gpt_oss_24layer_zero_cat_and_layer_boundaries_across_packed_mb(
    monkeypatch, packed_mb, expect_whole_layer_bounds, expected_buffers
):
    # Exact GPT-OSS-20B 24-layer proportions scaled at 1 MiB -> 16 bytes (bf16 = 2 B/elem).
    scale = 16
    budget = packed_mb * scale
    embed_shape = (8837,)  # 17,674 B == 1104.6 MiB
    lm_head_shape = (8837,)
    norm_shape = (1,)  # 2 B
    dense_shapes = [
        ("self_attn.q_proj.weight", (101,)),
        ("self_attn.k_proj.weight", (101,)),
        ("self_attn.v_proj.weight", (101,)),
        ("self_attn.o_proj.weight", (101,)),
    ]
    ep_shapes = [
        ("mlp.experts.gate_up_proj_bias", (2,)),
        ("mlp.experts.down_proj_bias", (2,)),
        ("mlp.experts.down_proj", (4050,)),
        ("mlp.experts.gate_up_proj", (8100,)),
    ]

    torch.manual_seed(42)
    globals_list = [
        ("model.embed_tokens.weight", torch.randn(embed_shape, dtype=torch.bfloat16)),
        ("lm_head.weight", torch.randn(lm_head_shape, dtype=torch.bfloat16)),
    ]
    globals_params = [(n, nn.Parameter(t)) for n, t in globals_list]
    put_globals_first = weight_gather.globals_close_cleanly(globals_params, [], budget=budget)

    layers_data: list[tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]] = []
    for layer_idx in range(24):
        prefix = []
        if layer_idx == 0:
            prefix.append(("model.norm.weight", torch.randn(norm_shape, dtype=torch.bfloat16)))
        for suffix, shp in dense_shapes:
            prefix.append((f"model.layers.{layer_idx}.{suffix}", torch.randn(shp, dtype=torch.bfloat16)))
        ep = [
            (f"model.layers.{layer_idx}.{suffix}", torch.randn(shp, dtype=torch.bfloat16)) for suffix, shp in ep_shapes
        ]
        layers_data.append((prefix, ep))

    ordered_originals: list[tuple[str, torch.Tensor]] = []
    if put_globals_first:
        ordered_originals.extend(globals_list)
    for prefix, ep in layers_data:
        ordered_originals.extend(prefix)
        ordered_originals.extend(ep)
    if not put_globals_first:
        ordered_originals.extend(globals_list)

    manifest = [(n, t.dtype, tuple(t.shape)) for n, t in ordered_originals]
    buf_sizes = weight_gather.packed_buffer_sizes_for_manifest(manifest, budget=budget)
    assert len(buf_sizes) == expected_buffers, (
        f"PACKED_MB={packed_mb}: expected {expected_buffers} buffers, got {len(buf_sizes)}"
    )

    client, comm, declared = _make_streaming_client(monkeypatch, packed_budget=budget)
    cursor = weight_gather._PackedBufferSlabCursor(buf_sizes, device="cpu")

    cat_calls = 0
    orig_cat = torch.cat

    def counting_cat(*args, **kwargs):
        nonlocal cat_calls
        cat_calls += 1
        return orig_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", counting_cat)
    client.begin_streaming_update(manifest)
    if put_globals_first:
        for n, t in globals_list:
            client.stream_named_param(n, cursor.copy_tensor(t), owned=True)
    for prefix, ep in layers_data:
        for n, pv in cursor.copy_prefix(prefix):
            client.stream_named_param(n, pv, owned=True)
        for n, et in ep:
            client.stream_named_param(n, cursor.copy_tensor(et), owned=True)
    if not put_globals_first:
        for n, t in globals_list:
            client.stream_named_param(n, cursor.copy_tensor(t), owned=True)
    client.finish_weight_update()

    assert cat_calls == 0, f"PACKED_MB={packed_mb}: expected 0 torch.cat copies, got {cat_calls}"
    assert len(declared) == 1
    assert len(comm.broadcasts) == expected_buffers

    buf_iter = iter(buf for _, buf in comm.broadcasts)
    unpacked: dict[str, torch.Tensor] = {}
    grp: list[tuple[str, list[int], torch.dtype, int]] = []
    grp_bytes = 0
    buf_name_lists: list[list[str]] = []

    def consume() -> None:
        nonlocal grp, grp_bytes
        if not grp:
            return
        raw = next(buf_iter)
        assert raw.numel() == grp_bytes
        buf_name_lists.append([n for n, _, _, _ in grp])
        for (n, shp, dt, _), sl in zip(grp, raw.split([sz for _, _, _, sz in grp]), strict=True):
            unpacked[n] = sl.contiguous().view(dt).view(shp)
        grp, grp_bytes = [], 0

    for n, dt, shp in manifest:
        sz = int(torch.Size(shp).numel()) * dt.itemsize
        grp.append((n, list(shp), dt, sz))
        grp_bytes += sz
        if grp_bytes > budget:
            consume()
    consume()
    assert next(buf_iter, None) is None

    for layer_idx in range(24):
        dense_bufs = {
            b_idx
            for b_idx, names in enumerate(buf_name_lists)
            if any(f"model.layers.{layer_idx}.self_attn." in nm for nm in names)
        }
        assert len(dense_bufs) == 1, (
            f"PACKED_MB={packed_mb}: layer {layer_idx} dense weights split across {dense_bufs}"
        )
        if expect_whole_layer_bounds:
            all_layer_bufs = {
                b_idx
                for b_idx, names in enumerate(buf_name_lists)
                if any(nm.startswith(f"model.layers.{layer_idx}.") for nm in names)
            }
            assert len(all_layer_bufs) == 1, (
                f"PACKED_MB={packed_mb}: layer {layer_idx} split across buffers {all_layer_bufs}"
            )

    for n, ref in ordered_originals:
        assert torch.equal(unpacked[n], ref), f"PACKED_MB={packed_mb}: bit mismatch on {n}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
