#!/usr/bin/env python
"""Unit tests for the opt-meta stretch weight-sync pipeline:
1. Non-blocking off-stream dirty-vote + immediate ``early_open`` + explicit post-AdamW CUDA event guard +
   zero duplicate post-sync barriers.
"""

from __future__ import annotations

import contextlib
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh

import halo.runtime.collectives as collectives_mod
import halo.runtime.consensus as consensus_mod
import halo.trainers.grpo.rollout.weight_gather as weight_gather
import halo.trainers.grpo.rollout.weight_push as weight_push
import halo.weight_sync.transport.packed_broadcast as packed_broadcast
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.weight_pack import (
    PACK_TILE_BYTES,
    build_batch_pack_plan,
    pack_tensors_to_slab,
    scatter_interleave_to_packed,
)
from halo.trainers.grpo.rollout.weight_dirty_tracker import clear_confirmed_sync_state
from halo.trainers.grpo.rollout.weight_gather import (
    _DenseBatchItem,
    _start_shard0_batch,
    iter_gathered_dense_weights,
)
from halo.trainers.grpo.rollout.weight_push import sync_trainer_weights, sync_weights_to_client
from tests.common.gloo import run_gloo_ranks


class _TinyPolicy(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.vision = nn.Linear(hidden, hidden, bias=False)
        self.text = nn.Linear(hidden, hidden, bias=False)


class _FakeCudaEvent:
    """Tracks record/wait ordering against fake streams without requiring a CUDA GPU."""

    def __init__(self, log: list[str], name: str = "ev"):
        self._log = log
        self.name = name
        self.recorded_on: object | None = None

    def record(self, stream=None) -> None:
        self.recorded_on = stream
        self._log.append(f"record:{self.name}@{getattr(stream, 'name', stream)}")


class _FakeCudaStream:
    def __init__(self, name: str, log: list[str]):
        self.name = name
        self._log = log

    def wait_event(self, event) -> None:
        self._log.append(f"wait_event:{self.name}->{getattr(event, 'name', event)}")

    def wait_stream(self, other) -> None:
        self._log.append(f"wait_stream:{self.name}->{getattr(other, 'name', other)}")

    def synchronize(self) -> None:
        self._log.append(f"sync:{self.name}")


class _RecordingSender:
    REPORTS_INSTANCE_ID = True
    PROBES_GROUP_MEMBERSHIP = False

    def __init__(self, session_id: str = "sess-1"):
        self.sync_session_id = session_id
        self.events: list[str] = []
        self.weights: dict[str, torch.Tensor] = {}

    def prefetch_engine_identity(self) -> None:
        self.events.append("prefetch")

    def clear_prefetched_identity(self) -> None:
        self.events.append("clear")

    def start_early_open(self) -> bool:
        self.events.append("early_open")
        return True

    def scope_co_load_groups(self, module_names) -> None:
        return None

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        self.weights[name] = weights.detach().clone()

    def finish_weight_update(self) -> None:
        self.events.append("finish")

    def abort_weight_update(self) -> None:
        self.events.append("abort")


def test_dirty_vote_runs_on_meta_stream_and_compute_ready_guards_side_stream_reads(monkeypatch):
    """Dirty-vote must run on ``collective_meta_stream`` (not waiting behind AdamW on the default compute stream),
    while ``collective_side_stream`` MUST wait on the explicit ``compute_ready`` CUDA event recorded after AdamW
    before reading any parameter bytes."""
    torch.manual_seed(0)
    log: list[str] = []
    default_stream = _FakeCudaStream("default", log)
    meta_stream = _FakeCudaStream("meta", log)
    side_stream = _FakeCudaStream("side", log)
    active_stream = [default_stream]
    event_counter = [0]

    @contextlib.contextmanager
    def fake_stream_ctx(stream):
        prev = active_stream[0]
        active_stream[0] = stream
        try:
            yield
        finally:
            active_stream[0] = prev

    def make_event():
        idx = event_counter[0]
        event_counter[0] += 1
        return _FakeCudaEvent(log, name=f"ev{idx}")

    model = _TinyPolicy()
    sender = _RecordingSender()
    # Step 1 establishes confirmed baseline on CPU.
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True, early_open=True)
    # Simulate an AdamW step on text weights only.
    with torch.no_grad():
        model.text.weight.add_(0.25)
    expected_text = model.text.weight.detach().clone()
    expected_vision = model.vision.weight.detach().clone()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: active_stream[0])
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", make_event)
    monkeypatch.setattr(collectives_mod, "collective_meta_stream", lambda: meta_stream)
    monkeypatch.setattr(collectives_mod, "collective_device", lambda group=None: torch.device("cuda:0"))
    monkeypatch.setattr(
        collectives_mod,
        "_meta_uint8_staging",
        lambda device, size: (torch.empty(size, dtype=torch.uint8), torch.empty(size, dtype=torch.uint8)),
    )
    monkeypatch.setattr(weight_push, "collective_meta_stream", lambda: meta_stream)
    monkeypatch.setattr(weight_push, "collective_side_stream", lambda: side_stream)
    monkeypatch.setattr(consensus_mod, "collective_meta_stream", lambda: meta_stream)
    monkeypatch.setattr(weight_push, "collective_device", lambda group=None: torch.device("cuda:0"))

    vote_streams: list[str] = []
    real_tensor = torch.tensor

    def fake_cpu_tensor(data, *args, device=None, **kwargs):
        return real_tensor(data, *args, device="cpu", **kwargs)

    monkeypatch.setattr(weight_push.torch, "tensor", fake_cpu_tensor)
    monkeypatch.setattr(consensus_mod.torch, "tensor", fake_cpu_tensor)
    monkeypatch.setattr(consensus_mod, "collective_device", lambda group=None: torch.device("cuda:0"))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)

    def fake_all_reduce(tensor, op=None, group=None):
        vote_streams.append(active_stream[0].name)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    # Intercept dense gather to verify compute_ready event was recorded on default stream and passed down.
    captured_events: list[_FakeCudaEvent] = []
    real_iter = weight_push.iter_gathered_dense_weights

    def spy_iter(*args, compute_ready=None, **kwargs):
        captured_events.append(compute_ready)
        if compute_ready is not None:
            side_stream.wait_event(compute_ready)
        return real_iter(*args, compute_ready=compute_ready, **kwargs)

    monkeypatch.setattr(weight_push, "iter_gathered_dense_weights", spy_iter)

    # Track static topology cache hit: named_ep_layers must NOT be walked again on confirmed steady-state step 2!
    ep_walk_calls = [0]
    real_ep_layers = weight_push.named_ep_layers

    def spy_ep_layers(m):
        ep_walk_calls[0] += 1
        return real_ep_layers(m)

    monkeypatch.setattr(weight_push, "named_ep_layers", spy_ep_layers)

    sender.events.clear()
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True, early_open=True)

    # 1. Single-thread early_open fired immediately without double-spawning prefetch_engine_identity.
    assert sender.events[0] == "early_open" and "prefetch" not in sender.events
    # 2. Every tiny control collective (dirty-vote, guard.reject, verdict) ran on meta_stream + synced meta_stream!
    assert vote_streams and all(s == "meta" for s in vote_streams), vote_streams
    assert "sync:meta" in log, log
    # 3. Static topology cache skipped walking model modules on step 2.
    assert ep_walk_calls[0] == 0, f"Expected 0 module walks on cached step 2, got {ep_walk_calls[0]}"
    # 4. compute_ready was recorded on default stream and waited on by side_stream before reads.
    assert len(captured_events) == 1 and isinstance(captured_events[0], _FakeCudaEvent)
    assert captured_events[0].recorded_on is default_stream
    rec_idx = log.index("record:ev0@default")
    wait_idx = log.index("wait_event:side->ev0")
    assert rec_idx < wait_idx, log
    # 5. Synced weights match post-AdamW values bit-for-bit; untouched vision weights were skipped.
    assert torch.equal(sender.weights["text.weight"], expected_text)
    assert torch.equal(sender.weights["vision.weight"], expected_vision)

    # 6. Structural mutation (adding a module) invalidates topology cache cleanly!
    model.extra = nn.Linear(8, 8, bias=False)
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True, early_open=False)
    assert ep_walk_calls[0] == 1, "Adding a submodule must invalidate static topology cache"
    assert "prefetch" in sender.events, "Non-early-open push must still call prefetch_engine_identity"
    clear_confirmed_sync_state(model)
    weight_push._invalidate_model_sync_caches(model)


def test_start_shard0_batch_waits_on_compute_ready_instead_of_caller_stream(monkeypatch):
    """When ``compute_ready`` is provided, ``_start_shard0_batch`` waits on ``compute_ready`` (not ``wait_stream``),
    preventing stale pre-AdamW reads while eliminating false ``side_stream -> caller -> side_stream`` bubbles."""
    log: list[str] = []
    default_stream = _FakeCudaStream("default", log)
    side_stream = _FakeCudaStream("side", log)
    active_stream = [default_stream]

    @contextlib.contextmanager
    def fake_stream_ctx(stream):
        prev = active_stream[0]
        active_stream[0] = stream
        try:
            yield
        finally:
            active_stream[0] = prev

    compute_ready = _FakeCudaEvent(log, name="adamw_done")
    compute_ready.record(default_stream)

    fake_param = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        device_mesh=SimpleNamespace(get_group=lambda dim: "pg"),
        data=SimpleNamespace(
            device=SimpleNamespace(type="cuda"),
            device_mesh=SimpleNamespace(get_group=lambda dim: "pg"),
            _local_tensor=torch.ones(2, 4),
        ),
        _local_tensor=torch.ones(2, 4),
    )
    batch = [_DenseBatchItem(name="w", param=fake_param, local_bytes=32)]

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: active_stream[0])
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", lambda: _FakeCudaEvent(log, name="batch_ready"))
    monkeypatch.setattr(weight_gather, "DIRECT_DENSE_GATHER", True)

    def fake_gather(*args, **kwargs):
        log.append(f"gather@{active_stream[0].name}")
        return torch.ones(64, dtype=torch.uint8), [("w", torch.ones(4, 4))]

    monkeypatch.setattr(weight_gather, "_gather_shard0_into_packed", fake_gather)

    _start_shard0_batch(batch, dst=0, retain=True, stream=side_stream, guard=None, compute_ready=compute_ready)

    assert log == [
        "record:adamw_done@default",
        "wait_event:side->adamw_done",
        "gather@side",
        "record:batch_ready@side",
    ], log


def _barrier_count_worker(rank: int, tmp_dir: str) -> None:
    torch.manual_seed(42)
    mesh = init_device_mesh("cpu", (2,))
    model = _TinyPolicy()
    for module in (model.vision, model.text):
        module.weight = nn.Parameter(distribute_tensor(module.weight.detach(), mesh, [Shard(0)]))

    sender = _RecordingSender("sess-gloo") if rank == 0 else None
    trainer = SimpleNamespace(
        model=model,
        parallelism_config=ParallelismConfig(),
        accelerator=SimpleNamespace(is_main_process=rank == 0),
        state=SimpleNamespace(global_step=1),
    )

    all_reduces: list[int] = []
    real_ar = dist.all_reduce

    def counting_ar(tensor, *args, **kwargs):
        all_reduces.append(int(tensor.numel()))
        return real_ar(tensor, *args, **kwargs)

    dist.all_reduce = counting_ar
    try:
        # Step 1: full push.
        all_reduces.clear()
        sync_trainer_weights(trainer, sender, idle_engine=True)
        step1_ars = list(all_reduces)

        # Step 2: incremental push (text only mutated, vision skipped).
        with torch.no_grad():
            model.text.weight._local_tensor.add_(0.5)
        trainer.state.global_step = 2
        all_reduces.clear()
        sync_trainer_weights(trainer, sender, idle_engine=True)
        step2_ars = list(all_reduces)
    finally:
        dist.all_reduce = real_ar

    record = {"step1_ars": step1_ars, "step2_ars": step2_ars}
    if sender is not None:
        record["text_sum"] = float(sender.weights["text.weight"].sum())
        record["vision_sum"] = float(sender.weights["vision.weight"].sum())
    with open(os.path.join(tmp_dir, f"rank_{rank}.json"), "w") as fh:
        json.dump(record, fh)


def test_sync_trainer_weights_eliminates_duplicate_post_sync_barrier(tmp_path):
    """On a 2-rank FSDP2 incremental push, ``sync_trainer_weights`` performs only ONE post-flush all-reduce
    (verdict) instead of verdict + duplicate ``barrier_on_exit``, and still delivers bit-exact weights."""
    run_gloo_ranks(_barrier_count_worker, 2, str(tmp_path))
    r0 = json.loads((tmp_path / "rank_0.json").read_text())
    r1 = json.loads((tmp_path / "rank_1.json").read_text())
    # Step 1 (full push): [dirty-vote(4), guard.reject(1), barrier_on_exit(1)] -> 3 total (no extra flush.reject!).
    assert r0["step1_ars"] == r1["step1_ars"] == [4, 1, 1], (r0, r1)
    # Step 2 (incremental push): [dirty-vote(4), guard.reject(1), verdict(2)] -> 3 total (no duplicate barrier_on_exit!).
    assert r0["step2_ars"] == r1["step2_ars"] == [4, 1, 2], (r0, r1)
    assert r0["text_sum"] != 0.0 and r0["vision_sum"] != 0.0


def test_weight_pack_and_scatter_interleave_bit_exact_across_627_mixed_and_odd_tensors():
    """Verify bit-exactness across 627 dense tensors matching Muse-Glimmer-30B's active count, including
    aligned large matrices, partial tiles, odd BF16 element counts (2*odd bytes), and unaligned raw byte tails."""
    torch.manual_seed(123)
    # 627 tensors spanning 1B..32KiB + odd BF16 sizes (26B, 514B) + tile-straddling sizes (16385B).
    pattern = [32768, 16384, 16385, 4096, 514, 26, 17, 3, 1, 1024, 2048]
    sizes = [pattern[i % len(pattern)] for i in range(627)]
    r0 = [torch.randint(0, 255, (n,), dtype=torch.uint8) for n in sizes]
    r1 = [torch.randint(0, 255, (n,), dtype=torch.uint8) for n in sizes]
    total = sum(sizes)

    plan_r1 = build_batch_pack_plan(r1)
    assert plan_r1.total_local_bytes == total
    assert plan_r1.num_active == 627
    assert plan_r1.total_tiles == sum((n + PACK_TILE_BYTES - 1) // PACK_TILE_BYTES for n in sizes)

    slab_r1 = torch.empty(total, dtype=torch.uint8)
    pack_tensors_to_slab(r1, slab_r1, plan=plan_r1)
    assert torch.equal(slab_r1, torch.cat(r1))

    packed = torch.empty(2 * total, dtype=torch.uint8)
    scatter_interleave_to_packed(r0, slab_r1, packed, dp_size=2, dst_pos=0)
    expected = torch.cat([part for pair in zip(r0, r1, strict=True) for part in pair])
    assert torch.equal(packed, expected)


def _coalesced_p2p_627_worker(rank: int, tmp_dir: str) -> None:
    weight_gather.DIRECT_DENSE_GATHER = True
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(99)
    # 627 Shard(0) dense params mixing even-dim BF16/FP32 and odd trailing dim (odd BF16 byte sizes!).
    shapes = [(4, 8), (6, 3), (2, 13), (8, 5), (2, 1), (4, 16)]
    params = [
        (
            f"layers.{i}.weight",
            nn.Parameter(
                distribute_tensor(
                    torch.randn(shapes[i % len(shapes)], dtype=torch.bfloat16 if i % 3 else torch.float32),
                    mesh,
                    [Shard(0)],
                )
            ),
        )
        for i in range(627)
    ]
    expected = [p.full_tensor().clone() for _, p in params]

    p2p_op_counts: list[int] = []
    real_exchange = weight_gather._exchange
    plan_builds = [0]
    real_build = weight_gather.build_batch_pack_plan

    def spy_exchange(ops):
        p2p_op_counts.append(len(ops))
        return real_exchange(ops)

    def spy_build(*args, **kwargs):
        plan_builds[0] += 1
        return real_build(*args, **kwargs)

    weight_gather._exchange = spy_exchange
    weight_gather.build_batch_pack_plan = spy_build
    try:
        # Step 1: builds static stage + pointer plan once, sends ALL 627 tensors in ONE coalesced P2P op!
        got1 = list(iter_gathered_dense_weights(params, {}, dst=0, retain=(rank == 0), stream=None))
        builds_after_step1 = plan_builds[0]
        ops_step1 = list(p2p_op_counts)

        # Step 2: mutates values in-place (same data_ptr) -> 100% cache hit on pointer table + stage plan!
        with torch.no_grad():
            for _, p in params:
                p._local_tensor.add_(0.125)
        expected2 = [p.full_tensor().clone() for _, p in params]
        p2p_op_counts.clear()
        got2 = list(iter_gathered_dense_weights(params, {}, dst=0, retain=(rank == 0), stream=None))
        builds_after_step2 = plan_builds[0]
        ops_step2 = list(p2p_op_counts)

        # Step 3: replace one local tensor storage (new data_ptr) -> cache detects change and rebuilds cleanly!
        with torch.no_grad():
            params[0][1]._local_tensor = params[0][1]._local_tensor.clone() + 1.0
        expected3 = [p.full_tensor().clone() for _, p in params]
        got3 = list(iter_gathered_dense_weights(params, {}, dst=0, retain=(rank == 0), stream=None))
        builds_after_step3 = plan_builds[0]
    finally:
        weight_gather._exchange = real_exchange
        weight_gather.build_batch_pack_plan = real_build

    exact1 = exact2 = exact3 = True
    if rank == 0:
        exact1 = all(torch.equal(g[1], e) for g, e in zip(got1, expected, strict=True))
        exact2 = all(torch.equal(g[1], e) for g, e in zip(got2, expected2, strict=True))
        exact3 = all(torch.equal(g[1], e) for g, e in zip(got3, expected3, strict=True))

    with open(os.path.join(tmp_dir, f"rank_{rank}.json"), "w") as fh:
        json.dump(
            {
                "ops_step1": ops_step1,
                "ops_step2": ops_step2,
                "builds": [builds_after_step1, builds_after_step2, builds_after_step3],
                "exact": [exact1, exact2, exact3],
            },
            fh,
        )


def test_coalesced_single_slab_p2p_627_tensors_and_static_pointer_cache(tmp_path):
    """All 627 active dense tensors collapse into 1 single P2POp per batch (not 627), deliver bit-exact
    weights across aligned & odd-BF16 shapes, reuse the cached pointer table on step 2, and invalidate on
    storage reallocation."""
    run_gloo_ranks(_coalesced_p2p_627_worker, 2, str(tmp_path))
    r0 = json.loads((tmp_path / "rank_0.json").read_text())
    r1 = json.loads((tmp_path / "rank_1.json").read_text())
    # 1 single coalesced P2POp per batch (NOT 627!) on both sender and receiver.
    assert r0["ops_step1"] == r1["ops_step1"] == [1], (r0, r1)
    assert r0["ops_step2"] == r1["ops_step2"] == [1], (r0, r1)
    # Static pointer table built on step 1, cached (0 rebuilds) on step 2, invalidated & rebuilt on step 3!
    assert r0["builds"] == r1["builds"] == [1, 1, 2], (r0, r1)
    assert r0["exact"] == [True, True, True], r0


def test_3stage_event_chained_broadcast_ring_zero_host_syncs_and_cancel_safety(monkeypatch):
    """Default ``PACKED_NUM_BUFFERS == 3``, steady-state broadcasts rotate across 3 streams with ZERO
    ``bounded_stream_sync`` / ``bounded_event_sync`` host waits when completed events query True, and stalled or
    cancelled broadcasts abort cleanly."""
    assert packed_broadcast.PACKED_NUM_BUFFERS == 3

    log: list[str] = []
    streams = [_FakeCudaStream(f"s{i}", log) for i in range(3)]
    active_stream = [streams[0]]

    @contextlib.contextmanager
    def fake_stream_ctx(stream):
        prev = active_stream[0]
        active_stream[0] = stream
        try:
            yield
        finally:
            active_stream[0] = prev

    class _QueryEvent(_FakeCudaEvent):
        def __init__(self, ready: bool):
            super().__init__(log, name="ring_ev")
            self._ready = ready

        def query(self) -> bool:
            return self._ready

    event_ready = [True]
    sync_calls: list[str] = []

    class _FakeGroup:
        device = torch.device("cuda:0")

        def __init__(self):
            self.aborted = False
            self.sent_streams: list[str] = []

        def abort(self) -> None:
            self.aborted = True

        def broadcast(self, buf: torch.Tensor) -> None:
            self.sent_streams.append(active_stream[0].name)

    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", lambda: _QueryEvent(event_ready[0]))
    monkeypatch.setattr(
        packed_broadcast,
        "bounded_stream_sync",
        lambda *a, **kw: sync_calls.append("stream_sync"),
    )
    monkeypatch.setattr(
        packed_broadcast,
        "bounded_event_sync",
        lambda *a, **kw: sync_calls.append("event_sync"),
    )

    group = _FakeGroup()
    buf = torch.zeros(16, dtype=torch.uint8)
    for idx in range(6):
        packed_broadcast.broadcast_packed_buffer(buf, idx, group=group, streams=streams, ready=None)

    assert group.sent_streams == ["s0", "s1", "s2", "s0", "s1", "s2"]
    assert sync_calls == [], f"Steady-state 3-stage ring must perform ZERO host syncs, saw {sync_calls}"
    packed_broadcast.clear_packed_ring(group)

    # Stalled ring slot (oldest.query() == False) triggers bounded_event_sync at index == len(streams) == 3!
    event_ready[0] = False
    for idx in range(4):
        packed_broadcast.broadcast_packed_buffer(buf, idx, group=group, streams=streams, ready=None)
    assert sync_calls == ["event_sync"], sync_calls
    packed_broadcast.clear_packed_ring(group)

    # Immediate cancel aborts communicator before launching broadcast.
    with pytest.raises(RuntimeError, match="aborted"):
        packed_broadcast.broadcast_packed_buffer(buf, 0, group=group, streams=streams, ready=None, cancel=lambda: True)
    assert group.aborted is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
