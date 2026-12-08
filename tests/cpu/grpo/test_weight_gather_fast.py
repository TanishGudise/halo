#!/usr/bin/env python
"""Bit-identical equivalence and OOM-recovery checks for fast EP broadcast gather, local pre-transform,
batched Shard(0) FSDP2 dense gather, and upfront streaming manifest planning."""

from __future__ import annotations

import datetime
import os
import types

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh

import halo.trainers.grpo.rollout.weight_gather as weight_gather
import halo.weight_sync.clients.vllm as vllm_module
from halo.models.moe.expert_layout import ExpertLayout, ExpertLayoutKind, to_hub_expert_tensors
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime.collectives import gather_cat_to_rank
from halo.runtime.consensus import DeferredRankFailure
from halo.runtime.dtensor import materialize_dtensor
from halo.trainers.grpo.rollout.weight_gather import (
    _gather_ep_dict_to_rank,
    _pre_transform_local_experts,
    broadcast_cat_to_rank,
    iter_gathered_dense_weights,
    plan_streaming_manifest,
)
from halo.weight_sync.transport.packed_broadcast import materialize_packed_group, packed_group_ends
from tests.common.gloo import new_groups, run_gloo_ranks
from tests.cpu.weight_sync.test_vllm_streaming_sync import _engine_unpack, _streaming_vllm_client

PG_TIMEOUT = datetime.timedelta(seconds=90)


def _broadcast_equiv_worker(rank: int, out_dir: str, world_size: int, dst: int) -> None:
    group = new_groups(rank, [list(range(world_size))], PG_TIMEOUT)
    torch.manual_seed(100 + rank)
    local = torch.randn(3, 5, 4, dtype=torch.bfloat16)

    calls = 0
    real_bcast = weight_gather.nccl_safe_broadcast

    def counting_bcast(tensor, src, group=None):
        nonlocal calls
        calls += 1
        real_bcast(tensor, src=src, group=group)

    weight_gather.nccl_safe_broadcast = counting_bcast
    try:
        fast = broadcast_cat_to_rank(local, group, world_size, dst=dst, receive=True)
    finally:
        weight_gather.nccl_safe_broadcast = real_bcast

    ref = gather_cat_to_rank(local, group, world_size, dst=dst, receive=True)
    if rank == dst:
        assert fast is not None and ref is not None
        assert torch.equal(fast, ref), "broadcast_cat_to_rank differed from gather_cat_to_rank"
    else:
        assert fast is None and ref is None
    with open(os.path.join(out_dir, f"calls_{rank}.txt"), "w") as fh:
        fh.write(str(calls))


@pytest.mark.parametrize(("world_size", "dst"), [(2, 0), (2, 1), (4, 0)], ids=["ws2-dst0", "ws2-dst1", "ws4-dst0"])
def test_broadcast_cat_to_rank_is_bit_identical_and_skips_dst_shard(tmp_path, world_size, dst):
    run_gloo_ranks(_broadcast_equiv_worker, world_size, str(tmp_path), world_size, dst, pg_timeout=PG_TIMEOUT)
    for rank in range(world_size):
        calls = int((tmp_path / f"calls_{rank}.txt").read_text())
        assert calls == world_size - 1, f"rank {rank} ran {calls} broadcasts, expected {world_size - 1}"


@pytest.mark.parametrize("kind", [ExpertLayoutKind.INTERLEAVED_GLU, ExpertLayoutKind.FUSED])
def test_pre_transform_commutes_bit_identically_with_dim0_concat(kind):
    layout = ExpertLayout(kind, key_prefix="experts.")
    torch.manual_seed(7)
    rank_locals = []
    for _ in range(2):
        if kind is ExpertLayoutKind.INTERLEAVED_GLU:
            rank_locals.append(
                {
                    "gate_proj_gmm": torch.randn(4, 6, 8, dtype=torch.bfloat16),
                    "up_proj_gmm": torch.randn(4, 6, 8, dtype=torch.bfloat16),
                    "gate_proj_gmm_bias": torch.randn(4, 8, dtype=torch.bfloat16),
                    "up_proj_gmm_bias": torch.randn(4, 8, dtype=torch.bfloat16),
                    "down_proj": torch.randn(4, 8, 6, dtype=torch.bfloat16),
                    "down_proj_bias": torch.randn(4, 6, dtype=torch.bfloat16),
                }
            )
        else:
            rank_locals.append(
                {
                    "gate_proj": torch.randn(4, 6, 8, dtype=torch.bfloat16),
                    "up_proj": torch.randn(4, 6, 8, dtype=torch.bfloat16),
                    "down_proj": torch.randn(4, 8, 6, dtype=torch.bfloat16),
                }
            )

    # Reference: concat along dim 0 first, then to_hub_expert_tensors.
    full_local = {k: torch.cat([r[k] for r in rank_locals], dim=0) for k in rank_locals[0]}
    expected = to_hub_expert_tensors(layout, full_local, device="cpu")

    # Fast path: pre-transform each rank locally, then concat along dim 0.
    per_rank_hub = []
    for loc in rank_locals:
        hub_loc, already_hub = _pre_transform_local_experts(layout, loc)
        assert already_hub is True
        per_rank_hub.append(hub_loc)
    actual = {k: torch.cat([r[k] for r in per_rank_hub], dim=0) for k in per_rank_hub[0]}

    assert list(actual) == list(expected)
    for key in expected:
        assert torch.equal(actual[key], expected[key]), f"mismatch on {key} for {kind}"


def _count_calls(module, name: str, counts: dict[str, int]):
    real = getattr(module, name)

    def counting(*args, **kwargs):
        counts[name] = counts.get(name, 0) + 1
        return real(*args, **kwargs)

    setattr(module, name, counting)
    return real


def _dense_batch_worker(rank: int, out_dir: str, direct: bool) -> None:
    weight_gather.DIRECT_DENSE_GATHER = direct
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(42)
    params: list[tuple[str, nn.Parameter]] = []
    for i in range(6):
        full = torch.randn(8, 4, dtype=torch.bfloat16 if i % 2 == 0 else torch.float32)
        params.append((f"layers.{i}.weight", nn.Parameter(distribute_tensor(full, mesh, [Shard(0)]))))
    # Odd dim-0 falls back cleanly to materialize_dtensor without failing.
    odd = torch.randn(5, 4, dtype=torch.float32)
    params.append(("layers.odd.weight", nn.Parameter(distribute_tensor(odd, mesh, [Shard(0)]))))

    expected = {name: materialize_dtensor(param.data).clone() for name, param in params}
    counts: dict[str, int] = {}
    real_bcast = _count_calls(weight_gather, "broadcast_cat_to_rank", counts)
    real_exchange = _count_calls(weight_gather, "_exchange", counts)
    real_unpack = _count_calls(weight_gather, "_unpack_coalesced_to_packed", counts)
    real_cat = _count_calls(torch, "cat", counts)
    try:
        got = {
            name: tensor
            for name, tensor, _owned in iter_gathered_dense_weights(params, {}, dst=0, retain=(rank == 0), stream=None)
            if tensor is not None
        }
    finally:
        weight_gather.broadcast_cat_to_rank = real_bcast
        weight_gather._exchange = real_exchange
        weight_gather._unpack_coalesced_to_packed = real_unpack
        torch.cat = real_cat

    if rank == 0:
        assert list(got) == list(expected)
        for name in expected:
            assert torch.equal(got[name], expected[name]), f"batched dense gather mismatch on {name}"
        # Every tensor from the coalesced Shard(0) batch shares contiguous storage for zero-copy vLLM broadcast.
        batched_flats = [got[f"layers.{i}.weight"].view(torch.uint8).view(-1) for i in range(6)]
        packed = materialize_packed_group(batched_flats)
        assert packed.data_ptr() == batched_flats[0].data_ptr(), "batched dense tensors must pack zero-copy"
    else:
        assert got == {}
    keys = ("broadcast_cat_to_rank", "_exchange", "_unpack_coalesced_to_packed", "cat")
    with open(os.path.join(out_dir, f"counts_{rank}.txt"), "w") as fh:
        fh.write(" ".join(str(counts.get(k, 0)) for k in keys))


_PACKED_BUDGET = 96


def _packed_cut_worker(rank: int, out_dir: str, direct: bool) -> None:
    weight_gather.DIRECT_DENSE_GATHER = direct
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(7)
    params: list[tuple[str, nn.Parameter]] = []
    for i, rows in enumerate((4, 8, 2, 6, 10, 4, 2, 8)):
        full = torch.randn(rows, 3, dtype=torch.bfloat16)
        params.append((f"layers.{i}.weight", nn.Parameter(distribute_tensor(full, mesh, [Shard(0)]))))
        if i == 3:
            # A non-batchable tensor mid-manifest: its own storage, then the cuts carry on from the same count.
            odd = torch.randn(5, 2, dtype=torch.bfloat16)
            params.append(("layers.odd.weight", nn.Parameter(distribute_tensor(odd, mesh, [Shard(0)]))))
    expected = [materialize_dtensor(param.data).clone() for _, param in params]
    sizes = [param.numel() * param.element_size() for _, param in params]
    ends = packed_group_ends(sizes, _PACKED_BUDGET, 1 << 20)
    got = [
        tensor
        for _, tensor, _owned in iter_gathered_dense_weights(
            params, {}, dst=0, retain=(rank == 0), stream=None, group_ends=ends
        )
    ]
    if rank != 0:
        assert all(tensor is None for tensor in got)
        return
    cats = 0
    real_cat = torch.cat

    def counting_cat(*args, **kwargs):
        nonlocal cats
        cats += 1
        return real_cat(*args, **kwargs)

    group: list[torch.Tensor] = []
    buffers: list[torch.Tensor] = []
    torch.cat = counting_cat
    try:
        for index, tensor in enumerate(got):
            group.append(tensor.view(torch.uint8).view(-1))
            if index in ends:
                buffers.append(materialize_packed_group(group))
                group = []
    finally:
        torch.cat = real_cat
    joined = real_cat(buffers)
    want = real_cat([tensor.view(torch.uint8).view(-1) for tensor in expected])
    with open(os.path.join(out_dir, "result.txt"), "w") as fh:
        fh.write(f"{len(buffers)} {len(ends)} {cats} {int(torch.equal(joined, want))}")


@pytest.mark.parametrize("direct", [True, False], ids=["direct", "coalesced"])
def test_dense_gathers_cut_at_the_packed_buffers_pack_with_no_copy_bit_for_bit(tmp_path, direct):
    """With the gathers closing where the packed buffers close, each buffer is a span of one gather's storage: the
    packing copies nothing, except around a tensor gathered on its own, and the bytes are the full tensors'."""
    run_gloo_ranks(_packed_cut_worker, 2, str(tmp_path), direct, pg_timeout=PG_TIMEOUT)
    buffers, ends, cats, exact = (int(v) for v in (tmp_path / "result.txt").read_text().split())
    assert buffers == ends and exact == 1
    # Only the buffer holding the odd tensor joins two storages.
    assert cats <= 1, f"{cats} packed buffers needed a copy"


@pytest.mark.parametrize("direct", [True, False], ids=["direct", "coalesced"])
def test_batched_dense_gather_coalesces_collectives_and_matches_full_tensor(tmp_path, direct):
    """Six even Shard(0) tensors ride one collective. The direct gather receives each shard into its packed slot, so
    no rank concatenates its shards and rank 0 reorders nothing; the coalesced one packs, broadcasts, then reorders."""
    run_gloo_ranks(_dense_batch_worker, 2, str(tmp_path), direct, pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        bcasts, exchanges, unpacks, cats = (int(v) for v in (tmp_path / f"counts_{rank}.txt").read_text().split())
        if direct:
            assert (bcasts, exchanges, unpacks, cats) == (0, 1, 0, 0), (rank, bcasts, exchanges, unpacks, cats)
        else:
            assert (bcasts, exchanges) == (1, 0), f"expected 6 even Shard(0) tensors in 1 collective, got {bcasts}"
            assert cats >= 1 and unpacks == (1 if rank == 0 else 0)


def _direct_oom_worker(rank: int, out_dir: str) -> None:
    """Rank 0 fails to allocate the packed buffer: it still posts every receive, so rank 1's sends match and both
    ranks reach the barrier, with the failure deferred to the next collective verdict."""
    weight_gather.DIRECT_DENSE_GATHER = True
    mesh = init_device_mesh("cpu", (2,))
    params = [
        (f"layers.{i}.weight", nn.Parameter(distribute_tensor(torch.randn(8, 4), mesh, [Shard(0)]))) for i in range(3)
    ]
    real = weight_gather._gather_shard0_into_packed

    def oom_once(batch, group, dp_size, *, dst, receive):
        if rank == 0 and receive:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory: injected on the packed send buffer")
        return real(batch, group, dp_size, dst=dst, receive=receive)

    weight_gather._gather_shard0_into_packed = oom_once
    guard = DeferredRankFailure("dense gather")
    try:
        got = [
            tensor
            for _, tensor, _owned in iter_gathered_dense_weights(
                params, {}, dst=0, retain=(rank == 0), stream=None, guard=guard
            )
        ]
    finally:
        weight_gather._gather_shard0_into_packed = real
    dist.barrier()
    with open(os.path.join(out_dir, f"oom_{rank}.txt"), "w") as fh:
        fh.write(f"{sum(t is None for t in got)} {int(guard.reason is not None)}")


def test_a_direct_gather_that_cannot_allocate_on_rank_0_keeps_its_peer_in_step(tmp_path):
    run_gloo_ranks(_direct_oom_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    assert (tmp_path / "oom_0.txt").read_text() == "3 1"
    assert (tmp_path / "oom_1.txt").read_text() == "3 0"


@pytest.mark.parametrize(
    ("sizes_gib", "ahead", "most_ahead"),
    [
        ([1.2] * 8, 2, 2),  # 1 GiB buffers: two ahead, as before
        ([4.0] * 6, 2, 2),  # two 4 GiB buffers fit the cap
        ([5.8] * 5, 2, 1),  # 6 GiB: one ahead
        ([7.4] * 4, 2, 1),  # 8 GiB: one ahead, never zero
        ([1.2] * 4, 0, 0),  # no side stream: in turn
    ],
)
def test_the_dense_gather_look_ahead_is_capped_by_bytes_and_keeps_one_batch_ahead(sizes_gib, ahead, most_ahead):
    sizes = [int(gib * (1 << 30)) for gib in sizes_gib]
    events: list[tuple[str, int]] = []
    issued_ahead: list[int] = []

    def start(index):
        events.append(("start", index))
        return index

    def finish(index):
        started = max(i for kind, i in events if kind == "start")
        issued_ahead.append(started - index)
        events.append(("finish", index))
        yield index

    cap = weight_gather.DENSE_GATHER_AHEAD_BYTES
    done = list(
        weight_gather._pipeline_batches(list(range(len(sizes))), sizes, start, finish, ahead=ahead, ahead_bytes=cap)
    )
    assert done == list(range(len(sizes)))
    assert [i for kind, i in events if kind == "start"] == list(range(len(sizes))), "collectives stay in batch order"
    assert max(issued_ahead) == most_ahead
    assert cap == 8704 << 20


def _oom_recovery_worker(rank: int, out_dir: str) -> None:
    group = new_groups(rank, [[0, 1]], PG_TIMEOUT)
    layer = types.SimpleNamespace(ep_config=types.SimpleNamespace(dispatch_ep_group=group, ep_size=2))
    tensors = {
        "a": torch.full((2, 4), float(rank + 1)),
        "b": torch.full((2, 4), float(rank + 2)),
        "c": torch.full((2, 4), float(rank + 3)),
    }
    real_bcast = weight_gather.broadcast_cat_to_rank
    seen = {"count": 0}

    def oom_on_coalesced(tensor, grp, world_size, *, dst, receive=True):
        if rank == 0 and receive:
            seen["count"] += 1
            if seen["count"] == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory: injected on coalesced EP layer gather")
        return real_bcast(tensor, grp, world_size, dst=dst, receive=receive)

    weight_gather.broadcast_cat_to_rank = oom_on_coalesced
    try:
        try:
            _gather_ep_dict_to_rank(layer, tensors, retain=(rank == 0), dst=0)
            outcome = "NO RAISE"
        except torch.cuda.OutOfMemoryError:
            outcome = "OOM"
    finally:
        weight_gather.broadcast_cat_to_rank = real_bcast
    dist.barrier(group=group)
    with open(os.path.join(out_dir, f"outcome_{rank}.txt"), "w") as fh:
        fh.write(outcome)


def _ep_coalesced_worker(rank: int, out_dir: str) -> None:
    group = new_groups(rank, [[0, 1]], PG_TIMEOUT)
    layer = types.SimpleNamespace(ep_config=types.SimpleNamespace(dispatch_ep_group=group, ep_size=2))
    torch.manual_seed(200 + rank)
    tensors = {
        "gate_up_proj": torch.randn(4, 6, 8, dtype=torch.bfloat16),
        "down_proj": torch.randn(4, 8, 6, dtype=torch.bfloat16),
        "gate_up_proj_bias": torch.randn(4, 8, dtype=torch.float32),
    }
    bcast_calls = 0
    real_bcast = weight_gather.broadcast_cat_to_rank

    def counting_bcast(*args, **kwargs):
        nonlocal bcast_calls
        bcast_calls += 1
        return real_bcast(*args, **kwargs)

    weight_gather.broadcast_cat_to_rank = counting_bcast
    try:
        got = _gather_ep_dict_to_rank(layer, tensors, retain=(rank == 0), dst=0)
    finally:
        weight_gather.broadcast_cat_to_rank = real_bcast
    refs = {k: gather_cat_to_rank(v, group, 2, dst=0, receive=(rank == 0)) for k, v in tensors.items()}
    if rank == 0:
        assert list(got) == list(tensors)
        for key in tensors:
            assert torch.equal(got[key], refs[key]), f"coalesced EP gather mismatch on {key}"
        flats = [got[key].view(torch.uint8).view(-1) for key in tensors]
        packed = materialize_packed_group(flats)
        assert packed.data_ptr() == flats[0].data_ptr(), "coalesced EP layer tensors must pack zero-copy"
    else:
        assert got == {}
    with open(os.path.join(out_dir, f"bcasts_{rank}.txt"), "w") as fh:
        fh.write(str(bcast_calls))


def test_ep_dict_gather_coalesces_into_one_collective_and_contiguous_packed_storage(tmp_path):
    run_gloo_ranks(_ep_coalesced_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        bcasts = int((tmp_path / f"bcasts_{rank}.txt").read_text())
        assert bcasts == 1, f"expected 3 EP tensors to coalesce into 1 collective, got {bcasts}"


def test_fast_ep_gather_oom_recovery_keeps_peers_in_step(tmp_path):
    run_gloo_ranks(_oom_recovery_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    assert (tmp_path / "outcome_0.txt").read_text() == "OOM"
    assert (tmp_path / "outcome_1.txt").read_text() == "NO RAISE"


class _PlanStubLayer(nn.Module):
    FAMILY = MoEFamilySpec(
        model_types=("plan_stub",),
        expert_layout=ExpertLayout(ExpertLayoutKind.INTERLEAVED_GLU, key_prefix="experts."),
    )

    def __init__(self):
        super().__init__()
        self.ep_config = types.SimpleNamespace(ep_size=2)
        self.expert_tp_size = 1
        self._expert_lora_attrs = frozenset()
        self.gate_proj_gmm = nn.Parameter(torch.zeros(4, 6, 8, dtype=torch.bfloat16))
        self.up_proj_gmm = nn.Parameter(torch.zeros(4, 6, 8, dtype=torch.bfloat16))
        self.down_proj = nn.Parameter(torch.zeros(4, 8, 6, dtype=torch.bfloat16))

    def forward(self, hidden_states, **kwargs):  # pragma: no cover - never called
        return hidden_states

    def _base_expert_named_params(self):
        return [
            ("gate_proj_gmm", self.gate_proj_gmm),
            ("up_proj_gmm", self.up_proj_gmm),
            ("down_proj", self.down_proj),
        ]


def test_plan_streaming_manifest_returns_none_on_cpu_and_predicts_interleaved_shapes():
    layer = _PlanStubLayer()
    # Non-CUDA sync device cleanly declines streaming.
    assert plan_streaming_manifest({"mlp": layer}, [], None, peft_prefix=None, sync_device=torch.device("cpu")) is None
    # Directly verify shape prediction helper against INTERLEAVED_GLU layout (EP=2 doubles experts 4 -> 8).
    predicted = weight_gather._predict_ep_layer_manifest(
        "mlp", layer, peft_prefix=None, sync_device=torch.device("cpu")
    )
    assert predicted == [
        ("mlp.experts.gate_up_proj", torch.bfloat16, (8, 6, 16)),
        ("mlp.experts.down_proj", torch.bfloat16, (8, 8, 6)),
    ]


# Muse Glimmer 30B's text weights with every dimension over 128 (bytes over 16384), in its emission order; each
# packed budget below is a Glimmer buffer size over the same 16384.
_GLIMMER_LAYER_SHAPES = (
    ("self_attn.q_proj", (32, 52)),
    ("self_attn.k_proj", (2, 52)),
    ("self_attn.v_proj", (2, 52)),
    ("self_attn.o_proj", (52, 32)),
    ("self_attn.gate_proj", (32, 52)),
    ("mlp.gate_proj", (156, 52)),
    ("mlp.up_proj", (156, 52)),
    ("mlp.down_proj", (52, 156)),
    ("input_layernorm", (52,)),
    ("post_attention_layernorm", (52,)),
    ("pre_feedforward_layernorm", (52,)),
    ("post_feedforward_layernorm", (52,)),
)
_GLIMMER_SCALE = 1 << 14


def _glimmer_scaled_manifest() -> list[tuple[str, tuple[int, ...]]]:
    shapes = [("model.language_model.embed_tokens.weight", (1578, 52))]
    for layer in range(4):
        shapes += [
            (f"model.language_model.layers.{layer}.{name}.weight", shape) for name, shape in _GLIMMER_LAYER_SHAPES
        ]
    return [*shapes, ("model.language_model.norm.weight", (52,)), ("lm_head.weight", (1578, 52))]


def _end_to_end_worker(rank: int, out_dir: str, budget: int, buffers: int) -> None:
    """The direct gather, cut where the packed buffers close, feeding the vLLM client and vLLM 0.32.0's consumer."""
    weight_gather.DIRECT_DENSE_GATHER = True
    mesh = init_device_mesh("cpu", (2,))
    generator = torch.Generator().manual_seed(budget + buffers)
    params = [
        (
            name,
            nn.Parameter(
                distribute_tensor(torch.randn(shape, generator=generator).to(torch.bfloat16), mesh, [Shard(0)])
            ),
        )
        for name, shape in _glimmer_scaled_manifest()
    ]
    expected = [materialize_dtensor(param.data).clone() for _, param in params]
    sizes = [param.numel() * param.element_size() for _, param in params]
    ends = packed_group_ends(sizes, budget, 64 * budget)
    gathered = iter_gathered_dense_weights(params, {}, dst=0, retain=(rank == 0), stream=None, group_ends=ends)
    if rank != 0:
        assert all(tensor is None for _, tensor, _ in gathered)
        return
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(vllm_module, "PACKED_NUM_BUFFERS", buffers)
        client, comm, _ = _streaming_vllm_client(monkeypatch, packed_budget=budget)
        monkeypatch.setattr(vllm_module, "_STREAM_MAX_DECLARED_BYTES", 64 * budget)
        manifest = [(name, torch.bfloat16, tuple(param.shape)) for name, param in params]
        counts: dict[str, int] = {}
        real_cat = _count_calls(torch, "cat", counts)
        try:
            client.begin_streaming_update(manifest)
            for name, tensor, owned in gathered:
                client.stream_named_param(name, tensor, owned=owned)
            client.finish_weight_update()
        finally:
            torch.cat = real_cat
        received = _engine_unpack([buffer for _, buffer in comm.broadcasts], manifest, budget)
    exact = all(
        got_name == name and torch.equal(got.view(torch.uint8), want.view(torch.uint8))
        for (name, _), want, (got_name, got) in zip(params, expected, received, strict=True)
    )
    with open(os.path.join(out_dir, "result.txt"), "w") as fh:
        fh.write(f"{len(comm.broadcasts)} {len(ends)} {counts.get('cat', 0)} {int(exact)}")


@pytest.mark.parametrize("glimmer_gib", [1, 4, 6])
@pytest.mark.parametrize("buffers", [2, 3, 4])
def test_the_direct_gather_streams_glimmer_shaped_weights_bit_for_bit_with_no_copy(tmp_path, glimmer_gib, buffers):
    """End to end at Glimmer's buffer geometry (scaled): every tensor vLLM 0.32.0's consumer unpacks is the full
    trained tensor bit for bit, each packed buffer is one gather's storage (no ``torch.cat`` anywhere on rank 0), and
    the trainer sends exactly the buffers the engine reads."""
    budget = (glimmer_gib << 30) // _GLIMMER_SCALE
    run_gloo_ranks(_end_to_end_worker, 2, str(tmp_path), budget, buffers, pg_timeout=PG_TIMEOUT)
    sent, ends, cats, exact = (int(v) for v in (tmp_path / "result.txt").read_text().split())
    assert (sent, cats, exact) == (ends, 0, 1), (sent, ends, cats, exact)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
