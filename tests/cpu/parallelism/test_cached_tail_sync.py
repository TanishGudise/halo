#!/usr/bin/env python
"""The step tail's cached work (``HALO_CACHED_TAIL_SYNC``): the parameter walk read off cached slots is the model's
``named_parameters()`` whatever FSDP2 swaps into them, the sweep's classification is the walk's own, and host flags agreed
over a gloo mirror of a device group are the device all-reduce's MAX, on real gloo ranks."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed import host_sync
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism import grad_sync, param_slots
from halo.trainers.parallelism.param_slots import live_named_parameters
from tests.common.gloo import run_gloo_ranks


def _model() -> nn.Module:
    """Nested, a tied weight, a ``None`` parameter slot and a module reached twice."""
    model = nn.Module()
    model.embed = nn.Embedding(5, 4)
    model.block = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    model.head = nn.Linear(4, 5, bias=False)
    model.head.weight = model.embed.weight
    model.again = model.block[0]
    model.block[1].register_parameter("bias", None)
    return model


def _trainer(model: nn.Module) -> SimpleNamespace:
    return SimpleNamespace(model=model, _top_level_model=lambda: model)


def _names_and_ids(named):
    return [(name, id(param)) for name, param in named]


def test_the_slots_read_the_walk_and_follow_a_swapped_parameter():
    model = _model()
    trainer = _trainer(model)
    assert _names_and_ids(live_named_parameters(trainer)) == _names_and_ids(model.named_parameters())
    # FSDP2 swaps the registered object between its sharded and unsharded parameter.
    model.block[0]._parameters["weight"] = nn.Parameter(torch.zeros(4, 4))
    model.block[1]._parameters["bias"] = nn.Parameter(torch.zeros(4))
    assert _names_and_ids(live_named_parameters(trainer)) == _names_and_ids(model.named_parameters())


def test_a_new_model_object_rebuilds_the_slots():
    trainer = _trainer(_model())
    live_named_parameters(trainer)
    trainer.model = other = nn.Linear(2, 2)
    trainer._top_level_model = lambda: other
    assert _names_and_ids(live_named_parameters(trainer)) == _names_and_ids(other.named_parameters())


def test_disabled_it_walks_the_model(monkeypatch):
    monkeypatch.setattr(param_slots, "CACHED_TAIL_SYNC", False)
    model = _model()
    calls = []
    trainer = SimpleNamespace(model=model, _top_level_model=lambda: calls.append(1) or model)
    live_named_parameters(trainer)
    live_named_parameters(trainer)
    assert len(calls) == 2 and not hasattr(trainer, "_tail_param_slots")


def _classifier(model: nn.Module, expert: nn.Parameter) -> SimpleNamespace:
    expert_ids = {id(expert)}
    return SimpleNamespace(
        model=model,
        _top_level_model=lambda: model,
        _get_sharded_expert_param_ids=lambda: expert_ids,
        _get_ep_param_ids=lambda: expert_ids,
    )


def _classify(host, ep_cfg):
    return [[id(p) for p in params] for params in DistributedTrainerMixin._classify_deferred_params(host, ep_cfg)]


def _uncached(model, expert, ep_cfg, monkeypatch):
    """The walk itself, on a fresh host with the cache off."""
    with monkeypatch.context() as patched:
        patched.setattr(grad_sync, "CACHED_TAIL_SYNC", False)
        patched.setattr(param_slots, "CACHED_TAIL_SYNC", False)
        return _classify(_classifier(model, expert), ep_cfg)


def test_the_cached_classification_is_the_walks_own(monkeypatch):
    model = _model()
    expert = model.block[0].weight
    host = _classifier(model, expert)
    ep_cfg = SimpleNamespace(is_deferred_dp=False, ep_group_size=1)
    first = _classify(host, ep_cfg)
    assert first == _uncached(model, expert, ep_cfg, monkeypatch)
    cached = host._classified_deferred_params
    assert _classify(host, ep_cfg) == first and host._classified_deferred_params is cached
    # A frozen parameter, then a swapped one, change the verdict and must not be served the old one.
    model.embed.weight.requires_grad_(False)
    assert _classify(host, ep_cfg) == _uncached(model, expert, ep_cfg, monkeypatch) != first
    model.block[1]._parameters["weight"] = nn.Parameter(torch.ones(4))
    assert _classify(host, ep_cfg) == _uncached(model, expert, ep_cfg, monkeypatch)
    # The caller may edit what it gets without editing the cache.
    expert_params, _, _ = DistributedTrainerMixin._classify_deferred_params(host, ep_cfg)
    expert_params.clear()
    assert _classify(host, ep_cfg)[0] == [id(expert)]


# Two shard groups and two replicate groups of a (2, 2) HSDP mesh over four ranks.
_SHARDS = ([0, 1], [2, 3])
_REPLICAS = ([0, 2], [1, 3])


def _flags(rank: int) -> list[bool]:
    return [rank == 0, rank in (1, 2), False, True, rank == 3]


def _host_sync_worker(rank: int, out_dir: str) -> None:
    shards = [dist.new_group(ranks) for ranks in _SHARDS]
    replicas = [dist.new_group(ranks) for ranks in _REPLICAS]
    shard, replica = shards[rank // 2], replicas[rank % 2]
    # The device all-reduce of the same flags, on CPU tensors over the same groups.
    present = torch.tensor(_flags(rank), dtype=torch.uint8)
    for group in (shard, replica):
        dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group)
    expected = [bool(flag) for flag in present.tolist()]
    # Taken for NCCL groups, so each gets its own gloo mirror, made by its ranks alone.
    with patch.object(host_sync.dist, "get_backend", lambda group: "nccl"):
        got = host_sync.host_flags_max(_flags(rank), [shard, replica])
        again = host_sync.host_flags_max(_flags(rank), [shard, replica])
    mirrors = {group: host_sync._MIRRORS[group] for group in (shard, replica)}
    result = {
        "matches": got == expected == again,
        "or_of_all": got == [any(_flags(r)[i] for r in range(4)) for i in range(5)],
        "mirrored": all(mirror is not group for group, mirror in mirrors.items()),
        "reused": len(host_sync._MIRRORS) == 2,
    }
    Path(out_dir, f"{rank}.json").write_text(json.dumps(result))


def test_host_flags_over_gloo_mirrors_match_the_device_max(tmp_path):
    run_gloo_ranks(_host_sync_worker, 4, str(tmp_path))
    for rank in range(4):
        result = json.loads(Path(tmp_path, f"{rank}.json").read_text())
        assert all(result.values()), (rank, result)


def test_a_gloo_group_is_its_own_host_group():
    group = object()
    with patch.object(host_sync.dist, "get_backend", lambda g: dist.Backend.GLOO):
        assert host_sync.host_group(group) is group


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
