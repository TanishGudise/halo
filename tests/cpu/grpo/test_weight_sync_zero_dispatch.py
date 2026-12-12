"""The per-sync weight walk reads FSDP2 DTensor parameters without a DTensor dispatch: the dirty-skip fingerprint and
the dense gather's batching, packing and fallback checks read ``_local_tensor`` and the DTensor's own metadata, where
``param.data`` or ``param.detach()`` would run DTensor's ``__torch_dispatch__`` once per parameter per sync. A
DTensor's ``detach()`` also hands back a local shard with a fresh version counter, so the fingerprint read through it
never saw a write made on the shard itself; read straight, it sees every write the old read saw and that one too, and
an FSDP2 training step still leaves a frozen parameter's fingerprint unchanged, so dirty-skip keeps skipping it."""

from __future__ import annotations

import datetime

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor, init_device_mesh
from torch.utils._python_dispatch import TorchDispatchMode

import halo.trainers.grpo.rollout.weight_gather as weight_gather
from halo.runtime.dtensor import to_local
from halo.trainers.grpo.rollout.weight_dirty_tracker import _tensor_fingerprint, capture_model_snapshot
from halo.trainers.grpo.rollout.weight_gather import _is_batchable_shard0_dtensor, iter_gathered_dense_weights
from tests.common.gloo import run_gloo_ranks

PG_TIMEOUT = datetime.timedelta(seconds=90)


class _DTensorDispatches(TorchDispatchMode):
    """Counts the ops dispatched with a DTensor among their tensor types; plain-tensor ops are not counted."""

    def __init__(self) -> None:
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if any(issubclass(kind, DTensor) for kind in types):
            self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


def _detached_fingerprint(param: torch.Tensor):
    """The fingerprint as read before: through ``param.detach()``."""
    local = to_local(param.detach())
    return (param._version, local._version, local.data_ptr(), tuple(param.shape), param.dtype)


def _zero_dispatch_worker(rank: int, direct: bool) -> None:
    weight_gather.DIRECT_DENSE_GATHER = direct
    mesh = init_device_mesh("cpu", (2,))
    torch.manual_seed(7)
    params = [
        (f"layers.{i}.weight", nn.Parameter(distribute_tensor(torch.randn(8, 4), mesh, [Shard(0)]))) for i in range(4)
    ]
    params.append(("norm.weight", nn.Parameter(torch.randn(4))))

    with _DTensorDispatches() as seen:
        snapshot, _ = capture_model_snapshot({}, params, {}, None)
        batchable = [_is_batchable_shard0_dtensor(param, {}, 0) for _, param in params]
        gathered = list(iter_gathered_dense_weights(params, {}, dst=0, retain=(rank == 0), stream=None))
    assert seen.ops == [], f"rank {rank}: the per-sync walk dispatched {seen.ops}"
    assert batchable == [True, True, True, True, False]
    # ``full_tensor`` is a collective, so every rank reads the expected weights.
    wants = [param.full_tensor() if isinstance(param, DTensor) else param.detach() for _, param in params]
    if rank == 0:
        for (name, _), (got_name, tensor, _owned), want in zip(params, gathered, wants, strict=True):
            assert got_name == name and torch.equal(tensor, want), name

    def fingerprints():
        return [_tensor_fingerprint(param) for _, param in params]

    assert snapshot.dense == dict(zip((name for name, _ in params), fingerprints(), strict=True))
    optimizer = torch.optim.AdamW([param for _, param in params], lr=0.1)

    def optimizer_step():
        loss = sum(param.full_tensor().sum() if isinstance(param, DTensor) else param.sum() for _, param in params)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    def in_place_on_the_dtensor():
        with torch.no_grad():
            for _, param in params:
                param.mul_(1.5)

    def in_place_on_the_local_shard():
        with torch.no_grad():
            for _, param in params:
                to_local(param).add_(1.0)

    for write, detached_sees_it in (
        (optimizer_step, True),
        (in_place_on_the_dtensor, True),
        (in_place_on_the_local_shard, False),
    ):
        before, before_detached = fingerprints(), [_detached_fingerprint(param) for _, param in params]
        write()
        after, after_detached = fingerprints(), [_detached_fingerprint(param) for _, param in params]
        assert all(old != new for old, new in zip(before, after, strict=True)), f"{write.__name__} went unseen"
        dtensors = [isinstance(param, DTensor) for _, param in params]
        detached_saw = [
            old != new for old, new, dt in zip(before_detached, after_detached, dtensors, strict=True) if dt
        ]
        assert all(saw == detached_sees_it for saw in detached_saw), write.__name__
        # Only the local version differs from the detached read; the outer version, storage, shape and dtype agree.
        for new, detached in zip(after, after_detached, strict=True):
            assert (new[0], *new[2:]) == (detached[0], *detached[2:]), write.__name__


def _fsdp2_frozen_worker(rank: int) -> None:
    torch.manual_seed(11)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
    for param in model[2].parameters():
        param.requires_grad_(False)
    for layer in (model[0], model[2], model[4]):
        fully_shard(layer)
    fully_shard(model)
    named = list(model.named_parameters())
    assert all(isinstance(param, DTensor) for _, param in named)
    optimizer = torch.optim.AdamW([param for _, param in named if param.requires_grad], lr=0.1)
    previous = {name: _tensor_fingerprint(param) for name, param in named}
    for step in range(3):
        model(torch.randn(4, 8, generator=torch.Generator().manual_seed(step * 2 + rank))).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        current = {name: _tensor_fingerprint(param) for name, param in named}
        for name, param in named:
            changed = current[name] != previous[name]
            assert changed == param.requires_grad, (rank, step, name, previous[name], current[name])
        previous = current


def test_the_per_sync_weight_walk_dispatches_nothing_and_the_fingerprint_still_sees_every_write():
    for direct in (True, False):
        run_gloo_ranks(_zero_dispatch_worker, 2, direct, pg_timeout=PG_TIMEOUT)


def test_an_fsdp2_training_step_changes_only_the_trained_parameters_fingerprints():
    run_gloo_ranks(_fsdp2_frozen_worker, 2, pg_timeout=PG_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
