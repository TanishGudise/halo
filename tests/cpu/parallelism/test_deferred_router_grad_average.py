"""The EP router/replicated grad average issued in backward and waited on at its end: on two gloo ranks the grads match
the synchronous per-hook average to the bit, a reentrant recompute that fires a hook twice included."""

from __future__ import annotations

import json
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer import grad_sync
from tests.common.gloo import run_gloo_ranks

WORLD = 2


def _segment(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.tanh(h @ w)


def _params() -> dict[str, nn.Parameter]:
    generator = torch.Generator().manual_seed(0)
    return {
        "once": nn.Parameter(torch.randn(16, 8, generator=generator)),
        # Two reentrant segments: two nested backwards, so its hook fires twice in one backward.
        "twice_reentrant": nn.Parameter(torch.randn(8, 8, generator=generator)),
        "non_reentrant": nn.Parameter(torch.randn(8, 8, generator=generator)),
        # fp32_grad_reduce on a non-fp32 grad needs an upcast buffer, so it stays synchronous.
        "upcast": nn.Parameter(torch.randn(8, 4, generator=generator, dtype=torch.float64)),
    }


def _loss(params: dict[str, nn.Parameter], x: torch.Tensor) -> torch.Tensor:
    h = x @ params["once"]
    h = checkpoint(_segment, h, params["twice_reentrant"], use_reentrant=True)
    h = checkpoint(_segment, h, params["twice_reentrant"], use_reentrant=True)
    h = checkpoint(_segment, h, params["non_reentrant"], use_reentrant=False)
    return ((h.double() @ params["upcast"]) ** 2).sum()


def _run(deferred: bool, rank: int, fp32: bool) -> dict:
    params = _params()
    calls = {"sync": 0, "async": 0}
    real_all_reduce = dist.all_reduce

    def counting_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        calls["async" if async_op else "sync"] += 1
        return real_all_reduce(tensor, op=op, group=group, async_op=async_op)

    ep_config = type("EP", (), {"stage_world_size": WORLD, "dp_scope_group": None, "fp32_grad_reduce": fp32})()
    handles = []
    if deferred:
        average = grad_sync.build_dp_average_grad_hook(ep_config)
        for p in params.values():
            handles.append(p.register_hook(average.before_accumulate(p)))
            handles.append(p.register_post_accumulate_grad_hook(average))
    else:
        divisor, group = WORLD, None

        def legacy(param):
            if param.grad is not None and grad_sync.should_sync_gradients():
                grad_sync.reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)

        for p in params.values():
            handles.append(p.register_post_accumulate_grad_hook(legacy))

    out: dict = {"grads": [], "pending_after_backward": []}
    generator = torch.Generator().manual_seed(100 + rank)
    with patch.object(dist, "all_reduce", counting_all_reduce):
        for _ in range(2):
            for p in params.values():
                p.grad = None
            # Two micro-steps: the first accumulates without syncing, the second syncs.
            for sync in (False, True):
                x = torch.randn(4, 16, generator=generator)
                with patch.object(grad_sync, "should_sync_gradients", return_value=sync):
                    _loss(params, x).backward()
                if deferred:
                    out["pending_after_backward"].append(len(average.pending))
            out["grads"].append(
                {
                    name: p.grad.view(-1).view(torch.int64 if p.dtype == torch.float64 else torch.int32).tolist()
                    for name, p in params.items()
                }
            )
    out["calls"] = calls
    for h in handles:
        h.remove()
    return out


def _worker(rank: int, out: str) -> None:
    results = {}
    for fp32 in (False, True):
        results[f"fp32={fp32}"] = {"legacy": _run(False, rank, fp32), "deferred": _run(True, rank, fp32)}
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


def test_deferred_average_matches_the_synchronous_one_to_the_bit(tmp_path):
    out = str(tmp_path / "runs")
    run_gloo_ranks(_worker, WORLD, out)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    for rank, results in enumerate(per_rank):
        for case, run in results.items():
            assert run["deferred"]["grads"] == run["legacy"]["grads"], (rank, case)
            assert all(n == 0 for n in run["deferred"]["pending_after_backward"]), (rank, case)
            # Every averaged grad but the upcast one went out async; the legacy hooks never do.
            assert run["legacy"]["calls"]["async"] == 0, (rank, case)
            assert run["deferred"]["calls"]["async"] > 0, (rank, case)
            # fp32_grad_reduce keeps the fp64 param's upcast reduce synchronous: one per synced backward.
            assert run["deferred"]["calls"]["sync"] == (2 if case == "fp32=True" else 0), (rank, case)
    # Both ranks hold the averaged grads.
    assert per_rank[0]["fp32=False"]["deferred"]["grads"] == per_rank[1]["fp32=False"]["deferred"]["grads"]


def test_a_hook_outside_backward_reduces_at_once():
    recorded = []
    hook = grad_sync.build_dp_average_grad_hook(
        type("EP", (), {"stage_world_size": 8, "dp_scope_group": None, "fp32_grad_reduce": False})()
    )
    param = nn.Parameter(torch.randn(2, 2))
    param.grad = torch.randn(2, 2)
    with (
        patch.object(grad_sync, "reduce_grad", lambda grad, **kw: recorded.append(kw)),
        patch.object(grad_sync, "should_sync_gradients", return_value=True),
    ):
        hook(param)
    assert recorded and recorded[0]["divisor"] == 8
    assert not hook.pending
