#!/usr/bin/env python
"""Replicated Non-Expert DDP steps AdamWBF16 bit for bit as the FSDP2 ``SHARD_GRAD_OP`` shards it replaces. The
stochastic rounding noise is keyed by an element's offset in the local tensor, so a whole replica drew other noise
than rank 1's shard did until each replica stepped its FSDP2 dim-0 shards apart."""

import copy

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import distribute_tensor

from halo.distributed.replicated_ddp import ReplicatedNonExpertDDP
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.stochastic_rounding import SR_DIM0_SHARDS_ATTR, sr_shard_views
from tests.common.repo import probe_findings

BF16 = torch.bfloat16
RANKS = 2
STEPS = 3
LR = 1e-3


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False, dtype=BF16)
        # Odd row counts: torch.chunk gives rank 0 the larger shard.
        self.out = nn.Linear(16, 7, bias=False, dtype=BF16)
        self.norm = nn.Parameter(torch.randn(65, dtype=BF16))
        self.scalar = nn.Parameter(torch.randn(1, dtype=BF16))


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Parameter(torch.randn(9, 16, dtype=BF16))
        self.layers = nn.ModuleList([_Layer(), _Layer()])


def _optimizer(model: nn.Module) -> AdamWBF16:
    return AdamWBF16(decay_groups(model.named_parameters(), set(), 0.0), lr=LR, weight_decay=0.0, use_triton=False)


def _worker(rank: int, init_file: str, round_as_sharded: bool, verdicts) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=RANKS, init_method=f"file://{init_file}")
    try:
        torch.manual_seed(0)
        replicated = _Toy()
        sharded = copy.deepcopy(replicated)
        mesh = init_device_mesh("cpu", (RANKS,))
        for layer in sharded.layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=False)
        fully_shard(sharded, mesh=mesh, reshard_after_forward=False)
        ddp = ReplicatedNonExpertDDP(replicated)
        if not round_as_sharded:
            for param in ddp.all_managed_params:
                setattr(param, SR_DIM0_SHARDS_ATTR, 1)
        opt_replicated, opt_sharded = _optimizer(replicated), _optimizer(sharded)
        params = dict(replicated.named_parameters())

        mismatches = []
        for step in range(STEPS):
            torch.manual_seed(100 + step)  # the same reduced gradient on both ranks, as after the all-reduce
            for name, shard_param in sharded.named_parameters():
                grad = torch.randn_like(params[name]) * 0.05
                params[name].grad = grad.clone()
                shard_param.grad = distribute_tensor(grad, mesh, shard_param.placements)
            opt_replicated.step()
            opt_sharded.step()
            for name, shard_param in sharded.named_parameters():
                if not torch.equal(shard_param.full_tensor(), params[name].detach()):
                    mismatches.append(f"step {step + 1} {name}")
                second = opt_sharded.state[shard_param]["exp_avg_sq"].full_tensor()
                if not torch.equal(second, opt_replicated.state[params[name]]["exp_avg_sq"]):
                    mismatches.append(f"step {step + 1} {name} exp_avg_sq")
        verdicts[rank] = mismatches
    finally:
        dist.destroy_process_group()


def _run(tmp_path, round_as_sharded: bool) -> dict:
    verdicts = mp.Manager().dict()
    mp.spawn(_worker, args=(str(tmp_path / "pg"), round_as_sharded, verdicts), nprocs=RANKS, join=True)
    return dict(verdicts)


def test_replicas_step_as_the_fsdp2_shards_they_replace(tmp_path):
    verdicts = _run(tmp_path, round_as_sharded=True)
    assert verdicts == {0: [], 1: []}


def test_whole_replicas_draw_other_noise_than_rank_one_shards(tmp_path):
    """Pins the mechanism: unmarked, every parameter rank 1 holds rows of diverges from the sharded step, and the
    one-row parameter FSDP2 leaves whole on rank 0 does not."""
    verdicts = _run(tmp_path, round_as_sharded=False)
    assert verdicts[0] == verdicts[1]
    diverged = {entry.split()[2] for entry in verdicts[0]}
    assert diverged == {
        "embed",
        *(f"layers.{i}.{leaf}" for i in (0, 1) for leaf in ("proj.weight", "out.weight", "norm")),
    }


def test_shard_views_follow_torch_chunk():
    param = nn.Parameter(torch.zeros(7, 3))
    setattr(param, SR_DIM0_SHARDS_ATTR, 2)
    views = sr_shard_views(param, (param.detach(), torch.arange(21.0).view(7, 3)))
    assert [view[1].shape[0] for view in views] == [4, 3]
    assert torch.equal(torch.cat([view[1] for view in views]), torch.arange(21.0).view(7, 3))
    scalar = nn.Parameter(torch.zeros(1))
    setattr(scalar, SR_DIM0_SHARDS_ATTR, 2)
    assert len(sr_shard_views(scalar, (scalar.detach(),))) == 1
    assert len(sr_shard_views(nn.Parameter(torch.zeros(8)), (torch.zeros(8),))) == 1


_GRAPH_MARKER = "SR_SHARD_GRAPH_FINDINGS:"
_GRAPH_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.stochastic_rounding import SR_DIM0_SHARDS_ATTR

findings = []
torch.manual_seed(7)
whole = torch.nn.Parameter(torch.randn(7, 400, dtype=torch.bfloat16))
setattr(whole, SR_DIM0_SHARDS_ATTR, 2)
shards = [torch.nn.Parameter(whole.detach()[:4].clone()), torch.nn.Parameter(whole.detach()[4:].clone())]


def opt(param):
    return AdamWBF16([{{"params": [param], "param_names": ["layers.0.w"], "weight_decay": 0.0}}], lr={LR}, eps=1e-8)


opt_whole, opt_shards = opt(whole), [opt(shard) for shard in shards]
step_whole, step_shards = torch.tensor(0), [torch.tensor(0), torch.tensor(0)]
lr = [torch.tensor({LR}, dtype=torch.float32)]
for step in range(3):
    grad = torch.randn(7, 400, dtype=torch.bfloat16) * 0.05
    whole.grad = grad.clone()
    shards[0].grad, shards[1].grad = grad[:4].clone(), grad[4:].clone()
    opt_whole.graph_step(step_whole, lr, use_triton_override=True)
    opt_whole.sync_graph_step_host_state()
    for shard_opt, shard_step in zip(opt_shards, step_shards):
        shard_opt.graph_step(shard_step, lr, use_triton_override=True)
        shard_opt.sync_graph_step_host_state()
    if not torch.equal(whole.detach(), torch.cat([s.detach() for s in shards])):
        findings.append(f"step {{step + 1}}: weights differ")
print({_GRAPH_MARKER!r} + "|".join(findings))
"""


def test_graph_step_rounds_each_shard_view_as_its_own_tensor():
    assert probe_findings(_GRAPH_PROBE, _GRAPH_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
