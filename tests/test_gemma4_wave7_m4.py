"""CPU & 2-rank Gloo unit tests for Wave 7 M4 (packed routing gather, streaming grad_norm, async host logging)."""

from __future__ import annotations

import os
import socket
import types

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from halo.distributed.expert_parallel.sync_free_ep2 import (
    _AllGatherRows,
    _gather_ids,
    _gather_routing,
)
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.metrics.world_metrics import world_sums


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_packed_routing_and_world_sums(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        group = dist.group.WORLD
        torch.manual_seed(42 + rank)
        n_tokens, top_k = 16, 8
        idx = torch.randint(0, 128, (n_tokens, top_k), dtype=torch.int64)
        w_packed = torch.randn(n_tokens, top_k, dtype=torch.float32, requires_grad=True)
        w_ref = w_packed.detach().clone().requires_grad_(True)

        idx_packed, w_all_packed = _gather_routing(idx, w_packed, group)
        idx_ref = _gather_ids(idx, group)
        w_all_ref = _AllGatherRows.apply(w_ref, group)

        assert idx_packed.dtype == idx.dtype
        assert w_all_packed.dtype == torch.float32
        assert torch.equal(idx_packed, idx_ref)
        assert torch.equal(w_all_packed, w_all_ref)

        # Verify exact backward parity (reduce_scatter of grad_w).
        torch.manual_seed(999 + rank)
        grad_out = torch.randn_like(w_all_packed)
        w_all_packed.backward(grad_out)
        w_all_ref.backward(grad_out)
        assert w_packed.grad is not None and w_ref.grad is not None
        assert torch.equal(w_packed.grad, w_ref.grad)

        # Verify bf16 fallback also stays exact.
        w_bf16 = torch.randn(n_tokens, top_k, dtype=torch.bfloat16, requires_grad=True)
        idx_bf16, w_all_bf16 = _gather_routing(idx, w_bf16, group)
        assert torch.equal(idx_bf16, idx_ref)
        assert w_all_bf16.dtype == torch.bfloat16

        # Verify CPU-only world_sums runs cleanly over Gloo host_group.
        sums = world_sums([10 + rank, torch.tensor(5 + rank, dtype=torch.long), 1.5 + rank])
        assert sums == [21.0, 11.0, 4.0]
    finally:
        dist.destroy_process_group()


def test_packed_routing_gather_and_cpu_world_sums_two_rank() -> None:
    port = _free_port()
    mp.spawn(_worker_packed_routing_and_world_sums, args=(2, port), nprocs=2, join=True)


def test_step_guard_passes_settled_norm_float_to_log() -> None:
    seen: list = []

    class _Base:
        def _maybe_log_save_evaluate(self, tr_loss, grad_norm, *args, **kwargs):
            seen.append(grad_norm)

    class _Trainer(NonFiniteStepGuardMixin, _Base):
        def __init__(self):
            self.state = types.SimpleNamespace(global_step=3)
            self.control = types.SimpleNamespace(should_log=True, should_evaluate=False, should_save=False)
            self._globalstep_last_logged = 2

    class _FakeCudaScalar(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    t = _Trainer()
    t._last_settled_norm = (3, 12.75)
    fake_cuda = torch.tensor(12.75).as_subclass(_FakeCudaScalar)
    t._maybe_log_save_evaluate(torch.tensor(1.0), fake_cuda)
    assert seen == [12.75] and isinstance(seen[0], float)
