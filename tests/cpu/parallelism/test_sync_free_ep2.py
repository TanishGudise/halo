#!/usr/bin/env python
"""The sync-free two-rank expert exchange (``halo/distributed/expert_parallel/sync_free_ep2.py``) on gloo ranks: each
rank's routed output, and the gradients of its tokens, gate weights and own experts, match one process running every
expert over both ranks' tokens; unequal token counts and a count past the capacity raise."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from halo.distributed.expert_parallel import sync_free_ep2
from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from tests.common.gloo import run_gloo_ranks

_EXPERTS, _TOP_K, _HIDDEN, _INTER, _TOKENS = 8, 2, 16, 8, 12


def _expert_weights() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(7)
    up = torch.randn(_EXPERTS, _HIDDEN, 2 * _INTER, generator=gen) * 0.3
    down = torch.randn(_EXPERTS, _INTER, _HIDDEN, generator=gen) * 0.3
    return up, down


def _rank_inputs(rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(100 + rank)
    x = torch.randn(_TOKENS, _HIDDEN, generator=gen)
    logits = torch.randn(_TOKENS, _EXPERTS, generator=gen)
    weights, idx = torch.softmax(logits, -1).topk(_TOP_K, dim=-1)
    grad = torch.randn(_TOKENS, _HIDDEN, generator=gen)
    return x, idx, weights, grad


def _ffn(x: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    gate, lin = (x @ up).chunk(2, -1)
    return (F.silu(gate) * lin) @ down


# What torch._grouped_mm leaves in rows past the last group end, forward and backward: memory it never writes.
_UNWRITTEN = 7.0


class _UnwrittenTailGrad(torch.autograd.Function):
    """The identity forward; backward, the rows from ``end`` on hold :data:`_UNWRITTEN`, as a grouped GEMM's input
    gradient does for rows outside every group."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, end: int) -> torch.Tensor:
        ctx.end = end
        return tokens.view_as(tokens)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        grad = grad.clone()
        grad[ctx.end :] = _UNWRITTEN
        return grad, None


def _grouped(up: torch.Tensor, down: torch.Tensor):
    """The grouped expert FFN over rows sorted by expert, a loop over ``offs`` here. As torch._grouped_mm, it writes
    nothing in the rows past the last end: they hold :data:`_UNWRITTEN` in the output and in the input's gradient."""

    def ffn(tokens: torch.Tensor, offs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        end = int(offs[-1])
        tokens = _UnwrittenTailGrad.apply(tokens, end)
        pieces, start = [], 0
        for expert, stop in enumerate(offs.tolist()):
            pieces.append(_ffn(tokens[start:stop], up[expert], down[expert]))
            start = stop
        pieces.append(tokens.new_full((tokens.shape[0] - start, _HIDDEN), _UNWRITTEN))
        return torch.cat(pieces)

    return ffn


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))


def _exchange_worker(rank: int, out_dir: str) -> None:
    world = dist.get_world_size()
    per_rank = _EXPERTS // world
    up_all, down_all = _expert_weights()
    # This rank's experts, and the reference's copy of every expert.
    up = up_all[rank * per_rank : (rank + 1) * per_rank].clone().requires_grad_()
    down = down_all[rank * per_rank : (rank + 1) * per_rank].clone().requires_grad_()
    x, idx, weights, grad = _rank_inputs(rank)
    x = x.requires_grad_()
    weights = weights.requires_grad_()
    out = sync_free_ep2.sync_free_expert_exchange(
        x,
        idx,
        weights,
        group=dist.group.WORLD,
        expert_start=rank * per_rank,
        experts_per_rank=per_rank,
        expert_ffn=_grouped(up, down),
        out_dtype=torch.float32,
    )
    (out * grad).sum().backward()

    # Reference: every expert over both ranks' tokens in one process, the loss summed over both ranks.
    ref_up = up_all.clone().requires_grad_()
    ref_down = down_all.clone().requires_grad_()
    ref_out, ref_x, ref_w = None, None, None
    total = 0.0
    for r in range(world):
        rx, ridx, rw, rgrad = _rank_inputs(r)
        rx, rw = rx.requires_grad_(), rw.requires_grad_()
        y = torch.zeros_like(rx)
        for k in range(_TOP_K):
            for t in range(_TOKENS):
                e = int(ridx[t, k])
                y = y.index_add(0, torch.tensor([t]), (rw[t, k] * _ffn(rx[t : t + 1], ref_up[e], ref_down[e])))
        total = total + (y * rgrad).sum()
        if r == rank:
            ref_out, ref_x, ref_w = y, rx, rw
    total.backward()

    def close(a: torch.Tensor, b: torch.Tensor) -> bool:
        return torch.allclose(a, b, rtol=1e-5, atol=1e-6)

    sl = slice(rank * per_rank, (rank + 1) * per_rank)
    result = {
        "out": close(out.detach(), ref_out.detach()),
        "grad_x": close(x.grad, ref_x.grad),
        "grad_weights": close(weights.grad, ref_w.grad),
        "grad_up": close(up.grad, ref_up.grad[sl]),
        "grad_down": close(down.grad, ref_down.grad[sl]),
        "cos_grad_x": _cos(x.grad, ref_x.grad),
        "cos_grad_weights": _cos(weights.grad, ref_w.grad),
    }
    Path(out_dir, f"{rank}.json").write_text(json.dumps(result))


def test_the_exchange_matches_every_expert_in_one_process(tmp_path):
    run_gloo_ranks(_exchange_worker, 2, str(tmp_path))
    for rank in range(2):
        result = json.loads(Path(tmp_path, f"{rank}.json").read_text())
        assert result["cos_grad_x"] >= 0.9999 and result["cos_grad_weights"] >= 0.9999, (rank, result)
        assert all(value for key, value in result.items() if not key.startswith("cos_")), (rank, result)


def _unequal_worker(rank: int, out_dir: str) -> None:
    sync_free_ep2._checked_groups.clear()
    x = torch.zeros(4 + rank, _HIDDEN)
    idx = torch.zeros(4 + rank, _TOP_K, dtype=torch.long)
    try:
        sync_free_ep2.sync_free_expert_exchange(
            x,
            idx,
            torch.zeros(4 + rank, _TOP_K),
            group=dist.group.WORLD,
            expert_start=rank * 4,
            experts_per_rank=4,
            expert_ffn=lambda tokens, offs, ids: tokens,
            out_dtype=torch.float32,
        )
        message = ""
    except RuntimeError as error:
        message = str(error)
    Path(out_dir, f"{rank}.json").write_text(json.dumps({"message": message}))


def test_unequal_token_counts_raise_on_every_rank(tmp_path):
    run_gloo_ranks(_unequal_worker, 2, str(tmp_path))
    for rank in range(2):
        assert "equal token counts" in json.loads(Path(tmp_path, f"{rank}.json").read_text())["message"]


def test_a_micro_batch_past_the_capacity_raises_before_any_collective(monkeypatch):
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV, "8")
    with pytest.raises(RuntimeError, match="at most"):
        sync_free_ep2.sync_free_expert_exchange(
            torch.zeros(9, _HIDDEN),
            torch.zeros(9, _TOP_K, dtype=torch.long),
            torch.zeros(9, _TOP_K),
            group=None,
            expert_start=0,
            experts_per_rank=4,
            expert_ffn=lambda tokens, offs, ids: tokens,
            out_dtype=torch.float32,
        )


def test_the_layer_takes_the_exchange_up_to_its_token_cap_and_deepep_past_it(monkeypatch):
    """One run covers every point: past HALO_EP2_SYNC_FREE_TOKENS (default 1024) the layer takes DeepEP instead of
    raising, after the ranks' counts are checked equal for that count."""
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_ENV, "1")
    checked = []
    monkeypatch.setattr(sync_free_ep2, "_check_equal_tokens", lambda n, group: checked.append(n))
    fields = {
        "ep_size": 2,
        "expert_tp_size": 1,
        "_use_grouped_mm": True,
        "dispatcher": SimpleNamespace(dispatch_group=None),
    }
    layer = SimpleNamespace(**fields)
    takes = layer_module.EPMoELayerBase.takes_sync_free_exchange
    assert sync_free_ep2.ep2_sync_free_tokens() == 1024
    assert takes(layer, 1024) and not takes(layer, 1025) and checked == [1024, 1025]
    assert takes(layer), "without a count, eligibility alone"
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV, "4096")
    assert takes(layer, 2048)


def test_the_equal_count_check_runs_once_per_token_count(monkeypatch):
    """A new count is checked on every rank before the cap decides the exchange, so all ranks decide alike."""
    gathered = []

    def all_gather_object(out, obj, group=None):
        gathered.append(obj)
        out[:] = [obj, obj]

    monkeypatch.setattr(sync_free_ep2.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(sync_free_ep2.dist, "all_gather_object", all_gather_object)
    sync_free_ep2._checked_groups.clear()
    for n in (1024, 1024, 2048, 1024, 2048):
        sync_free_ep2._check_equal_tokens(n, None)
    assert gathered == [1024, 2048]


def test_the_layer_takes_the_exchange_only_where_every_rank_can(monkeypatch):
    def takes(**overrides) -> bool:
        fields = {"ep_size": 2, "expert_tp_size": 1, "_use_grouped_mm": True, **overrides}
        return layer_module.EPMoELayerBase.takes_sync_free_exchange(SimpleNamespace(**fields))

    assert not takes(), "off by default"
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_ENV, "1")
    assert takes()
    assert not takes(ep_size=4) and not takes(ep_size=1)
    assert not takes(expert_tp_size=2)
    assert not takes(_use_grouped_mm=False)
    monkeypatch.setattr(layer_module, "active_recompute_scope", lambda: object())
    assert not takes(), "a recompute replays DeepEP's dispatch, which this path has no counterpart for"


def test_gemma4_enables_sync_free_ep2_by_default_up_to_4096_without_env_vars(monkeypatch):
    """Zero-env checkout: Gemma 4 auto-enables sync-free EP2 through 4096 tokens while honoring explicit opt-out
    and keeping non-Gemma families off by default."""
    from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer  # noqa: PLC0415
    from halo.models.families import gemma4_dense_graphs as graphs  # noqa: PLC0415
    from halo.models.families import gemma4_full_step_graph as fsg  # noqa: PLC0415

    for env in (
        sync_free_ep2.EP2_SYNC_FREE_ENV,
        sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV,
        graphs.DENSE_GRAPHS_ENV,
        fsg.FULL_STEP_GRAPH_ENV,
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(sync_free_ep2, "_check_equal_tokens", lambda n, group: None)

    gemma_layer = EPGemma4MoELayer.__new__(EPGemma4MoELayer)
    gemma_layer.ep_size = 2
    gemma_layer.expert_tp_size = 1
    gemma_layer._use_grouped_mm = True
    gemma_layer.dispatcher = SimpleNamespace(dispatch_group=None)

    assert sync_free_ep2.ep2_sync_free_enabled() is False, "non-Gemma global default stays off"
    assert graphs.dense_graphs_enabled() is True
    assert gemma_layer.sync_free_token_cap() == 4096
    assert gemma_layer.takes_sync_free_exchange(1024) is True
    assert gemma_layer.takes_sync_free_exchange(2048) is True
    assert gemma_layer.takes_sync_free_exchange(4096) is True
    assert gemma_layer.takes_sync_free_exchange(4097) is False

    # Explicit opt-out disables Gemma 4 sync-free EP2 cleanly.
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_ENV, "0")
    assert gemma_layer.takes_sync_free_exchange(1024) is False
    monkeypatch.delenv(sync_free_ep2.EP2_SYNC_FREE_ENV, raising=False)

    # Disabling dense graphs also disables Gemma 4 auto sync-free EP2 unless HALO_EP2_SYNC_FREE=1 is passed.
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "0")
    assert gemma_layer.takes_sync_free_exchange(1024) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
