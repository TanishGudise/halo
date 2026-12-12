"""CPU & simulated-EP8 parity, NaN-tail safety, HBM guard, and zero-host-sync tests for ``sync_free_ep8``."""

from __future__ import annotations

import ast
import inspect
import pathlib
import textwrap

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.sync_free_ep import (
    NEMOTRON_SYNC_FREE_EP_CAP_FACTOR_ENV,
    NEMOTRON_SYNC_FREE_EP_ENV,
    NEMOTRON_SYNC_FREE_EP_MAX_TOKENS_ENV,
    can_use_sync_free_ep,
    estimated_sync_free_peak_gib,
    localize_expert_ids,
    nemotron_sync_free_ep_cap_factor,
    nemotron_sync_free_ep_enabled,
    nemotron_sync_free_ep_max_tokens,
    pad_rank_tokens,
    sync_free_all_gather,
    sync_free_capacity,
    sync_free_ep_fits_hbm,
    sync_free_reduce_scatter,
)
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import SYNC_FREE_CAPACITY_EXCEEDED, sort_routing_by_expert
from halo.models.families.nemotron_h_sac import plan_nemotron_gc_tiers
from tests.common.gloo import run_gloo_ranks


def _cpu_grouped_gateless_ffn(
    sorted_tokens: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    offs: torch.Tensor,
    *,
    poison_tail_with_nan: bool = False,
) -> torch.Tensor:
    """Exact CPU reference for ``F.grouped_mm`` gateless ``relu2`` expert FFN honoring ``offs`` group bounds.

    When ``poison_tail_with_nan`` is True, rows ``[offs[-1], n_cap)`` are filled with NaN (matching uninitialized
    output tail memory from CUTLASS grouped GEMM) to prove tail rows never leak into outputs or gradients.
    """
    n_cap, hidden = sorted_tokens.shape
    num_local = up_proj.shape[0]
    parts: list[torch.Tensor] = []
    start = 0
    for e in range(num_local):
        end = int(offs[e].item())
        if end > start:
            x_e = sorted_tokens[start:end]
            h_e = F.relu(x_e @ up_proj[e]).square()
            parts.append(h_e @ down_proj[e])
        start = end
    used = start
    if used < n_cap:
        if poison_tail_with_nan:
            tail = torch.full((n_cap - used, hidden), float("nan"), dtype=sorted_tokens.dtype)
        else:
            tail = torch.zeros((n_cap - used, hidden), dtype=sorted_tokens.dtype)
        parts.append(tail)
    out = torch.cat(parts, dim=0) if parts else torch.zeros_like(sorted_tokens)
    # Match F.grouped_mm's autograd contract when all local groups are empty (grad = exact 0 tensor, not None).
    zero_anchor = (up_proj.sum() + down_proj.sum()) * 0.0
    return out + zero_anchor.to(out.dtype)


def _reference_single_rank_moe(
    rank_xs: list[torch.Tensor],
    rank_experts: list[torch.Tensor],
    rank_weights: list[torch.Tensor],
    up_all: torch.Tensor,
    down_all: torch.Tensor,
) -> list[torch.Tensor]:
    """Ground-truth dense single-rank MoE over all E experts (equivalent to DeepEP exact math)."""
    outs: list[torch.Tensor] = []
    num_experts = up_all.shape[0]
    for x, exp, w in zip(rank_xs, rank_experts, rank_weights, strict=True):
        out = torch.zeros_like(x)
        for e in range(num_experts):
            rows, slots = torch.where(exp == e)
            if rows.numel() == 0:
                continue
            h = F.relu(x.index_select(0, rows) @ up_all[e]).square()
            y = (h @ down_all[e]) * w[rows, slots].unsqueeze(-1).to(x.dtype)
            out = out.index_add(0, rows, y)
        outs.append(out)
    return outs


def _simulated_sync_free_ep8_moe(
    rank_xs: list[torch.Tensor],
    rank_experts: list[torch.Tensor],
    rank_weights: list[torch.Tensor],
    up_shards: list[torch.Tensor],
    down_shards: list[torch.Tensor],
    *,
    cap_factor: float = 2.0,
    poison_tail_with_nan: bool = True,
) -> list[torch.Tensor]:
    """Deterministic 8-rank in-process simulation of ``sync_free_ep8`` (exact same pad -> all_gather ->
    fixed-capacity sort -> permute -> grouped FFN -> weighted unpermute -> reduce_scatter -> slice autograd graph)."""
    ep_size = len(rank_xs)
    local_lens = [x.shape[0] for x in rank_xs]
    t_pad = max(local_lens)
    top_k = rank_experts[0].shape[1]
    e_local = up_shards[0].shape[0]

    # 1. Pad each rank to rank-uniform t_pad (differentiable for x and weights, -1 sentinel for experts).
    padded = [pad_rank_tokens(x, e, w, t_pad) for x, e, w in zip(rank_xs, rank_experts, rank_weights, strict=True)]
    # 2. AllGather across ep_group (cat along dim 0 has exact reduce_scatter(SUM) backward per slice!).
    all_x = torch.cat([p[0] for p in padded], dim=0)
    all_experts = torch.cat([p[1] for p in padded], dim=0)
    all_weights = torch.cat([p[2] for p in padded], dim=0)
    n_cap = sync_free_capacity(all_x.shape[0], top_k, ep_size, cap_factor=cap_factor)

    # 3. Each EP rank computes its partial routed output using only its local experts [start, end).
    partials: list[torch.Tensor] = []
    for r in range(ep_size):
        local_experts = localize_expert_ids(all_experts, r * e_local)
        sorted_tok_idx, sorted_w, _sorted_e, offs, inv_map = sort_routing_by_expert(
            local_experts, all_weights, e_local, None, max_slots=n_cap
        )
        sorted_x = MoEGatherPermute.apply(all_x, sorted_tok_idx, inv_map)
        expert_out = _cpu_grouped_gateless_ffn(
            sorted_x, up_shards[r], down_shards[r], offs, poison_tail_with_nan=poison_tail_with_nan
        )
        partial = MoEWeightedUnpermute.apply(
            expert_out.to(all_x.dtype).contiguous(), sorted_w.to(all_x.dtype), sorted_tok_idx, inv_map
        )
        partials.append(partial)

    # 4. ReduceScatter(SUM) across ranks, then slice back to each rank's unpadded length.
    summed = torch.stack(partials, dim=0).sum(dim=0)
    return [summed[r * t_pad : r * t_pad + local_lens[r]] for r in range(ep_size)]


def _make_routing(
    rng: torch.Generator,
    rank_lens: list[int],
    num_experts: int,
    top_k: int,
    mode: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Build deterministic global expert ids and normalized routing weights for each EP rank."""
    ep_size = len(rank_lens)
    e_local = num_experts // ep_size
    rank_experts: list[torch.Tensor] = []
    rank_weights: list[torch.Tensor] = []
    for t_r in rank_lens:
        scores = torch.randn((t_r, num_experts), generator=rng)
        if mode == "skew_25pct":
            # Bias rank 0's local experts so rank 0 receives >1.25x average load.
            scores[:, :e_local] += 0.85
        elif mode == "empty_rank_and_experts":
            # Rank 3 receives zero tokens globally; expert 1 on rank 0 also receives zero tokens.
            scores[:, 3 * e_local : 4 * e_local] = -1e9
            scores[:, 1] = -1e9
        topk_vals, topk_idx = torch.topk(scores, k=top_k, dim=-1)
        probs = torch.sigmoid(topk_vals)
        probs = (probs / probs.sum(dim=-1, keepdim=True)) * 2.5
        rank_experts.append(topk_idx.long())
        rank_weights.append(probs.float())
    return rank_experts, rank_weights


@pytest.mark.parametrize(
    ("mode", "rank_lens", "dtype", "tol"),
    [
        ("uniform", [8] * 8, torch.float32, 2e-5),
        ("skew_25pct", [12] * 8, torch.float32, 2e-5),
        ("empty_rank_and_experts", [10] * 8, torch.float32, 2e-5),
        ("skew_25pct", [7, 11, 5, 13, 9, 6, 10, 8], torch.float32, 2e-5),
        ("empty_rank_and_experts", [7, 11, 5, 13, 9, 6, 10, 8], torch.bfloat16, 2e-2),
    ],
)
def test_sync_free_ep8_simulated_fwd_bwd_parity(mode: str, rank_lens: list[int], dtype: torch.dtype, tol: float):
    """Simulated 8-rank ``sync_free_ep8`` (with NaN-poisoned tail rows) matches single-rank reference fwd + bwd."""
    rng = torch.Generator().manual_seed(2026)
    ep_size, e_local, top_k, hidden, inter = 8, 4, 6, 32, 24
    num_experts = ep_size * e_local

    rank_experts, base_weights = _make_routing(rng, rank_lens, num_experts, top_k, mode)
    base_xs = [torch.randn((t_r, hidden), generator=rng, dtype=dtype) * 0.5 for t_r in rank_lens]
    base_up = torch.randn((num_experts, hidden, inter), generator=rng, dtype=dtype) * 0.2
    base_down = torch.randn((num_experts, inter, hidden), generator=rng, dtype=dtype) * 0.2
    grad_outs = [torch.randn((t_r, hidden), generator=rng, dtype=dtype) * 0.5 for t_r in rank_lens]

    # Reference path
    ref_xs = [x.clone().requires_grad_(True) for x in base_xs]
    ref_ws = [w.clone().requires_grad_(True) for w in base_weights]
    ref_up = base_up.clone().requires_grad_(True)
    ref_down = base_down.clone().requires_grad_(True)
    ref_outs = _reference_single_rank_moe(ref_xs, rank_experts, ref_ws, ref_up, ref_down)
    ref_loss = sum((o * g).sum() for o, g in zip(ref_outs, grad_outs, strict=True))
    ref_loss.backward()

    # Sync-free EP8 path (with NaN-poisoned tail rows to verify tail isolation)
    sf_xs = [x.clone().requires_grad_(True) for x in base_xs]
    sf_ws = [w.clone().requires_grad_(True) for w in base_weights]
    sf_up_shards = [base_up[r * e_local : (r + 1) * e_local].clone().requires_grad_(True) for r in range(ep_size)]
    sf_down_shards = [base_down[r * e_local : (r + 1) * e_local].clone().requires_grad_(True) for r in range(ep_size)]
    sf_outs = _simulated_sync_free_ep8_moe(
        sf_xs, rank_experts, sf_ws, sf_up_shards, sf_down_shards, cap_factor=2.0, poison_tail_with_nan=True
    )
    sf_loss = sum((o * g).sum() for o, g in zip(sf_outs, grad_outs, strict=True))
    sf_loss.backward()

    for r in range(ep_size):
        assert torch.isfinite(sf_outs[r]).all(), f"non-finite output on rank {r}"
        assert (sf_outs[r] - ref_outs[r]).abs().max().item() <= tol
        assert torch.isfinite(sf_xs[r].grad).all(), f"non-finite dx on rank {r}"
        assert (sf_xs[r].grad - ref_xs[r].grad).abs().max().item() <= tol
        assert torch.isfinite(sf_ws[r].grad).all(), f"non-finite dw on rank {r}"
        assert (sf_ws[r].grad - ref_ws[r].grad).abs().max().item() <= tol
        ref_up_r = ref_up.grad[r * e_local : (r + 1) * e_local]
        ref_down_r = ref_down.grad[r * e_local : (r + 1) * e_local]
        assert torch.isfinite(sf_up_shards[r].grad).all()
        assert torch.isfinite(sf_down_shards[r].grad).all()
        assert (sf_up_shards[r].grad - ref_up_r).abs().max().item() <= tol
        assert (sf_down_shards[r].grad - ref_down_r).abs().max().item() <= tol

    if mode == "empty_rank_and_experts":
        assert sf_up_shards[3].grad.abs().max().item() == 0.0
        assert sf_down_shards[3].grad.abs().max().item() == 0.0
        assert sf_up_shards[0].grad[1].abs().max().item() == 0.0


def test_sync_free_capacity_overflow_raises():
    """Exceeding ``max_slots`` raises cleanly rather than silently dropping tokens."""
    experts = torch.zeros((4, 6), dtype=torch.long)  # 24 local slots
    weights = torch.ones((4, 6), dtype=torch.float32)
    with pytest.raises(RuntimeError, match=SYNC_FREE_CAPACITY_EXCEEDED):
        sort_routing_by_expert(experts, weights, num_local_experts=4, counts=None, max_slots=16)


def test_sync_free_ep_defaults_and_rank_uniform_registration(monkeypatch):
    """All sync_free_ep flags default ON with zero env vars and appear in ``rank_uniform_settings``."""
    for var in (
        NEMOTRON_SYNC_FREE_EP_ENV,
        NEMOTRON_SYNC_FREE_EP_MAX_TOKENS_ENV,
        NEMOTRON_SYNC_FREE_EP_CAP_FACTOR_ENV,
    ):
        monkeypatch.delenv(var, raising=False)
    assert nemotron_sync_free_ep_enabled() is True
    assert nemotron_sync_free_ep_max_tokens() == 8192
    assert nemotron_sync_free_ep_cap_factor() == 1.5

    settings = rank_uniform_settings()
    assert settings[NEMOTRON_SYNC_FREE_EP_ENV] is True
    assert settings[NEMOTRON_SYNC_FREE_EP_MAX_TOKENS_ENV] == 8192
    assert settings[NEMOTRON_SYNC_FREE_EP_CAP_FACTOR_ENV] == 1.5


def test_sync_free_ep_hbm_guard_and_sac_budget():
    """Verify H200 (141 GiB) HBM ceilings through 12,976 tok and H100 (80 GiB) guard."""
    # Within default MAX_TOKENS=8192 on 141 GiB H200: comfortably <= 125 GiB and 52/52 uncheckpointed.
    block_types = ["linear_attention"] * 23 + ["moe"] * 23 + ["attention"] * 6
    for tok in (4000, 5500, 6144, 8192):
        peak = estimated_sync_free_peak_gib(tok, cap_factor=2.0)
        assert peak <= 115.0, f"expected peak <= 115 GiB at {tok}, got {peak:.1f}"
        assert sync_free_ep_fits_hbm(tok, 141.0, cap_factor=2.0) is True
        unckpt, sac, full = plan_nemotron_gc_tiers(block_types, tok, 141.0, sync_free_ep=True)
        assert (len(unckpt), len(sac), len(full)) == (52, 0, 0)

    # Real EPConfig instance (catches attribute regressions like ep_group vs dispatch_ep_group!).
    real_ep_cfg = EPConfig(
        ep_size=8,
        stage_world_size=8,
        nvlink_domain_size=8,
        experts_fsdp_managed=False,
    )

    # Single-process EPConfig leaves dispatch_ep_group=None -> can_use_sync_free_ep must return False cleanly!
    class _StubLayer:
        ep_size = real_ep_cfg.ep_size
        expert_tp_size = real_ep_cfg.expert_tp_size
        _lowp = None
        _use_grouped_mm = True
        hidden_dim = 2688
        ep_config = real_ep_cfg

    stub = _StubLayer()
    assert can_use_sync_free_ep(stub, 5500, 5500, total_mem_gib=141.0) is False
    # With a live dispatch_ep_group populated on the real EPConfig:
    real_ep_cfg.dispatch_ep_group = object()
    assert can_use_sync_free_ep(stub, 5500, 5500, total_mem_gib=141.0) is True
    assert can_use_sync_free_ep(stub, 8192, 8192, total_mem_gib=141.0) is True
    assert can_use_sync_free_ep(stub, 12976, 12976, total_mem_gib=141.0) is False
    # 80 GiB H100 at 8192 tokens cleanly declines sync_free_ep via HBM guard.
    assert can_use_sync_free_ep(stub, 8192, 8192, total_mem_gib=80.0) is False
    # DeepEP fallback at 12,976 tokens on 141 GiB H200 keeps all 52/52 uncheckpointed safely <= 105 GiB.
    unckpt_12k, sac_12k, full_12k = plan_nemotron_gc_tiers(block_types, 12976, 141.0, sync_free_ep=False)
    assert (len(unckpt_12k), len(sac_12k), len(full_12k)) == (52, 0, 0)


def test_sync_free_ep_zero_host_syncs_ast():
    """Verify neither ``sync_free_ep.py`` nor ``_dispatch_compute_combine_sync_free`` calls host-sync APIs."""
    forbidden_attrs = {"item", "cpu", "numpy", "tolist", "nonzero"}
    sync_free_src = pathlib.Path(inspect.getsourcefile(pad_rank_tokens)).read_text()
    for label, src in (
        ("sync_free_ep.py", sync_free_src),
        (
            "_dispatch_compute_combine_sync_free",
            inspect.getsource(EPNemotronHMoELayer._dispatch_compute_combine_sync_free),
        ),
    ):
        tree = ast.parse(textwrap.dedent(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_attrs:
                    raise AssertionError(f"Host-sync call .{node.func.attr}() found in {label}:{node.lineno}")
                if isinstance(node.func, ast.Name) and node.func.id in forbidden_attrs:
                    raise AssertionError(f"Host-sync call {node.func.id}() found in {label}:{node.lineno}")


@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
def test_sync_free_packed_all_gather_single_collective_and_async_bwd(monkeypatch, x_dtype):
    """Wave 7: sync_free_all_gather issues zero-copy async direct all_gather for x alongside one packed uint8
    metadata collective for (weights, int16 experts), and concurrent async_op=True reduce_scatter in backward."""
    ep_size = 4
    ag_calls: list[tuple[tuple[int, ...], torch.dtype, bool]] = []
    rs_calls: list[tuple[tuple[int, ...], torch.dtype, bool]] = []
    waited: list[tuple[str, int]] = []

    class _FakeWork:
        def __init__(self, kind: str, idx: int) -> None:
            self.kind = kind
            self.idx = idx

        def wait(self) -> None:
            waited.append((self.kind, self.idx))

    def fake_all_gather(out, inp, group=None, async_op=False):
        ag_calls.append((tuple(inp.shape), inp.dtype, bool(async_op)))
        out.copy_(inp.repeat(ep_size, 1))
        return _FakeWork("ag", len(ag_calls)) if async_op else None

    def fake_reduce_scatter(out, inp, op=None, group=None, async_op=False):
        rs_calls.append((tuple(inp.shape), inp.dtype, bool(async_op)))
        chunks = inp.view(ep_size, out.shape[0], *out.shape[1:])
        out.copy_(chunks.sum(dim=0))
        return _FakeWork("rs", len(rs_calls)) if async_op else None

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", fake_reduce_scatter)

    x = torch.randn(7, 33, dtype=x_dtype, requires_grad=True)
    w = torch.randn(7, 6, dtype=torch.float32, requires_grad=True)
    e = torch.tensor([[0, 1, 127, 42, -1, 63]] * 7, dtype=torch.int64)

    all_x, all_e, all_w = sync_free_all_gather(x, e, w, ep_group=object(), ep_size=ep_size)
    assert len(ag_calls) == 2, f"Expected direct x + packed meta all_gather, got {ag_calls}"
    assert ag_calls[0] == ((7, 33), x_dtype, True)
    assert ag_calls[1][1] == torch.uint8 and ag_calls[1][2] is True
    assert ("ag", 1) in waited and ("ag", 2) in waited
    assert torch.equal(all_x, x.detach().repeat(ep_size, 1))
    assert torch.equal(all_w, w.detach().repeat(ep_size, 1))
    assert torch.equal(all_e, e.repeat(ep_size, 1).to(torch.int32))
    assert all_e.dtype == torch.int32

    gx = torch.randn_like(all_x)
    gw = torch.randn_like(all_w)
    ((all_x * gx).sum() + (all_w * gw).sum()).backward()
    assert len(rs_calls) == 2
    assert all(async_flag for _, _, async_flag in rs_calls)
    assert waited == [("ag", 1), ("ag", 2), ("rs", 1), ("rs", 2)]
    assert torch.allclose(x.grad, gx.view(ep_size, 7, 33).sum(dim=0))
    assert torch.allclose(w.grad, gw.view(ep_size, 7, 6).sum(dim=0))


def _real_ep_config_two_rank_worker(rank: int) -> None:
    world_size = dist.get_world_size()
    ep_cfg = EPConfig(
        ep_size=world_size,
        stage_world_size=world_size,
        nvlink_domain_size=world_size,
        experts_fsdp_managed=False,
    )
    assert ep_cfg.dispatch_ep_group is not None

    class _RealCfgLayer:
        ep_size = ep_cfg.ep_size
        expert_tp_size = ep_cfg.expert_tp_size
        _lowp = None
        _use_grouped_mm = True
        hidden_dim = 16
        ep_config = ep_cfg

    assert can_use_sync_free_ep(_RealCfgLayer(), 6, 8, total_mem_gib=141.0) is True
    torch.manual_seed(100 + rank)
    x = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
    w = torch.randn(8, 2, dtype=torch.float32, requires_grad=True)
    e = torch.randint(0, 4, (8, 2), dtype=torch.int64)
    all_x, all_e, all_w = sync_free_all_gather(x, e, w, ep_cfg.dispatch_ep_group, ep_cfg.ep_size)
    assert all_x.shape == (16, 16) and all_e.shape == (16, 2) and all_w.shape == (16, 2)
    out = sync_free_reduce_scatter(all_x * all_w.sum(dim=-1, keepdim=True), ep_cfg.dispatch_ep_group, ep_cfg.ep_size)
    assert out.shape == (8, 16)
    out.pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()


def test_sync_free_ep_real_ep_config_two_rank_gloo():
    """End-to-end 2-rank Gloo test using a real EPConfig (verifies dispatch_ep_group wiring, no mocks)."""
    run_gloo_ranks(_real_ep_config_two_rank_worker, 2)
