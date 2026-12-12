"""CPU + TRITON_INTERPRET=1 + 2-rank Gloo verification for opt-nemotron Wave 10b (DDP-preserving):
- Preserves HALO_NEMOTRON_REPLICATED_DDP=1 default (exact 102ec242 gradient reduction & SR order)
- Zero-recompute HBM-cached Mamba-2 SSD backward (HALO_NEMOTRON_SSD_CACHE_FWD=1): bit-exact to recompute, 0 backward recompute calls
- ReplicatedNonExpertDDP persistent flat comm buffer: reuses single backing slab across buckets/steps, bit-exact on 2-rank Gloo
- Deferred async EP router/shared-expert all-reduces, deferred expert /8 divide, cached tail sync, zero-sync multi-rank head_logprobs, 256-tok int32 sync_free_ep
"""

from __future__ import annotations

import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from halo.distributed.expert_parallel.sync_free_ep import (
    bucket_sync_free_tokens,
    nemotron_sync_free_ep_enabled,
    sync_free_all_gather,
)
from halo.distributed.host_sync import (
    CACHED_TAIL_SYNC,
    DEFER_EXPERT_DIVIDE,
    async_grad_norm_overlap_enabled,
    host_group,
)
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.distributed.replicated_ddp import (
    NEMOTRON_REPLICATED_DDP_ENV,
    ReplicatedNonExpertDDP,
    nemotron_replicated_ddp_enabled,
)
from halo.kernels import nemotron_ssd
from halo.kernels.head_logprobs import _should_compact_zero_grad_rows
from halo.kernels.nemotron_ssd import (
    _SSD_FWD_CACHE_MAX_BYTES,
    NEMOTRON_SSD_CACHE_FWD_ENV,
    _should_cache_ssd_fwd,
    nemotron_ssd_cache_fwd_enabled,
    triton_mamba2_chunk_scan,
)
from halo.models.families.nemotron_h_sac import nemotron_adaptive_gc_enabled, nemotron_gc_safety_gib
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.param_groups import decay_groups
from halo.trainers.metrics.world_metrics import world_sums
from halo.trainers.parallelism.param_slots import live_named_parameters


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_wave10b_zero_env_defaults_preserve_replicated_ddp(monkeypatch):
    for var in (
        NEMOTRON_REPLICATED_DDP_ENV,
        NEMOTRON_SSD_CACHE_FWD_ENV,
        "HALO_NEMOTRON_GC_SAFETY_GIB",
        "HALO_NEMOTRON_SYNC_FREE_EP",
        "HALO_NEMOTRON_ADAPTIVE_GC",
        "HALO_ASYNC_GRAD_NORM_OVERLAP",
    ):
        monkeypatch.delenv(var, raising=False)

    assert nemotron_replicated_ddp_enabled() is True
    assert nemotron_ssd_cache_fwd_enabled() is True
    assert nemotron_sync_free_ep_enabled() is True
    assert nemotron_adaptive_gc_enabled() is True
    assert nemotron_gc_safety_gib() == 26.0
    assert async_grad_norm_overlap_enabled() is True
    assert CACHED_TAIL_SYNC is True
    assert DEFER_EXPERT_DIVIDE is True

    settings = rank_uniform_settings()
    assert settings[NEMOTRON_REPLICATED_DDP_ENV] is True
    assert settings[NEMOTRON_SSD_CACHE_FWD_ENV] is True
    assert settings["HALO_CACHED_TAIL_SYNC"] is True
    assert settings["HALO_DEFER_EXPERT_DIVIDE"] is True
    assert settings["HALO_ASYNC_GRAD_NORM_OVERLAP"] is True


def test_ssd_fwd_cache_hbm_guard(monkeypatch):
    monkeypatch.delenv(NEMOTRON_SSD_CACHE_FWD_ENV, raising=False)
    assert _should_cache_ssd_fwd(torch.device("cpu"), _SSD_FWD_CACHE_MAX_BYTES) is True
    assert _should_cache_ssd_fwd(torch.device("cpu"), _SSD_FWD_CACHE_MAX_BYTES + 1) is False

    monkeypatch.setenv(NEMOTRON_SSD_CACHE_FWD_ENV, "0")
    assert _should_cache_ssd_fwd(torch.device("cpu"), 1024) is False


def test_ssd_fwd_cache_bit_exact_and_skips_backward_recompute(monkeypatch):
    """Under TRITON_INTERPRET=1, caching (m_decay, b_fp32, c_fp32, x_scaled) produces bit-identical forward+backward
    gradients to recomputing them while eliminating all 5 recompute calls in backward."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires TRITON_INTERPRET=1")

    torch.manual_seed(2026)
    batch, seq_len, n_heads, head_dim, n_groups, state_size, chunk_size = 1, 32, 4, 16, 2, 16, 16
    x0 = torch.randn(batch, seq_len, n_heads, head_dim, dtype=torch.bfloat16)
    dt0 = torch.randn(batch, seq_len, n_heads, dtype=torch.bfloat16)
    A0 = -torch.rand(n_heads, dtype=torch.float32) * 0.5 - 0.1
    B0 = torch.randn(batch, seq_len, n_groups, state_size, dtype=torch.bfloat16)
    C0 = torch.randn(batch, seq_len, n_groups, state_size, dtype=torch.bfloat16)
    D0 = torch.randn(n_heads, dtype=torch.float32)
    dt_bias0 = torch.randn(n_heads, dtype=torch.float32) * 0.2
    seq_idx = torch.tensor([[0] * 11 + [1] * 13 + [2] * 8], dtype=torch.int32)
    dout = torch.randn(batch, seq_len, n_heads, head_dim, dtype=torch.float32)

    def _run(cache_flag: str):
        monkeypatch.setenv(NEMOTRON_SSD_CACHE_FWD_ENV, cache_flag)
        x = x0.clone().requires_grad_(True)
        dt = dt0.clone().requires_grad_(True)
        A = A0.clone().requires_grad_(True)
        B = B0.clone().requires_grad_(True)
        C = C0.clone().requires_grad_(True)
        D = D0.clone().requires_grad_(True)
        dt_bias = dt_bias0.clone().requires_grad_(True)
        out = triton_mamba2_chunk_scan(
            x, dt, A, B, C, chunk_size, D, dt_bias, None, True, (0.0, float("inf")), False, seq_idx=seq_idx
        )
        out.backward(dout)
        return out.detach(), (x.grad, dt.grad, A.grad, B.grad, C.grad, D.grad, dt_bias.grad)

    out_recomp, grads_recomp = _run("0")

    # Instrument backward recompute helpers to prove 0 backward calls when cache is active.
    bwd_calls = {"build_m": 0, "pack_bc": 0, "scale_x": 0}
    in_bwd = False
    orig_build_m = nemotron_ssd._build_m_decay
    orig_pack_bc = nemotron_ssd._pack_bc_fp32
    orig_scale_x = nemotron_ssd._scale_pack_x_end

    def _spy_build_m(*a, **k):
        if in_bwd:
            bwd_calls["build_m"] += 1
        return orig_build_m(*a, **k)

    def _spy_pack_bc(*a, **k):
        if in_bwd:
            bwd_calls["pack_bc"] += 1
        return orig_pack_bc(*a, **k)

    def _spy_scale_x(*a, **k):
        if in_bwd:
            bwd_calls["scale_x"] += 1
        return orig_scale_x(*a, **k)

    monkeypatch.setattr(nemotron_ssd, "_build_m_decay", _spy_build_m)
    monkeypatch.setattr(nemotron_ssd, "_pack_bc_fp32", _spy_pack_bc)
    monkeypatch.setattr(nemotron_ssd, "_scale_pack_x_end", _spy_scale_x)
    monkeypatch.setenv(NEMOTRON_SSD_CACHE_FWD_ENV, "1")

    x = x0.clone().requires_grad_(True)
    dt = dt0.clone().requires_grad_(True)
    A = A0.clone().requires_grad_(True)
    B = B0.clone().requires_grad_(True)
    C = C0.clone().requires_grad_(True)
    D = D0.clone().requires_grad_(True)
    dt_bias = dt_bias0.clone().requires_grad_(True)
    out_cached = triton_mamba2_chunk_scan(
        x, dt, A, B, C, chunk_size, D, dt_bias, None, True, (0.0, float("inf")), False, seq_idx=seq_idx
    )
    in_bwd = True
    out_cached.backward(dout)
    in_bwd = False
    grads_cached = (x.grad, dt.grad, A.grad, B.grad, C.grad, D.grad, dt_bias.grad)

    assert bwd_calls == {"build_m": 0, "pack_bc": 0, "scale_x": 0}, f"Unexpected backward recomputes: {bwd_calls}"
    assert torch.equal(out_cached.detach(), out_recomp)
    for idx, (gc, gr) in enumerate(zip(grads_cached, grads_recomp, strict=True)):
        assert torch.equal(gc, gr), f"Gradient {idx} not bit-identical with SSD fwd cache"


def test_adamw_bf16_defer_grad_divide_bit_exact():
    torch.manual_seed(17)
    p_ref = nn.Parameter(torch.randn(16, 32, dtype=torch.bfloat16))
    p_def = nn.Parameter(p_ref.detach().clone())
    opt_ref = AdamWBF16(decay_groups([("expert.up", p_ref)], [], 0.0), lr=5e-4, use_triton=False)
    opt_def = AdamWBF16(decay_groups([("expert.up", p_def)], [], 0.0), lr=5e-4, use_triton=False)
    for step in range(4):
        g = torch.randn_like(p_ref) * (0.5 + step * 0.25)
        p_ref.grad = g.clone()
        p_ref.grad.div_(8)
        p_def.grad = g.clone()
        scale = torch.tensor(0.75, dtype=torch.float32)
        opt_ref.defer_grad_scale(scale)
        opt_def.defer_grad_scale(scale)
        opt_def.defer_grad_divide([p_def], 8)
        opt_ref.step()
        opt_def.step()
        assert torch.equal(p_ref.data, p_def.data)
        assert torch.equal(opt_ref.state[p_ref]["exp_avg"], opt_def.state[p_def]["exp_avg"])
        assert torch.equal(opt_ref.state[p_ref]["exp_avg_sq"], opt_def.state[p_def]["exp_avg_sq"])


def test_head_logprobs_multi_rank_skips_nonzero_sync(monkeypatch):
    hidden = torch.randn(512, 32, dtype=torch.bfloat16)
    targets = torch.randint(0, 64, (512,))
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    assert _should_compact_zero_grad_rows(True, 512, targets, [], hidden) is False
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    assert _should_compact_zero_grad_rows(True, 512, targets, [], hidden) is True


def test_live_named_parameters_tracks_slot_swaps():
    m = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    trainer = SimpleNamespace(model=m, _top_level_model=lambda: m)
    assert [n for n, _ in live_named_parameters(trainer)] == ["0.weight", "1.weight"]
    swapped = nn.Parameter(torch.zeros(4, 4))
    m[0].weight = swapped
    assert live_named_parameters(trainer)[0][1] is swapped


def _gloo_wave10b_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        # 1. Verify sync_free_all_gather 256-tok bucketing + int32 expert unpacking.
        assert bucket_sync_free_tokens(4317, max_tokens=8192) == 4352
        x = torch.full((4, 8), float(rank + 1), dtype=torch.bfloat16, requires_grad=True)
        experts = torch.tensor([[0, 1], [2, 3], [0, 3], [1, 2]], dtype=torch.long)
        weights = torch.full((4, 2), 0.5, dtype=torch.bfloat16, requires_grad=True)
        all_x, all_experts, all_weights = sync_free_all_gather(x, experts, weights, dist.group.WORLD, world_size)
        assert all_experts.dtype == torch.int32
        assert torch.equal(all_experts[:4], experts.to(torch.int32))
        assert all_x.shape == (world_size * 4, 8)
        assert all_weights.shape == (world_size * 4, 2)

        # 2. Verify gloo host mirror world_sums.
        assert host_group(dist.group.WORLD) is dist.group.WORLD
        assert world_sums([rank + 1, 10]) == [float(sum(range(1, world_size + 1))), float(10 * world_size)]

        # 3. Verify ReplicatedNonExpertDDP persistent flat comm buffer reuses one slab and averages grads identically.
        class _ToyBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False, dtype=torch.bfloat16) for _ in range(4)])

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    h = layer(h)
                return h

        torch.manual_seed(0)
        model = _ToyBackbone()
        ddp = ReplicatedNonExpertDDP(model, dp_group=dist.group.WORLD, layers_per_bucket=2)
        first_slab_ptr: int | None = None
        for step in range(3):
            for p in model.parameters():
                p.grad = None
            inp = torch.full((2, 8), float(rank + 1 + step), dtype=torch.bfloat16)
            loss = model(inp).float().sum()
            loss.backward()
            ddp.finish_backward()
            slab = ddp._comm_bufs[(torch.device("cpu"), torch.bfloat16)]
            if first_slab_ptr is None:
                first_slab_ptr = slab.data_ptr()
            else:
                assert slab.data_ptr() == first_slab_ptr, "Persistent comm slab must be reused without reallocation"
            # Verify grads match across both ranks bit-for-bit after DDP AVG.
            for p in model.parameters():
                assert p.grad is not None
                ref = p.grad.clone()
                dist.broadcast(ref, src=0)
                assert torch.equal(p.grad, ref)
    finally:
        dist.destroy_process_group()


def test_wave10b_two_rank_gloo_persistent_ddp_and_sync_free():
    port = _free_port()
    mp.spawn(_gloo_wave10b_worker, args=(2, port), nprocs=2, join=True)
