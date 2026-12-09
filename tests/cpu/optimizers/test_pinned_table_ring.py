#!/usr/bin/env python
"""Unit tests for the reusable 1D-flat pinned host/device table staging rings in AdamWBF16 and grad_norm."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

import pytest
import torch

from halo.kernels import grad_norm
from halo.optimizers import adamw_bf16


def _fake_empty_factory(alloc_count: list[int]):
    real_empty = torch.empty

    def fake_empty(*args, **kwargs):
        alloc_count[0] += 1
        kwargs.pop("pin_memory", None)
        kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    return fake_empty


def test_pinned_table_ring_is_contiguous_and_reuses_slots(monkeypatch):
    allocs = [0]
    monkeypatch.setattr(torch, "empty", _fake_empty_factory(allocs))
    ring = adamw_bf16._PinnedTableRing(rows=7, dtype=torch.int64)
    fake_dev = torch.device("cuda", 0)

    seen_ptrs = []
    for step in range(adamw_bf16._TABLE_RING_SLOTS * 2):
        # cols=35 < cap=64 must still return a strictly C-contiguous (7, 35) view!
        table = torch.arange(7 * 35, dtype=torch.int64).reshape(7, 35) + step * 1000
        out = ring.stage(table, fake_dev)
        assert out.shape == (7, 35)
        assert out.is_contiguous()
        assert out.stride() == (35, 1)
        assert torch.equal(out, table)
        seen_ptrs.append(out.data_ptr())

    # Allocated once (16 host + 16 dev = 32), never re-allocated on subsequent steps.
    assert allocs[0] == adamw_bf16._TABLE_RING_SLOTS * 2
    assert len(set(seen_ptrs[: adamw_bf16._TABLE_RING_SLOTS])) == adamw_bf16._TABLE_RING_SLOTS
    assert seen_ptrs[0] == seen_ptrs[adamw_bf16._TABLE_RING_SLOTS]


def test_grad_norm_stage_index_is_contiguous_and_reuses_slots(monkeypatch):
    allocs = [0]
    monkeypatch.setattr(torch, "empty", _fake_empty_factory(allocs))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(grad_norm, "_INDEX_RING", {})
    fake_dev = torch.device("cuda", 0)

    seen_ptrs = []
    for step in range(grad_norm._RING_SLOTS * 2):
        table = torch.arange(3 * 130, dtype=torch.int64).reshape(3, 130) + step * 1000
        out = grad_norm._stage_index(table, fake_dev)
        assert out.shape == (3, 130)
        assert out.is_contiguous()
        assert out.stride() == (130, 1)
        assert torch.equal(out, table)
        seen_ptrs.append(out.data_ptr())

    assert allocs[0] == grad_norm._RING_SLOTS * 2
    assert len(set(seen_ptrs[: grad_norm._RING_SLOTS])) == grad_norm._RING_SLOTS
    assert seen_ptrs[0] == seen_ptrs[grad_norm._RING_SLOTS]


def test_fast_step_plan_matches_launch_tables_and_invalidates_cleanly(monkeypatch):
    """Cached _FastStepPlan emits bit-identical index/hparams tables across steps and falls back on grad=None."""
    torch.manual_seed(0)
    p0 = torch.nn.Parameter(torch.randn(128, dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.randn(256, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
    groups = [
        {"params": [p0, p1], "param_names": ["w0", "w1"], "weight_decay": 0.01},
        {"params": [p2], "param_names": ["b0"], "weight_decay": 0.0},
    ]
    opt = adamw_bf16.AdamWBF16(groups, lr=1e-3, betas=(0.9, 0.99), eps=1e-8)
    for p in (p0, p1, p2):
        opt.state[p] = {"step": 1, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
        p.grad = torch.randn_like(p)

    # Mock CUDA predicates on CPU tensors so we exercise _build_fast_step_plan + _try_fast_step directly.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda dev: 256)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: self)

    launched: list[tuple[torch.Tensor, torch.Tensor, int]] = []

    def _capture_launch(p, g, ea, easq, n, index, hparams, num_programs, grad_scale, skip, table_size, spec):
        launched.append((index.clone(), hparams.clone(), num_programs))

    monkeypatch.setattr(adamw_bf16, "_launch_fused_tensors", _capture_launch)

    plan = adamw_bf16._build_fast_step_plan(opt)
    assert plan is not None and len(plan.chunks) == 1

    # Compare against reference _launch_tables for 3 steps!
    for step in (2, 3, 4):
        for p in (p0, p1, p2):
            p.grad = torch.randn_like(p)
        expected_updates = []
        for g in opt.param_groups:
            hp = adamw_bf16._fused_hparams(g, step)
            for p, name in zip(g["params"], g["param_names"], strict=True):
                st = {"step": step, "exp_avg": opt.state[p]["exp_avg"], "exp_avg_sq": opt.state[p]["exp_avg_sq"]}
                expected_updates.append(adamw_bf16._fused_update(p, name, st, g, hp))
        ref_idx, ref_hp, ref_progs = adamw_bf16._launch_tables(expected_updates)

        launched.clear()
        assert adamw_bf16._try_fast_step(opt, plan, grad_scale=None, skip=None) is True
        assert len(launched) == 1
        got_idx, got_hp, got_progs = launched[0]
        assert got_progs == ref_progs
        assert torch.equal(got_idx, ref_idx)
        assert torch.equal(got_hp, ref_hp)
        assert all(opt.state[p]["step"] == step for p in (p0, p1, p2))

    # Invalidation: grad becomes None -> returns False without mutating step counters!
    p1.grad = None
    assert adamw_bf16._try_fast_step(opt, plan, grad_scale=None, skip=None) is False
    assert all(opt.state[p]["step"] == 4 for p in (p0, p1, p2))


@pytest.mark.parametrize("has_scale", [False, True])
@pytest.mark.parametrize("has_skip", [False, True])
def test_adam_bf16_sr_v4_kernel_sm90a_v4_streaming_zero_spills(has_scale: bool, has_skip: bool):
    """Hopper 128-bit streaming variant compiles 7 v4.b32 L1::evict_first ops with 0 B spills."""
    import triton  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
    if not os.path.exists(ptxas):
        pytest.skip("bundled ptxas unavailable in this CPU container")

    sig = {
        "p_base": "*bf16",
        "grad_base": "*bf16",
        "ea_base": "*bf16",
        "easq_base": "*bf16",
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": "*fp32" if has_scale else "*bf16",
        "skip_ptr": "*i1" if has_skip else "*bf16",
        "HAS_GRAD_SCALE": "constexpr",
        "HAS_SKIP": "constexpr",
        "NUMEL_DIVISIBLE": "constexpr",
        "P_ALIGNED": "constexpr",
        "GRAD_ALIGNED": "constexpr",
        "EA_ALIGNED": "constexpr",
        "EASQ_ALIGNED": "constexpr",
        "TABLE_SIZE": "constexpr",
        "BLOCKS_PER_PROGRAM": "constexpr",
        "BLOCK_SIZE": "constexpr",
    }
    constexprs = {
        "HAS_GRAD_SCALE": has_scale,
        "HAS_SKIP": has_skip,
        "NUMEL_DIVISIBLE": True,
        "P_ALIGNED": True,
        "GRAD_ALIGNED": True,
        "EA_ALIGNED": True,
        "EASQ_ALIGNED": True,
        "TABLE_SIZE": 256,
        "BLOCKS_PER_PROGRAM": adamw_bf16._BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": adamw_bf16.SR_BLOCK_SIZE,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 5, 7, 8)}
    ptx = triton.compile(
        ASTSource(fn=adamw_bf16._adam_bf16_sr_v4_kernel, signature=sig, constexprs=constexprs, attrs=attrs),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": adamw_bf16._ADAM_V4_NUM_WARPS, "maxnreg": adamw_bf16._ADAM_V4_MAX_REGISTERS},
    ).asm["ptx"]
    assert len(re.findall(r"ld\.global\.L1::evict_first\.L2::cache_hint\.v4\.b32", ptx)) == 4
    assert len(re.findall(r"st\.global\.L1::evict_first\.L2::cache_hint\.v4\.b32", ptx)) == 3
    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as f:
        f.write(ptx)
        f.flush()
        out = subprocess.run([ptxas, "-v", "-arch=sm_90a", f.name, "-o", "/dev/null"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "0 bytes spill stores, 0 bytes spill loads" in out.stderr, out.stderr


def test_adam_bf16_sr_v4_kernel_matches_baseline_interpreted():
    """Run both kernels under TRITON_INTERPRET=1 in a clean subprocess and assert bit-for-bit equality."""
    code = """
import torch
from halo.optimizers import adamw_bf16 as a

torch.manual_seed(7)
n = 1536
p1 = torch.randn(n, dtype=torch.bfloat16)
g = torch.randn(n, dtype=torch.bfloat16)
ea1 = torch.randn(n, dtype=torch.bfloat16) * 0.1
easq1 = torch.rand(n, dtype=torch.bfloat16) * 0.01
p2, ea2, easq2 = p1.clone(), ea1.clone(), easq1.clone()
scale = torch.tensor(0.37, dtype=torch.float32)
skip = torch.tensor(False, dtype=torch.bool)
hp = a._fused_hparams({'lr': 1e-3, 'betas': (0.9, 0.999), 'eps': 1e-8, 'weight_decay': 0.01}, 3)
index = torch.tensor([[0], [n], [123456], [0], [0], [0], [0]], dtype=torch.int64)
hparams = torch.tensor([[x] for x in hp], dtype=torch.float32)
kw = dict(HAS_GRAD_SCALE=True, HAS_SKIP=True, NUMEL_DIVISIBLE=True, P_ALIGNED=True, GRAD_ALIGNED=True,
          EA_ALIGNED=True, EASQ_ALIGNED=True, TABLE_SIZE=1, BLOCKS_PER_PROGRAM=16, BLOCK_SIZE=a.SR_BLOCK_SIZE)
a._adam_bf16_sr_kernel[(1,)](p1, g, ea1, easq1, index, hparams, 1, scale, skip, **kw)
a._adam_bf16_sr_v4_kernel[(1,)](p2, g, ea2, easq2, index, hparams, 1, scale, skip, **kw)
assert torch.equal(p1, p2), 'p mismatch'
assert torch.equal(ea1, ea2), 'ea mismatch'
assert torch.equal(easq1, easq2), 'easq mismatch'
print('OK')
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if proc.returncode != 0 and "triton" in proc.stderr.lower() and "No module named" in proc.stderr:
        pytest.skip("triton unavailable")
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stderr
