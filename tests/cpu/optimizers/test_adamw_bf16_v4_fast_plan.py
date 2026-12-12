#!/usr/bin/env python
"""Tests for the 128-bit streaming ``_adam_bf16_sr_v4_kernel`` (Hopper + Blackwell 0-spill),
``_PinnedTableRing``, and ``_FastStepPlan`` (including ``SR_DIM0_SHARDS_ATTR`` shard views,
deferred gradient divide, and unused ``p.grad is None`` parameters)."""

import os
import re
import subprocess
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import triton
import triton.backends.nvidia as triton_nvidia
from torch.distributed.tensor import DTensor, Shard, init_device_mesh
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _ADAM_V4_MAX_REGISTERS,
    _ADAM_V4_NUM_WARPS,
    _BLOCKS_PER_PROGRAM,
    _MAX_TENSORS_PER_LAUNCH,
    _ROLE_ROWS,
    _ROW_FIRST_PROGRAM,
    _ROW_NUMEL,
    _ROW_SEED,
    AdamWBF16,
    _adam_bf16_sr_v4_kernel,
    _build_fast_step_plan,
    _tensors_per_launch,
    _try_fast_step,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE, SR_DIM0_SHARDS_ATTR
from tests.common.repo import probe_findings

_V4_PARITY_MARKER = "ADAM_V4_PARITY:"
_V4_PARITY_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.optimizers.adamw_bf16 import (
    _BLOCKS_PER_PROGRAM,
    _adam_bf16_sr_kernel,
    _adam_bf16_sr_v4_kernel,
    _divisibility,
    _FusedUpdate,
    _launch_tables,
    _specialization,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE

findings = []
torch.manual_seed(17)
hparams = (0.9, 0.999, 1e-3 / 0.1, (1.0 - 0.999) ** 0.5, 1e-8, 1.0 - 1e-4, 0.1, 0.001)
for has_scale in (False, True):
    for has_skip in (False, True):
        for skip_val in ((False, True) if has_skip else (False,)):
            shapes = [(64,), (2048,), (1040,)]
            p_a = [torch.randn(s, dtype=torch.bfloat16) for s in shapes]
            g_a = [torch.randn(s, dtype=torch.bfloat16) * 0.1 for s in shapes]
            ea_a = [torch.randn(s, dtype=torch.bfloat16) * 0.01 for s in shapes]
            easq_a = [torch.rand(s, dtype=torch.bfloat16) * 0.01 for s in shapes]
            p_b = [t.clone() for t in p_a]
            g_b = [t.clone() for t in g_a]
            ea_b = [t.clone() for t in ea_a]
            easq_b = [t.clone() for t in easq_a]

            upd_a = [
                _FusedUpdate(p, (p, g, ea, easq), hparams, 100 + i, _divisibility((p, g, ea, easq)))
                for i, (p, g, ea, easq) in enumerate(zip(p_a, g_a, ea_a, easq_a, strict=True))
            ]
            upd_b = [
                _FusedUpdate(p, (p, g, ea, easq), hparams, 100 + i, _divisibility((p, g, ea, easq)))
                for i, (p, g, ea, easq) in enumerate(zip(p_b, g_b, ea_b, easq_b, strict=True))
            ]
            idx_a, hp_a, nprog = _launch_tables(upd_a)
            idx_b, hp_b, _ = _launch_tables(upd_b)
            scale = torch.tensor(0.375, dtype=torch.float32) if has_scale else g_a[0]
            skip = torch.tensor(skip_val, dtype=torch.bool) if has_skip else g_a[0]
            spec = _specialization(u.divisible for u in upd_a)
            _adam_bf16_sr_kernel[(nprog,)](
                p_a[0], g_a[0], ea_a[0], easq_a[0], idx_a, hp_a, len(upd_a), scale, skip,
                HAS_GRAD_SCALE=has_scale, HAS_SKIP=has_skip, TABLE_SIZE=4,
                BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM, BLOCK_SIZE=SR_BLOCK_SIZE, **spec,
            )
            _adam_bf16_sr_v4_kernel[(nprog,)](
                p_b[0], g_b[0], ea_b[0], easq_b[0], idx_b, hp_b, len(upd_b), scale, skip,
                HAS_GRAD_SCALE=has_scale, HAS_SKIP=has_skip, TABLE_SIZE=4,
                BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM, BLOCK_SIZE=SR_BLOCK_SIZE, **spec,
            )
            for i in range(len(shapes)):
                for role, a, b in (("p", p_a[i], p_b[i]), ("ea", ea_a[i], ea_b[i]), ("easq", easq_a[i], easq_b[i])):
                    if not torch.equal(a, b):
                        findings.append(f"sc={{has_scale}} sk={{has_skip}}/{{skip_val}} idx={{i}} {{role}} mismatch")
print({_V4_PARITY_MARKER!r} + "|".join(findings))
"""


def test_adam_bf16_sr_v4_kernel_matches_baseline_interpreted():
    assert probe_findings(_V4_PARITY_PROBE, _V4_PARITY_MARKER) == []


@pytest.mark.parametrize("arch", [90, 100, 103], ids=["sm90a", "sm100a", "sm103a"])
@pytest.mark.parametrize(("has_scale", "has_skip"), [(True, True), (False, False)], ids=["scale_skip", "plain"])
def test_adam_bf16_sr_v4_kernel_ptx_v4_and_zero_spills(arch, has_scale, has_skip):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires TRITON_INTERPRET=0")
    target = GPUTarget("cuda", arch, 32)
    sig = {
        "p_base": "*bf16",
        "grad_base": "*bf16",
        "ea_base": "*bf16",
        "easq_base": "*bf16",
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": "*fp32" if has_scale else "*bf16",
        "skip_ptr": "*i1",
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
    cx = {
        "HAS_GRAD_SCALE": has_scale,
        "HAS_SKIP": has_skip,
        "NUMEL_DIVISIBLE": True,
        "P_ALIGNED": True,
        "GRAD_ALIGNED": True,
        "EA_ALIGNED": True,
        "EASQ_ALIGNED": True,
        "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH if arch >= 90 else 1,
        "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": SR_BLOCK_SIZE,
    }
    divisible_args = ("p_base", "grad_base", "ea_base", "easq_base", "index_table", "hparam_table", "grad_scale_ptr")
    attrs = {(_adam_bf16_sr_v4_kernel.arg_names.index(k),): [["tt.divisibility", 16]] for k in divisible_args}
    asm = triton.compile(
        ASTSource(fn=_adam_bf16_sr_v4_kernel, signature=sig, constexprs=cx, attrs=attrs),
        target=target,
        options={"num_warps": _ADAM_V4_NUM_WARPS, "maxnreg": _ADAM_V4_MAX_REGISTERS},
    ).asm
    ptx = asm["ptx"]
    assert len(re.findall(r"ld\.global\.[\w.:]*L1::evict_first[\w.:]*v4\.b32", ptx)) == 4
    assert len(re.findall(r"st\.global\.[\w.:]*L1::evict_first[\w.:]*v4\.b32", ptx)) == 3
    assert len(re.findall(r"(?:ld|st)\.global\.[\w.:]*v2\.b32", ptx)) == 0

    nv_bin = os.path.join(os.path.dirname(triton_nvidia.__file__), "bin")
    ptxas_bin = os.path.join(nv_bin, "ptxas-blackwell" if arch >= 100 else "ptxas")
    if os.path.exists(ptxas_bin):
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as f:
            f.write(ptx)
            f.flush()
            res = subprocess.run(
                [ptxas_bin, "-v", f"-arch=sm_{arch}a", f.name, "-o", "/dev/null"],
                capture_output=True,
                text=True,
                check=True,
            )
        assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr, res.stderr


def test_fast_step_plan_matches_general_path_with_sr_shards_divided_and_no_grad(monkeypatch):
    """Covers ReplicatedNonExpertDDP (SR_DIM0_SHARDS_ATTR=2, even + odd rows, chunk starting at shard 1),
    EP expert defer_grad_divide, and unused multimodal tower params (p.grad is None)."""
    _tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(adamw_bf16, "_MAX_TENSORS_PER_LAUNCH", 2)  # force multi-chunk wrap onto shard 1!
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

    recorded_fast: list[tuple] = []
    recorded_ref: list[tuple] = []
    sink = recorded_ref

    def _capture_launch(
        p_base,
        g_base,
        ea_base,
        easq_base,
        num_tensors,
        index,
        hparams,
        num_programs,
        grad_scale,
        skip,
        table_size,
        spec,
    ):
        sink.append(
            (
                p_base.data_ptr(),
                g_base.data_ptr(),
                ea_base.data_ptr(),
                easq_base.data_ptr(),
                num_tensors,
                index.clone(),
                hparams.clone(),
                num_programs,
                None if grad_scale is None else float(grad_scale.item()),
                skip,
                table_size,
                dict(spec),
            )
        )

    monkeypatch.setattr(adamw_bf16, "_launch_fused_tensors", _capture_launch)

    try:
        # Build two identical parameter sets (ref runs general path, fast runs _FastStepPlan).
        def _make_model():
            # Undivided non-expert replicated params (1-row aligned param shifts shard alignment so chunk 1 starts
            # on shard view 1 of p_even; plus even rows, odd rows, and 1-element scalar).
            p_one = nn.Parameter(torch.zeros(1, 16, dtype=torch.bfloat16))
            p_even = nn.Parameter(torch.zeros(4, 16, dtype=torch.bfloat16))
            p_odd = nn.Parameter(torch.zeros(7, 16, dtype=torch.bfloat16))
            p_mid = nn.Parameter(torch.zeros(6, 16, dtype=torch.bfloat16))
            p_scalar = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            for p in (p_one, p_even, p_odd, p_mid, p_scalar):
                setattr(p, SR_DIM0_SHARDS_ATTR, 2)
            # Divided EP expert params (no SR_DIM0_SHARDS_ATTR).
            p_exp0 = nn.Parameter(torch.zeros(8, 16, dtype=torch.bfloat16))
            p_exp1 = nn.Parameter(torch.zeros(8, 16, dtype=torch.bfloat16))
            # Unused multimodal tower param (p.grad stays None).
            p_vision = nn.Parameter(torch.zeros(4, 16, dtype=torch.bfloat16))
            groups = [
                {
                    "params": [p_one, p_even, p_odd, p_mid, p_exp0, p_vision],
                    "param_names": ["l0.one", "l0.even", "l0.odd", "l0.mid", "l0.exp0", "vision.w"],
                    "weight_decay": 0.1,
                },
                {
                    "params": [p_scalar, p_exp1],
                    "param_names": ["l0.scalar", "l0.exp1"],
                    "weight_decay": 0.0,
                },
            ]
            opt = AdamWBF16(groups, lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
            return opt, [p_one, p_even, p_odd, p_mid, p_scalar, p_exp0, p_exp1, p_vision]

        opt_ref, params_ref = _make_model()
        opt_fast, params_fast = _make_model()
        # Keep exact same storage addresses? No — compare relative offsets, numels, seeds, hparams, scales!

        def _assign_grads(params, step_idx):
            torch.manual_seed(50 + step_idx)
            for p in params[:-1]:  # leave vision.w grad=None
                p.grad = torch.randn_like(p)
            params[-1].grad = None

        # Step 1 initializes state on both via general path.
        _assign_grads(params_ref, 1)
        _assign_grads(params_fast, 1)
        opt_ref.defer_grad_divide([params_ref[5], params_ref[6]], 2)
        opt_fast.defer_grad_divide([params_fast[5], params_fast[6]], 2)
        sink = recorded_ref
        opt_ref.step()
        sink = recorded_fast
        opt_fast.step()

        # Build fast plan on opt_fast for steps 2 and 3 (also verify a chunk starts at shard 1!).
        divided_fast = frozenset({id(params_fast[5]), id(params_fast[6])})
        plan = _build_fast_step_plan(opt_fast, divided_fast)
        assert plan is not None
        assert len(plan.no_grad_params) == 1
        assert plan.has_divided
        assert any(c.first_elem_off > 0 for c in plan.chunks), "expected a chunk starting on shard view 1"

        for step_idx, lr_val, gscale in ((2, 1e-3, None), (3, 5e-4, torch.tensor(0.25))):
            for g in opt_ref.param_groups:
                g["lr"] = lr_val
            for g in opt_fast.param_groups:
                g["lr"] = lr_val
            _assign_grads(params_ref, step_idx)
            _assign_grads(params_fast, step_idx)
            opt_ref.defer_grad_divide([params_ref[5], params_ref[6]], 2)
            if gscale is not None:
                opt_ref.defer_grad_scale(gscale)

            recorded_ref.clear()
            sink = recorded_ref
            opt_ref.step()

            recorded_fast.clear()
            sink = recorded_fast
            ok = _try_fast_step(opt_fast, plan, gscale, divided_fast, 2, None)
            assert ok is True

            assert len(recorded_fast) == len(recorded_ref)

            # Match launches by (num_tensors, num_programs, grad_scale, seeds_tuple).
            def _sig(entries):
                return sorted(
                    (
                        e[4],
                        e[7],
                        (e[8] is not None, e[8] or 0.0),
                        e[10],
                        tuple(sorted(e[11].items())),
                        tuple(e[5][_ROW_FIRST_PROGRAM.value].tolist()),
                        tuple(e[5][_ROW_NUMEL.value].tolist()),
                        tuple(e[5][_ROW_SEED.value].tolist()),
                        tuple(round(v, 7) for v in e[6].flatten().tolist()),
                    )
                    for e in entries
                )

            assert _sig(recorded_fast) == _sig(recorded_ref), f"step {step_idx} launch tables diverged"
            # Also verify every role row offset in fast launches is element-aligned with zero-offset base column 0.
            for entry in recorded_fast:
                idx_tbl = entry[5]
                for row in _ROLE_ROWS:
                    assert idx_tbl[row, 0].item() == 0
            # Verify every param's step counter (including vision.w with grad=None!) incremented identically.
            assert [opt_fast.state[p]["step"] for p in params_fast] == [opt_ref.state[p]["step"] for p in params_ref]
            assert opt_fast.state[params_fast[-1]]["step"] == step_idx

        # Verify clean fallback without mutating state["step"] when a vision param gets a grad or divided changes.
        steps_before = [opt_fast.state[p]["step"] for p in params_fast]
        params_fast[-1].grad = torch.ones_like(params_fast[-1])
        assert _try_fast_step(opt_fast, plan, None, divided_fast, 2, None) is False
        assert [opt_fast.state[p]["step"] for p in params_fast] == steps_before

        params_fast[-1].grad = None
        assert _try_fast_step(opt_fast, plan, None, frozenset(), 1, None) is False
        assert [opt_fast.state[p]["step"] for p in params_fast] == steps_before

        setattr(params_fast[0], SR_DIM0_SHARDS_ATTR, 1)
        assert _try_fast_step(opt_fast, plan, None, divided_fast, 2, None) is False
        assert [opt_fast.state[p]["step"] for p in params_fast] == steps_before
    finally:
        _tensors_per_launch.cache_clear()


def test_fast_step_plan_supports_fsdp2_dtensor_shards_and_empty_rank_shard(monkeypatch):
    """FSDP2 ``SHARD_GRAD_OP`` wraps non-expert parameters in ``DTensor`` (including empty local shards on
    rank 1 for 1-element ``layer_scalar`` parameters) beside plain EP expert parameters and unused vision
    ``DTensor``s. ``_FastStepPlan`` must build and match the general ``AdamWBF16.step()`` path bit-for-bit."""
    _tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(adamw_bf16, "_MAX_TENSORS_PER_LAUNCH", 4)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

    recorded_fast: list[tuple] = []
    recorded_ref: list[tuple] = []
    sink = recorded_ref

    def _capture_launch(
        p_base,
        g_base,
        ea_base,
        easq_base,
        num_tensors,
        index,
        hparams,
        num_programs,
        grad_scale,
        skip,
        table_size,
        spec,
    ):
        sink.append(
            (
                num_tensors,
                num_programs,
                None if grad_scale is None else float(grad_scale.item()),
                table_size,
                tuple(sorted(spec.items())),
                tuple(index[_ROW_FIRST_PROGRAM.value].tolist()),
                tuple(index[_ROW_NUMEL.value].tolist()),
                tuple(index[_ROW_SEED.value].tolist()),
                tuple(round(v, 7) for v in hparams.flatten().tolist()),
            )
        )

    monkeypatch.setattr(adamw_bf16, "_launch_fused_tensors", _capture_launch)

    started_pg = not dist.is_initialized()
    if started_pg:
        with tempfile.NamedTemporaryFile() as f:
            dist.init_process_group("gloo", init_method=f"file://{f.name}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))

        def _make_fsdp_opt():
            p_dt = nn.Parameter(
                DTensor.from_local(torch.zeros(4, 16, dtype=torch.bfloat16), mesh, [Shard(0)], run_check=False)
            )
            # Simulates rank 1's empty local shard of a 1-element layer_scalar under FSDP2 Shard(0).
            p_empty_dt = nn.Parameter(
                DTensor.from_local(
                    torch.zeros(0, dtype=torch.bfloat16),
                    mesh,
                    [Shard(0)],
                    shape=torch.Size([1]),
                    stride=(1,),
                    run_check=False,
                )
            )
            p_exp = nn.Parameter(torch.zeros(8, 16, dtype=torch.bfloat16))
            p_vision_dt = nn.Parameter(
                DTensor.from_local(torch.zeros(4, 16, dtype=torch.bfloat16), mesh, [Shard(0)], run_check=False)
            )
            groups = [
                {
                    "params": [p_dt, p_empty_dt, p_exp, p_vision_dt],
                    "param_names": ["l0.q", "l0.layer_scalar", "l0.exp0", "vision.w"],
                    "weight_decay": 0.1,
                }
            ]
            return AdamWBF16(groups, lr=1e-3, betas=(0.9, 0.95), eps=1e-8), [p_dt, p_empty_dt, p_exp, p_vision_dt]

        opt_ref, params_ref = _make_fsdp_opt()
        opt_fast, params_fast = _make_fsdp_opt()

        def _set_grads(params, step_idx):
            torch.manual_seed(700 + step_idx)
            params[0].grad = DTensor.from_local(
                torch.randn(4, 16, dtype=torch.bfloat16), mesh, [Shard(0)], run_check=False
            )
            params[1].grad = DTensor.from_local(
                torch.zeros(0, dtype=torch.bfloat16),
                mesh,
                [Shard(0)],
                shape=torch.Size([1]),
                stride=(1,),
                run_check=False,
            )
            params[2].grad = torch.randn(8, 16, dtype=torch.bfloat16)
            params[3].grad = None

        # Step 1 initializes optimizer state via general path.
        _set_grads(params_ref, 1)
        _set_grads(params_fast, 1)
        opt_ref.defer_grad_divide([params_ref[2]], 2)
        opt_fast.defer_grad_divide([params_fast[2]], 2)
        sink = recorded_ref
        opt_ref.step()
        sink = recorded_fast
        opt_fast.step()

        divided_fast = frozenset({id(params_fast[2])})
        plan = _build_fast_step_plan(opt_fast, divided_fast)
        assert plan is not None, "FSDP2 DTensor + empty rank shard + EP expert must build _FastStepPlan"
        assert len(plan.no_grad_params) == 1
        assert len(plan.active_params) == 3

        _set_grads(params_ref, 2)
        _set_grads(params_fast, 2)
        opt_ref.defer_grad_divide([params_ref[2]], 2)
        gscale = torch.tensor(0.5, dtype=torch.float32)
        opt_ref.defer_grad_scale(gscale)

        recorded_ref.clear()
        sink = recorded_ref
        opt_ref.step()

        recorded_fast.clear()
        sink = recorded_fast
        assert _try_fast_step(opt_fast, plan, gscale, divided_fast, 2, None) is True
        assert sorted(recorded_fast) == sorted(recorded_ref)
        assert [opt_fast.state[p]["step"] for p in params_fast] == [2, 2, 2, 2]
    finally:
        _tensors_per_launch.cache_clear()
        if started_pg and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
