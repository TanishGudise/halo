#!/usr/bin/env python
"""The fused fp32 AdamWBF16 step: which params take it, the host scalars it reads, the arithmetic it compiles to on
sm_90, sm_100 and sm_103, and (in a fresh process, since ``TRITON_INTERPRET`` is read at kernel definition) its writes
against the eager step's."""

import re
import struct

import numpy as np
import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _ADAM_FP32_MAX_REGISTERS,
    _ADAM_NUM_WARPS,
    _BLOCKS_PER_PROGRAM,
    _MAX_TENSORS_PER_LAUNCH,
    _ROW_INV_BC2_SQRT,
    _ROW_NEG_STEP_SIZE,
    AdamWBF16,
    _adam_fp32_kernel,
    _fused_fp32_update,
    _launch_tables,
    _step_hparams,
    _tensors_per_launch,
    _write_aten_reciprocals,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE
from tests.common.adamw_fp32_reference import INTERPRETER_ULPS, CudaParameter
from tests.common.repo import probe_findings

_MARKER = "FUSED_FP32_ADAMW_MISMATCHES:"


def _probe(exact: bool, max_ulps: int) -> str:
    return f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
torch.cuda.get_device_capability = lambda device=None: (10, 0)
torch.Tensor.pin_memory = lambda self: self
from tests.common.adamw_fp32_reference import CudaParameter, fp32_step_mismatches
print({_MARKER!r} + "|".join(
    fp32_step_mismatches("cpu", exact={exact}, max_ulps={max_ulps}, parameter_cls=CudaParameter)
))
"""


_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
_FLOAT_OP = re.compile(
    r"^\s*(?:@%p\d+\s+)?((?:fma|mul|add|sub|div|sqrt|rcp|cvt|max|min|neg|abs|mad|ex2|lg2)\.[\w.]+)\s"
)
_FP32_KERNEL_SIGNATURE = {
    "p_base": "*fp32",
    "grad_base": "*fp32",
    "ea_base": "*fp32",
    "easq_base": "*fp32",
    "index_table": "*i64",
    "hparam_table": "*fp32",
    "num_tensors": "i32",
    "grad_scale_ptr": "*fp32",
    "skip_ptr": "*i1",
}
_DIVISIBLE = ("p_base", "grad_base", "ea_base", "easq_base", "index_table", "hparam_table")


@pytest.fixture
def capability(monkeypatch):
    _tensors_per_launch.cache_clear()
    yield lambda major_minor: monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    _tensors_per_launch.cache_clear()


def test_fused_fp32_step_matches_eager_bit_for_bit_where_products_are_exact():
    findings = probe_findings(_probe(exact=True, max_ulps=0), _MARKER)
    assert not findings, findings


def test_fused_fp32_step_tracks_eager_under_the_interpreters_split_fma():
    findings = probe_findings(_probe(exact=False, max_ulps=INTERPRETER_ULPS), _MARKER)
    assert not findings, findings


def test_the_reciprocal_row_takes_atens_own_quotient():
    """Runs of equal divisors, as two param groups at different steps give: each column gets ATen's 1 / divisor, and
    no other row moves."""
    divisors = [(1.0 - 0.999**3) ** 0.5] * 3 + [(1.0 - 0.95**40) ** 0.5] * 2 + [(1.0 - 0.999**3) ** 0.5]
    hparams = torch.arange(8 * len(divisors), dtype=torch.float32).view(8, len(divisors))
    hparams[_ROW_INV_BC2_SQRT.value] = torch.tensor(divisors)
    before = hparams.clone()
    _write_aten_reciprocals(hparams, divisors)
    expected = torch.cat([torch.ones(1) / divisor for divisor in divisors])
    assert torch.equal(hparams[_ROW_INV_BC2_SQRT.value].view(torch.int32), expected.view(torch.int32))
    others = [row for row in range(8) if row != _ROW_INV_BC2_SQRT.value]
    assert torch.equal(hparams[others], before[others])


def test_update_rows_hold_the_rounded_eager_scalars():
    p = torch.zeros(5)
    p.grad = torch.ones(5)
    group = {"lr": 3e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.1}
    state = {"step": 7, "exp_avg": torch.zeros(5), "exp_avg_sq": torch.zeros(5)}
    update = _fused_fp32_update(p, state, group)
    beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, 7)
    _, hparams, _ = _launch_tables([update])
    expected = [beta1, beta2, -step_size, None, eps, wd_factor, 1.0 - beta1, 1.0 - beta2]
    for row, value in enumerate(expected):
        if value is not None:
            assert hparams[row, 0].item() == struct.unpack("f", struct.pack("f", value))[0], row
    assert (_ROW_NEG_STEP_SIZE.value, _ROW_INV_BC2_SQRT.value) == (2, 3)
    # The divisor itself, until the launch writes ATen's multiplier for it on the device.
    assert hparams[_ROW_INV_BC2_SQRT.value, 0].item() == float(np.float32(bc2_sqrt))
    assert update.seed == 0


def test_a_zero_step_keeps_its_sign():
    """-0.0 times a positive quotient adds -0.0, where 0 - 0.0 would add +0.0 and turn a -0.0 weight positive."""
    p = torch.zeros(1)
    p.grad = torch.ones(1)
    update = _fused_fp32_update(
        p,
        {"step": 1, "exp_avg": torch.zeros(1), "exp_avg_sq": torch.zeros(1)},
        {"lr": 0.0, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0},
    )
    _, hparams, _ = _launch_tables([update])
    assert str(hparams[_ROW_NEG_STEP_SIZE.value, 0].item()) == "-0.0"


@pytest.mark.parametrize(
    "build",
    [
        lambda: nn.Parameter(torch.zeros(4, 6).t()),
        lambda: nn.Parameter(torch.zeros(6, dtype=torch.float64)),
    ],
    ids=["non_contiguous", "float64"],
)
def test_params_the_kernel_cannot_take_stay_eager(capability, monkeypatch, build):
    capability((10, 0))
    launches = []
    monkeypatch.setattr(adamw_bf16, "_launch_fused", lambda updates, *_: launches.append(updates[:]))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    p = build()
    reference = nn.Parameter(p.detach().clone())
    p = CudaParameter(p.detach())
    for param, grad in ((p, torch.ones_like(p)), (reference, torch.ones_like(reference))):
        param.grad = grad
    AdamWBF16([("w", p)], lr=1e-2).step()
    AdamWBF16([("w", reference)], lr=1e-2, use_triton=False).step()
    assert not launches
    assert torch.equal(p.detach(), reference.detach())


@pytest.mark.parametrize("major_minor", [(10, 0), (10, 3), (9, 0)], ids=["sm100", "sm103", "sm90"])
def test_fp32_params_take_their_own_fused_launches(capability, monkeypatch, major_minor):
    """Beside bf16 params, under a deferred clip scale and an armed skip flag; every launch is one dtype's, full
    launches go out mid-step, and every fused param's version moves."""
    capability(major_minor)
    launches = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, index, hparams, num_programs, scale, skip, table_size: launches.append(
            (updates[:], scale, skip, table_size)
        ),
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    sizes = [(32, torch.float32)] * 300 + [(32, torch.bfloat16)] * 3 + [(0, torch.float32)] + [(33, torch.float32)] * 2
    params = [CudaParameter(torch.zeros(n, dtype=dtype)) for n, dtype in sizes]
    for p in params:
        p.grad = torch.ones_like(p)
    optimizer = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2)
    versions = [p._version for p in params]
    scale, skip = torch.tensor(0.5), torch.tensor(False)
    optimizer.defer_grad_scale(scale)
    optimizer.skip_next_step_if(skip)
    optimizer.step()

    width = _MAX_TENSORS_PER_LAUNCH if major_minor in {(10, 0), (10, 3)} else 1
    by_index = {id(p): i for i, p in enumerate(params)}
    launched = [[by_index[id(update.param)] for update in updates] for updates, *_ in launches]
    aligned_fp32 = list(range(300))
    if width == 1:
        assert launched == [[i] for i, (n, _) in enumerate(sizes) if n]
    else:
        assert launched == [aligned_fp32[:width], aligned_fp32[width:], [300, 301, 302], [304, 305]]
    for updates, launch_scale, launch_skip, table_size in launches:
        assert len({update.tensors[0].dtype for update in updates}) == 1
        assert torch.equal(launch_scale, scale) and launch_skip is skip
        assert table_size == width
    assert [p._version for p in params] == [v + 1 for v in versions], "every fused param's version moves"


def test_the_fp32_launch_takes_the_fp32_kernel_unfused(capability, monkeypatch):
    capability((10, 0))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    calls = []

    class _Recorder:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append((self.name, kwargs))

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", _Recorder("fp32"))
    monkeypatch.setattr(adamw_bf16, "_adam_bf16_sr_kernel", _Recorder("bf16"))
    params = [CudaParameter(torch.zeros(8)), CudaParameter(torch.zeros(8, dtype=torch.bfloat16))]
    for p in params:
        p.grad = torch.ones_like(p)
    AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-2).step()
    options = dict(calls)
    assert options.keys() == {"fp32", "bf16"}
    assert options["fp32"]["enable_fp_fusion"] is False
    assert options["fp32"]["maxnreg"] == _ADAM_FP32_MAX_REGISTERS
    assert "enable_fp_fusion" not in options["bf16"], "the bf16 launch compiles as before"
    assert (
        options["fp32"]["BLOCK_SIZE"] == SR_BLOCK_SIZE and options["fp32"]["BLOCKS_PER_PROGRAM"] == _BLOCKS_PER_PROGRAM
    )


def _fp32_ptx(target: GPUTarget, *, scale: bool, skip: bool, aligned: bool) -> str:
    names = _adam_fp32_kernel.arg_names
    divisible = _DIVISIBLE if aligned else ("index_table", "hparam_table")
    attrs = {(names.index(name),): [["tt.divisibility", 16]] for name in divisible}
    constexprs = {
        "HAS_GRAD_SCALE": scale,
        "HAS_SKIP": skip,
        "NUMEL_DIVISIBLE": aligned,
        "P_ALIGNED": aligned,
        "GRAD_ALIGNED": aligned,
        "EA_ALIGNED": aligned,
        "EASQ_ALIGNED": aligned,
        "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH,
        "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": SR_BLOCK_SIZE,
    }
    source = ASTSource(fn=_adam_fp32_kernel, signature=_FP32_KERNEL_SIGNATURE, constexprs=constexprs, attrs=attrs)
    options = {"num_warps": _ADAM_NUM_WARPS, "maxnreg": _ADAM_FP32_MAX_REGISTERS, "enable_fp_fusion": False}
    asm = triton.compile(source, target=target, options=options).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"
    return asm["ptx"]


@pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm{t.arch}")
@pytest.mark.parametrize(
    ("scale", "skip", "aligned"), [(True, True, True), (False, False, False), (True, False, False)]
)
def test_the_kernel_compiles_to_the_eager_steps_rounding(target, scale, skip, aligned):
    """Per element: 3 FMAs, an IEEE square root and division, one add (``eps``) and the five rounded products (six
    under a clip scale). Nothing approximate, flushed to zero or contracted beyond the three FMAs."""
    ptx = _fp32_ptx(target, scale=scale, skip=skip, aligned=aligned)
    ops: dict[str, int] = {}
    for line in ptx.splitlines():
        if match := _FLOAT_OP.match(line):
            ops[match.group(1)] = ops.get(match.group(1), 0) + 1
    float_ops = {op: count for op, count in ops.items() if op.endswith(".f32") or ".f32." in op}
    per_element = float_ops.get("sqrt.rn.f32", 0)
    assert per_element, f"no IEEE square root: {float_ops}"
    expected = {
        "fma.rn.f32": 3 * per_element,
        "mul.rn.f32": (6 if scale else 5) * per_element,
        "add.rn.f32": per_element,
        "sqrt.rn.f32": per_element,
        "div.rn.f32": per_element,
    }
    assert float_ops == expected, float_ops
    assert ".ftz" not in ptx and ".approx" not in ptx
    if aligned:
        assert "ld.global.v4.b32" in ptx and "st.global.v4.b32" in ptx, "aligned tensors move 16 bytes a thread"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
