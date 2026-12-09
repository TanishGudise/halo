#!/usr/bin/env python
"""Liger's llama-mode RMSNorm backward with every row in flight (``HALO_EXACT_RMS_NORM_BACKWARD``,
``halo/kernels/rms_norm_backward.py``): dX and dW bit for bit Liger's, run under Triton's interpreter in a fresh process
against Liger's own kernels launched as its ``rms_norm_backward`` launches them; the comparison's control; the
kernels' sm_90 build; and which calls take it. bf16 bits are checked on CUDA: tests/gpu/kernels/test_exact_rms_norm_backward.py."""

import re
import types

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import rms_norm_backward
from halo.model_loading.liger import fused_modules
from tests.common.repo import probe_findings

_MARKER = "RMS_NORM_BACKWARD_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from tests.common.rms_norm_reference import interpreter_compat, {check}
interpreter_compat()
print({marker!r} + "|".join({check}({args})))
"""


def test_dx_and_dw_match_ligers_bit_for_bit():
    """fp32, since the interpreter multiplies bf16 by bf16 wrongly: the same partition and summation order."""
    probe = _PROBE.format(check="mismatches", marker=_MARKER, args='"cpu", torch.float32')
    assert probe_findings(probe, _MARKER) == []


def test_apply_gives_ligers_function_bits_through_autograd():
    probe = _PROBE.format(check="apply_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def test_the_bit_comparison_sees_another_summation_order():
    probe = _PROBE.format(check="control_findings", marker=_MARKER, args="")
    assert probe_findings(probe, _MARKER) == []


def _signature(kernel, constexprs: dict) -> dict:
    fp32_pointers = ("RSTD_ptr", "dW_ptr", "partials_ptr")
    return {
        name: "constexpr"
        if name in constexprs
        else ("*fp32" if name in fp32_pointers else "*bf16")
        if name.endswith("_ptr")
        else "fp32"
        if name == "offset"
        else "i32"
        for name in kernel.arg_names
    }


_KERNELS = {
    "rows_dx_hidden": (
        rms_norm_backward._rows_dx_kernel,
        {"X_dtype": triton.language.bfloat16, "BLOCK_SIZE": 4096},
        8,
    ),
    "rows_dx_head": (rms_norm_backward._rows_dx_kernel, {"X_dtype": triton.language.bfloat16, "BLOCK_SIZE": 128}, 4),
    "rows_dw_chain": (
        rms_norm_backward._rows_dw_chain_kernel,
        {"X_dtype": triton.language.bfloat16, "CHAIN_COLS": 256},
        4,
    ),
    "blocks_dw_chain": (rms_norm_backward._blocks_dw_chain_kernel, {"CHAIN_COLS": 128}, 4),
}


@pytest.mark.parametrize("name", _KERNELS)
def test_the_kernels_build_for_sm90a_without_spills(name):
    kernel, constexprs, num_warps = _KERNELS[name]
    source = ASTSource(fn=kernel, signature=_signature(kernel, constexprs), constexprs=constexprs)
    ptx = triton.compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": num_warps}).asm["ptx"]
    assert re.search(r"^\.target sm_90a", ptx, re.M), "not built for sm_90a"
    assert "ld.local" not in ptx and "st.local" not in ptx, "register spills"


def _ctx(**overrides):
    fields = {"elementwise_affine": True, "casting_mode": 0, "row_mode": None, "BLOCK_SIZE": 128} | overrides
    return types.SimpleNamespace(**fields)


class _ReportsCuda(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


@pytest.mark.parametrize(
    ("case", "ctx", "expected"),
    [
        ("served", _ctx(), True),
        ("gemma_mode", _ctx(casting_mode=1), False),
        ("no_weight", _ctx(elementwise_affine=False), False),
        ("row_mode", _ctx(row_mode=True), False),
    ],
)
def test_only_the_llama_mode_with_a_weight_on_cuda_takes_it(case, ctx, expected):
    dy = torch.zeros(1, 128).expand(rms_norm_backward.NARROW_MIN_ROWS + 16, 128)
    assert rms_norm_backward._takes_exact_backward(ctx, dy.as_subclass(_ReportsCuda)) is expected
    assert rms_norm_backward._takes_exact_backward(ctx, dy) is False


def test_the_switch_keeps_ligers_backward(monkeypatch):
    monkeypatch.setenv(rms_norm_backward.EXACT_RMS_NORM_BACKWARD_ENV, "0")
    assert (
        rms_norm_backward._takes_exact_backward(
            _ctx(), torch.zeros(1, 128).expand(rms_norm_backward.NARROW_MIN_ROWS + 16, 128).as_subclass(_ReportsCuda)
        )
        is False
    )


@pytest.mark.parametrize(
    ("tokens", "shape", "expected"),
    [
        (4096, (2560,), False),  # wide rows: the hidden norm tied at 4,096 tokens
        (4097, (2560,), True),
        (16384, (2560,), True),
        (24576, (2560,), True),
        (4096, (32, 128), False),  # narrow rows: the gates disagree at 131,072 rows and fewer
        (4096, (8, 128), False),
        (16384, (8, 128), False),
        (4097, (32, 128), True),
        (16384, (32, 128), True),
        (24576, (8, 128), True),
        (2304, (8, 128), False),  # Liger's per-row kernel over narrow rows, never measured
        (256, (8, 128), False),
    ],
)
def test_only_the_shapes_where_it_beats_ligers_take_it(tokens, shape, expected):
    """The 42924b3c and c2d01c69 gates on one H200 measured Qwen3-4B's norms at 4,096 and 16,384 tokens."""
    block_size = triton.next_power_of_2(shape[-1])
    rows = tokens * (shape[0] if len(shape) == 2 else 1)
    assert rms_norm_backward.beats_ligers(rows, block_size) is expected


def test_a_norm_past_the_native_cap_runs_the_exact_function(monkeypatch):
    calls = []
    monkeypatch.setattr(fused_modules.ExactRMSNormFunction, "apply", lambda *args: calls.append(args) or args[0])
    norm = types.SimpleNamespace(
        native_rms_max_tokens=8,
        weight=torch.ones(4),
        variance_epsilon=1e-6,
        offset=0.0,
        casting_mode="llama",
        in_place=True,
        row_mode=None,
    )
    fused_modules.native_rms_norm_forward(norm, torch.randn(1, 9, 4))
    assert len(calls) == 1 and calls[0][2:] == (1e-6, 0.0, "llama", True, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
