#!/usr/bin/env python
"""The fused rotate-half rotary (``halo/kernels/rotate_half_rotary.py``) against transformers' eager Gemma 4 rotary:
bit for bit in bf16 and fp16, forward and backward, to rounding in fp32 and fp64, and inside a tiny Gemma 4 model's
loss and gradients, under Triton's interpreter in a fresh process; plus its dispatch, its refusals and its build for
every GPU target."""

import pytest
import torch
import triton
from transformers.models.gemma4 import modeling_gemma4
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import rotate_half_rotary as rotary
from halo.model_loading import model_preparation
from tests.common.repo import probe_findings

_MARKER = "ROTARY_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.rotary_reference import {check}
print({marker!r} + "|".join({check}()))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


@pytest.mark.parametrize("check", ["bit_exact_findings", "wide_dtype_findings", "gemma4_model_findings"])
def test_the_kernel_matches_the_eager_rotary(check):
    assert probe_findings(_PROBE.format(check=check, marker=_MARKER), _MARKER) == []


_POSITIONS_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import tests.common.rotary_reference  # the GPU's bf16 rounding in the interpreter
from tests.common.gemma4_rotary_positions import gemma4_position_findings
print({_MARKER!r} + "|".join(gemma4_position_findings("cpu", seq=256)))
"""


def test_the_kernel_matches_transformers_at_the_row_shapes_over_packed_and_permuted_positions():
    """``tests/gpu/kernels/test_rotate_half_rotary_gemma4_positions.py`` runs the same check at 2048 positions."""
    assert probe_findings(_POSITIONS_PROBE, _MARKER) == []


def test_the_interpreter_rounds_like_the_gpu_under_the_probe():
    assert probe_findings(_PROBE.format(check="interpreter_cast_findings", marker=_MARKER), _MARKER) == []


def test_the_comparison_fails_its_negative_controls():
    assert probe_findings(_PROBE.format(check="control_findings", marker=_MARKER), _MARKER) == []


def _tables(batch, seq, dim, dtype=torch.bfloat16):
    return torch.ones(batch, seq, dim, dtype=dtype), torch.zeros(batch, seq, dim, dtype=dtype)


@pytest.mark.parametrize(
    ("x", "tables", "unsqueeze_dim"),
    [
        (torch.zeros(2, 3, 4, 8), _tables(2, 3, 8, torch.float32), 0),  # heads at no supported dim
        (torch.zeros(2, 3, 8), _tables(2, 3, 8, torch.float32), 2),  # 3-D
        (torch.zeros(2, 3, 4, 7), _tables(2, 3, 7, torch.float32), 2),  # odd head dim
        (torch.zeros(2, 3, 4, 8, dtype=torch.bfloat16), _tables(2, 3, 8, torch.float32), 2),  # promoting pair
        (torch.zeros(2, 3, 4, 8, dtype=torch.bfloat16), _tables(2, 1, 8), 2),  # table length differs
        (torch.zeros(2, 3, 4, 8, dtype=torch.bfloat16), _tables(3, 3, 8), 2),  # table batch differs
        (torch.zeros(2, 3, 4, 16, dtype=torch.bfloat16)[..., ::2], _tables(2, 3, 8), 2),  # strided head dim
        (torch.zeros(2, 3, 4, 8, dtype=torch.int32), _tables(2, 3, 8), 2),  # integer
    ],
    ids=["dim0", "three_d", "odd_dim", "promoting", "short_table", "table_batch", "strided_dim", "int"],
)
def test_calls_the_kernel_cannot_compute_are_refused(x, tables, unsqueeze_dim):
    assert not rotary.fusable(x, *tables, unsqueeze_dim)


def test_a_trainable_table_is_refused():
    cos, sin = _tables(2, 3, 8)
    assert not rotary.fusable(torch.zeros(2, 3, 4, 8, dtype=torch.bfloat16), cos.requires_grad_(), sin, 2)


def test_gemma4_calls_are_fusable_at_the_row_geometry():
    """26B-A4B: 16 query heads at 256 and 512, 8 sliding and 2 global key heads; tables ``[1, S, D]``."""
    for heads, dim in ((16, 256), (8, 256), (16, 512), (2, 512)):
        assert rotary.fusable(torch.zeros(1, 4, heads, dim, dtype=torch.bfloat16), *_tables(1, 4, dim), 2)


class _ReportsCuda(torch.Tensor):
    """Takes the drop-in's CUDA branch without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


def test_the_drop_in_takes_the_kernel_only_on_cuda_and_when_enabled(monkeypatch):
    calls = []
    monkeypatch.setattr(rotary, "rotate_half_rotary", lambda *args: calls.append("kernel") or args[0])
    x, (cos, sin) = torch.randn(1, 3, 2, 8, dtype=torch.bfloat16), _tables(1, 3, 8)
    eager = rotary.gemma4_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
    assert calls == [] and torch.equal(eager, rotary.rotate_half_rotary_eager(x, cos, sin, 2))
    rotary.gemma4_apply_rotary_pos_emb(x.as_subclass(_ReportsCuda), cos, sin, unsqueeze_dim=2)
    assert calls == ["kernel"]
    monkeypatch.setattr(rotary, "_FUSED_ROTARY_ENABLED", False)
    rotary.gemma4_apply_rotary_pos_emb(x.as_subclass(_ReportsCuda), cos, sin, unsqueeze_dim=2)
    assert calls == ["kernel"]


def test_the_eager_reference_is_transformers_gemma4_rotary():
    x, cos, sin = torch.randn(2, 5, 3, 16), torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    expected = (x * cos.unsqueeze(2)) + (modeling_gemma4.rotate_half(x) * sin.unsqueeze(2))
    assert torch.equal(rotary.rotate_half_rotary_eager(x, cos, sin, 2), expected)


def test_install_points_gemma4_at_the_drop_in_once(monkeypatch):
    monkeypatch.setattr(modeling_gemma4, "apply_rotary_pos_emb", modeling_gemma4.apply_rotary_pos_emb)
    assert rotary.install_gemma4_fused_rotary() is True
    assert modeling_gemma4.apply_rotary_pos_emb is rotary.gemma4_apply_rotary_pos_emb
    assert rotary.install_gemma4_fused_rotary() is False


def test_install_is_a_no_op_when_disabled(monkeypatch):
    original = modeling_gemma4.apply_rotary_pos_emb
    monkeypatch.setattr(modeling_gemma4, "apply_rotary_pos_emb", original)
    monkeypatch.setattr(rotary, "_FUSED_ROTARY_ENABLED", False)
    assert rotary.install_gemma4_fused_rotary() is False
    assert modeling_gemma4.apply_rotary_pos_emb is original


def test_family_patches_install_it_for_gemma4_only(monkeypatch):
    installed = []
    monkeypatch.setattr(model_preparation, "install_gemma4_fused_rotary", lambda: installed.append(True))
    for model_type, expected in (("gemma4", [True]), ("gemma4_text", [True]), ("qwen3", [])):
        installed.clear()
        model_preparation.apply_family_patches(type("Config", (), {"model_type": model_type})(), None)
        assert installed == expected, model_type


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize(("heads", "dim"), [(16, 256), (8, 256), (16, 512), (2, 512)])
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
def test_the_kernel_compiles_for_every_target_without_contracting_a_product(target, backward, heads, dim, dtype):
    """The interpreter runs each op as written, so it cannot see a fused multiply-add; the PTX can. With fusion on, a
    bf16 build carries ``fma.rn.bf16`` and moved 11-23% of the elements off eager on B300."""
    half = dim // 2
    block_d = triton.next_power_of_2(half)
    block_h = max(1, min(triton.next_power_of_2(heads), rotary._TILE_ELEMENTS // block_d))
    constexprs = {"BACKWARD": backward, "BLOCK_H": block_h, "BLOCK_D": block_d}
    kernel = rotary._rotate_half_kernel
    signature = {
        name: "constexpr" if name in constexprs else (f"*{dtype}" if name.endswith("_ptr") else "i32")
        for name in kernel.arg_names
    }
    source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
    asm = triton.compile(source, target=target, options=rotary.COMPILE_OPTIONS).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"]
    assert "fma." not in asm["ptx"]


def test_the_ptx_check_sees_the_contraction_the_options_remove():
    kernel = rotary._rotate_half_kernel
    constexprs = {"BACKWARD": False, "BLOCK_H": 16, "BLOCK_D": 128}
    signature = {
        name: "constexpr" if name in constexprs else ("*bf16" if name.endswith("_ptr") else "i32")
        for name in kernel.arg_names
    }
    source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
    fused = triton.compile(source, target=_TARGETS[1], options={**rotary.COMPILE_OPTIONS, "enable_fp_fusion": True})
    assert "fma.rn.bf16" in fused.asm["ptx"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
