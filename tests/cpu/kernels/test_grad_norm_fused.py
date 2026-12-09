#!/usr/bin/env python
"""The fused gradient sum of squares (``halo/kernels/grad_norm.py``) the clip's norm takes on CUDA: within fp32
roundoff of float64 and of the ``torch._foreach_norm`` path, repeatable, non-finite on a non-finite gradient, under
Triton's interpreter in a fresh process; its dispatch and fallbacks; its build for every GPU target."""

import re

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import grad_norm
from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq
from tests.common.repo import probe_findings

_MARKER = "GRAD_NORM_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.grad_norm_reference import sum_of_squares_findings
print({_MARKER!r} + "|".join(sum_of_squares_findings("cpu")))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


def test_the_kernel_sums_every_square_within_fp32_roundoff():
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize(
    "shards",
    [
        [],
        [torch.zeros(4, 4).t()],  # strided
        [torch.zeros(4, dtype=torch.float64)],
        [torch.zeros(4, dtype=torch.int32)],
    ],
    ids=["empty", "strided", "fp64", "int"],
)
def test_shards_the_kernel_cannot_take_fall_back(shards):
    assert not grad_norm.fusable(shards)
    assert grad_norm.sum_of_squares(shards) is None


class _ReportsCuda(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def test_the_clip_takes_the_kernel_on_cuda_only_and_when_enabled(monkeypatch):
    calls = []
    monkeypatch.setattr(grad_clipping, "sum_of_squares", lambda shards: calls.append(len(shards)) or torch.tensor(9.0))
    shards = [torch.full((3,), 2.0), torch.ones(2)]
    eager = local_grad_norm_sq(shards, device=torch.device("cpu"))
    assert calls == [] and float(eager) == pytest.approx(14.0, rel=1e-6)
    cuda_shards = [shard.as_subclass(_ReportsCuda) for shard in shards]
    assert torch.equal(local_grad_norm_sq(cuda_shards, device=torch.device("cpu")), torch.tensor(9.0))
    assert calls == [2]
    monkeypatch.setattr(grad_clipping, "fused_grad_norm_enabled", lambda: False)
    local_grad_norm_sq(cuda_shards, device=torch.device("cpu"))
    assert calls == [2]


def test_a_shard_the_kernel_refuses_keeps_the_foreach_path(monkeypatch):
    monkeypatch.setattr(grad_clipping, "sum_of_squares", lambda shards: None)
    shards = [torch.full((3,), 2.0).as_subclass(_ReportsCuda), torch.ones(2).as_subclass(_ReportsCuda)]
    assert float(local_grad_norm_sq(shards, device=torch.device("cpu"))) == pytest.approx(14.0, rel=1e-6)


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("table_size", [1, 8, 1024])
def test_the_kernel_compiles_for_every_target(target, dtype, table_size):
    kernel = grad_norm._sum_squares_kernel
    constexprs = {
        "TABLE_SIZE": table_size,
        "BLOCKS_PER_PROGRAM": grad_norm._BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": grad_norm._BLOCK_SIZE,
    }
    types = {"base_ptr": f"*{dtype}", "index_table": "*i64", "num_tensors": "i32", "partials_ptr": "*fp32"}
    signature = {name: "constexpr" if name in constexprs else types[name] for name in kernel.arg_names}
    asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"]


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_an_aligned_shard_reads_128_bit_vectors(target, dtype):
    """With the pointers 16-byte aligned, as the launcher marks a CUDA allocation, the full-span path loads 16 bytes a
    lane and spills nothing."""
    kernel = grad_norm._sum_squares_kernel
    constexprs = {
        "TABLE_SIZE": 8,
        "BLOCKS_PER_PROGRAM": grad_norm._BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": grad_norm._BLOCK_SIZE,
    }
    types = {"base_ptr": f"*{dtype}", "index_table": "*i64", "num_tensors": "i32", "partials_ptr": "*fp32"}
    signature = {name: "constexpr" if name in constexprs else types[name] for name in kernel.arg_names}
    aligned = {(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in ("base_ptr", "partials_ptr")}
    source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs, attrs=aligned)
    ptx = triton.compile(source, target=target).asm["ptx"]
    lanes = 32 * 4  # Triton's default four warps
    vectors = grad_norm._BLOCKS_PER_PROGRAM * grad_norm._BLOCK_SIZE // lanes // (8 if dtype == "bf16" else 4)
    assert len(re.findall(r"ld\.global\S*\.v4\.b32", ptx)) == vectors
    assert "ld.local" not in ptx and "st.local" not in ptx


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
