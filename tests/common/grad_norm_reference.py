"""The fused sum of squares (``halo/kernels/grad_norm.py``) against a float64 reference and against the
``torch._foreach_norm`` path the clip took before. Runs under ``TRITON_INTERPRET=1`` set before Triton is imported, or
on CUDA."""

import math

import torch

from halo.kernels import grad_norm
from halo.kernels.grad_norm import sum_of_squares

# float64 against an fp32 sum of fp32 squares over ~10^5 elements: a few units of fp32 roundoff.
FP64_RTOL = 2e-6
# The old path roots each shard's norm and squares their norm again: two more fp32 roundings.
FOREACH_RTOL = 1e-5
_SIZES = (0, 1, 7, 2048, 2049, 32768, 32769, 70001)


def _shards(device: str, seed: int = 0) -> list[torch.Tensor]:
    """bf16 and fp32 shards, separate and packed in shared buffers at odd element offsets in reverse order (negative
    offsets from a launch's first shard), as FSDP2's reduce-scatter outputs can lie."""
    generator = torch.Generator().manual_seed(seed)
    shards = []
    for dtype in (torch.bfloat16, torch.float32):
        buffer = (torch.randn(sum(_SIZES) + 64, generator=generator) * 3).to(dtype).to(device)
        cursor = 1
        packed = []
        for n in _SIZES:
            packed.append(buffer.narrow(0, cursor, n))
            cursor += n + 3
        shards += list(reversed(packed))
        shards += [(torch.randn(n, generator=generator) * 0.01).to(dtype).to(device) for n in _SIZES[::2]]
    return shards


def _fp64(shards: list[torch.Tensor]) -> float:
    return sum(float(shard.double().pow(2).sum()) for shard in shards)


def _foreach(shards: list[torch.Tensor]) -> float:
    live = [shard for shard in shards if shard.numel()]
    return float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(live, dtype=torch.float32))).pow(2))


def _rel(got: float, want: float) -> float:
    return abs(got - want) / abs(want)


def _program_partials(shards: list[torch.Tensor]) -> torch.Tensor:
    """Every program's partial for one launch over ``shards``."""
    index, programs = grad_norm._index_table(shards)
    partials = torch.empty(programs, dtype=torch.float32, device=shards[0].device)
    grad_norm._sum_squares_kernel[(programs,)](
        shards[0],
        index.to(shards[0].device),
        len(shards),
        partials,
        TABLE_SIZE=grad_norm._table_size(len(shards)),
        BLOCKS_PER_PROGRAM=grad_norm._BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=grad_norm._BLOCK_SIZE,
    )
    return partials


def vector_path_findings(device: str) -> list[str]:
    """The same values read through the 128-bit path (the shard 16-byte aligned to the launch's base) and through the
    masked path (one element off it) give every program the same partial, bit for bit."""
    findings = []
    span = grad_norm._BLOCKS_PER_PROGRAM * grad_norm._BLOCK_SIZE
    generator = torch.Generator().manual_seed(1)
    for dtype in (torch.bfloat16, torch.float32):
        values = (torch.randn(2 * span + 777, generator=generator) * 3).to(dtype).to(device)
        aligned = _program_partials([values])
        buffer = torch.empty(values.numel() + 1, dtype=dtype, device=device)
        buffer[1:].copy_(values)
        shifted = _program_partials([buffer.narrow(0, 0, 1), buffer.narrow(0, 1, values.numel())])[1:]
        if not torch.equal(aligned, shifted):
            findings.append(f"{dtype}: the 128-bit and masked paths differ: {aligned.tolist()} vs {shifted.tolist()}")
    return findings


def sum_of_squares_findings(device: str) -> list[str]:
    findings = vector_path_findings(device)
    shards = _shards(device)
    got = sum_of_squares(shards)
    if got is None or got.dtype != torch.float32 or got.dim() != 0:
        return [f"expected a 0-dim fp32 tensor, got {got!r}"]
    value, want = float(got), _fp64(shards)
    if _rel(value, want) > FP64_RTOL:
        findings.append(f"against float64: {value} vs {want}, rel {_rel(value, want):.2e}")
    if _rel(value, _foreach(shards)) > FOREACH_RTOL:
        findings.append(f"against _foreach_norm: {value} vs {_foreach(shards)}")
    if not torch.equal(got, sum_of_squares(shards)):
        findings.append("two calls on the same shards differ")
    # Every shard counts: one holding a share of the sum well past the tolerance moves it past the tolerance.
    for i, shard in enumerate(shards):
        if _fp64([shard]) < 100 * FP64_RTOL * want:
            continue
        if _rel(float(sum_of_squares(shards[:i] + shards[i + 1 :])), want) <= FP64_RTOL:
            findings.append(f"leaving out shard {i} went unnoticed")
    # Launches split at the per-launch cap write their partials after one another.
    cap = grad_norm._MAX_TENSORS_PER_LAUNCH
    grad_norm._MAX_TENSORS_PER_LAUNCH = 3
    try:
        split = float(sum_of_squares(shards))
    finally:
        grad_norm._MAX_TENSORS_PER_LAUNCH = cap
    if _rel(split, want) > FP64_RTOL:
        findings.append(f"split into launches of 3: {split} vs {want}")
    # A non-finite gradient must leave a non-finite norm for the step guard.
    for bad in (math.inf, math.nan):
        poisoned = [shard.clone() for shard in shards]
        poisoned[3].view(-1)[5] = bad
        if math.isfinite(float(sum_of_squares(poisoned))):
            findings.append(f"a {bad} gradient gave a finite sum")
    empty = sum_of_squares([shard for shard in shards if not shard.numel()])
    if empty is None or float(empty) != 0.0:
        findings.append(f"empty shards summed to {empty}")
    return findings
