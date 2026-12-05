#!/usr/bin/env python
"""The fused gradient sum of squares on CUDA: the interpreter tier's checks on the real kernel, and its time against
``torch._foreach_norm`` over one EP2 rank's worth of Gemma 4 26B-A4B gradient shards (~980 shards, ~13B elements
scaled down by ``_SCALE``)."""

import time

import torch

from halo.kernels.grad_norm import sum_of_squares
from tests.common.grad_norm_reference import sum_of_squares_findings
from tests.common.harness import gpu_test_main, record_check

# One rank's shards, element counts divided by this so the timing fits any test GPU.
_SCALE = 16
# Per layer: 3 expert banks of 64 experts, 20 dense shards (attention, norms, router).
_LAYERS = 30
_EXPERT_ELEMENTS = 64 * 2 * 704 * 2816
_DENSE_ELEMENTS = (2816 * 4096, 2816 * 1024, 4096 * 2816, 2816, 256, 256, 2816 * 128, 2816)


def _rank_shards() -> list[torch.Tensor]:
    shards = []
    for _ in range(_LAYERS):
        shards += [torch.randn(_EXPERT_ELEMENTS // _SCALE, device="cuda").bfloat16() for _ in range(3)]
        shards += [torch.randn(max(n // _SCALE, 1), device="cuda").bfloat16() for n in _DENSE_ELEMENTS]
    return shards


def _ms(fn, repeats: int = 5) -> float:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


def test_matches_the_reference_on_cuda():
    findings = sum_of_squares_findings("cuda")
    assert not findings, findings


@gpu_test_main(exact_world_size=1, prefix="grad_norm_fused", partial_state=False, process_group=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_the_reference_on_cuda", test_matches_the_reference_on_cuda)
    shards = _rank_shards()
    fused_ms = _ms(lambda: sum_of_squares(shards))
    foreach_ms = _ms(lambda: torch.linalg.vector_norm(torch.stack(torch._foreach_norm(shards, dtype=torch.float32))))
    elements = sum(shard.numel() for shard in shards)
    metrics = {
        "shards": len(shards),
        "elements": elements,
        "fused_ms": fused_ms,
        "foreach_ms": foreach_ms,
        "fused_tb_per_s": elements * 2 / fused_ms / 1e9,
    }

    def fused_is_not_slower() -> None:
        assert fused_ms <= foreach_ms, f"fused {fused_ms:.2f} ms against _foreach_norm {foreach_ms:.2f} ms"

    record_check(checks, "fused_is_not_slower", fused_is_not_slower)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
