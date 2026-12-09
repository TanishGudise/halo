#!/usr/bin/env python
"""``halo/kernels/rms_norm_backward.py`` on CUDA at Qwen3-4B's norms (hidden 2,560; per-head Q 32x128 and K 8x128) at
4,096 and 16,384 tokens, bf16: dX and dW equal ``LigerRMSNormFunction``'s backward bit for bit; a call it takes
(``beats_ligers``: the hidden norm and the Q norm at 16,384 tokens) is faster, and one it leaves runs Liger's. Times are
the median backward per norm."""

import statistics
import time

import torch
import triton
from liger_kernel.ops.rms_norm import LigerRMSNormFunction

from halo.kernels.rms_norm_backward import ExactRMSNormFunction, beats_ligers
from tests.common.harness import gpu_test_main, record_check

# (name, trailing shape) of each of Qwen3-4B's norms per token.
_NORMS = (("hidden", (2560,)), ("q_norm", (32, 128)), ("k_norm", (8, 128)))


def _case(tokens: int, shape: tuple, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(1, tokens, *shape, device="cuda", generator=generator) * 2).bfloat16()
    w = (1 + torch.randn(shape[-1], device="cuda", generator=generator) * 0.1).bfloat16()
    dy = torch.randn(1, tokens, *shape, device="cuda", generator=generator).bfloat16()
    return x, w, dy


def _run(function, x, w, dy):
    xr, wr = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    y = function.apply(xr, wr, 1e-6, 0.0, "llama", True, None)
    y.backward(dy.clone())
    return xr.grad, wr.grad


def _backward_us(function, x, w, dy, repeats: int = 50) -> float:
    xr, wr = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    times = []
    for index in range(repeats + 2):
        y = function.apply(xr, wr, 1e-6, 0.0, "llama", True, None)
        grad = dy.clone()
        torch.cuda.synchronize()
        start = time.perf_counter()
        y.backward(grad)
        torch.cuda.synchronize()
        if index >= 2:
            times.append(time.perf_counter() - start)
        xr.grad = wr.grad = None
    return statistics.median(times) * 1e6


@gpu_test_main(exact_world_size=1, prefix="exact_rms_norm_backward", partial_state=False, process_group=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    for tokens in (4096, 16384):
        for name, shape in _NORMS:
            x, w, dy = _case(tokens, shape)
            want, got = _run(LigerRMSNormFunction, x, w, dy), _run(ExactRMSNormFunction, x, w, dy)

            def same_bits(want=want, got=got) -> None:
                for label, a, b in (("dX", got[0], want[0]), ("dW", got[1], want[1])):
                    assert torch.equal(a.view(torch.int16), b.view(torch.int16)), (
                        f"{label} differs: max {(a.float() - b.float()).abs().max().item()}"
                    )

            liger_us = _backward_us(LigerRMSNormFunction, x, w, dy)
            exact_us = _backward_us(ExactRMSNormFunction, x, w, dy)
            metrics |= {f"{name}_{tokens}_liger_us": liger_us, f"{name}_{tokens}_exact_us": exact_us}

            record_check(checks, f"same_bits_{name}_{tokens}", same_bits)
            rows = x.numel() // shape[-1]
            if beats_ligers(rows, triton.next_power_of_2(shape[-1])):

                def faster(liger_us=liger_us, exact_us=exact_us) -> None:
                    assert exact_us < liger_us, f"exact {exact_us:.1f} us against Liger's {liger_us:.1f} us"

                record_check(checks, f"faster_{name}_{tokens}", faster)
            else:
                metrics[f"{name}_{tokens}_runs"] = "liger"
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
