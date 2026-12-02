#!/usr/bin/env python
"""Inkling 2's attention-residual kernels against an fp64 copy of the eager residual, forward and backward, no worse than
the eager fp32 residual by more than a small ratio, across stack widths, query counts and block dtypes; no compile after
the warm-up at any token count; and one Inkling-2-Mini-width call at 8,192 tokens faster than the eager residual at no
higher peak."""

import time

import torch

from halo.kernels import attention_residual as kernels
from halo.kernels.attention_residual import attention_residual, warm_attention_residual_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
EPS = 1e-6
# The kernel's error against fp64 holds under this ratio times the eager fp32 residual's, or the floor, whichever is
# larger: both compute in fp32, in different orders.
ERROR_RATIO = 2.0
FLOOR = 1e-6
_KERNEL_FUNCTIONS = (kernels._residual_fwd_kernel, kernels._residual_bwd_kernel)


def _eager(blocks, partial, queries):
    stack = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2)
    precision = torch.promote_types(stack.dtype, torch.float32)
    stack = stack.to(precision)
    stack = stack * torch.rsqrt(stack.square().mean(-1, keepdim=True) + EPS)
    weights = (stack @ queries.to(precision).T * stack.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stack


def _vjp(fn, blocks, partial, queries, dout):
    leaves = [t.detach().clone().requires_grad_() for t in (blocks, partial, queries)]
    out = fn(*leaves)
    out.backward(dout.to(out.dtype))
    return [out.detach(), *(leaf.grad for leaf in leaves)]


def _inputs(tokens, finished, n_queries, hidden, dtype, seed=0):
    generator = torch.Generator(device=DEV).manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, device=DEV, generator=generator, dtype=torch.float64) * 3

    blocks, partial = draw(tokens, finished, hidden).to(dtype), draw(tokens, hidden).to(dtype)
    return blocks, partial, draw(n_queries, hidden) / 3, draw(tokens, n_queries, hidden) / 3


def _kernel(blocks, partial, queries):
    return attention_residual(blocks, partial, queries, EPS, blocks.shape[-1] ** -0.5)


def test_matches_fp64_no_worse_than_eager():
    names = ("out", "dblocks", "dpartial", "dqueries")
    for finished, n_queries, hidden, dtype in (
        (0, 1, 2304, torch.float32),
        (3, 3, 2304, torch.float32),
        (4, 4, 2304, torch.bfloat16),
        (8, 1, 4608, torch.bfloat16),
        (5, 1, 300, torch.float32),
    ):
        blocks, partial, queries, dout = _inputs(37, finished, n_queries, hidden, dtype)
        exact = _vjp(_eager, blocks.double(), partial.double(), queries.double(), dout)
        eager = _vjp(_eager, blocks, partial, queries.float(), dout)
        kernel = _vjp(_kernel, blocks, partial, queries.float(), dout)
        for name, got, stock, reference in zip(names, kernel, eager, exact, strict=True):
            assert got is not None, f"{name} at {finished} blocks, {n_queries} queries, {dtype}: no gradient"
            # A stack with no finished block has an empty blocks gradient: its shape is all there is to hold.
            if reference.numel() == 0:
                assert got.shape == stock.shape == reference.shape, (
                    f"{name} at {finished} blocks: shape {tuple(got.shape)}, eager {tuple(stock.shape)}, "
                    f"reference {tuple(reference.shape)}"
                )
                continue
            scale = reference.abs().max().item()
            error = (got.double() - reference).abs().max().item() / scale
            stock_error = (stock.double() - reference).abs().max().item() / scale
            log(
                f"  {finished} blocks, {n_queries} queries, {hidden}, {dtype}, {name}: {error:.2e} (eager {stock_error:.2e})"
            )
            assert error <= max(FLOOR, ERROR_RATIO * stock_error), (
                f"{name} at {finished} blocks, {n_queries} queries, {hidden}, {dtype}: {error:.2e} against eager's "
                f"{stock_error:.2e}"
            )


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def test_no_compile_after_the_warm_up_for_any_token_count():
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    warm_attention_residual_kernels(torch.device(DEV), torch.bfloat16, 2304, 4)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    # Triton specializes an integer on divisibility by 16 and on 1, so those counts are in beside odd ones.
    for tokens, finished, n_queries in ((1, 0, 1), (16, 1, 3), (37, 4, 4), (4096, 2, 1), (4097, 3, 3)):
        blocks, partial, queries, dout = _inputs(tokens, finished, n_queries, 2304, torch.bfloat16)
        _vjp(_kernel, blocks, partial.float(), queries.float(), dout)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def _time_and_peak(fn, blocks, partial, queries, dout) -> tuple[float, float]:
    """Forward and backward alone: the leaves and the upstream gradient are built once, outside the timed loop."""
    leaves = [t.detach().clone().requires_grad_() for t in (blocks, partial, queries)]
    dout = dout.float()

    def step():
        torch.autograd.grad(fn(*leaves), leaves, dout)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(10):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 10 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def _kernel_bytes(blocks, partial, dout) -> int:
    """The kernels' HBM traffic with no cache reuse: each direction sweeps the stack (and the forward's output
    gradient) twice and writes once."""
    stack = blocks.numel() * blocks.element_size() + partial.numel() * 4
    grads = dout.numel() * 4
    return 2 * stack + grads + 2 * (stack + grads) + stack


def test_faster_than_eager_at_no_higher_peak():
    """Inkling-2-Mini's widest residual: 4 finished blocks and the partial one at width 2304, one query, 8,192 tokens,
    bf16 blocks and an fp32 partial as the MLP input's. The kernels' time is logged against their traffic; only eager
    is a bound, as the bandwidth a GPU reaches varies by part."""
    blocks, partial, queries, dout = _inputs(8192, 4, 1, 2304, torch.bfloat16)
    inputs = (blocks, partial.float(), queries.float(), dout)
    eager_ms, eager_peak = _time_and_peak(_eager, *inputs)
    kernel_ms, kernel_peak = _time_and_peak(_kernel, *inputs)
    traffic = _kernel_bytes(blocks, inputs[1], dout)
    log(
        f"  8,192 tokens fwd+bwd: eager {eager_ms:.2f} ms / {eager_peak:.2f} GiB, kernel {kernel_ms:.2f} ms / "
        f"{kernel_peak:.2f} GiB; kernel traffic {traffic / 1e9:.2f} GB at {traffic / kernel_ms / 1e6:.0f} GB/s"
    )
    assert kernel_ms < eager_ms, "the kernels are slower than the eager residual"
    assert kernel_peak <= eager_peak, "the kernels peak above the eager residual"


@gpu_test_main(exact_world_size=1, prefix="attention_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_fp64", test_matches_fp64_no_worse_than_eager)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_token_count)
    record_check(checks, "faster_at_no_higher_peak", test_faster_than_eager_at_no_higher_peak)
    return {"checks": checks}


if __name__ == "__main__":
    run()
