#!/usr/bin/env python
"""One GPU, a minute or two: the ``inkling2_relative_flex`` FlexAttention forward and backward at Inkling-2-Mini's
attention shapes under candidate tile and launch options, against the options the kernel ships with
(``halo/models/attention/inkling2_relative_flex.py``). The backward ran 605 ms a step at 4096x5 on the H200.

    python scripts/profiling/inkling2_flex_tiles_bench.py [--batch 5] [--seq 4096] [--window 1024]

Prints, per option set (each on top of the shipped ones, ``fwd_``/``bwd_`` prefixing one direction's launch options),
the forward and forward+backward time of one sliding-window call and of one full-attention call, and the largest
difference from the shipped options in the output and the three input gradients (a tile changes
only the order of the kernel's fp32 sums). A set that does not fit the GPU's shared memory prints its error. Run the
winner in a launch with ``HALO_INKLING2_FLEX_KERNEL_OPTIONS`` before changing the default.
"""

from __future__ import annotations

import argparse
import os

import torch

from halo.models.attention import inkling2_relative_flex as kernel

HEADS, KV_HEADS, HEAD_DIM, EXTENT = 24, 8, 128, 1024
# Each set is relative to the shipped options; ``fwd_``/``bwd_`` prefix a launch option to one direction's kernels.
CANDIDATES = (
    "",  # the shipped options
    "fwd_num_stages=2",
    "fwd_num_stages=3",
    "fwd_num_warps=4",
    "fwd_num_warps=8,fwd_num_stages=2",
    "bwd_num_stages=1",
    "bwd_num_stages=2",
    "bwd_num_stages=3",
    "bwd_num_warps=4",
    "bwd_num_warps=8",
    "USE_TMA=1",
    "fwd_USE_TMA=1",
    "bwd_USE_TMA=1",
    "BLOCK_M1=64,BLOCK_N1=128",
    "BLOCK_M2=128,BLOCK_N2=64",
    "BLOCK_M=64",
)
# Every set compiles a graph of its own; past Dynamo's default of 8 the kernel falls back to the unfused one.
_RECOMPILE_LIMIT = 4 * len(CANDIDATES) + 8


def _inputs(batch: int, seq: int, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(torch.bfloat16).requires_grad_()

    def heads_by_seq(heads):  # laid out as the layers hand them over: [batch, seq, heads, dim] storage
        return randn(batch, seq, heads, HEAD_DIM).detach().transpose(1, 2).requires_grad_()

    return (
        heads_by_seq(HEADS),
        heads_by_seq(KV_HEADS),
        heads_by_seq(KV_HEADS),
        randn(batch, HEADS, seq, EXTENT, scale=0.1),
        randn(batch, HEADS, seq, 1),
    )


def _call(inputs, window):
    query, key, value, bias, sinks = inputs
    out, _ = kernel.inkling2_relative_flex_attention(
        None, query, key, value, None, HEAD_DIM**-0.5, sliding_window=window, position_bias=bias, sinks=sinks
    )
    return out


def _time_ms(fn, iters: int = 10) -> float:
    for _ in range(3):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _measure(inputs, window, grad):
    def forward():
        with torch.no_grad():
            _call(inputs, window)

    def forward_backward():
        for t in inputs:
            t.grad = None
        _call(inputs, window).backward(grad)

    forward_backward()
    results = [_call(inputs, window).detach(), *(inputs[i].grad.clone() for i in range(4))]
    return _time_ms(forward), _time_ms(forward_backward), results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--window", type=int, default=1024)
    args = parser.parse_args()
    for name in ("recompile_limit", "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), _RECOMPILE_LIMIT))
    kernel.register_inkling2_relative_flex()
    inputs = _inputs(args.batch, args.seq)
    grad = torch.randn(args.batch, args.seq, HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
    print(f"{'options':66s} {'kind':8s} {'fwd ms':>8s} {'fwd+bwd':>8s} {'max |diff| out, dq, dk, dv':>30s}")
    reference: dict[str, list[torch.Tensor]] = {}
    for spec in CANDIDATES:
        os.environ[kernel.KERNEL_OPTIONS_ENV] = spec
        for kind, window in (("sliding", args.window), ("full", None)):
            try:
                forward_ms, step_ms, results = _measure(inputs, window, grad)
            except Exception as error:  # noqa: BLE001 - a set that does not fit prints its error and the sweep goes on
                print(f"{spec or '(shipped)':66s} {kind:8s} {type(error).__name__}: {str(error)[:80]}")
                torch._dynamo.reset()
                continue
            base = reference.setdefault(kind, results)
            diffs = ", ".join(
                f"{(a.float() - b.float()).abs().max().item():.1e}" for a, b in zip(results[:4], base[:4], strict=True)
            )
            print(f"{spec or '(shipped)':66s} {kind:8s} {forward_ms:8.3f} {step_ms:8.3f} {diffs:>30s}")
    os.environ.pop(kernel.KERNEL_OPTIONS_ENV, None)


if __name__ == "__main__":
    main()
