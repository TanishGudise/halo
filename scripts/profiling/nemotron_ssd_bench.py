#!/usr/bin/env python
"""Standalone 1-minute GPU micro-benchmark for Nemotron-3.5-Lightning Mamba-2 SSD:
pure-Triton SSD (``halo.kernels.nemotron_ssd``) vs eager fp32 ``torch.einsum`` (``_document_chunk_scan``).

Measures forward + backward latency (ms), peak allocated VRAM (MiB), and max abs / rel diff across
Nemotron-3.5-Lightning's exact geometry (H=64, P=64, G=8, N=128, Q=128) for both single-document SFT
and multi-document packed ``seq_idx`` Offline GRPO rows.

Usage:
    python scripts/profiling/nemotron_ssd_bench.py
    python scripts/profiling/nemotron_ssd_bench.py --seq-lens 4096 8192 16384 --precision tf32
"""

from __future__ import annotations

import argparse
import time

import torch

from halo.kernels.nemotron_ssd import triton_mamba2_chunk_scan
from halo.models.families import nemotron_h


def _make_inputs(
    batch: int,
    seq_len: int,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    dtype: torch.dtype,
    device: torch.device,
    packed_docs: int = 1,
):
    gen = torch.Generator(device="cpu").manual_seed(42 + seq_len + packed_docs)
    x = torch.randn(batch, seq_len, heads, head_dim, generator=gen, dtype=dtype).to(device).requires_grad_(True)
    dt = (torch.randn(batch, seq_len, heads, generator=gen, dtype=dtype) - 2.0).to(device).requires_grad_(True)
    A = (-0.1 * torch.linspace(0.5, 2.0, heads, dtype=torch.float32)).to(device).requires_grad_(True)
    B = torch.randn(batch, seq_len, groups, state_size, generator=gen, dtype=dtype).to(device).requires_grad_(True)
    C = torch.randn(batch, seq_len, groups, state_size, generator=gen, dtype=dtype).to(device).requires_grad_(True)
    D = torch.linspace(0.5, 1.5, heads, dtype=torch.float32).to(device).requires_grad_(True)
    dt_bias = torch.linspace(-1.0, 1.0, heads, dtype=torch.float32).to(device).requires_grad_(True)
    dout = torch.randn(batch, seq_len, heads, head_dim, generator=gen, dtype=torch.float32).to(device)

    seq_idx = None
    if packed_docs > 1:
        # Variable-length packed documents resembling offline GRPO 8-row micro-batches (~300-1100 tokens each).
        base = seq_len // packed_docs
        rem = seq_len - base * packed_docs
        lengths = [base + (1 if i < rem else 0) for i in range(packed_docs)]
        row_seq = torch.cat([torch.full((ln,), i, dtype=torch.int32) for i, ln in enumerate(lengths)])
        seq_idx = row_seq.unsqueeze(0).expand(batch, -1).contiguous().to(device)

    return x, dt, A, B, C, D, dt_bias, dout, seq_idx


def _time_fn(fn, *, warmup: int, iters: int) -> tuple[float, float]:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    return ms, peak_mib


def _bench_case(
    *,
    label: str,
    batch: int,
    seq_len: int,
    packed_docs: int,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    chunk_size: int,
    precision: str,
    hybrid_bmm: bool,
    warmup: int,
    iters: int,
) -> None:
    device = torch.device("cuda")
    x, dt, A, B, C, D, dt_bias, dout, seq_idx = _make_inputs(
        batch, seq_len, heads, head_dim, groups, state_size, torch.bfloat16, device, packed_docs=packed_docs
    )
    tensors = (x, dt, A, B, C, D, dt_bias)

    def run_eager():
        for t in tensors:
            t.grad = None
        if seq_idx is not None:
            layout = nemotron_h._resolve_row_layout(seq_idx)
            out = nemotron_h._scan_documents(
                layout,
                x,
                dt,
                A,
                B,
                C,
                chunk_size=chunk_size,
                D=D,
                dt_bias=dt_bias,
                initial_states=None,
                dt_softplus=True,
                dt_limit=(0.0, float("inf")),
            )
        else:
            out, _ = nemotron_h._grouped_chunk_scan(
                x, dt, A, B, C, chunk_size, D, dt_bias, None, True, (0.0, float("inf"))
            )
        out.backward(dout)
        return out

    def run_triton():
        for t in tensors:
            t.grad = None
        out = triton_mamba2_chunk_scan(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            D,
            dt_bias,
            None,
            True,
            (0.0, float("inf")),
            False,
            seq_idx=seq_idx,
            precision=precision,
            hybrid_bmm=hybrid_bmm,
        )
        out.backward(dout)
        return out

    # 1. Exact parity check (forward + all 7 backward gradients)
    with torch.autocast("cuda", enabled=False):
        eager_out = run_eager().detach().float()
        eager_grads = [t.grad.detach().float().clone() for t in tensors]
        tri_out = run_triton().detach().float()
        tri_grads = [t.grad.detach().float().clone() for t in tensors]

    out_abs = (tri_out - eager_out).abs().max().item()
    out_rel = out_abs / max(eager_out.abs().max().item(), 1e-12)
    grad_rel = max(
        (tg - eg).abs().max().item() / max(eg.abs().max().item(), 1e-12)
        for tg, eg in zip(tri_grads, eager_grads, strict=True)
    )

    # 2. Timing + peak VRAM (single layer, and projected 23-layer Lightning cost)
    with torch.autocast("cuda", enabled=False):
        eager_ms, eager_mib = _time_fn(run_eager, warmup=warmup, iters=iters)
        tri_ms, tri_mib = _time_fn(run_triton, warmup=warmup, iters=iters)

    speedup = eager_ms / max(tri_ms, 1e-9)
    print(
        f"{label:22s} | eager={eager_ms:6.2f} ms ({eager_mib:7.1f} MiB) | "
        f"ssd={tri_ms:5.2f} ms ({tri_mib:6.1f} MiB) | "
        f"{speedup:5.2f}x (23L: {eager_ms * 23:6.1f}->{tri_ms * 23:5.1f} ms) | "
        f"fwd_abs={out_abs:.2e} fwd_rel={out_rel:.2e} max_grad_rel={grad_rel:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Nemotron-3.5-Lightning Mamba-2 SSD micro-benchmark")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=["auto", "tf32", "ieee", "bf16"],
        help="Precision mode (omit to benchmark Wave-5 hybrid strict-IEEE, Wave-3 pure-Triton IEEE, and TF32).",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required to run nemotron_ssd_bench.py")

    props = torch.cuda.get_device_properties(0)
    if args.precision is not None:
        configs = [(f"{args.precision} (hybrid_bmm=True)", args.precision, True)]
    else:
        configs = [
            ("Wave-5 auto (Hybrid Strict-IEEE cuBLAS SGEMM + Triton)", "auto", True),
            ("Wave-3 auto (Pure-Triton Strict-IEEE)", "auto", False),
            ("Reference tf32 (Pure-Triton TF32 — disallowed under highest)", "tf32", False),
        ]
    print(f"GPU: {props.name} ({props.total_memory / (1024**3):.1f} GiB)")
    print("Geometry: Nemotron-3.5-Lightning (H=64, P=64, G=8, N=128, Q=128, 23 Mamba layers)")
    for title, prec, hybrid in configs:
        print(f"\n=== {title} ===")
        print("-" * 128)
        for seq_len in args.seq_lens:
            _bench_case(
                label=f"sft_1x{seq_len}",
                batch=1,
                seq_len=seq_len,
                packed_docs=1,
                heads=64,
                head_dim=64,
                groups=8,
                state_size=128,
                chunk_size=128,
                precision=prec,
                hybrid_bmm=hybrid,
                warmup=args.warmup,
                iters=args.iters,
            )
        # Offline GRPO packed 8-row representative shape (~6,400 real tokens packed into 1 varlen row)
        _bench_case(
            label="grpo_packed_8x800",
            batch=1,
            seq_len=6400,
            packed_docs=8,
            heads=64,
            head_dim=64,
            groups=8,
            state_size=128,
            chunk_size=128,
            precision=prec,
            hybrid_bmm=hybrid,
            warmup=args.warmup,
            iters=args.iters,
        )


if __name__ == "__main__":
    main()
