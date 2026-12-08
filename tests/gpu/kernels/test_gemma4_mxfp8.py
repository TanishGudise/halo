#!/usr/bin/env python
"""Fast ~30 s 1-GPU B300 micro-benchmark & parity check for Gemma 4 Blackwell native MXFP8 (1x32 E4M3 + E8M0)
at exact Gemma 4 26B-A4B EP2 shapes (16384x1 / 8192x2 MoE experts and dense MLP / Q / O projections)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.lowp import mxfp8_blackwell as mxfp8
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

# Exact Gemma 4 26B-A4B EP2 shapes per rank (30 layers: 25 sliding + 5 global).
_EXPERTS_PER_RANK = 64
_TOP_K = 8
_HIDDEN = 2816
_MOE_INTER = 704
_DENSE_INTER = 2112
_LAYERS = 30
_SLIDING_LAYERS = 25
_GLOBAL_LAYERS = 5


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm().item() / bf.norm().clamp(min=1e-12).item())


def _bench_moe_shape(
    name: str,
    tokens_per_rank: int,
    k: int,
    n: int,
    device: torch.device,
) -> tuple[dict[str, bool], dict[str, object]]:
    """Compare BF16 ``grouped_mm`` vs native MXFP8 ``mxfp8_grouped_gemm`` (fwd + bwd) at exact EP2 expert shapes."""
    torch.manual_seed(0)
    total_routed = tokens_per_rank * _TOP_K
    base_per_expert = total_routed // _EXPERTS_PER_RANK
    counts = tuple([base_per_expert] * _EXPERTS_PER_RANK)
    offs = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0)

    x_bf = (torch.randn(total_routed, k, device=device, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    w_bf = (torch.randn(_EXPERTS_PER_RANK, k, n, device=device, dtype=torch.bfloat16) * (k**-0.5)).requires_grad_(True)
    grad = torch.randn(total_routed, n, device=device, dtype=torch.bfloat16) * 0.1

    y_bf = grouped_mm(x_bf, w_bf, offs=offs)
    dx_bf, dw_bf = torch.autograd.grad(y_bf, (x_bf, w_bf), grad)

    x_mx = x_bf.detach().clone().requires_grad_(True)
    w_mx = w_bf.detach().clone().requires_grad_(True)
    y_mx = mxfp8.mxfp8_grouped_gemm(x_mx, w_mx, offs=offs, weight_cacheable=True, recv_counts=counts)
    dx_mx, dw_mx = torch.autograd.grad(y_mx, (x_mx, w_mx), grad)

    y_cos, dx_cos, dw_cos = _cos(y_mx, y_bf), _cos(dx_mx, dx_bf), _cos(dw_mx, dw_bf)
    y_rel, dx_rel, dw_rel = _rel_err(y_mx, y_bf), _rel_err(dx_mx, dx_bf), _rel_err(dw_mx, dw_bf)

    def _bf_fwd():
        with torch.no_grad():
            grouped_mm(x_bf.detach(), w_bf.detach(), offs=offs)

    def _mx_fwd():
        with torch.no_grad():
            mxfp8.mxfp8_grouped_gemm(
                x_mx.detach(), w_mx.detach(), offs=offs, weight_cacheable=True, recv_counts=counts
            )

    def _bf_step():
        x_t = x_bf.detach().requires_grad_(True)
        w_bf.grad = None
        grouped_mm(x_t, w_bf, offs=offs).backward(grad)

    def _mx_step():
        x_t = x_mx.detach().requires_grad_(True)
        w_mx.grad = None
        mxfp8.mxfp8_grouped_gemm(x_t, w_mx, offs=offs, weight_cacheable=True, recv_counts=counts).backward(grad)

    torch.cuda.synchronize()
    bf_fwd_ms = float(triton.testing.do_bench(_bf_fwd, warmup=5, rep=20))
    mx_fwd_ms = float(triton.testing.do_bench(_mx_fwd, warmup=5, rep=20))
    bf_step_ms = float(triton.testing.do_bench(_bf_step, warmup=5, rep=20))
    mx_step_ms = float(triton.testing.do_bench(_mx_step, warmup=5, rep=20))

    checks = {
        f"{name}_y_cos_ok": y_cos > 0.998,
        f"{name}_dx_cos_ok": dx_cos > 0.998,
        f"{name}_dw_cos_ok": dw_cos > 0.995,
        f"{name}_y_rel_ok": y_rel < 0.045,
        f"{name}_finite": bool(y_mx.isfinite().all() and dx_mx.isfinite().all() and dw_mx.isfinite().all()),
    }
    metrics = {
        f"{name}_bf16_fwd_ms": round(bf_fwd_ms, 3),
        f"{name}_mxfp8_fwd_ms": round(mx_fwd_ms, 3),
        f"{name}_fwd_speedup": round(bf_fwd_ms / max(mx_fwd_ms, 1e-6), 3),
        f"{name}_bf16_step_ms": round(bf_step_ms, 3),
        f"{name}_mxfp8_step_ms": round(mx_step_ms, 3),
        f"{name}_step_speedup": round(bf_step_ms / max(mx_step_ms, 1e-6), 3),
        f"{name}_saved_x30_ms": round((bf_step_ms - mx_step_ms) * _LAYERS, 2),
        f"{name}_y_cos": round(y_cos, 6),
        f"{name}_dx_cos": round(dx_cos, 6),
        f"{name}_dw_cos": round(dw_cos, 6),
        f"{name}_y_rel": round(y_rel, 5),
        f"{name}_dx_rel": round(dx_rel, 5),
        f"{name}_dw_rel": round(dw_rel, 5),
    }
    log(
        f"MoE {name} (E={_EXPERTS_PER_RANK}, T={total_routed}, K={k}, N={n}): "
        f"fwd {bf_fwd_ms:.3f}->{mx_fwd_ms:.3f} ms ({metrics[f'{name}_fwd_speedup']:.2f}x) | "
        f"step {bf_step_ms:.3f}->{mx_step_ms:.3f} ms ({metrics[f'{name}_step_speedup']:.2f}x, "
        f"30L save={metrics[f'{name}_saved_x30_ms']:+.2f} ms) | "
        f"cos(y/dx/dw)={y_cos:.4f}/{dx_cos:.4f}/{dw_cos:.4f}"
    )
    return checks, metrics


def _bench_dense_shape(
    name: str,
    rows: int,
    k: int,
    n: int,
    layers: int,
    device: torch.device,
) -> tuple[dict[str, bool], dict[str, object]]:
    """Compare BF16 ``F.linear`` vs native MXFP8 ``mxfp8_linear`` (fwd + bwd) at Gemma 4 dense shapes."""
    torch.manual_seed(1)
    x_bf = (torch.randn(rows, k, device=device, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    w_bf = (torch.randn(n, k, device=device, dtype=torch.bfloat16) * (k**-0.5)).requires_grad_(True)
    grad = torch.randn(rows, n, device=device, dtype=torch.bfloat16) * 0.1

    y_bf = F.linear(x_bf, w_bf)
    dx_bf, dw_bf = torch.autograd.grad(y_bf, (x_bf, w_bf), grad)

    x_mx = x_bf.detach().clone().requires_grad_(True)
    w_mx = w_bf.detach().clone().requires_grad_(True)
    y_mx = mxfp8.mxfp8_linear(x_mx, w_mx)
    dx_mx, dw_mx = torch.autograd.grad(y_mx, (x_mx, w_mx), grad)

    y_cos, dx_cos, dw_cos = _cos(y_mx, y_bf), _cos(dx_mx, dx_bf), _cos(dw_mx, dw_bf)

    def _bf_step():
        x_t = x_bf.detach().requires_grad_(True)
        w_bf.grad = None
        F.linear(x_t, w_bf).backward(grad)

    def _mx_step():
        x_t = x_mx.detach().requires_grad_(True)
        w_mx.grad = None
        mxfp8.mxfp8_linear(x_t, w_mx).backward(grad)

    torch.cuda.synchronize()
    bf_ms = float(triton.testing.do_bench(_bf_step, warmup=5, rep=20))
    mx_ms = float(triton.testing.do_bench(_mx_step, warmup=5, rep=20))
    checks = {
        f"{name}_y_cos_ok": y_cos > 0.998,
        f"{name}_dx_cos_ok": dx_cos > 0.998,
        f"{name}_dw_cos_ok": dw_cos > 0.998,
    }
    metrics = {
        f"{name}_bf16_step_ms": round(bf_ms, 3),
        f"{name}_mxfp8_step_ms": round(mx_ms, 3),
        f"{name}_step_speedup": round(bf_ms / max(mx_ms, 1e-6), 3),
        f"{name}_saved_ms": round((bf_ms - mx_ms) * layers, 2),
        f"{name}_y_cos": round(y_cos, 6),
        f"{name}_dx_cos": round(dx_cos, 6),
        f"{name}_dw_cos": round(dw_cos, 6),
    }
    log(
        f"Dense {name} ({rows}x{k}->{n}, {layers}L): step {bf_ms:.3f}->{mx_ms:.3f} ms "
        f"({metrics[f'{name}_step_speedup']:.2f}x, save={metrics[f'{name}_saved_ms']:+.2f} ms) | "
        f"cos={y_cos:.4f}/{dx_cos:.4f}/{dw_cos:.4f}"
    )
    return checks, metrics


@gpu_test_main(exact_world_size=1, prefix="gemma4_mxfp8", partial_state=False)
def run(ctx) -> dict:
    device = torch.device("cuda", 0)
    caps = mxfp8.audit_blackwell_mxfp8_capabilities()
    log(f"Blackwell MXFP8 capability audit: {caps}")

    checks: dict[str, bool] = {
        "is_blackwell_or_mxfp8_api": bool(caps["has_scaled_mm"] and caps["has_scaled_grouped_mm"])
    }
    metrics: dict[str, object] = {"capabilities": caps}

    # Exact Gemma 4 16384x1 and 8192x2 shapes (both have 16384 tokens/rank -> 131,072 routed rows = 2048 rows/expert).
    for name, toks, k, n in (
        ("moe_16384_gate_up", 16384, _HIDDEN, 2 * _MOE_INTER),
        ("moe_16384_down", 16384, _MOE_INTER, _HIDDEN),
        ("moe_8192_gate_up", 8192, _HIDDEN, 2 * _MOE_INTER),
        ("moe_8192_down", 8192, _MOE_INTER, _HIDDEN),
    ):
        c, m = _bench_moe_shape(name, toks, k, n, device)
        checks.update(c)
        metrics.update(m)

    # Dense MLP (gate+up fused + down) and attention Q/O projections at 16384 tokens/rank.
    for name, rows, k, n, layers in (
        ("dense_16384_mlp_gate_up", 16384, _HIDDEN, 2 * _DENSE_INTER, _LAYERS),
        ("dense_16384_mlp_down", 16384, _DENSE_INTER, _HIDDEN, _LAYERS),
        ("dense_16384_sliding_q", 16384, _HIDDEN, 4096, _SLIDING_LAYERS),
        ("dense_16384_sliding_o", 16384, 4096, _HIDDEN, _SLIDING_LAYERS),
        ("dense_16384_global_q", 16384, _HIDDEN, 8192, _GLOBAL_LAYERS),
        ("dense_16384_global_o", 16384, 8192, _HIDDEN, _GLOBAL_LAYERS),
    ):
        c, m = _bench_dense_shape(name, rows, k, n, layers, device)
        checks.update(c)
        metrics.update(m)

    metrics["wgrad_2d2d_native"] = not mxfp8._WGRAD_2D2D_UNSUPPORTED
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
