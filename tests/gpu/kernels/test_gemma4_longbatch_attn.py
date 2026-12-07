#!/usr/bin/env python
"""1-GPU B300 parity + timing check for Gemma 4 long-context global (D=512) and two-tri sliding (D=256) attention."""

from __future__ import annotations

import torch
import triton

from halo.kernels import gemma4_fused_ops as g4
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

_GLOBAL_H_Q = 16
_GLOBAL_H_KV = 2
_GLOBAL_D = 512
_GLOBAL_LAYERS = 5

_SLIDING_H_Q = 16
_SLIDING_H_KV = 8
_SLIDING_D = 256
_SLIDING_W = 1024
_SLIDING_LAYERS = 25


def _fp32_causal_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grad: torch.Tensor, *, window: int | None, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, seq, h_q, _ = q.shape
    h_kv = k.shape[2]
    grp = h_q // h_kv
    qf = q.detach().float().requires_grad_(True)
    kf = k.detach().float().requires_grad_(True)
    vf = v.detach().float().requires_grad_(True)
    kk = kf.repeat_interleave(grp, dim=2)
    vv = vf.repeat_interleave(grp, dim=2)
    pos = torch.arange(seq, device=q.device)
    allowed = pos[None, :] <= pos[:, None]
    if window is not None:
        allowed = allowed & ((pos[:, None] - pos[None, :]) < window)
    scores = (torch.einsum("bshd,bthd->bhst", qf, kk) * scale).masked_fill(~allowed[None, None], float("-inf"))
    out = torch.einsum("bhst,bthd->bshd", torch.softmax(scores, dim=-1), vv)
    dq, dk, dv = torch.autograd.grad(out, (qf, kf, vf), grad.float())
    return out.detach(), dq.detach(), dk.detach(), dv.detach()


def _max_abs(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.float() - ref.float()).abs().max().item())


def _bench_one_global_shape(batch: int, seq: int, device: torch.device) -> dict[str, float]:
    q_b = torch.randn(batch, seq, _GLOBAL_H_Q, _GLOBAL_D, device=device, dtype=torch.bfloat16, requires_grad=True)
    k_b = torch.randn(batch, seq, _GLOBAL_H_KV, _GLOBAL_D, device=device, dtype=torch.bfloat16, requires_grad=True)
    v_b = torch.randn(batch, seq, _GLOBAL_H_KV, _GLOBAL_D, device=device, dtype=torch.bfloat16, requires_grad=True)
    g_b = torch.randn_like(q_b)

    def _fwd():
        with torch.no_grad():
            g4.gemma4_global_attention(q_b.detach(), k_b.detach(), v_b.detach(), scale=1.0, force=True)

    def _fwd_bwd():
        q_b.grad = k_b.grad = v_b.grad = None
        y = g4.gemma4_global_attention(q_b, k_b, v_b, scale=1.0, force=True)
        assert y is not None
        y.backward(g_b)

    _fwd_bwd()
    torch.cuda.synchronize()
    fwd_ms = float(triton.testing.do_bench(_fwd, warmup=3, rep=15))
    tot_ms = float(triton.testing.do_bench(_fwd_bwd, warmup=3, rep=15))
    bwd_ms = max(0.0, tot_ms - fwd_ms)
    return {
        "fwd_x5_ms": round(fwd_ms * _GLOBAL_LAYERS, 2),
        "bwd_x5_ms": round(bwd_ms * _GLOBAL_LAYERS, 2),
        "total_x5_ms": round(tot_ms * _GLOBAL_LAYERS, 2),
    }


def _bench_global(device: torch.device) -> tuple[dict[str, bool], dict[str, object]]:
    checks: dict[str, bool] = {}
    metrics: dict[str, object] = {}

    # 1. Parity at realistic Gemma 4 QK-norm scale (rms(Q)~1.0, rms(K)~0.0625, scale=1.0).
    torch.manual_seed(11)
    q = torch.randn(1, 512, _GLOBAL_H_Q, _GLOBAL_D, device=device, dtype=torch.bfloat16)
    k = (torch.randn(1, 512, _GLOBAL_H_KV, _GLOBAL_D, device=device, dtype=torch.float32) * 0.0625).to(torch.bfloat16)
    v = torch.randn(1, 512, _GLOBAL_H_KV, _GLOBAL_D, device=device, dtype=torch.bfloat16)
    grad = torch.randn_like(q)
    ref_o, ref_dq, ref_dk, ref_dv = _fp32_causal_ref(q, k, v, grad, window=None, scale=1.0)

    qg = q.detach().clone().requires_grad_(True)
    kg = k.detach().clone().requires_grad_(True)
    vg = v.detach().clone().requires_grad_(True)
    out = g4.gemma4_global_attention(qg, kg, vg, scale=1.0, force=True)
    assert out is not None
    out.backward(grad)
    errs = {
        "o": _max_abs(out, ref_o),
        "dq": _max_abs(qg.grad, ref_dq),
        "dk": _max_abs(kg.grad, ref_dk),
        "dv": _max_abs(vg.grad, ref_dv),
    }
    metrics["global_parity_s512"] = errs
    checks["global_parity_o"] = errs["o"] <= 0.05
    checks["global_parity_dq"] = errs["dq"] <= 0.15
    checks["global_parity_dk"] = errs["dk"] <= 0.60
    checks["global_parity_dv"] = errs["dv"] <= 0.25
    metrics["global_cudnn_fwd_available"] = g4._try_cudnn_causal_forward(q, k, v, 1.0) is not None
    log(f"  [global parity s512] {errs} cudnn_fwd={metrics['global_cudnn_fwd_available']}")

    # 2. 5-layer B300 timings at key long-context / high-batch shapes.
    for batch, seq in ((8, 2048), (1, 8192), (2, 8192), (1, 16384)):
        row = _bench_one_global_shape(batch, seq, device)
        torch.cuda.empty_cache()
        tag = f"global_{seq}x{batch}"
        metrics[tag] = row
        log(f"  [{tag}] {row}")

    return checks, metrics


def _bench_one_sliding_shape(batch: int, seq: int, device: torch.device) -> dict[str, float]:
    q = torch.randn(batch, seq, _SLIDING_H_Q, _SLIDING_D, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, seq, _SLIDING_H_KV, _SLIDING_D, device=device, dtype=torch.bfloat16)
    v = torch.randn(batch, seq, _SLIDING_H_KV, _SLIDING_D, device=device, dtype=torch.bfloat16)
    grad = torch.randn_like(q)
    out, lse = g4._fa4_sliding_fwd(q, k, v, window=_SLIDING_W, scale=1.0)

    def _bwd_fa2():
        g4._fa2_sliding_bwd(grad, q, k, v, out, lse, window=_SLIDING_W, scale=1.0)

    def _bwd_tt_odd():
        g4._fa4_two_tri_sliding_bwd(grad, q, k, v, out, lse, window=_SLIDING_W, scale=1.0, pad_cross_even=False)

    def _bwd_tt_even():
        g4._fa4_two_tri_sliding_bwd(grad, q, k, v, out, lse, window=_SLIDING_W, scale=1.0, pad_cross_even=True)

    _bwd_fa2()
    _bwd_tt_odd()
    _bwd_tt_even()
    torch.cuda.synchronize()
    fa2_ms = float(triton.testing.do_bench(_bwd_fa2, warmup=3, rep=20))
    odd_ms = float(triton.testing.do_bench(_bwd_tt_odd, warmup=3, rep=20))
    even_ms = float(triton.testing.do_bench(_bwd_tt_even, warmup=3, rep=20))
    row: dict[str, float] = {
        "fa2_bwd_x25_ms": round(fa2_ms * _SLIDING_LAYERS, 2),
        "two_tri_bwd_x25_ms": round(odd_ms * _SLIDING_LAYERS, 2),
        "two_tri_even_bwd_x25_ms": round(even_ms * _SLIDING_LAYERS, 2),
        "delta_x25_ms": round((odd_ms - fa2_ms) * _SLIDING_LAYERS, 2),
    }

    # Detailed 4-stage micro-breakdown on 16384x1 (n_diag=16, odd n_cross=15) to isolate any FA4 odd-batch cost.
    if batch == 1 and seq == 16384:
        n_blk = seq // _SLIDING_W
        lse_diag = (
            lse.view(batch, _SLIDING_H_Q, n_blk, _SLIDING_W)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(n_blk, _SLIDING_H_Q, _SLIDING_W)
        )
        dq_buf, dk_buf, dv_buf = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        qc, kc, vc, oc, doc, lc = g4._pack_cross_tri_bwd(q, k, v, out, grad, lse, window=_SLIDING_W)
        dqc, dkc, dvc = g4._fa4_causal_bwd(doc, qc, kc, vc, oc, lc, scale=1.0)
        torch.cuda.synchronize()
        row["s16k_diag16_x25_ms"] = round(
            float(
                triton.testing.do_bench(
                    lambda: g4._fa4_causal_bwd(
                        grad.view(n_blk, _SLIDING_W, _SLIDING_H_Q, _SLIDING_D),
                        q.view(n_blk, _SLIDING_W, _SLIDING_H_Q, _SLIDING_D),
                        k.view(n_blk, _SLIDING_W, _SLIDING_H_KV, _SLIDING_D),
                        v.view(n_blk, _SLIDING_W, _SLIDING_H_KV, _SLIDING_D),
                        out.view(n_blk, _SLIDING_W, _SLIDING_H_Q, _SLIDING_D),
                        lse_diag,
                        scale=1.0,
                        dq=dq_buf.view(n_blk, _SLIDING_W, _SLIDING_H_Q, _SLIDING_D),
                        dk=dk_buf.view(n_blk, _SLIDING_W, _SLIDING_H_KV, _SLIDING_D),
                        dv=dv_buf.view(n_blk, _SLIDING_W, _SLIDING_H_KV, _SLIDING_D),
                    ),
                    warmup=3,
                    rep=20,
                )
            )
            * _SLIDING_LAYERS,
            2,
        )
        row["s16k_pack_x25_ms"] = round(
            float(
                triton.testing.do_bench(
                    lambda: g4._pack_cross_tri_bwd(q, k, v, out, grad, lse, window=_SLIDING_W), warmup=3, rep=20
                )
            )
            * _SLIDING_LAYERS,
            2,
        )
        row["s16k_cross15_x25_ms"] = round(
            float(
                triton.testing.do_bench(
                    lambda: g4._fa4_causal_bwd(doc, qc, kc, vc, oc, lc, scale=1.0), warmup=3, rep=20
                )
            )
            * _SLIDING_LAYERS,
            2,
        )
        row["s16k_add_x25_ms"] = round(
            float(
                triton.testing.do_bench(
                    lambda: g4._add_cross_tri_grads(dqc, dkc, dvc, dq_buf, dk_buf, dv_buf, window=_SLIDING_W),
                    warmup=3,
                    rep=20,
                )
            )
            * _SLIDING_LAYERS,
            2,
        )

    return row


def _bench_sliding_two_tri(device: torch.device) -> tuple[dict[str, bool], dict[str, object]]:
    checks: dict[str, bool] = {}
    metrics: dict[str, object] = {}

    if not (g4._has_fa4() and g4._has_fa4_bwd() and g4._has_fa2()):
        metrics["sliding_two_tri_skipped"] = "requires flash_attn + flash_attn.cute with _flash_attn_bwd"
        return checks, metrics

    # 1. Parity on divisible S=2048 and non-divisible S=2500 at Gemma 4 QK-norm scale.
    for seq in (2048, 2500):
        torch.manual_seed(23 + seq)
        q = torch.randn(1, seq, _SLIDING_H_Q, _SLIDING_D, device=device, dtype=torch.bfloat16)
        k = (torch.randn(1, seq, _SLIDING_H_KV, _SLIDING_D, device=device, dtype=torch.float32) * 0.0625).to(
            torch.bfloat16
        )
        v = torch.randn(1, seq, _SLIDING_H_KV, _SLIDING_D, device=device, dtype=torch.bfloat16)
        grad = torch.randn_like(q)
        ref_o, ref_dq, ref_dk, ref_dv = _fp32_causal_ref(q, k, v, grad, window=_SLIDING_W, scale=1.0)
        out, lse = g4._fa4_sliding_fwd(q, k, v, window=_SLIDING_W, scale=1.0)
        dq2, dk2, dv2 = g4._fa2_sliding_bwd(grad, q, k, v, out, lse, window=_SLIDING_W, scale=1.0)
        dq_tt, dk_tt, dv_tt = g4._fa4_two_tri_sliding_bwd(grad, q, k, v, out, lse, window=_SLIDING_W, scale=1.0)
        tt_err = {
            "o": _max_abs(out, ref_o),
            "dq": _max_abs(dq_tt, ref_dq),
            "dk": _max_abs(dk_tt, ref_dk),
            "dv": _max_abs(dv_tt, ref_dv),
        }
        fa2_err = {
            "dq": _max_abs(dq2, ref_dq),
            "dk": _max_abs(dk2, ref_dk),
            "dv": _max_abs(dv2, ref_dv),
        }
        metrics[f"sliding_two_tri_parity_s{seq}"] = {"two_tri": tt_err, "fa2": fa2_err}
        checks[f"sliding_two_tri_s{seq}_dq_ok"] = tt_err["dq"] <= max(0.05, 1.5 * fa2_err["dq"])
        checks[f"sliding_two_tri_s{seq}_dk_ok"] = tt_err["dk"] <= max(0.35, 1.5 * fa2_err["dk"])
        checks[f"sliding_two_tri_s{seq}_dv_ok"] = tt_err["dv"] <= max(0.08, 1.5 * fa2_err["dv"])
        log(f"  [sliding parity s{seq}] two_tri={tt_err} fa2={fa2_err}")

    # 2. Odd-batch B=15 check at 16384x1 (plus 8192x2 and 2048x8) comparing fa2 vs two_tri (odd vs even-padded cross).
    for batch, seq in ((1, 16384), (2, 8192), (8, 2048)):
        row = _bench_one_sliding_shape(batch, seq, device)
        torch.cuda.empty_cache()
        metrics[f"sliding_{seq}x{batch}"] = row
        log(f"  [sliding_{seq}x{batch}] {row}")

    return checks, metrics


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="gemma4_longbatch_attn")
def run(ctx):
    del ctx
    device = torch.device("cuda")
    g_checks, g_metrics = _bench_global(device)
    s_checks, s_metrics = _bench_sliding_two_tri(device)
    return {"checks": {**g_checks, **s_checks}, "metrics": {**g_metrics, **s_metrics}}


if __name__ == "__main__":
    run()
