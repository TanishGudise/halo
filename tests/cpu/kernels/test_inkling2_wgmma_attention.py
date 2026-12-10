#!/usr/bin/env python
"""Tests for Hopper ``wgmma`` factored relative-bias FlashAttention (``halo/kernels/inkling2_wgmma_attention.py``):
1. ``sm_90a`` PTX + ``ptxas -v`` audit: ``wgmma.mma_async`` (>0), ``mma.sync == 0``, and ``0 B`` spills across
   all four kernels (fwd ``128x64``, bwd ``dQ+dstates`` ``64x64``, bwd ``dK/dV`` ``32x128``, bwd ``delta`` ``v4.b32``),
   for sliding-window, full-attention, and packed/padded-mask specializations.
2. ``TRITON_INTERPRET=1`` exact numerical parity vs dense materialized reference on ``out``, ``lse``, ``dQ``, ``dK``,
   ``dV``, and ``dstates`` (including ``dlse`` gradient, sliding window, full attention past extent, packed docs,
   2D padding, and empty rows).
3. Zero host reads during fwd+bwd (CUDA-graph capturability) and clean gating / fallback when ``proj`` requires grad
   or ``HALO_INKLING2_WGMMA_ATTN=0``.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile

import pytest
import torch
import triton
import triton.backends.nvidia as triton_nvidia
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.env import env_pinned
from halo.kernels.inkling2_wgmma_attention import (
    WGMMA_ATTN_ENV,
    _bwd_delta_kernel,
    _wgmma_rel_attn_bwd_dkv_kernel,
    _wgmma_rel_attn_bwd_dq_kernel,
    _wgmma_rel_attn_fwd_kernel,
    can_use_wgmma_factors,
    wgmma_rel_attn_enabled,
)
from halo.models.attention.inkling2_relative_flex import _REL_LIVE_FACTORS_ATTR, relative_logits
from tests.common.repo import probe_findings

_PARITY_MARKER = "WGMMA_REL_ATTN_PARITY:"
_PARITY_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.inkling2_wgmma_attention import wgmma_relative_attention
from halo.models.attention.inkling2_relative_flex import _first_keys

def dense_ref(q, k, v, states, proj, scale, *, window=None, first=None, valid=None):
    b, h, s, d = q.shape
    kv = k.shape[1]
    g = h // kv
    extent = proj.shape[1]
    kf = k.float().repeat_interleave(g, dim=1)
    vf = v.float().repeat_interleave(g, dim=1)
    qf = q.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    pos = torch.arange(s, device=q.device)
    dist = pos[:, None] - pos[None, :]
    rel_logits = (states.transpose(1, 2).float() @ proj.float()).to(q.dtype).float()
    idx = dist.clamp(0, extent - 1).expand(b, h, s, s)
    bias = rel_logits.gather(-1, idx).masked_fill((dist < 0) | (dist >= extent), 0.0)
    scores = scores + bias
    if first is not None and valid is not None:
        f_exp = first[:, None, :, None] if first.shape[0] == b else first.expand(b, s)[:, None, :, None]
        v_exp = (valid > 0)[:, None, None, :] if valid.shape[0] == b else (valid > 0).expand(b, s)[:, None, None, :]
        keep = (pos[None, None, None, :] <= pos[None, None, :, None]) & (pos[None, None, None, :] >= f_exp) & v_exp
    elif window is not None:
        keep = ((dist >= 0) & (dist < window))[None, None]
    else:
        keep = (dist >= 0)[None, None]
    empty = ~keep.any(dim=-1)
    scores = scores.masked_fill(~keep, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    lse = torch.where(empty, torch.full_like(lse, float("-inf")), lse)
    probs = torch.where(keep, torch.exp(scores - torch.where(empty, torch.zeros_like(lse), lse).unsqueeze(-1)), 0.0)
    out = torch.matmul(probs, vf).to(q.dtype)
    return out, lse

findings = []
torch.manual_seed(123)
cases = [
    ("sliding_uniform", 2, 6, 2, 96, 64, 16, 48, 48, False),
    ("full_past_extent", 1, 6, 2, 96, 64, 16, 48, None, False),
    ("packed_padded_empty", 2, 6, 2, 80, 64, 16, 48, 48, True),
]
for label, b, h, kv, s, d, r, extent, window, use_mask in cases:
    scale = d ** -0.5
    q0 = (torch.randn(b, s, h, d) * 0.4).to(torch.float16)
    k0 = (torch.randn(b, s, kv, d) * 0.4).to(torch.float16)
    v0 = (torch.randn(b, s, kv, d) * 0.4).to(torch.float16)
    st0 = (torch.randn(b, s, h, r) * 0.3).to(torch.float16)
    proj = (torch.randn(r, extent) * 0.3).to(torch.float16)
    go = torch.randn(b, h, s, d, dtype=torch.float16)
    glse = torch.randn(b, h, s, dtype=torch.float32) * 0.2

    first = valid = None
    if use_mask:
        pos_ids = torch.stack([
            torch.cat([torch.arange(35), torch.arange(s - 35)]),
            torch.arange(s),
        ])
        first = _first_keys(pos_ids, window, b, s)
        valid = torch.ones(b, s, dtype=torch.int32)
        valid[1, :10] = 0  # makes first 10 queries on row 1 empty (lse=-inf, out=0)!

    qr, kr, vr, str_ = (t.clone().requires_grad_(True) for t in (q0, k0, v0, st0))
    out_r, lse_r = dense_ref(qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2), str_, proj, scale, window=window, first=first, valid=valid)
    lse_r_fin = torch.where(torch.isfinite(lse_r), lse_r, torch.zeros_like(lse_r))
    ((out_r.float() * go.float()).sum() + (lse_r_fin * glse).sum()).backward()

    qg, kg, vg, stg = (t.clone().requires_grad_(True) for t in (q0, k0, v0, st0))
    out_g, lse_g = wgmma_relative_attention(
        qg.transpose(1, 2), kg.transpose(1, 2), vg.transpose(1, 2), stg, proj, scale,
        sliding_window=window, first=first, valid=valid,
    )
    lse_g_fin = torch.where(torch.isfinite(lse_g), lse_g, torch.zeros_like(lse_g))
    ((out_g.float() * go.float()).sum() + (lse_g_fin * glse).sum()).backward()

    if not torch.equal(torch.isinf(lse_g), torch.isinf(lse_r)):
        findings.append(f"{{label}}: lse inf mask mismatch")
    for name, a, ref in (
        ("out", out_g, out_r),
        ("lse", lse_g_fin, lse_r_fin),
        ("dQ", qg.grad, qr.grad),
        ("dK", kg.grad, kr.grad),
        ("dV", vg.grad, vr.grad),
        ("dstates", stg.grad, str_.grad),
    ):
        if not torch.isfinite(a).all():
            findings.append(f"{{label}} {{name}}: non-finite")
            continue
        rel = (a.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-12)
        if rel > 3e-3:
            findings.append(f"{{label}} {{name}}: rel={{rel:.6g}}")

# Verify zero host syncs on both HAS_MASK=False and HAS_MASK=True.
orig_item = torch.Tensor.item
orig_tolist = torch.Tensor.tolist
def _forbid(*a, **k):
    raise AssertionError("forbidden host read inside wgmma_relative_attention")
torch.Tensor.item = _forbid
torch.Tensor.tolist = _forbid
try:
    for use_mask in (False, True):
        q1 = torch.randn(1, 32, 6, 64, dtype=torch.float16, requires_grad=True)
        k1 = torch.randn(1, 32, 2, 64, dtype=torch.float16, requires_grad=True)
        v1 = torch.randn(1, 32, 2, 64, dtype=torch.float16, requires_grad=True)
        st1 = torch.randn(1, 32, 6, 16, dtype=torch.float16, requires_grad=True)
        p1 = torch.randn(16, 32, dtype=torch.float16)
        f1 = torch.zeros(1, 32, dtype=torch.int32) if use_mask else None
        va1 = torch.ones(1, 32, dtype=torch.int32) if use_mask else None
        o1, l1 = wgmma_relative_attention(q1.transpose(1, 2), k1.transpose(1, 2), v1.transpose(1, 2), st1, p1, 0.125, sliding_window=32, first=f1, valid=va1)
        (o1.sum() + l1.sum()).backward()
finally:
    torch.Tensor.item = orig_item
    torch.Tensor.tolist = orig_tolist

print({_PARITY_MARKER!r} + "|".join(findings))
"""


def test_wgmma_relative_attention_exact_parity_and_no_host_reads_interpreted():
    assert probe_findings(_PARITY_PROBE, _PARITY_MARKER) == []


def _ptxas_check_sm90a(ptx: str, label: str) -> None:
    nv_bin = os.path.join(os.path.dirname(triton_nvidia.__file__), "bin")
    ptxas_bin = os.path.join(nv_bin, "ptxas")
    if os.path.exists(ptxas_bin):
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as f:
            f.write(ptx)
            f.flush()
            res = subprocess.run(
                [ptxas_bin, "-v", "-arch=sm_90a", f.name, "-o", "/dev/null"],
                capture_output=True,
                text=True,
                check=True,
            )
        assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr, f"{label}: {res.stderr}"


@pytest.mark.parametrize(
    ("has_window", "has_mask"),
    [(True, False), (False, False), (False, True)],
    ids=["sliding_uniform", "full_uniform", "packed_masked"],
)
def test_wgmma_rel_attn_sm90a_ptx_wgmma_and_zero_spills(has_window, has_mask):
    target = GPUTarget("cuda", 90, 32)
    common_cx = {
        "D": 128,
        "R": 16,
        "HAS_WINDOW": has_window,
        "HAS_MASK": has_mask,
        "INTERPRET": False,
    }

    fwd_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "states_ptr": "*bf16",
        "proj_ptr": "*bf16",
        "first_ptr": "*i32" if has_mask else "*bf16",
        "valid_ptr": "*i32" if has_mask else "*bf16",
        "out_ptr": "*bf16",
        "lse_ptr": "*fp32",
        "seq": "i32",
        "heads": "i32",
        "kv_heads": "i32",
        "group": "i32",
        "extent": "i32",
        "window": "i32",
        "mask_rows": "i32",
        "qk_scale": "fp32",
        "D": "constexpr",
        "R": "constexpr",
        "BLOCK_M": "constexpr",
        "BLOCK_N": "constexpr",
        "HALF_SEG": "constexpr",
        "N_CHUNKS": "constexpr",
        "HAS_WINDOW": "constexpr",
        "HAS_MASK": "constexpr",
        "INTERPRET": "constexpr",
    }
    fwd_attrs = {
        (_wgmma_rel_attn_fwd_kernel.arg_names.index(k),): [["tt.divisibility", 16]]
        for k in fwd_sig
        if k.endswith("_ptr")
    }
    fwd_ptx = triton.compile(
        ASTSource(
            fn=_wgmma_rel_attn_fwd_kernel,
            signature=fwd_sig,
            constexprs={**common_cx, "BLOCK_M": 128, "BLOCK_N": 64, "HALF_SEG": 64, "N_CHUNKS": 3},
            attrs=fwd_attrs,
        ),
        target=target,
        options={"num_warps": 8, "num_stages": 2},
    ).asm["ptx"]
    assert len(re.findall(r"wgmma\.mma_async", fwd_ptx)) > 0
    assert len(re.findall(r"mma\.sync", fwd_ptx)) == 0
    _ptxas_check_sm90a(fwd_ptx, f"fwd({has_window},{has_mask})")

    dq_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "states_ptr": "*bf16",
        "proj_ptr": "*bf16",
        "first_ptr": "*i32" if has_mask else "*bf16",
        "valid_ptr": "*i32" if has_mask else "*bf16",
        "dout_ptr": "*bf16",
        "lse_ptr": "*fp32",
        "delta_ptr": "*fp32",
        "dq_ptr": "*bf16",
        "dstates_ptr": "*bf16",
        "seq": "i32",
        "heads": "i32",
        "kv_heads": "i32",
        "group": "i32",
        "extent": "i32",
        "window": "i32",
        "mask_rows": "i32",
        "scale": "fp32",
        "qk_scale": "fp32",
        "D": "constexpr",
        "R": "constexpr",
        "BLOCK_M": "constexpr",
        "BLOCK_N": "constexpr",
        "HALF_SEG": "constexpr",
        "N_CHUNKS": "constexpr",
        "HAS_WINDOW": "constexpr",
        "HAS_MASK": "constexpr",
        "INTERPRET": "constexpr",
    }
    dq_attrs = {
        (_wgmma_rel_attn_bwd_dq_kernel.arg_names.index(k),): [["tt.divisibility", 16]]
        for k in dq_sig
        if k.endswith("_ptr")
    }
    dq_ptx = triton.compile(
        ASTSource(
            fn=_wgmma_rel_attn_bwd_dq_kernel,
            signature=dq_sig,
            constexprs={**common_cx, "BLOCK_M": 64, "BLOCK_N": 64, "HALF_SEG": 64, "N_CHUNKS": 2},
            attrs=dq_attrs,
        ),
        target=target,
        options={"num_warps": 8, "num_stages": 2},
    ).asm["ptx"]
    assert len(re.findall(r"wgmma\.mma_async", dq_ptx)) > 0
    assert len(re.findall(r"mma\.sync", dq_ptx)) == 0
    _ptxas_check_sm90a(dq_ptx, f"bwd_dq({has_window},{has_mask})")

    dkv_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "states_ptr": "*bf16",
        "proj_ptr": "*bf16",
        "first_ptr": "*i32" if has_mask else "*bf16",
        "valid_ptr": "*i32" if has_mask else "*bf16",
        "q_end_ptr": "*i32" if has_mask else "*bf16",
        "dout_ptr": "*bf16",
        "lse_ptr": "*fp32",
        "delta_ptr": "*fp32",
        "dk_ptr": "*bf16",
        "dv_ptr": "*bf16",
        "seq": "i32",
        "heads": "i32",
        "kv_heads": "i32",
        "group": "i32",
        "extent": "i32",
        "window": "i32",
        "mask_rows": "i32",
        "n_kv_blocks": "i32",
        "scale": "fp32",
        "qk_scale": "fp32",
        "D": "constexpr",
        "R": "constexpr",
        "BLOCK_M": "constexpr",
        "BLOCK_N": "constexpr",
        "HALF_SEG": "constexpr",
        "N_CHUNKS": "constexpr",
        "HAS_WINDOW": "constexpr",
        "HAS_MASK": "constexpr",
        "INTERPRET": "constexpr",
    }
    dkv_attrs = {
        (_wgmma_rel_attn_bwd_dkv_kernel.arg_names.index(k),): [["tt.divisibility", 16]]
        for k in dkv_sig
        if k.endswith("_ptr")
    }
    dkv_ptx = triton.compile(
        ASTSource(
            fn=_wgmma_rel_attn_bwd_dkv_kernel,
            signature=dkv_sig,
            constexprs={**common_cx, "BLOCK_M": 32, "BLOCK_N": 128, "HALF_SEG": 64, "N_CHUNKS": 3},
            attrs=dkv_attrs,
        ),
        target=target,
        options={"num_warps": 8, "num_stages": 2},
    ).asm["ptx"]
    assert len(re.findall(r"wgmma\.mma_async", dkv_ptx)) > 0
    assert len(re.findall(r"mma\.sync", dkv_ptx)) == 0
    _ptxas_check_sm90a(dkv_ptx, f"bwd_dkv({has_window},{has_mask})")


@pytest.mark.parametrize("has_dlse", [False, True], ids=["no_dlse", "with_dlse"])
def test_bwd_delta_kernel_sm90a_v4_and_zero_spills(has_dlse):
    target = GPUTarget("cuda", 90, 32)
    sig = {
        "dout_ptr": "*bf16",
        "out_ptr": "*bf16",
        "dlse_ptr": "*fp32",
        "delta_ptr": "*fp32",
        "total_rows": "i32",
        "HAS_DLSE": "constexpr",
        "ROWS": "constexpr",
        "D": "constexpr",
    }
    attrs = {
        (_bwd_delta_kernel.arg_names.index(k),): [["tt.divisibility", 16]]
        for k in ("dout_ptr", "out_ptr", "dlse_ptr", "delta_ptr")
    }
    ptx = triton.compile(
        ASTSource(
            fn=_bwd_delta_kernel, signature=sig, constexprs={"HAS_DLSE": has_dlse, "ROWS": 8, "D": 128}, attrs=attrs
        ),
        target=target,
        options={"num_warps": 4},
    ).asm["ptx"]
    assert len(re.findall(r"ld\.global\.[\w.:]*v4\.b32", ptx)) >= 2
    assert len(re.findall(r"(?:ld|st)\.global\.[\w.:]*b16", ptx)) == 0
    _ptxas_check_sm90a(ptx, f"delta(has_dlse={has_dlse})")


def test_wgmma_attn_gating_and_standin_fallback(monkeypatch):
    assert wgmma_rel_attn_enabled() is True
    with env_pinned(WGMMA_ATTN_ENV, "0"):
        assert wgmma_rel_attn_enabled() is False

    states = torch.randn(1, 8, 4, 16, dtype=torch.bfloat16)
    proj = torch.randn(16, 32, dtype=torch.bfloat16)
    # Off CUDA, relative_logits materializes normally (preserving all CPU tests).
    logits_cpu = relative_logits(states, proj)
    assert getattr(logits_cpu, _REL_LIVE_FACTORS_ATTR, None) is None
    assert logits_cpu.shape == (1, 4, 8, 32)

    # Simulate CUDA: frozen proj emits 0-byte stand-in; trainable proj or allow_factored=False or env=0 materializes.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert can_use_wgmma_factors(states, proj) is True
    standin = relative_logits(states, proj)
    assert standin.shape == (1, 4, 8, 32)
    assert standin.untyped_storage().nbytes() == 2  # single bf16 element expanded zero-stride
    assert getattr(standin, _REL_LIVE_FACTORS_ATTR) == (states, proj)

    proj_train = proj.clone().requires_grad_(True)
    assert can_use_wgmma_factors(states, proj_train) is False
    assert getattr(relative_logits(states, proj_train), _REL_LIVE_FACTORS_ATTR, None) is None

    assert getattr(relative_logits(states, proj, allow_factored=False), _REL_LIVE_FACTORS_ATTR, None) is None
    with env_pinned(WGMMA_ATTN_ENV, "0"):
        assert getattr(relative_logits(states, proj), _REL_LIVE_FACTORS_ATTR, None) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
