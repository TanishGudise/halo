#!/usr/bin/env python
"""Fused QKV-split + QK-RMSNorm + RoPE kernel tests: TRITON_INTERPRET=1 fwd/bwd parity and sm_90a 0-spill PTX."""

import re

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import fused_qk_norm_rope as fqr
from tests.common.repo import probe_findings

_MARKER = "FUSED_QK_NORM_ROPE_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb
from halo.kernels.fused_qk_norm_rope import _FusedQKNormRoPE
from tests.common.rms_norm_reference import interpreter_compat
interpreter_compat()

torch.manual_seed(0)
B, S, nq, nkv, D = 2, 23, 4, 2, 16
Q, K, V = nq * D, nkv * D, nkv * D
eps = 1e-6
qkv = torch.randn(B, S, Q + K + V, dtype=torch.float32)
cos = torch.randn(B, S, D, dtype=torch.float32)
sin = torch.randn(B, S, D, dtype=torch.float32)
q_norm = Qwen3RMSNorm(D, eps=eps)
k_norm = Qwen3RMSNorm(D, eps=eps)
with torch.no_grad():
    q_norm.weight.normal_(1.0, 0.1)
    k_norm.weight.normal_(1.0, 0.1)

# Reference eager path
qkv_ref = qkv.clone().requires_grad_(True)
q_w_ref = q_norm.weight.detach().clone().requires_grad_(True)
k_w_ref = k_norm.weight.detach().clone().requires_grad_(True)
q_norm.weight = torch.nn.Parameter(q_w_ref)
k_norm.weight = torch.nn.Parameter(k_w_ref)
qr, kr, vr = qkv_ref.split((Q, K, V), dim=-1)
q_e = q_norm(qr.view(B, S, nq, D)).transpose(1, 2)
k_e = k_norm(kr.view(B, S, nkv, D)).transpose(1, 2)
v_e = vr.view(B, S, nkv, D).transpose(1, 2)
q_e, k_e = apply_rotary_pos_emb(q_e, k_e, cos, sin)

dq = torch.randn_like(q_e)
dk = torch.randn_like(k_e)
dv = torch.randn_like(v_e)
(q_e * dq).sum().add((k_e * dk).sum()).add((v_e * dv).sum()).backward()

# Fused Triton kernel path (under TRITON_INTERPRET=1)
qkv_f = qkv.clone().requires_grad_(True)
q_w_f = q_w_ref.detach().clone().requires_grad_(True)
k_w_f = k_w_ref.detach().clone().requires_grad_(True)
q_f, k_f, v_f = _FusedQKNormRoPE.apply(qkv_f, q_w_f, k_w_f, cos, sin, nq, nkv, D, eps)
(q_f * dq).sum().add((k_f * dk).sum()).add((v_f * dv).sum()).backward()

findings = []
for name, a, b in (
    ("q_out", q_f, q_e),
    ("k_out", k_f, k_e),
    ("v_out", v_f, v_e),
    ("d_qkv", qkv_f.grad, qkv_ref.grad),
    ("dq_w", q_w_f.grad, q_norm.weight.grad),
    ("dk_w", k_w_f.grad, k_norm.weight.grad),
):
    diff = (a - b).abs().max().item()
    if diff > 1e-4 or not a.isfinite().all():
        findings.append(f"{{name}}: max_diff={{diff:.3e}}")
print({marker!r} + "|".join(findings))
"""


def test_fused_qk_norm_rope_matches_eager_fwd_and_bwd():
    assert probe_findings(_PROBE.format(marker=_MARKER), _MARKER) == []


@pytest.mark.parametrize("kind", ["fwd", "bwd"])
def test_fused_qk_norm_rope_builds_for_sm90a_without_spills(kind):
    if kind == "fwd":
        kernel = fqr._fused_qk_norm_rope_fwd_kernel
        sig = {
            name: "constexpr"
            if name in ("HALF_DIM", "BLOCK_T")
            else "*fp32"
            if name in ("q_rstd_ptr", "k_rstd_ptr")
            else "*bf16"
            if name.endswith("_ptr")
            else "fp32"
            if name == "eps"
            else "i32"
            for name in kernel.arg_names
        }
        warps = fqr._FWD_WARPS
    else:
        kernel = fqr._fused_qk_norm_rope_bwd_kernel
        sig = {
            name: "constexpr"
            if name in ("HALF_DIM", "BLOCK_T")
            else "*fp32"
            if name in ("q_rstd_ptr", "k_rstd_ptr", "dq_w_partial_ptr", "dk_w_partial_ptr")
            else "*bf16"
            if name.endswith("_ptr")
            else "i32"
            for name in kernel.arg_names
        }
        warps = fqr._BWD_WARPS
    src = ASTSource(fn=kernel, signature=sig, constexprs={"HALF_DIM": 64, "BLOCK_T": fqr._BLOCK_T})
    ptx = triton.compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": warps}).asm["ptx"]
    assert re.search(r"^\.target sm_90a", ptx, re.M), "not built for sm_90a"
    assert "ld.local" not in ptx and "st.local" not in ptx, f"{kind} spilled registers on sm_90a"
