#!/usr/bin/env python
"""Fused residual-add + RMSNorm Triton tests: TRITON_INTERPRET=1 exact parity, sm_90a 0-spill PTX, and Qwen3 stack parity."""

from __future__ import annotations

import copy
import re

import pytest
import torch
import triton
import triton.language as tl
from transformers import Qwen3Config, Qwen3ForCausalLM
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import fused_residual_rms_norm as frrn
from halo.models import decoder_layer_graphs as graphs
from halo.models.families import qwen3_fused_projections as qfp
from tests.common.repo import probe_findings

_MARKER = "FUSED_RES_RMS_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from tests.common.rms_norm_reference import interpreter_compat
interpreter_compat()
from halo.kernels import fused_residual_rms_norm as frrn

findings = []
for dtype in (torch.float32, torch.bfloat16):
    # Triton's CPU interpreter truncates bf16 conversions (up to ~1.5% relative error); fp32 checks exact math.
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    atol = 1e-4 if dtype == torch.float32 else 5e-2
    for offset in (0.0, 1.0):
        for has_dsum in (True, False):
            g = torch.Generator().manual_seed(17)
            rows, cols = 19, 96
            res = (torch.randn(rows, cols, generator=g) * 0.5).to(dtype)
            delta = (torch.randn(rows, cols, generator=g) * 0.5).to(dtype)
            w = (1.0 + torch.randn(cols, generator=g) * 0.1).to(dtype)
            dy = torch.randn(rows, cols, generator=g).to(dtype)
            dsum = torch.randn(rows, cols, generator=g).to(dtype) if has_dsum else None
            eps = 1e-6

            y_tri, sum_tri, rstd, bs, nw = frrn._triton_forward(res, delta, w, eps, offset)
            dtot_tri, dw_tri = frrn._triton_backward(dy, dsum, sum_tri, w, rstd, offset, bs, nw, programs=4)

            res_r = res.clone().requires_grad_(True)
            delta_r = delta.clone().requires_grad_(True)
            w_r = w.clone().requires_grad_(True)
            y_ref, sum_ref = frrn._eager_residual_rms_norm(res_r, delta_r, w_r, eps, offset)
            if has_dsum:
                torch.autograd.backward([y_ref, sum_ref], [dy, dsum])
            else:
                torch.autograd.backward([y_ref], [dy])

            for name, got, want in (
                ("sum", sum_tri, sum_ref),
                ("y", y_tri, y_ref),
                ("d_res", dtot_tri, res_r.grad),
                ("d_delta", dtot_tri, delta_r.grad),
                ("d_w", dw_tri, w_r.grad),
            ):
                if not torch.allclose(got.float(), want.float(), rtol=rtol, atol=atol):
                    diff = (got.float() - want.float()).abs().max().item()
                    findings.append(f"{{dtype}}/off={{offset}}/dsum={{has_dsum}}/{{name}}:max_diff={{diff:.4g}}")

print({_MARKER!r} + "|".join(findings))
"""


def test_fused_residual_rms_norm_triton_interpret_matches_eager():
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize("block_size", [4096, 8192])
@pytest.mark.parametrize("has_offset", [False, True])
def test_fused_residual_rms_norm_fwd_builds_for_sm90a_without_spills(block_size, has_offset):
    sig = {
        "RES_ptr": "*bf16",
        "res_row_stride": "i32",
        "DELTA_ptr": "*bf16",
        "delta_row_stride": "i32",
        "W_ptr": "*bf16",
        "Y_ptr": "*bf16",
        "y_row_stride": "i32",
        "SUM_ptr": "*bf16",
        "sum_row_stride": "i32",
        "RSTD_ptr": "*fp32",
        "n_cols": "i32",
        "eps": "fp32",
        "offset": "fp32",
        "HAS_OFFSET": "constexpr",
        "X_DTYPE": "constexpr",
        "BLOCK_SIZE": "constexpr",
    }
    src = ASTSource(
        fn=frrn._fused_residual_rms_norm_fwd_kernel,
        signature=sig,
        constexprs={"HAS_OFFSET": has_offset, "X_DTYPE": tl.bfloat16, "BLOCK_SIZE": block_size},
    )
    ptx = triton.compile(
        src, target=GPUTarget("cuda", 90, 32), options={"num_warps": frrn._num_warps_for_block(block_size)}
    ).asm["ptx"]
    assert re.search(r"^\.target sm_90a", ptx, re.M)
    assert "ld.local" not in ptx and "st.local" not in ptx, f"fwd spilled on sm_90a for BLOCK_SIZE={block_size}"


@pytest.mark.parametrize("block_size", [4096, 8192])
@pytest.mark.parametrize("has_dsum", [True, False])
def test_fused_residual_rms_norm_bwd_builds_for_sm90a_without_spills(block_size, has_dsum):
    sig = {
        "DY_ptr": "*bf16",
        "dy_row_stride": "i32",
        "DSUM_ptr": "*bf16",
        "dsum_row_stride": "i32",
        "X_ptr": "*bf16",
        "x_row_stride": "i32",
        "W_ptr": "*bf16",
        "RSTD_ptr": "*fp32",
        "DTOTAL_ptr": "*bf16",
        "dtotal_row_stride": "i32",
        "DW_PARTIALS_ptr": "*fp32",
        "dw_row_stride": "i32",
        "n_rows": "i32",
        "n_cols": "i32",
        "rows_per_prog": "i32",
        "offset": "fp32",
        "HAS_OFFSET": "constexpr",
        "HAS_DSUM": "constexpr",
        "X_DTYPE": "constexpr",
        "BLOCK_SIZE": "constexpr",
    }
    src = ASTSource(
        fn=frrn._fused_residual_rms_norm_bwd_kernel,
        signature=sig,
        constexprs={
            "HAS_OFFSET": False,
            "HAS_DSUM": has_dsum,
            "X_DTYPE": tl.bfloat16,
            "BLOCK_SIZE": block_size,
        },
    )
    ptx = triton.compile(
        src, target=GPUTarget("cuda", 90, 32), options={"num_warps": frrn._num_warps_for_block(block_size)}
    ).asm["ptx"]
    assert re.search(r"^\.target sm_90a", ptx, re.M)
    assert "ld.local" not in ptx and "st.local" not in ptx, (
        f"bwd spilled on sm_90a for BLOCK_SIZE={block_size}, has_dsum={has_dsum}"
    )


def test_unified_qwen3_stack_with_fused_residuals_matches_reference(monkeypatch):
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attn_implementation="eager",
    )
    ref = Qwen3ForCausalLM(cfg).train()
    fused = copy.deepcopy(ref)
    assert qfp.apply_qwen3_fused_projections(fused, fused.config) == 3
    assert graphs.install_unified_decoder_graph(fused, fused.config) is True

    # Force the fused residual loop inside _UnifiedDecoderStack to execute on CPU (using eager fallback math).
    fused_calls = [0]
    real_frrn = frrn.fused_residual_rms_norm

    def tracked_frrn(*args, **kwargs):
        fused_calls[0] += 1
        return real_frrn(*args, **kwargs)

    monkeypatch.setattr(graphs, "fused_residual_rms_norm", tracked_frrn)
    monkeypatch.setattr(graphs, "_cuda_training_call", lambda mod, h: mod.training and torch.is_grad_enabled())
    monkeypatch.setattr(graphs, "_use_fused_stack_residuals", lambda h: True)

    ids = torch.randint(0, 97, (1, 16), generator=torch.Generator().manual_seed(42))
    loss_r = ref(input_ids=ids, labels=ids, use_cache=False).loss
    loss_r.backward()

    with graphs.graph_scope():
        loss_f = fused(input_ids=ids, labels=ids, use_cache=False).loss
    loss_f.backward()

    # 3 layers * 2 residual+norm boundaries = 6 fused calls (3 intra + 2 inter + 1 final norm)!
    assert fused_calls[0] == 6
    torch.testing.assert_close(loss_f, loss_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fused.model.norm.weight.grad, ref.model.norm.weight.grad, rtol=1e-5, atol=1e-5)
    for i in range(3):
        torch.testing.assert_close(
            fused.model.layers[i].input_layernorm.weight.grad,
            ref.model.layers[i].input_layernorm.weight.grad,
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            fused.model.layers[i].post_attention_layernorm.weight.grad,
            ref.model.layers[i].post_attention_layernorm.weight.grad,
            rtol=1e-5,
            atol=1e-5,
        )
