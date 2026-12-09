#!/usr/bin/env python
"""Fused QKV + gate_up projections and zero-copy Triton SwiGLU for dense Qwen3 (CPU parity + sm_90a 0-spill PTX)."""

import copy
import re

import pytest
import torch
import triton
from transformers import Qwen3Config, Qwen3ForCausalLM
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import fused_gate_up_silu as gu_silu
from halo.models.families import qwen3_fused_projections as qfp


def _tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(cfg).train()


def test_fused_projections_match_unfused_forward_backward_and_state_dict():
    ref = _tiny_qwen3()
    initial = {k: v.clone() for k, v in ref.state_dict().items()}
    fused = copy.deepcopy(ref)

    assert qfp.apply_qwen3_fused_projections(fused, fused.config) == 2
    assert hasattr(fused.model.layers[0].self_attn, "qkv_proj")
    assert hasattr(fused.model.layers[0].mlp, "gate_up_proj")
    assert not hasattr(fused.model.layers[0].self_attn, "q_proj")
    assert not hasattr(fused.model.layers[0].mlp, "gate_proj")

    # State dict round-trip keeps standard HF unfused keys!
    emitted = fused.state_dict()
    assert set(emitted.keys()) == set(initial.keys())
    for k in initial:
        torch.testing.assert_close(emitted[k], initial[k])

    # Loading unfused HF state_dict into fused model works seamlessly.
    fused.load_state_dict(initial)

    ids = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(7))
    loss_ref = ref(input_ids=ids, labels=ids, use_cache=False).loss
    loss_fused = fused(input_ids=ids, labels=ids, use_cache=False).loss
    torch.testing.assert_close(loss_fused, loss_ref, rtol=1e-5, atol=1e-5)

    loss_ref.backward()
    loss_fused.backward()

    # Check gradients match across Q/K/V and gate/up slices!
    for i in range(2):
        r_attn, f_attn = ref.model.layers[i].self_attn, fused.model.layers[i].self_attn
        expected_qkv_grad = torch.cat(
            [r_attn.q_proj.weight.grad, r_attn.k_proj.weight.grad, r_attn.v_proj.weight.grad]
        )
        torch.testing.assert_close(f_attn.qkv_proj.weight.grad, expected_qkv_grad, rtol=1e-5, atol=1e-5)

        r_mlp, f_mlp = ref.model.layers[i].mlp, fused.model.layers[i].mlp
        expected_gu_grad = torch.cat([r_mlp.gate_proj.weight.grad, r_mlp.up_proj.weight.grad])
        torch.testing.assert_close(f_mlp.gate_up_proj.weight.grad, expected_gu_grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(f_mlp.down_proj.weight.grad, r_mlp.down_proj.weight.grad, rtol=1e-5, atol=1e-5)


def test_env_flag_disables_fusion(monkeypatch):
    monkeypatch.setenv(qfp.QWEN3_FUSED_PROJECTIONS_ENV, "0")
    model = _tiny_qwen3()
    assert qfp.apply_qwen3_fused_projections(model, model.config) == 0
    assert hasattr(model.model.layers[0].self_attn, "q_proj")


@pytest.mark.parametrize("kind", ["fwd", "bwd"])
def test_fused_gate_up_silu_builds_for_sm90a_without_spills(kind):
    if kind == "fwd":
        kernel = gu_silu._fused_gate_up_silu_fwd_kernel
        sig = {
            "gu_ptr": "*bf16",
            "gu_row_stride": "i32",
            "out_ptr": "*bf16",
            "out_row_stride": "i32",
            "n_cols": "i32",
            "BLOCK_M": "constexpr",
        }
    else:
        kernel = gu_silu._fused_gate_up_silu_bwd_kernel
        sig = {
            "dout_ptr": "*bf16",
            "dout_row_stride": "i32",
            "gu_ptr": "*bf16",
            "gu_row_stride": "i32",
            "dgu_ptr": "*bf16",
            "dgu_row_stride": "i32",
            "n_cols": "i32",
            "BLOCK_M": "constexpr",
        }
    src = ASTSource(fn=kernel, signature=sig, constexprs={"BLOCK_M": gu_silu._BLOCK_M})
    ptx = triton.compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": gu_silu._NUM_WARPS}).asm["ptx"]
    assert re.search(r"^\.target sm_90a", ptx, re.M)
    assert "ld.local" not in ptx and "st.local" not in ptx, f"{kind} spilled registers on sm_90a"
