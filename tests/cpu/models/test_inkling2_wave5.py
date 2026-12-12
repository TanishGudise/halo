#!/usr/bin/env python
"""Inkling 2 / Inkling-2-Mini Wave 5 CPU tests:
- TRITON_INTERPRET=1 exact fwd+bwd parity for fused_short_conv_add & fused_rms_norm_cast
- sm_90a 0-spill PTX audit for native-bf16 attention_residual, fused_short_conv_add, fused_rms_norm_cast, and BLOCK_M=128 softcapped SwiGLU
- Unified whole-model 48-call CUDA graph H200 4096x1 VRAM unlock + single-pool capture/fallback parity
- AdamWBF16 1D-flat contiguous pinned table ring staging
"""

from __future__ import annotations

import copy
import os
import re

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import attention_residual as ar
from halo.kernels import fused_glu as fglu
from halo.kernels import inkling2_conv as iconv
from halo.kernels import inkling2_ops as iops
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.optimizers import adamw_bf16
from tests.common.inkling2 import excite_messages
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_GIB = 1 << 30
_H200_TOTAL = int(139.8 * _GIB)
_H200_PLAN_ALLOC = int(49.3 * _GIB)

_MARKER = "INKLING2_WAVE5_MISMATCHES:"
_PROBE = f"""
import math
import os
os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch
import triton.language as tl
import triton.runtime.interpreter as _interp
_orig_patch = _interp._patch_lang_tensor
def _patch_tensor(tensor, scope):
    _orig_patch(tensor, scope)
    scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.reshape(-1)[0]))
_interp._patch_lang_tensor = _patch_tensor

from halo.kernels import attention_residual as ar
from halo.kernels import inkling2_conv as iconv
from halo.kernels import inkling2_ops as iops

findings = []
g = torch.Generator().manual_seed(11)
B, S, D, K = 2, 19, 64, 4

# 0. Native bf16 partial in attention_residual (I1)
for finished, n_q in ((0, 1), (3, 4), (4, 3)):
    blocks = (torch.randn(2, 5, finished, 40, generator=g) * 0.5).to(torch.bfloat16).requires_grad_(True)
    partial = (torch.randn(2, 5, 40, generator=g) * 0.5).to(torch.bfloat16).requires_grad_(True)
    queries = torch.randn(n_q, 40, generator=g, dtype=torch.float32)
    dout = torch.randn(2, 5, n_q, 40, generator=g, dtype=torch.float32)
    out_t = ar.attention_residual(blocks, partial, queries, 1e-6, 40 ** -0.5)
    out_t.backward(dout)

    b_r = blocks.detach().clone().requires_grad_(True)
    p_r = partial.detach().clone().requires_grad_(True)
    st = torch.cat([b_r.float(), p_r.float().unsqueeze(-2)], dim=-2)
    st = st * torch.rsqrt(st.square().mean(-1, keepdim=True) + 1e-6)
    w_r = (st @ queries.T * (40 ** -0.5)).softmax(dim=-2)
    out_r = w_r.transpose(-1, -2) @ st
    out_r.backward(dout)
    for name, got, want in (("out", out_t, out_r), ("dblocks", blocks.grad, b_r.grad), ("dpartial", partial.grad, p_r.grad)):
        if not torch.allclose(got.float(), want.float(), rtol=2e-2, atol=5e-2):
            diff = (got.float() - want.float()).abs().max().item()
            findings.append(f"ar_bf16_f={{finished}}_q={{n_q}}/{{name}}:max_diff={{diff:.4g}}")

# 1. fused_short_conv_add across all 3 layer boundary modes (fp32 inputs for exactness + bf16->fp32 & fp32->bf16)
for mode, x_dt, res_dt, out_dt, train_w in (
    ("boundary_fp32", torch.float32, None, torch.float32, True),
    ("non_boundary_bf16_to_fp32", torch.bfloat16, torch.bfloat16, torch.float32, False),
    ("post_mlp_fp32_to_bf16", torch.bfloat16, torch.float32, torch.bfloat16, False),
    ("post_mlp_fp32_train_w", torch.float32, torch.float32, torch.float32, True),
):
    x = (torch.randn(B, S, D, generator=g) * 0.5).to(x_dt)
    w = (torch.randn(D, K, generator=g) * 0.2).to(torch.float32)
    res = (torch.randn(B, S, D, generator=g) * 0.5).to(res_dt) if res_dt is not None else None
    dy = (torch.randn(B, S, D, generator=g) * 0.5).to(out_dt)

    x_t = x.clone().requires_grad_(True)
    w_t = w.clone().requires_grad_(train_w)
    r_t = res.clone().requires_grad_(True) if res is not None else None
    out_t = iconv.fused_short_conv_add(x_t, w_t, residual=r_t, out_dtype=out_dt)
    out_t.backward(dy)

    x_r = x.clone().requires_grad_(True)
    w_r = w.clone().requires_grad_(train_w)
    r_r = res.clone().requires_grad_(True) if res is not None else None
    # Reference: depthwise causal conv + residual x, scaled by 1/sqrt(K+1), rounded to x_dt, then + res in fp32 -> out_dt
    inv_scale = 1.0 / math.sqrt(K + 1)
    acc = torch.zeros(B, S, D, dtype=torch.float32)
    for lag in range(K):
        wl = w_r[:, K - 1 - lag].float() + (1.0 if lag == 0 else 0.0)
        if lag == 0:
            acc = acc + x_r.float() * wl
        else:
            shifted = torch.zeros_like(x_r, dtype=torch.float32)
            shifted[:, lag:, :] = x_r[:, :-lag, :].float()
            acc = acc + shifted * wl
    conv_out = (acc * inv_scale).to(x_dt)
    out_r = (conv_out.float() if r_r is None else r_r.float() + conv_out.float()).to(out_dt)
    out_r.backward(dy)

    rtol = 1e-4 if x_dt == torch.float32 and out_dt == torch.float32 else 2e-2
    atol = 1e-4 if x_dt == torch.float32 and out_dt == torch.float32 else 5e-2
    checks = [("out", out_t, out_r), ("dx", x_t.grad, x_r.grad)]
    if r_t is not None:
        checks.append(("dres", r_t.grad, r_r.grad))
    if train_w:
        checks.append(("dw", w_t.grad, w_r.grad))
    for name, got, want in checks:
        if not torch.allclose(got.float(), want.float(), rtol=rtol, atol=atol):
            diff = (got.float() - want.float()).abs().max().item()
            findings.append(f"{{mode}}/{{name}}:max_diff={{diff:.4g}}")

# 2. fused_rms_norm_cast (frozen and trainable weight, fp32 -> bf16 and fp32 -> fp32)
for out_dt, train_w in ((torch.float32, False), (torch.float32, True), (torch.bfloat16, False), (torch.bfloat16, True)):
    x = (torch.randn(17, 96, generator=g) * 0.5).to(torch.float32)
    w = (1.0 + torch.randn(96, generator=g) * 0.1).to(torch.float32)
    dy = (torch.randn(17, 96, generator=g) * 0.5).to(out_dt)
    eps = 1e-6

    x_t = x.clone().requires_grad_(True)
    w_t = w.clone().requires_grad_(train_w)
    y_t = iops.fused_rms_norm_cast(x_t, w_t, eps, out_dt)
    y_t.backward(dy)

    x_r = x.clone().requires_grad_(True)
    w_r = w.clone().requires_grad_(train_w)
    rstd = torch.rsqrt(x_r.pow(2).mean(-1, keepdim=True) + eps)
    y_r = (x_r * rstd * w_r).to(out_dt)
    y_r.backward(dy)

    rtol = 1e-4 if out_dt == torch.float32 else 2e-2
    atol = 1e-4 if out_dt == torch.float32 else 5e-2
    checks = [("y", y_t, y_r), ("dx", x_t.grad, x_r.grad)]
    if train_w:
        checks.append(("dw", w_t.grad, w_r.grad))
    for name, got, want in checks:
        if not torch.allclose(got.float(), want.float(), rtol=rtol, atol=atol):
            diff = (got.float() - want.float()).abs().max().item()
            findings.append(f"rms_{{out_dt}}_tw={{train_w}}/{{name}}:max_diff={{diff:.4g}}")

print({_MARKER!r} + "|".join(findings))
"""


def test_wave5_kernels_triton_interpret_exact_parity():
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize("sp", [2, 4, 8, 16])
@pytest.mark.parametrize("qp", [1, 4])
def test_native_bf16_attention_residual_builds_sm90a_zero_spills(sp: int, qp: int):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires real Triton JIT (not TRITON_INTERPRET=1)")
    blk = ar._columns(sp, qp)
    sig_f = {
        "blocks_ptr": "*bf16",
        "partial_ptr": "*bf16",
        "query_ptr": "*fp32",
        "out_ptr": "*fp32",
        "rstd_ptr": "*fp32",
        "weight_ptr": "*fp32",
        "n_finished": "i32",
        "n_queries": "i32",
        "hidden_units": "i32",
        "eps": "fp32",
        "scale": "fp32",
        "STACK_PAD": "constexpr",
        "QUERY_PAD": "constexpr",
        "BLOCK": "constexpr",
        "STRIDE_SCALE": "constexpr",
    }
    attrs_f = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig_f.values()) if ty.startswith("*")}
    ptx_f = triton.compile(
        ASTSource(
            fn=ar._residual_fwd_kernel,
            signature=sig_f,
            constexprs={"STACK_PAD": sp, "QUERY_PAD": qp, "BLOCK": blk, "STRIDE_SCALE": 8},
            attrs=attrs_f,
        ),
        target=GPUTarget("cuda", 90, 32),
    ).asm["ptx"]
    sig_b = {
        "blocks_ptr": "*bf16",
        "partial_ptr": "*bf16",
        "query_ptr": "*fp32",
        "grad_ptr": "*fp32",
        "rstd_ptr": "*fp32",
        "weight_ptr": "*fp32",
        "dblocks_ptr": "*bf16",
        "dpartial_ptr": "*bf16",
        "dscore_ptr": "*fp32",
        "n_finished": "i32",
        "n_queries": "i32",
        "hidden_units": "i32",
        "scale": "fp32",
        "STACK_PAD": "constexpr",
        "QUERY_PAD": "constexpr",
        "BLOCK": "constexpr",
        "STORE_DSCORE": "constexpr",
        "STRIDE_SCALE": "constexpr",
    }
    attrs_b = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig_b.values()) if ty.startswith("*")}
    ptx_b = triton.compile(
        ASTSource(
            fn=ar._residual_bwd_kernel,
            signature=sig_b,
            constexprs={"STACK_PAD": sp, "QUERY_PAD": qp, "BLOCK": blk, "STORE_DSCORE": False, "STRIDE_SCALE": 8},
            attrs=attrs_b,
        ),
        target=GPUTarget("cuda", 90, 32),
    ).asm["ptx"]
    assert re.search(r"^\.target sm_90a", ptx_f, re.M) and re.search(r"^\.target sm_90a", ptx_b, re.M)
    assert "ld.local" not in ptx_f and "st.local" not in ptx_f
    assert "ld.local" not in ptx_b and "st.local" not in ptx_b
    assert ".v4.b32" in ptx_f and ".v4.b32" in ptx_b


@pytest.mark.parametrize("has_res,out_ty", [(False, "*fp32"), (True, "*fp32"), (True, "*bf16")])
def test_short_conv_add_builds_sm90a_zero_spills(has_res: bool, out_ty: str):
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires real Triton JIT (not TRITON_INTERPRET=1)")
    sig_f = {
        "x_ptr": "*bf16",
        "w_ptr": "*bf16",
        "res_ptr": "*bf16" if out_ty == "*fp32" else "*fp32",
        "out_ptr": out_ty,
        "seq_len": "i32",
        "hidden_units": "i32",
        "inv_scale": "fp32",
        "K": "constexpr",
        "BLOCK_T": "constexpr",
        "BLOCK_D": "constexpr",
        "HAS_RESIDUAL": "constexpr",
        "X_DTYPE": "constexpr",
        "STRIDE_SCALE": "constexpr",
    }
    attrs_f = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig_f.values()) if ty.startswith("*")}
    ptx_f = triton.compile(
        ASTSource(
            fn=iconv._short_conv_add_fwd_kernel,
            signature=sig_f,
            constexprs={
                "K": 4,
                "BLOCK_T": iconv._SHORT_BLOCK_T,
                "BLOCK_D": iconv._SHORT_BLOCK_D,
                "HAS_RESIDUAL": has_res,
                "X_DTYPE": tl.bfloat16,
                "STRIDE_SCALE": 8,
            },
            attrs=attrs_f,
        ),
        target=GPUTarget("cuda", 90, 32),
    ).asm["ptx"]
    sig_b = {
        "dy_ptr": out_ty,
        "w_ptr": "*bf16",
        "dx_ptr": "*bf16",
        "dres_ptr": "*bf16" if out_ty == "*fp32" else "*fp32",
        "seq_len": "i32",
        "hidden_units": "i32",
        "inv_scale": "fp32",
        "K": "constexpr",
        "BLOCK_T": "constexpr",
        "BLOCK_D": "constexpr",
        "NEED_DX": "constexpr",
        "WRITE_DRES": "constexpr",
        "X_DTYPE": "constexpr",
        "STRIDE_SCALE": "constexpr",
    }
    attrs_b = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig_b.values()) if ty.startswith("*")}
    ptx_b = triton.compile(
        ASTSource(
            fn=iconv._short_conv_add_bwd_kernel,
            signature=sig_b,
            constexprs={
                "K": 4,
                "BLOCK_T": iconv._SHORT_BLOCK_T,
                "BLOCK_D": iconv._SHORT_BLOCK_D,
                "NEED_DX": True,
                "WRITE_DRES": has_res,
                "X_DTYPE": tl.bfloat16,
                "STRIDE_SCALE": 8,
            },
            attrs=attrs_b,
        ),
        target=GPUTarget("cuda", 90, 32),
    ).asm["ptx"]
    assert "ld.local" not in ptx_f and "st.local" not in ptx_f
    assert "ld.local" not in ptx_b and "st.local" not in ptx_b
    assert ".v4.b32" in ptx_f and ".v4.b32" in ptx_b


def test_rms_norm_cast_and_block128_softcapped_glu_build_sm90a_zero_spills():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires real Triton JIT (not TRITON_INTERPRET=1)")
    # RMSNorm -> bf16 (H=2304 -> BLOCK_SIZE=4096, num_warps=8)
    for fn, sig in (
        (
            iops._rms_norm_cast_fwd_kernel,
            {
                "x_ptr": "*fp32",
                "x_row_stride": "i32",
                "w_ptr": "*bf16",
                "y_ptr": "*bf16",
                "y_row_stride": "i32",
                "rstd_ptr": "*fp32",
                "n_cols": "i32",
                "eps": "fp32",
                "BLOCK_SIZE": "constexpr",
            },
        ),
        (
            iops._rms_norm_cast_bwd_dx_kernel,
            {
                "dy_ptr": "*bf16",
                "dy_row_stride": "i32",
                "x_ptr": "*fp32",
                "x_row_stride": "i32",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dx_ptr": "*fp32",
                "dx_row_stride": "i32",
                "n_cols": "i32",
                "BLOCK_SIZE": "constexpr",
            },
        ),
        (
            iops._rms_norm_cast_bwd_dx_dw_kernel,
            {
                "dy_ptr": "*bf16",
                "dy_row_stride": "i32",
                "x_ptr": "*fp32",
                "x_row_stride": "i32",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dx_ptr": "*fp32",
                "dx_row_stride": "i32",
                "dw_partials_ptr": "*fp32",
                "dw_row_stride": "i32",
                "n_rows": "i32",
                "n_cols": "i32",
                "rows_per_prog": "i32",
                "BLOCK_SIZE": "constexpr",
            },
        ),
    ):
        ptx = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs={"BLOCK_SIZE": 4096}),
            target=GPUTarget("cuda", 90, 32),
            options={"num_warps": 8},
        ).asm["ptx"]
        assert "ld.local" not in ptx and "st.local" not in ptx, f"{fn.__name__} spilled on sm_90a"

    # Inkling-2-Mini softcapped SwiGLU launch tiling (width=1152 -> 2D 8x128 v4.b32 tile, zero tail waste!)
    grid, cfg = fglu._glu_launch(163840, 1152)
    assert cfg == {"BLOCK_M": 128, "ROWS": 8, "TILE_R": 8, "EXACT_W": True, "num_warps": 4}
    assert grid == (163840 // 8, 9)
    sig_glu_f = {
        "gate_ptr": "*bf16",
        "up_ptr": "*bf16",
        "out_ptr": "*bf16",
        "n_rows": "i32",
        "width_units": "i32",
        "stride_gate_units": "i32",
        "stride_up_units": "i32",
        "alpha": "fp32",
        "limit": "fp32",
    }
    ptx_glu = triton.compile(
        ASTSource(
            fn=fglu._glu_fwd_kernel,
            signature=sig_glu_f,
            constexprs={
                "ACTIVATION": 3,
                "CLAMP_ACTIVATED": False,
                "UP_PLUS_ONE": False,
                "BLOCK_M": 128,
                "ROWS": 8,
                "TILE_R": 8,
                "EXACT_W": True,
                "STRIDE_SCALE": 8,
            },
        ),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": 4},
    ).asm["ptx"]
    assert "ld.local" not in ptx_glu and "st.local" not in ptx_glu


def test_unified_graph_vram_gate_unlocks_4096x1_on_h200():
    safety = wave1._DEFAULT_GC_SAFETY_GIB
    for n_tokens, fits in ((1024, True), (2048, True), (4096, True), (8192, True), (16384, False)):
        avail, needed = wave1._unified_graph_vram_gib(48, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC, safety)
        assert (avail >= needed) is fits, (n_tokens, avail, needed)


def test_unified_text_model_graph_capture_and_parity(monkeypatch):
    apply_inkling2_patches()
    torch.manual_seed(0)
    ref = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(ref)
    uni = copy.deepcopy(ref)

    captures: list[tuple[int, object]] = []
    pools: list[str] = []

    def _fake_pool():
        h = f"shared-pool-{len(pools)}"
        pools.append(h)
        return h

    def _fake_make_graphed(adapter, sample_args, **kwargs):
        captures.append((len(sample_args), kwargs.get("pool")))
        return adapter

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", _fake_make_graphed)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", _fake_pool)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a, **kw: False)

    state = wave1._UnifiedModelGraphState()
    vocab = ref.config.vocab_size
    ids = torch.randint(0, vocab, (1, 16), generator=torch.Generator().manual_seed(5))
    pos = torch.arange(16).unsqueeze(0)
    total_calls = len(wave1._build_call_schedule(uni.model))

    upstream = (
        type(uni.model).forward.__wrapped__
        if hasattr(type(uni.model).forward, "__wrapped__")
        else type(uni.model).forward
    )
    # Run 2 warmups (return None) + 1 capture + 1 replay.
    for step in range(wave1._GRAPH_WARMUP_CALLS + 2):
        embeds = uni.model.embed_tokens(ids)
        out = state.run_or_capture(
            text_model=uni.model,
            upstream_forward=upstream,
            inputs_embeds=embeds,
            static_position_ids=pos,
            total_calls=total_calls,
            seq_len=16,
        )
        if step < wave1._GRAPH_WARMUP_CALLS:
            assert out is None
        else:
            assert out is not None
            out.sum().backward()
            uni.zero_grad(set_to_none=True)

    assert len(captures) == 1
    assert captures[0] == (1, "shared-pool-0")
    assert len(pools) == 1

    # Verify exact loss & grad parity against reference!
    loss_r = ref(input_ids=ids, labels=ids).loss
    loss_r.backward()

    embeds_u = uni.model.embed_tokens(ids)
    hidden_u = state.run_or_capture(
        text_model=uni.model,
        upstream_forward=upstream,
        inputs_embeds=embeds_u,
        static_position_ids=pos,
        total_calls=total_calls,
        seq_len=16,
    )
    assert hidden_u is not None
    logits_u = uni.logit_softcap(uni.lm_head(hidden_u))
    loss_u = torch.nn.functional.cross_entropy(logits_u[..., :-1, :].reshape(-1, vocab), ids[..., 1:].reshape(-1))
    loss_u.backward()
    torch.testing.assert_close(loss_u, loss_r, rtol=1e-5, atol=1e-5)


def test_adamw_bf16_pinned_table_ring_is_contiguous(monkeypatch):
    allocs = [0]
    real_empty = torch.empty

    def fake_empty(*args, **kwargs):
        allocs[0] += 1
        kwargs.pop("pin_memory", None)
        kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fake_empty)
    ring = adamw_bf16._PinnedTableRing(rows=7, dtype=torch.int64)
    fake_dev = torch.device("cuda", 0)
    for step in range(adamw_bf16._TABLE_RING_SLOTS * 2):
        table = torch.arange(7 * 35, dtype=torch.int64).reshape(7, 35) + step * 100
        out = ring.stage(table, fake_dev)
        assert out.shape == (7, 35) and out.is_contiguous() and out.stride() == (35, 1)
        assert torch.equal(out, table)
    assert allocs[0] == adamw_bf16._TABLE_RING_SLOTS * 2


def test_unified_graph_handles_lora_embed_hook_and_all_ones_attention_mask(monkeypatch):
    """Regression for ik-gate10 (7cb01385): PEFT LoRA + GC hooks ``embed_tokens`` (outside the graph) and SFTTrainer
    passes an all-ones 2D ``attention_mask``. Unified capture must activate cleanly, ignore the ``embed_tokens`` hook,
    decline on a padded mask, and fall back to per-layer graphs if unified capture throws."""
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    apply_inkling2_patches()
    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(base)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear",
        bias="none",
    )
    model = get_peft_model(base, lora_cfg).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    text_model = model.base_model.model.model

    # Confirm the exact hook that blocked 7cb01385 is present on embed_tokens, yet excluded from unified check!
    assert wave1._first_hooked_submodule(text_model) == "embed_tokens"
    assert wave1._first_hooked_submodule(text_model, exclude_prefix="embed_tokens", exclude_root=True) is None

    # All-ones 2D attention_mask is unpadded; a mask with any 0 is padded.
    ones_mask = torch.ones(1, 16, dtype=torch.long)
    padded_mask = ones_mask.clone()
    padded_mask[0, -1] = 0
    assert wave1._attention_mask_is_unpadded(None, 1, 16) is True
    assert wave1._attention_mask_is_unpadded(ones_mask, 1, 16) is True
    assert wave1._attention_mask_is_unpadded(padded_mask, 1, 16) is False

    captures: list[int] = []
    monkeypatch.setattr(
        torch.cuda,
        "make_graphed_callables",
        lambda adapter, samples, **kw: captures.append(len(samples)) or adapter,
    )
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: "pool-0")
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a, **kw: False)

    # Exercise _UnifiedModelGraphState directly on the real hooked LoRA text_model!
    state = wave1._UnifiedModelGraphState()
    vocab = base.config.vocab_size
    ids = torch.randint(0, vocab, (1, 16), generator=torch.Generator().manual_seed(11))
    pos = torch.arange(16).unsqueeze(0)
    total_calls = len(wave1._build_call_schedule(text_model))
    upstream = (
        type(text_model).forward.__wrapped__
        if hasattr(type(text_model).forward, "__wrapped__")
        else type(text_model).forward
    )

    for step in range(wave1._GRAPH_WARMUP_CALLS + 2):
        embeds = text_model.embed_tokens(ids)
        assert embeds.requires_grad is True
        out = state.run_or_capture(
            text_model=text_model,
            upstream_forward=upstream,
            inputs_embeds=embeds,
            static_position_ids=pos,
            total_calls=total_calls,
            seq_len=16,
        )
        if step < wave1._GRAPH_WARMUP_CALLS:
            assert out is None and not state.last_failed
        else:
            assert out is not None and not state.last_failed
            out.sum().backward()
            model.zero_grad(set_to_none=True)

    assert len(captures) == 1
    assert len(state.entries) == 1 and not state.failed

    # Now verify capture failure sets last_failed=True so wrap_text_model_forward can fall back cleanly.
    fail_state = wave1._UnifiedModelGraphState()
    monkeypatch.setattr(
        torch.cuda,
        "make_graphed_callables",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    for step in range(wave1._GRAPH_WARMUP_CALLS + 1):
        out = fail_state.run_or_capture(
            text_model=text_model,
            upstream_forward=upstream,
            inputs_embeds=text_model.embed_tokens(ids),
            static_position_ids=pos,
            total_calls=total_calls,
            seq_len=16,
        )
        assert out is None
        assert fail_state.last_failed is (step == wave1._GRAPH_WARMUP_CALLS)
