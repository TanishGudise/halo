"""CPU tests for Gemma 4 3-tier selective activation checkpointing (SAC) and MLP-overlap safety guards."""

from __future__ import annotations

import functools
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import CheckpointPolicy, checkpoint

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.models.families import gemma4, gemma4_sac
from halo.models.gradient_checkpointing import RecomputeScope, active_recompute_scope, scoped_checkpoint_func


def test_gemma4_sac_env_and_rank_uniform_registration(monkeypatch):
    """``HALO_GEMMA4_SAC`` defaults ON, honors overrides, and is tracked in ``rank_uniform_settings()``."""
    monkeypatch.delenv("HALO_GEMMA4_SAC", raising=False)
    assert gemma4_sac.gemma4_sac_enabled() is True
    assert rank_uniform_settings()["HALO_GEMMA4_SAC"] is True

    monkeypatch.setenv("HALO_GEMMA4_SAC", "0")
    assert gemma4_sac.gemma4_sac_enabled() is False
    assert rank_uniform_settings()["HALO_GEMMA4_SAC"] is False


def test_gemma4_sac_policy_decisions():
    """Saves long-contraction matmuls (>=2048) and SDPA; recomputes short-contraction expert down (704) and pointwise."""
    aten = torch.ops.aten
    big_left = torch.empty((4, 2048))
    huge_left = torch.empty((4, 2816))
    small_left = torch.empty((4, 704))
    rhs_big = torch.empty((2048, 32))
    rhs_small = torch.empty((704, 32))
    bias = torch.empty((32,))

    assert gemma4_sac.gemma4_sac_policy(None, aten.mm.default, big_left, rhs_big) is CheckpointPolicy.MUST_SAVE
    assert gemma4_sac.gemma4_sac_policy(None, aten.mm.default, huge_left, rhs_big) is CheckpointPolicy.MUST_SAVE
    assert (
        gemma4_sac.gemma4_sac_policy(None, aten.mm.default, small_left, rhs_small) is CheckpointPolicy.PREFER_RECOMPUTE
    )
    assert (
        gemma4_sac.gemma4_sac_policy(None, aten.addmm.default, bias, big_left, rhs_big) is CheckpointPolicy.MUST_SAVE
    )
    assert (
        gemma4_sac.gemma4_sac_policy(None, aten.addmm.default, bias, small_left, rhs_small)
        is CheckpointPolicy.PREFER_RECOMPUTE
    )
    assert (
        gemma4_sac.gemma4_sac_policy(None, aten.bmm.default, torch.empty((2, 4, 2112)), torch.empty((2, 2112, 8)))
        is CheckpointPolicy.MUST_SAVE
    )
    assert (
        gemma4_sac.gemma4_sac_policy(None, aten._grouped_mm.default, huge_left, torch.empty((2, 2816, 16)))
        is CheckpointPolicy.MUST_SAVE
    )
    assert (
        gemma4_sac.gemma4_sac_policy(None, aten._grouped_mm.default, small_left, torch.empty((2, 704, 16)))
        is CheckpointPolicy.PREFER_RECOMPUTE
    )
    assert gemma4_sac.gemma4_sac_policy(None, aten.add.Tensor, big_left, big_left) is CheckpointPolicy.PREFER_RECOMPUTE
    for sdpa_op in gemma4_sac._ALWAYS_SAVE_OPS:
        assert gemma4_sac.gemma4_sac_policy(None, sdpa_op) is CheckpointPolicy.MUST_SAVE


def test_gemma4_3tier_gc_sac_calibration_b300_and_h200():
    """Verify exact B300 (235 GiB) and H200 (141 GiB) 3-tier partition across all 9 benchmark shapes."""
    # B300 235 GiB: 1024x1, 2048x1, 4096x1, 8192x1 MUST keep 30/30 uncheckpointed (0 SAC, 0 full) for CUDA graphs.
    for n_tok in (1024, 2048, 4096, 8192):
        unckpt, sac, full = gemma4_sac.plan_gemma4_gc_tiers(30, n_tok, 235.0, safety_gib=22.0, sac_enabled=True)
        assert len(unckpt) == 30 and len(sac) == 0 and len(full) == 0

    # B300 16384 tokens: eliminates all full-recompute layers via SAC (26 unckpt + 4 SAC + 0 full).
    unckpt16, sac16, full16 = gemma4_sac.plan_gemma4_gc_tiers(30, 16384, 235.0, safety_gib=22.0, sac_enabled=True)
    assert len(unckpt16) == 26 and len(sac16) == 4 and len(full16) == 0
    assert unckpt16.isdisjoint(sac16) and unckpt16 | sac16 | full16 == frozenset(range(30))

    # B300 4096x5 (20480 tokens): 0 uncheckpointed (safety guard), 30 SAC, 0 full (keeps >= 22 GiB safety margin).
    unckpt20, sac20, full20 = gemma4_sac.plan_gemma4_gc_tiers(30, 20480, 235.0, safety_gib=22.0, sac_enabled=True)
    assert len(unckpt20) == 0 and len(sac20) == 30 and len(full20) == 0

    # H200 141 GiB at 8192 tokens: upgrades all 30 layers out of full GC (4 unckpt + 26 SAC + 0 full).
    unckpt_h8, sac_h8, full_h8 = gemma4_sac.plan_gemma4_gc_tiers(30, 8192, 141.0, safety_gib=22.0, sac_enabled=True)
    assert len(unckpt_h8) == 4 and len(sac_h8) == 26 and len(full_h8) == 0

    # H200 141 GiB at 16384 tokens: partial SAC + full fallback within budget (0 unckpt + 12 SAC + 18 full).
    unckpt_h16, sac_h16, full_h16 = gemma4_sac.plan_gemma4_gc_tiers(
        30, 16384, 141.0, safety_gib=22.0, sac_enabled=True
    )
    assert len(unckpt_h16) == 0 and len(sac_h16) == 12 and len(full_h16) == 18
    assert sac_h16.isdisjoint(full_h16) and sac_h16 | full_h16 == frozenset(range(30))

    # HALO_GEMMA4_SAC=0 degrades identically to Wave 1 2-tier bypass (0 SAC everywhere, 0 unckpt at 20480).
    u_off, s_off, f_off = gemma4_sac.plan_gemma4_gc_tiers(30, 20480, 235.0, safety_gib=22.0, sac_enabled=False)
    assert len(u_off) == 0 and len(s_off) == 0 and len(f_off) == 30
    assert (
        gemma4.gemma4_adaptive_gc_bypass_indices(30, 16384, 235.0, safety_gib=22.0)
        == (gemma4_sac.plan_gemma4_gc_tiers(30, 16384, 235.0, safety_gib=22.0, sac_enabled=False)[0])
    )


class _TinyGemma4CheckpointedLayer(nn.Module):
    """Minimal Gemma-4-shaped layer with a long-contraction (>=2048) matmul, cheap GeGLU/norm, and short (704) matmul."""

    def __init__(self, d_in: int = 2048, d_mid: int = 704, d_out: int = 16):
        super().__init__()
        self.proj_long = nn.Linear(d_in, d_mid, bias=False)
        self.proj_short = nn.Linear(d_mid, d_out, bias=False)
        self.proj_back = nn.Linear(d_out, d_in, bias=False)
        self.norm_w = nn.Parameter(torch.ones(d_in))
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = None

    def _body(self, x: torch.Tensor) -> torch.Tensor:
        rstd = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = (x.float() * rstd * self.norm_w.float()).to(x.dtype)
        h = F.gelu(self.proj_long(xn), approximate="tanh")
        h = self.proj_short(h)
        return x + self.proj_back(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and self._gradient_checkpointing_func is not None:
            return self._gradient_checkpointing_func(self._body, x)
        return self._body(x)


class Gemma4TextModel(nn.Module):
    """Stub named ``Gemma4TextModel`` so ``_install_gemma4_adaptive_gc`` attaches its pre-hook."""

    def __init__(self, n_layers: int, gc_enabled: bool):
        super().__init__()
        full_ckpt = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=False))
        self.layers = nn.ModuleList([_TinyGemma4CheckpointedLayer() for _ in range(n_layers)])
        for layer in self.layers:
            layer.gradient_checkpointing = gc_enabled
            layer._gradient_checkpointing_func = full_ckpt if gc_enabled else None

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)
        return h


def test_gemma4_sac_bit_exact_gradients_and_hook_transitions(monkeypatch):
    """SAC produces bit-exact forward and backward gradients vs full GC, and is a strict no-op when GC is off."""
    monkeypatch.delenv("HALO_GEMMA4_ADAPTIVE_GC", raising=False)
    monkeypatch.delenv("HALO_GEMMA4_SAC", raising=False)
    monkeypatch.delenv("HALO_GEMMA4_GC_SAFETY_GIB", raising=False)

    # 1. Exact no-op when gradient_checkpointing=False (mirrors gemma4-26b-a4b-sft-ep2).
    model_nogc = Gemma4TextModel(n_layers=4, gc_enabled=False).to(torch.bfloat16)
    assert gemma4._install_gemma4_adaptive_gc(model_nogc, total_mem_gib_override=235.0) == 1
    x0 = torch.randn(1, 2, 2048, dtype=torch.bfloat16)
    _ = model_nogc(inputs_embeds=x0)
    assert all(not layer.gradient_checkpointing for layer in model_nogc.layers)
    assert all(not getattr(layer, "_halo_sac_active", False) for layer in model_nogc.layers)

    # 2. Bit-exact forward + backward parity: full GC vs selective SAC (bf16, K=2048 saved, K=704 recomputed).
    torch.manual_seed(42)
    ref = Gemma4TextModel(n_layers=2, gc_enabled=True).to(torch.bfloat16)
    sac = Gemma4TextModel(n_layers=2, gc_enabled=True).to(torch.bfloat16)
    sac.load_state_dict(ref.state_dict())
    for layer in sac.layers:
        layer._gradient_checkpointing_func = gemma4_sac.gemma4_sac_checkpoint

    x_ref = torch.randn(1, 4, 2048, dtype=torch.bfloat16, requires_grad=True)
    x_sac = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn_like(x_ref)

    y_ref = ref(inputs_embeds=x_ref)
    y_sac = sac(inputs_embeds=x_sac)
    assert torch.equal(y_sac, y_ref), "SAC forward output differed from full GC"

    y_ref.backward(grad_out)
    y_sac.backward(grad_out)
    assert torch.equal(x_sac.grad, x_ref.grad), "SAC input gradient differed from full GC"
    for (name, p_ref), (_, p_sac) in zip(ref.named_parameters(), sac.named_parameters(), strict=True):
        assert torch.equal(p_sac.grad, p_ref.grad), f"SAC param grad differed on {name}"

    # 3. Verify pre-hook dynamically assigns unckpt -> SAC -> full tiers across token counts and restores full GC func.
    model_gc = Gemma4TextModel(n_layers=30, gc_enabled=True)
    orig_funcs = [layer._gradient_checkpointing_func for layer in model_gc.layers]
    assert gemma4._install_gemma4_adaptive_gc(model_gc, total_mem_gib_override=235.0) == 1
    hook = next(iter(model_gc._forward_pre_hooks.values()))

    # 4096x1 -> 30 uncheckpointed, 0 SAC, 0 full.
    hook(model_gc, (), {"input_ids": torch.empty((1, 4096), dtype=torch.long)})
    assert sum(not l.gradient_checkpointing for l in model_gc.layers) == 30
    assert sum(getattr(l, "_halo_sac_active", False) for l in model_gc.layers) == 0

    # 16384x1 -> 26 uncheckpointed, 4 SAC (using gemma4_sac_checkpoint), 0 full.
    hook(model_gc, (), {"input_ids": torch.empty((1, 16384), dtype=torch.long)})
    assert sum(not l.gradient_checkpointing for l in model_gc.layers) == 26
    assert sum(getattr(l, "_halo_sac_active", False) for l in model_gc.layers) == 4
    for layer in model_gc.layers:
        if getattr(layer, "_halo_sac_active", False):
            assert layer._gradient_checkpointing_func is gemma4_sac.gemma4_sac_checkpoint

    # 4096x5 -> 0 uncheckpointed, 30 SAC, 0 full.
    hook(model_gc, (), {"input_ids": torch.empty((5, 4096), dtype=torch.long)})
    assert sum(not l.gradient_checkpointing for l in model_gc.layers) == 0
    assert sum(getattr(l, "_halo_sac_active", False) for l in model_gc.layers) == 30

    # Disabling HALO_GEMMA4_SAC=0 restores original full checkpoint func cleanly on all 30 layers.
    monkeypatch.setenv("HALO_GEMMA4_SAC", "0")
    hook(model_gc, (), {"input_ids": torch.empty((5, 4096), dtype=torch.long)})
    assert sum(l.gradient_checkpointing for l in model_gc.layers) == 30
    assert sum(getattr(l, "_halo_sac_active", False) for l in model_gc.layers) == 0
    for layer, orig_fn in zip(model_gc.layers, orig_funcs, strict=True):
        assert layer._gradient_checkpointing_func is orig_fn


def test_gemma4_mlp_overlap_guards_against_gc_sac_and_recompute(monkeypatch):
    """``_can_overlap_mlp_v2`` disables side-stream overlap whenever a layer is checkpointed, SAC, or recomputing."""
    monkeypatch.setattr(gemma4, "_can_use_fused_mlp", lambda mlp, x: True)
    monkeypatch.setattr(gemma4, "gemma4_mlp_overlap_v2_enabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    fake_x = types.SimpleNamespace(is_cuda=True, ndim=3, shape=(1, 4096, 16), numel=lambda: 4096 * 16)
    layer = types.SimpleNamespace(
        mlp=object(),
        experts=types.SimpleNamespace(ep_size=2),
        gradient_checkpointing=False,
        _halo_sac_active=False,
    )
    assert gemma4._can_overlap_mlp_v2(layer, fake_x) is True

    layer.gradient_checkpointing = True
    assert gemma4._can_overlap_mlp_v2(layer, fake_x) is False

    layer.gradient_checkpointing = False
    layer._halo_sac_active = True
    assert gemma4._can_overlap_mlp_v2(layer, fake_x) is False

    layer._halo_sac_active = False
    with RecomputeScope():
        assert active_recompute_scope() is not None
        assert gemma4._can_overlap_mlp_v2(layer, fake_x) is False
    assert gemma4._can_overlap_mlp_v2(layer, fake_x) is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
