"""CPU + TRITON_INTERPRET=1 + sm_90a/sm_100a/sm_103a PTX verification for opt-mistral Wave 1."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import transformers.models.mistral4.modeling_mistral4 as m4
from transformers import Mistral4Config, Mistral4ForCausalLM

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import OFFLINE_GRPO_PACKED_ENV, offline_grpo_packed_enabled
from halo.kernels import mistral4_fused_ops as mfops
from halo.kernels.grad_norm import fused_grad_norm_enabled
from halo.kernels.mistral4_fused_ops import (
    EP_SHARED_OVERLAP_BWD_ENV,
    MISTRAL4_FUSED_OPS_ENV,
    ep_shared_overlap_bwd_enabled,
    fused_mistral4_mla_k_rope_expand,
    fused_mistral4_mla_q_rope_scale,
    fused_mistral4_router,
    mistral4_fused_ops_enabled,
    supports_fused_mistral4_mla,
    supports_fused_mistral4_router,
)
from halo.models.families.mistral4 import (
    MISTRAL4_FAST_FLCE_ENV,
    _compacted_flce_loss,
    apply_mistral4_patches,
    mistral4_fast_flce_enabled,
)
from halo.models.families.mistral4_sac import (
    MISTRAL4_ADAPTIVE_GC_ENV,
    MISTRAL4_GC_SAFETY_GIB_ENV,
    MISTRAL4_SAC_ENV,
    current_mistral4_gc_plan_tokens,
    mistral4_adaptive_gc_enabled,
    mistral4_gc_safety_gib,
    mistral4_gc_token_scope,
    mistral4_sac_enabled,
    plan_mistral4_gc_tiers,
)
from tests.common.models import TINY_MISTRAL4_CONFIG

try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile
except ImportError:
    triton = GPUTarget = ASTSource = triton_compile = None

try:
    from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
except ImportError:
    LogprobScoringMixin = OfflineGRPOTrainer = None


def test_rank_uniform_settings_and_zero_env_defaults(monkeypatch):
    """All Mistral-4 Wave-1 env vars are rank-uniform and default ON cleanly with zero env flags."""
    for var in (
        "HALO_FUSED_GRAD_NORM",
        MISTRAL4_FUSED_OPS_ENV,
        MISTRAL4_FAST_FLCE_ENV,
        MISTRAL4_ADAPTIVE_GC_ENV,
        MISTRAL4_SAC_ENV,
        MISTRAL4_GC_SAFETY_GIB_ENV,
        EP_SHARED_OVERLAP_BWD_ENV,
        OFFLINE_GRPO_PACKED_ENV,
    ):
        monkeypatch.delenv(var, raising=False)

    settings = rank_uniform_settings()
    for key in (
        "HALO_FUSED_GRAD_NORM",
        MISTRAL4_FUSED_OPS_ENV,
        MISTRAL4_FAST_FLCE_ENV,
        MISTRAL4_ADAPTIVE_GC_ENV,
        MISTRAL4_SAC_ENV,
        MISTRAL4_GC_SAFETY_GIB_ENV,
        EP_SHARED_OVERLAP_BWD_ENV,
        OFFLINE_GRPO_PACKED_ENV,
    ):
        assert key in settings, f"Missing rank-uniform key: {key}"

    assert fused_grad_norm_enabled() is True
    assert mistral4_fused_ops_enabled() is True
    assert mistral4_fast_flce_enabled() is True
    assert mistral4_adaptive_gc_enabled() is True
    assert mistral4_sac_enabled() is True
    assert mistral4_gc_safety_gib() == 14.0
    assert ep_shared_overlap_bwd_enabled() is True
    assert offline_grpo_packed_enabled() is True


def test_mistral4_adaptive_gc_tiers_b300_sizing_and_safety():
    """Exact 8x B300 (268 GiB) sizing for Mistral-Small-4-119B EP8: eliminates ~60-72% MoE recompute safely."""
    # Case 1: Mistral-Small-4-119B EP8 fp32_experts=true (55.4 GiB/rank params -> ~231.6 GiB static) at 6k packed tok.
    unckpt, sac, full = plan_mistral4_gc_tiers(
        36, n_tokens=6000, total_mem_gib=268.0, param_gib=55.4, safety_gib=14.0, sac_enabled=True
    )
    assert len(unckpt) + len(sac) + len(full) == 36
    assert unckpt.isdisjoint(sac) and unckpt.isdisjoint(full) and sac.isdisjoint(full)
    # Tier-1 + Tier-2 (MoE/DeepEP uncheckpointed) covers >= 20/36 layers safely under 254 GiB!
    assert len(unckpt) + len(sac) >= 20 and len(sac) >= 20
    assert (unckpt, sac, full) == plan_mistral4_gc_tiers(
        36, n_tokens=6000, total_mem_gib=268.0, param_gib=55.4, safety_gib=14.0, sac_enabled=True
    )

    # Case 2: BF16 experts/params (27.7 GiB/rank -> ~120.8 GiB static) at 6k packed tok -> all 36 layers uncheckpointed!
    u_bf16, s_bf16, f_bf16 = plan_mistral4_gc_tiers(
        36, n_tokens=6000, total_mem_gib=268.0, param_gib=27.7, safety_gib=14.0, sac_enabled=True
    )
    assert len(u_bf16) == 36 and not s_bf16 and not f_bf16

    # Case 3: Huge 49k SFT micro-batch -> all 36 layers stay full-GC (zero OOM risk).
    u_big, s_big, f_big = plan_mistral4_gc_tiers(
        36, n_tokens=49152, total_mem_gib=268.0, param_gib=55.4, safety_gib=14.0, sac_enabled=True
    )
    assert not u_big and not s_big and len(f_big) == 36

    # Case 4: Token scope override restores cleanly.
    assert current_mistral4_gc_plan_tokens(2048) == 2048
    with mistral4_gc_token_scope(6144):
        assert current_mistral4_gc_plan_tokens(2048) == 6144
    assert current_mistral4_gc_plan_tokens(2048) == 2048


def test_mistral4_sac_decoder_layer_exact_cpu_parity():
    """FSDP2-safe Tier-2 SAC inside Mistral4DecoderLayer matches uncheckpointed forward + backward exactly."""
    apply_mistral4_patches()
    torch.manual_seed(11)
    cfg = Mistral4Config(**TINY_MISTRAL4_CONFIG)
    cfg._attn_implementation = "sdpa"
    model = Mistral4ForCausalLM(cfg).float().train()
    ids = torch.randint(0, cfg.vocab_size, (2, 24))

    model.zero_grad(set_to_none=True)
    loss_ref = model(input_ids=ids, use_cache=False).logits.pow(2).mean()
    loss_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Enable Tier-2 SAC flag directly on half the layers and verify exact parity
    model.zero_grad(set_to_none=True)
    try:
        for idx, layer in enumerate(model.model.layers):
            layer._halo_sac_attn_only = idx % 2 == 0
        loss_sac = model(input_ids=ids, use_cache=False).logits.pow(2).mean()
        loss_sac.backward()
    finally:
        for layer in model.model.layers:
            layer._halo_sac_attn_only = False

    assert torch.allclose(loss_sac.detach(), loss_ref.detach(), atol=1e-6, rtol=1e-6)
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.allclose(p.grad, grads_ref[n], atol=1e-5, rtol=1e-5), n


def test_fused_mistral4_guards():
    logits = torch.randn(16, 128)
    assert supports_fused_mistral4_router(logits, n_group=8, topk_group=4, top_k=4, routing_replay=False)
    assert supports_fused_mistral4_router(logits, n_group=1, topk_group=1, top_k=4, routing_replay=False)
    assert not supports_fused_mistral4_router(logits, n_group=8, topk_group=4, top_k=4, routing_replay=True)
    assert not supports_fused_mistral4_router(
        torch.randn(16, 512), n_group=8, topk_group=4, top_k=4, routing_replay=False
    )
    assert not supports_fused_mistral4_router(logits, n_group=7, topk_group=2, top_k=4, routing_replay=False)

    assert supports_fused_mistral4_mla(128, 64, 128)
    assert supports_fused_mistral4_mla(16, 16, 32)
    assert not supports_fused_mistral4_mla(128, 63, 128)
    assert not supports_fused_mistral4_mla(512, 64, 128)


def test_offline_grpo_packed_admits_mistral4_with_llama4_scale(monkeypatch):
    if OfflineGRPOTrainer is None:
        pytest.skip("OfflineGRPOTrainer dependencies not installed in this image")

    def _run_gate(
        cfg, attn_impl: str, *, batch_size: int = 8, chunked: bool = True, cp: bool = False, pp: bool = False
    ):
        cfg._attn_implementation = attn_impl
        model = SimpleNamespace(config=cfg)
        stub = SimpleNamespace(
            _use_chunked_grpo_logprobs=chunked,
            _pp_runner=object() if pp else None,
            parallelism_config=SimpleNamespace(is_cp_mode=cp),
            args=SimpleNamespace(per_device_train_batch_size=batch_size),
            accelerator=SimpleNamespace(unwrap_model=lambda m: m),
            model=model,
            _packs_microbatches=False,
        )
        OfflineGRPOTrainer._configure_offline_packed_microbatches(stub)
        return stub._packs_microbatches

    # Mistral4 with llama_4_scaling_beta=0.1 MUST be admitted on FA4/FA3/FA2 (per-doc position_ids restart at 0).
    for impl in ("flash_attention_4", "flash_attention_3", "flash_attention_2"):
        assert _run_gate(Mistral4Config(**TINY_MISTRAL4_CONFIG), impl) is True

    # Non-isolating SDPA, batch=1, CP, PP, or explicit opt-out must stay off.
    assert _run_gate(Mistral4Config(**TINY_MISTRAL4_CONFIG), "sdpa") is False
    assert _run_gate(Mistral4Config(**TINY_MISTRAL4_CONFIG), "flash_attention_4", batch_size=1) is False
    assert _run_gate(Mistral4Config(**TINY_MISTRAL4_CONFIG), "flash_attention_4", cp=True) is False
    assert _run_gate(Mistral4Config(**TINY_MISTRAL4_CONFIG), "flash_attention_4", pp=True) is False

    monkeypatch.setenv(OFFLINE_GRPO_PACKED_ENV, "0")
    assert _run_gate(Mistral4Config(**TINY_MISTRAL4_CONFIG), "flash_attention_4") is False


def test_packed_logps_exact_parity_with_llama4_scale_on_tiny_mistral4():
    """On tiny Mistral4 (llama_4_scaling_beta=0.1), packed varlen scoring equals serial per-row in logprobs + grads."""
    if LogprobScoringMixin is None:
        pytest.skip("LogprobScoringMixin dependencies not installed in this image")

    torch.manual_seed(42)
    cfg = Mistral4Config(**TINY_MISTRAL4_CONFIG)
    cfg._attn_implementation = "sdpa"
    model = Mistral4ForCausalLM(cfg).float().train()

    class _Host(LogprobScoringMixin):
        def __init__(self, packed: bool):
            self.model = model
            self.ref_model = None
            self.temperature = 1.0
            self._use_chunked_grpo_logprobs = True
            self._packs_microbatches = packed
            self.args = SimpleNamespace(per_device_train_batch_size=4, per_device_eval_batch_size=4)
            self.accelerator = SimpleNamespace(unwrap_model=lambda m: m, device=torch.device("cpu"))

    # Variable-length left-padded prompts + right-padded completions (lengths > 256 would exercise log scale step;
    # set orig_max_pos=32 so log scale steps inside our tiny sequence!).
    cfg.rope_parameters["original_max_position_embeddings"] = 32
    model = Mistral4ForCausalLM(cfg).float().train()

    batch, prompt_w, comp_w = 4, 28, 36
    prompt_lens = [11, 28, 17, 23]
    comp_lens = [25, 36, 19, 31]
    input_ids = torch.zeros(batch, prompt_w + comp_w, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros(batch, comp_w, dtype=torch.float32)
    gen = torch.Generator().manual_seed(7)
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        toks = torch.randint(1, cfg.vocab_size, (pl + cl,), generator=gen)
        start = prompt_w - pl
        input_ids[i, start : prompt_w + cl] = toks
        attention_mask[i, start : prompt_w + cl] = 1
        comp_mask[i, :cl] = 1.0

    # Serial per-row reference
    serial = _Host(packed=False)
    model.zero_grad(set_to_none=True)
    logps_s, _ = serial._chunked_completion_logps(model, input_ids, attention_mask, comp_w, batch, False)
    loss_s = (logps_s * comp_mask).sum() / comp_mask.sum()
    loss_s.backward()
    grads_s = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Packed varlen single pass
    packed = _Host(packed=True)
    model.zero_grad(set_to_none=True)
    logps_p, _ = packed._chunked_completion_logps(model, input_ids, attention_mask, comp_w, batch, False)
    loss_p = (logps_p * comp_mask).sum() / comp_mask.sum()
    loss_p.backward()

    active = comp_mask.bool()
    assert torch.allclose(logps_p[active], logps_s[active], atol=1e-5, rtol=1e-5)
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.allclose(p.grad, grads_s[name], atol=1e-4, rtol=1e-4), f"grad mismatch in {name}"


def test_compacted_flce_loss_matches_eager_ce_and_num_items_in_batch():
    """Compacted FLCE matches standard shifted CE on both mean and num_items_in_batch sum/denom modes."""
    torch.manual_seed(0)
    hidden = torch.randn(2, 16, 64, requires_grad=True)
    lm_head = torch.nn.Linear(64, 128, bias=False)
    labels = torch.randint(0, 128, (2, 16))
    labels[0, :6] = -100
    labels[1, :3] = -100

    def _cpu_flce(x, weight, target, bias=None, ignore_index=-100, reduction="mean"):
        logits = F.linear(x, weight, bias)
        return F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)

    with patch("halo.models.families.mistral4.liger_fused_linear_cross_entropy", _cpu_flce):
        # 1. Mean reduction
        loss_c = _compacted_flce_loss(hidden, lm_head, labels)
        ref_logits = lm_head(hidden[:, :-1, :]).reshape(-1, 128)
        ref_loss = F.cross_entropy(ref_logits, labels[:, 1:].reshape(-1), ignore_index=-100, reduction="mean")
        assert torch.allclose(loss_c, ref_loss, atol=1e-6, rtol=1e-6)

        # 2. num_items_in_batch reduction
        n_items = torch.tensor(42)
        loss_n = _compacted_flce_loss(hidden, lm_head, labels, num_items_in_batch=n_items)
        ref_n = F.cross_entropy(ref_logits, labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum") / 42.0
        assert torch.allclose(loss_n, ref_n, atol=1e-6, rtol=1e-6)

        # 3. All-ignored labels stay connected to autograd with 0 loss
        all_ign = torch.full_like(labels, -100)
        loss_z = _compacted_flce_loss(hidden, lm_head, all_ign)
        assert loss_z.item() == 0.0 and loss_z.requires_grad


def test_apply_mistral4_patches_is_idempotent():
    apply_mistral4_patches()
    apply_mistral4_patches()


def _ref_group_limited_softmax_router(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    n_group: int,
    topk_group: int,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
):
    scores = logits.softmax(dim=-1)
    sel = scores if bias is None else scores + bias.unsqueeze(0)
    if n_group > 1:
        epg = logits.shape[-1] // n_group
        group_scores = sel.view(-1, n_group, epg).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(-1, n_group, epg).reshape(-1, logits.shape[-1])
        sel = sel.masked_fill(~score_mask.bool(), float("-inf"))
    topk_idx = torch.topk(sel, k=top_k, dim=-1, sorted=False)[1]
    topk_w = scores.gather(1, topk_idx)
    if norm_topk_prob:
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    topk_w = topk_w * routed_scaling_factor
    return topk_idx, topk_w


@pytest.mark.parametrize("n_group,topk_group", [(8, 4), (1, 1)])
@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_triton_interpret_mistral4_router_parity(n_group, topk_group, use_bias, norm_topk_prob):
    if triton is None or os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Run with TRITON_INTERPRET=1 in a Triton-enabled image")

    gen = torch.Generator().manual_seed(100 + n_group + int(use_bias) * 7)
    base_logits = torch.randn(12, 128, generator=gen, dtype=torch.float32)
    bias = torch.randn(128, generator=gen, dtype=torch.float32) * 0.15 if use_bias else None

    l_ref = base_logits.clone().requires_grad_(True)
    idx_ref, w_ref = _ref_group_limited_softmax_router(
        l_ref,
        bias,
        n_group=n_group,
        topk_group=topk_group,
        top_k=4,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=2.5,
    )

    l_tr = base_logits.clone().requires_grad_(True)
    idx_tr, w_tr = fused_mistral4_router(
        l_tr,
        bias,
        n_group=n_group,
        topk_group=topk_group,
        top_k=4,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=2.5,
    )

    ref_s, ref_p = torch.sort(idx_ref, dim=-1)
    tr_s, tr_p = torch.sort(idx_tr, dim=-1)
    assert torch.equal(tr_s, ref_s)
    assert torch.allclose(w_tr.gather(1, tr_p), w_ref.gather(1, ref_p), atol=1e-6, rtol=1e-5)

    grad_s = torch.randn_like(w_ref)
    w_ref.backward(torch.empty_like(w_ref).scatter_(1, ref_p, grad_s))
    w_tr.backward(torch.empty_like(w_tr).scatter_(1, tr_p, grad_s))
    assert torch.allclose(l_tr.grad, l_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("rope_interleave", [True, False])
@pytest.mark.parametrize("beta", [0.1, None])
def test_triton_interpret_mistral4_mla_q_and_kv_parity(rope_interleave, beta):
    if triton is None or os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Run with TRITON_INTERPRET=1 in a Triton-enabled image")

    B, S, H = 2, 9, 4
    D_nope, D_rope, D_v = 32, 16, 32
    orig_max_pos = 4
    gen = torch.Generator().manual_seed(202 + int(rope_interleave))

    q_base = torch.randn(B, S, H, D_nope + D_rope, generator=gen, dtype=torch.float32)
    kv_base = torch.randn(B, S, H, D_nope + D_v, generator=gen, dtype=torch.float32)
    kr_base = torch.randn(B, S, D_rope, generator=gen, dtype=torch.float32)
    angles = torch.randn(B, S, D_rope // 2, generator=gen, dtype=torch.float32)
    cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1)
    sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1)
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 8], [0, 4, 8, 12, 0, 1, 2, 3, 4]], dtype=torch.long)

    # Reference Q + K + V
    q_ref_in = q_base.clone().requires_grad_(True)
    kv_ref_in = kv_base.clone().requires_grad_(True)
    kr_ref_in = kr_base.clone().requires_grad_(True)

    q_t = q_ref_in.transpose(1, 2)
    q_pass, q_rot = torch.split(q_t, [D_nope, D_rope], dim=-1)
    kr_4d = kr_ref_in.unsqueeze(1)
    if rope_interleave:
        q_rot_e, kr_e = m4.apply_rotary_pos_emb_interleave(q_rot, kr_4d, cos, sin)
    else:
        q_rot_e, kr_e = m4.apply_rotary_pos_emb(q_rot, kr_4d, cos, sin)
    q_ref = torch.cat((q_pass, q_rot_e), dim=-1)
    if beta is not None:
        q_ref = q_ref * m4.get_llama_4_attn_scale(pos, beta, orig_max_pos).to(q_ref.dtype)

    k_nope_r, v_ref = torch.split(kv_ref_in.transpose(1, 2), [D_nope, D_v], dim=-1)
    k_ref = torch.cat((k_nope_r, kr_e.expand(-1, H, -1, -1)), dim=-1)

    # Fused Q + K + V
    q_tr_in = q_base.clone().requires_grad_(True)
    kv_tr_in = kv_base.clone().requires_grad_(True)
    kr_tr_in = kr_base.clone().requires_grad_(True)

    q_tr = fused_mistral4_mla_q_rope_scale(
        q_tr_in,
        cos,
        sin,
        pos,
        qk_nope_head_dim=D_nope,
        qk_rope_head_dim=D_rope,
        rope_interleave=rope_interleave,
        llama4_beta=beta,
        orig_max_pos=orig_max_pos,
    )
    k_tr, v_tr = fused_mistral4_mla_k_rope_expand(
        kv_tr_in,
        kr_tr_in,
        cos,
        sin,
        qk_nope_head_dim=D_nope,
        qk_rope_head_dim=D_rope,
        v_head_dim=D_v,
        rope_interleave=rope_interleave,
    )

    assert torch.allclose(q_tr, q_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k_tr, k_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_tr, v_ref, atol=1e-5, rtol=1e-5)

    gq = torch.randn_like(q_ref)
    gk = torch.randn_like(k_ref)
    gv = torch.randn_like(v_ref)
    (q_ref * gq).sum().backward()
    ((k_ref * gk).sum() + (v_ref * gv).sum()).backward()
    (q_tr * gq).sum().backward()
    ((k_tr * gk).sum() + (v_tr * gv).sum()).backward()

    assert torch.allclose(q_tr_in.grad, q_ref_in.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kv_tr_in.grad, kv_ref_in.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kr_tr_in.grad, kr_ref_in.grad, atol=1e-5, rtol=1e-5)


def test_ptx_zero_spills_sm90_sm100_sm103():
    """Compile all 7 Mistral-4 Triton kernels at exact Mistral-Small-4-119B dims and verify 0 spills via ptxas -v."""
    if triton_compile is None or os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("Triton compiler not available or TRITON_INTERPRET=1 active")
    ptxas_default = shutil.which("ptxas") or "/usr/local/lib/python3.12/site-packages/triton/backends/nvidia/bin/ptxas"
    ptxas_bw = (
        shutil.which("ptxas-blackwell")
        or "/usr/local/lib/python3.12/site-packages/triton/backends/nvidia/bin/ptxas-blackwell"
    )
    targets = []
    if os.path.exists(ptxas_default):
        targets.append(("sm_90a", 90, ptxas_default))
    if os.path.exists(ptxas_bw):
        targets.append(("sm_100a", 100, ptxas_bw))
        targets.append(("sm_103a", 103, ptxas_bw))
    if not targets:
        pytest.skip("No ptxas binary available")

    kernel_specs = [
        (
            "mistral4_router_fwd",
            mfops._mistral4_router_fwd_kernel,
            {
                "logits_ptr": "*fp32",
                "bias_ptr": "*fp32",
                "indices_ptr": "*i64",
                "weights_ptr": "*fp32",
                "n_tokens": "i32",
                "n_experts": "i32",
                "scale": "fp32",
            },
            {
                "N_GROUP": 8,
                "TOPK_GROUP": 4,
                "EXPERTS_PER_GROUP": 16,
                "TOP_K": 4,
                "BLOCK_E": 128,
                "BLOCK_G": 8,
                "BLOCK_K": 4,
                "HAS_BIAS": True,
                "NORM_TOPK_PROB": True,
            },
            4,
        ),
        (
            "mistral4_router_bwd",
            mfops._mistral4_router_bwd_kernel,
            {
                "logits_ptr": "*fp32",
                "indices_ptr": "*i64",
                "weights_ptr": "*fp32",
                "grad_weights_ptr": "*fp32",
                "dlogits_ptr": "*fp32",
                "n_tokens": "i32",
                "n_experts": "i32",
                "scale": "fp32",
            },
            {"TOP_K": 4, "BLOCK_E": 128, "NORM_TOPK_PROB": True},
            4,
        ),
        (
            "mistral4_mla_q_rope_scale_fwd",
            mfops._mistral4_mla_q_rope_scale_fwd_kernel,
            {
                "q_ptr": "*bf16",
                "cos_ptr": "*bf16",
                "sin_ptr": "*bf16",
                "pos_ptr": "*i64",
                "out_ptr": "*bf16",
                "stride_q_b": "i32",
                "stride_q_s": "i32",
                "stride_q_h": "i32",
                "stride_c_b": "i32",
                "stride_c_s": "i32",
                "stride_p_b": "i32",
                "stride_p_s": "i32",
                "stride_o_b": "i32",
                "stride_o_h": "i32",
                "stride_o_s": "i32",
                "seq_len": "i32",
                "n_heads": "i32",
                "beta": "fp32",
                "orig_max_pos": "fp32",
            },
            {
                "D_NOPE": 128,
                "D_ROPE": 64,
                "BLOCK_NOPE": 128,
                "BLOCK_HALF": 32,
                "ROPE_INTERLEAVE": True,
                "HAS_LLAMA4_SCALE": True,
            },
            4,
        ),
        (
            "mistral4_mla_q_rope_scale_bwd",
            mfops._mistral4_mla_q_rope_scale_bwd_kernel,
            {
                "do_ptr": "*bf16",
                "cos_ptr": "*bf16",
                "sin_ptr": "*bf16",
                "pos_ptr": "*i64",
                "dq_ptr": "*bf16",
                "stride_o_b": "i32",
                "stride_o_h": "i32",
                "stride_o_s": "i32",
                "stride_c_b": "i32",
                "stride_c_s": "i32",
                "stride_p_b": "i32",
                "stride_p_s": "i32",
                "stride_q_b": "i32",
                "stride_q_s": "i32",
                "stride_q_h": "i32",
                "seq_len": "i32",
                "n_heads": "i32",
                "beta": "fp32",
                "orig_max_pos": "fp32",
            },
            {
                "D_NOPE": 128,
                "D_ROPE": 64,
                "BLOCK_NOPE": 128,
                "BLOCK_HALF": 32,
                "ROPE_INTERLEAVE": True,
                "HAS_LLAMA4_SCALE": True,
            },
            4,
        ),
        (
            "mistral4_mla_k_rope_expand_fwd",
            mfops._mistral4_mla_k_rope_expand_fwd_kernel,
            {
                "kv_b_ptr": "*bf16",
                "k_rot_ptr": "*bf16",
                "cos_ptr": "*bf16",
                "sin_ptr": "*bf16",
                "k_out_ptr": "*bf16",
                "v_out_ptr": "*bf16",
                "stride_kv_b": "i32",
                "stride_kv_s": "i32",
                "stride_kv_h": "i32",
                "stride_kr_b": "i32",
                "stride_kr_s": "i32",
                "stride_c_b": "i32",
                "stride_c_s": "i32",
                "stride_ko_b": "i32",
                "stride_ko_h": "i32",
                "stride_ko_s": "i32",
                "stride_vo_b": "i32",
                "stride_vo_h": "i32",
                "stride_vo_s": "i32",
                "seq_len": "i32",
            },
            {
                "D_NOPE": 128,
                "D_ROPE": 64,
                "D_V": 128,
                "BLOCK_NOPE": 128,
                "BLOCK_HALF": 32,
                "BLOCK_V": 128,
                "ROPE_INTERLEAVE": True,
            },
            4,
        ),
        (
            "mistral4_mla_kv_b_bwd",
            mfops._mistral4_mla_kv_b_bwd_kernel,
            {
                "dk_ptr": "*bf16",
                "dv_ptr": "*bf16",
                "dkv_b_ptr": "*bf16",
                "stride_ko_b": "i32",
                "stride_ko_h": "i32",
                "stride_ko_s": "i32",
                "stride_vo_b": "i32",
                "stride_vo_h": "i32",
                "stride_vo_s": "i32",
                "stride_kv_b": "i32",
                "stride_kv_s": "i32",
                "stride_kv_h": "i32",
                "seq_len": "i32",
            },
            {"D_NOPE": 128, "D_V": 128, "BLOCK_NOPE": 128, "BLOCK_V": 128},
            4,
        ),
        (
            "mistral4_mla_k_rot_bwd",
            mfops._mistral4_mla_k_rot_bwd_kernel,
            {
                "dk_ptr": "*bf16",
                "cos_ptr": "*bf16",
                "sin_ptr": "*bf16",
                "dk_rot_ptr": "*bf16",
                "stride_ko_b": "i32",
                "stride_ko_h": "i32",
                "stride_ko_s": "i32",
                "stride_c_b": "i32",
                "stride_c_s": "i32",
                "stride_kr_b": "i32",
                "stride_kr_s": "i32",
                "seq_len": "i32",
                "n_heads": "i32",
            },
            {"D_NOPE": 128, "D_ROPE": 64, "BLOCK_HALF": 32, "ROPE_INTERLEAVE": True},
            4,
        ),
    ]

    for arch, cap, ptxas_bin in targets:
        target = GPUTarget("cuda", cap, 32)
        for name, fn, sig, consts, nw in kernel_specs:
            compiled = triton_compile(
                ASTSource(fn=fn, signature=sig, constexprs=consts),
                target=target,
                options={"num_warps": nw, "num_stages": 2},
            )
            ptx = compiled.asm["ptx"]
            assert "ld.local" not in ptx and "st.local" not in ptx, f"local mem in {arch} {name}"
            with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
                f.write(ptx)
                ptx_path = f.name
            cubin_path = ptx_path + ".cubin"
            try:
                res = subprocess.run(
                    [ptxas_bin, "-v", f"-arch={arch}", ptx_path, "-o", cubin_path], capture_output=True, text=True
                )
                assert res.returncode == 0, f"{arch} {name} ptxas failed: {res.stderr}"
                assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr, (
                    f"spill in {arch} {name}: {res.stderr}"
                )
            finally:
                os.unlink(ptx_path)
                if os.path.exists(cubin_path):
                    os.unlink(cubin_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
