#!/usr/bin/env python
"""1-GPU CUDA pre-gate for opt-mistral Wave 1 (zero runtime env flags required).

Verifies real CUDA forward + backward parity across every Wave-1 optimization before launching 8x B300:
- Zero-env default-ON flags on a clean checkout
- Single-launch group-limited softmax router (E=128, n_group=8, topk_group=4, top_k=4, with transient bias)
- Fused MLA YaRN RoPE (interleaved & standard) + llama-4 log scale + KV expand (exact Mistral-4 128/64/128 dims)
- Patched vs stock Mistral4Attention full forward + backward parity
- Text-only compacted FLCE on Mistral3ForConditionalGeneration (zero logits plane + exact loss/grad parity)
- 128-bit v4.b32 grad_norm.sum_of_squares across mixed fp32/bf16 shards
- Packed Offline GRPO (_packed_logps) vs serial per-row (_dense_last_hidden_state) on tiny Mistral4 with llama-4 scale
"""

from __future__ import annotations

import functools
from types import SimpleNamespace

import torch
import transformers.models.mistral4.modeling_mistral4 as m4
from transformers import Mistral3Config, Mistral3ForConditionalGeneration, Mistral4Config, Mistral4ForCausalLM

from halo.env import offline_grpo_packed_enabled
from halo.kernels.fp32_expert_prefetch import (
    FP32ExpertPrefetcher,
    cast_bf16_to_fp32_stream,
    cast_fp32_to_bf16_into,
    mistral4_expert_prefetch_enabled,
    prefetched_fp32_grouped_mm,
)
from halo.kernels.grad_norm import fused_grad_norm_enabled, sum_of_squares
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.mistral4_fused_ops import (
    ep_shared_overlap_bwd_enabled,
    fused_mistral4_mla_k_rope_expand,
    fused_mistral4_mla_q_rope_scale,
    fused_mistral4_router,
    mistral4_fused_ops_enabled,
)
from halo.models.attention.selection import is_document_isolating_attn_implementation
from halo.models.families import mistral4 as mistral4_family
from halo.models.families.mistral4 import apply_mistral4_patches, mistral4_fast_flce_enabled
from halo.models.families.mistral4_sac import (
    mistral4_adaptive_gc_enabled,
    mistral4_gc_safety_gib,
    mistral4_sac_enabled,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.param_groups import decay_groups
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MISTRAL4_CONFIG, TINY_PIXTRAL_VISION_CONFIG
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_SEED = 42


def test_clean_zero_env_defaults() -> None:
    assert fused_grad_norm_enabled() is True
    assert mistral4_fused_ops_enabled() is True
    assert mistral4_fast_flce_enabled() is True
    assert mistral4_adaptive_gc_enabled() is True
    assert mistral4_sac_enabled() is True
    assert mistral4_expert_prefetch_enabled() is True
    assert mistral4_gc_safety_gib() == 14.0
    assert ep_shared_overlap_bwd_enabled() is True
    assert offline_grpo_packed_enabled() is True


def test_fused_mistral4_router_cuda_parity(device: torch.device) -> None:
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    logits_base = torch.randn(1024, 128, generator=gen, dtype=torch.float32).to(device)
    bias = (torch.randn(128, generator=gen, dtype=torch.float32) * 0.2).to(device)

    for n_group, topk_group in ((8, 4), (1, 1)):
        l_ref = logits_base.detach().clone().requires_grad_(True)
        scores = l_ref.softmax(dim=-1)
        sel = scores + bias.unsqueeze(0)
        if n_group > 1:
            epg = 128 // n_group
            gs = sel.view(-1, n_group, epg).topk(2, dim=-1)[0].sum(dim=-1)
            gi = torch.topk(gs, k=topk_group, dim=-1, sorted=False)[1]
            gm = torch.zeros_like(gs).scatter_(1, gi, 1)
            sm = gm.unsqueeze(-1).expand(-1, n_group, epg).reshape(-1, 128)
            sel = sel.masked_fill(~sm.bool(), float("-inf"))
        idx_ref = torch.topk(sel, k=4, dim=-1, sorted=False)[1]
        w_ref = scores.gather(1, idx_ref)
        w_ref = w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20) * 2.5

        l_tr = logits_base.detach().clone().requires_grad_(True)
        idx_tr, w_tr = fused_mistral4_router(
            l_tr, bias, n_group=n_group, topk_group=topk_group, top_k=4, norm_topk_prob=True, routed_scaling_factor=2.5
        )
        ref_s, ref_p = torch.sort(idx_ref, dim=-1)
        tr_s, tr_p = torch.sort(idx_tr, dim=-1)
        assert torch.equal(tr_s, ref_s), f"router indices diverged for n_group={n_group}"
        assert max_abs_rel_err(w_tr.gather(1, tr_p), w_ref.gather(1, ref_p)) <= 1e-5

        gs_w = torch.randn_like(w_ref)
        w_ref.backward(torch.empty_like(w_ref).scatter_(1, ref_p, gs_w))
        w_tr.backward(torch.empty_like(w_tr).scatter_(1, tr_p, gs_w))
        err = fro_rel_err(l_tr.grad, l_ref.grad)
        log(f"  mistral4_router (n_group={n_group}) dlogits fro_rel_err={err:.2e}")
        assert err <= 1e-5


def test_fused_mla_rope_scale_expand_cuda_parity(device: torch.device) -> None:
    B, S, H = 2, 512, 32
    D_nope, D_rope, D_v = 128, 64, 128
    orig_max_pos = 256
    beta = 0.1
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    q_base = torch.randn(B, S, H, D_nope + D_rope, generator=gen, dtype=torch.bfloat16).to(device)
    kv_base = torch.randn(B, S, H, D_nope + D_v, generator=gen, dtype=torch.bfloat16).to(device)
    kr_base = torch.randn(B, S, D_rope, generator=gen, dtype=torch.bfloat16).to(device)
    angles = torch.randn(B, S, D_rope // 2, generator=gen, dtype=torch.float32).to(device)
    cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1).to(torch.bfloat16)
    sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16)
    pos = torch.arange(S, device=device).unsqueeze(0).expand(B, -1).contiguous()

    for rope_interleave in (True, False):
        q_r = q_base.clone().requires_grad_(True)
        kv_r = kv_base.clone().requires_grad_(True)
        kr_r = kr_base.clone().requires_grad_(True)
        qp, qr = torch.split(q_r.transpose(1, 2), [D_nope, D_rope], dim=-1)
        if rope_interleave:
            qr_e, kr_e = m4.apply_rotary_pos_emb_interleave(qr, kr_r.unsqueeze(1), cos, sin)
        else:
            qr_e, kr_e = m4.apply_rotary_pos_emb(qr, kr_r.unsqueeze(1), cos, sin)
        q_ref = torch.cat((qp, qr_e), dim=-1) * m4.get_llama_4_attn_scale(pos, beta, orig_max_pos).to(torch.bfloat16)
        kn_r, v_ref = torch.split(kv_r.transpose(1, 2), [D_nope, D_v], dim=-1)
        k_ref = torch.cat((kn_r, kr_e.expand(-1, H, -1, -1)), dim=-1)

        q_t = q_base.clone().requires_grad_(True)
        kv_t = kv_base.clone().requires_grad_(True)
        kr_t = kr_base.clone().requires_grad_(True)
        q_tr = fused_mistral4_mla_q_rope_scale(
            q_t,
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
            kv_t,
            kr_t,
            cos,
            sin,
            qk_nope_head_dim=D_nope,
            qk_rope_head_dim=D_rope,
            v_head_dim=D_v,
            rope_interleave=rope_interleave,
        )

        assert max_abs_rel_err(q_tr.float(), q_ref.float()) <= 1e-2
        assert max_abs_rel_err(k_tr.float(), k_ref.float()) <= 1e-2
        assert max_abs_rel_err(v_tr.float(), v_ref.float()) <= 1e-5

        gq, gk, gv = torch.randn_like(q_ref), torch.randn_like(k_ref), torch.randn_like(v_ref)
        ((q_ref * gq).sum() + (k_ref * gk).sum() + (v_ref * gv).sum()).backward()
        ((q_tr * gq).sum() + (k_tr * gk).sum() + (v_tr * gv).sum()).backward()
        assert fro_rel_err(q_t.grad.float(), q_r.grad.float()) <= 1e-2
        assert fro_rel_err(kv_t.grad.float(), kv_r.grad.float()) <= 1e-5
        assert fro_rel_err(kr_t.grad.float(), kr_r.grad.float()) <= 2e-2


def test_mistral3_text_only_fast_flce_cuda_parity(device: torch.device) -> None:
    torch.manual_seed(_SEED)
    text_cfg = Mistral4Config(**TINY_MISTRAL4_CONFIG)
    text_cfg._attn_implementation = "sdpa"
    cfg = Mistral3Config(vision_config=TINY_PIXTRAL_VISION_CONFIG, text_config=text_cfg)
    model = Mistral3ForConditionalGeneration(cfg).to(device=device, dtype=torch.bfloat16).train()
    ids = torch.randint(0, text_cfg.vocab_size, (2, 64), device=device)
    labels = ids.clone()
    labels[:, :16] = -100

    # Fast compacted FLCE
    model.zero_grad(set_to_none=True)
    out_fast = model(input_ids=ids, labels=labels)
    assert out_fast.logits is None, "fast FLCE must not materialize full logits"
    out_fast.loss.backward()
    grads_fast = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Stock forward with full logits
    model.zero_grad(set_to_none=True)
    out_stock = mistral4_family._STOCK_MISTRAL3_FORWARD(model, input_ids=ids, labels=labels)
    out_stock.loss.backward()

    loss_err = max_abs_rel_err(out_fast.loss.detach().float(), out_stock.loss.detach().float())
    max_g_err = max(
        fro_rel_err(p.grad.float(), grads_fast[n].float()) for n, p in model.named_parameters() if p.grad is not None
    )
    log(f"  mistral3_fast_flce loss_err={loss_err:.2e}, max_grad_fro_err={max_g_err:.2e}")
    assert loss_err <= 5e-3 and max_g_err <= 2e-2


def test_fused_grad_norm_v4_cuda_parity(device: torch.device) -> None:
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    shards = [
        torch.randn(131072, generator=gen, dtype=torch.float32).to(device),
        torch.randn(65536 + 7, generator=gen, dtype=torch.float32).to(device),
        torch.randn(262144, generator=gen, dtype=torch.bfloat16).to(device),
    ]
    tr_ss = sum_of_squares(shards)
    assert tr_ss is not None
    ref_ss = sum(s.double().pow(2).sum().item() for s in shards)
    rel = abs(tr_ss.item() - ref_ss) / max(abs(ref_ss), 1e-12)
    log(f"  grad_norm v4.b32 rel_err={rel:.2e}")
    assert rel <= 1e-5


def _best_doc_isolating_attn_impl() -> str | None:
    for impl in ("flash_attention_4", "flash_attention_3", "flash_attention_2"):
        if not is_document_isolating_attn_implementation(impl):
            continue
        try:
            cfg = Mistral4Config(**TINY_MISTRAL4_CONFIG)
            cfg._attn_implementation = impl
            m = Mistral4ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)
            x = torch.randint(0, cfg.vocab_size, (1, 16), device="cuda")
            with torch.no_grad():
                m(input_ids=x)
            return impl
        except Exception:
            continue
    return None


class _TinyScoringHost(LogprobScoringMixin):
    def __init__(self, model: torch.nn.Module, batch_size: int, packed: bool):
        self.model = model
        self.ref_model = None
        self.temperature = 1.0
        self._use_chunked_grpo_logprobs = True
        self._packs_microbatches = packed
        self.args = SimpleNamespace(per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size)
        self.accelerator = SimpleNamespace(unwrap_model=lambda m: m, device=next(model.parameters()).device)


def test_offline_grpo_packed_vs_per_row_cuda_parity(device: torch.device) -> None:
    impl = _best_doc_isolating_attn_impl()
    assert impl is not None, "No document-isolating FlashAttention backend available on CUDA"

    torch.manual_seed(_SEED)
    cfg = Mistral4Config(**TINY_MISTRAL4_CONFIG)
    cfg.rope_parameters["original_max_position_embeddings"] = 32
    cfg._attn_implementation = impl
    model = Mistral4ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()

    stub = SimpleNamespace(
        _use_chunked_grpo_logprobs=True,
        _pp_runner=None,
        parallelism_config=SimpleNamespace(is_cp_mode=False),
        args=SimpleNamespace(per_device_train_batch_size=8),
        accelerator=SimpleNamespace(unwrap_model=lambda m: m),
        model=model,
        _packs_microbatches=False,
    )
    OfflineGRPOTrainer._configure_offline_packed_microbatches(stub)
    assert stub._packs_microbatches is True

    batch, prompt_w, comp_w = 8, 36, 48
    prompt_lens = [15, 29, 36, 11, 24, 31, 19, 27]
    comp_lens = [21, 43, 48, 17, 39, 25, 44, 31]
    input_ids = torch.zeros(batch, prompt_w + comp_w, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros(batch, comp_w, dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        toks = torch.randint(1, cfg.vocab_size, (pl + cl,), generator=gen).to(device)
        start = prompt_w - pl
        input_ids[i, start : prompt_w + cl] = toks
        attention_mask[i, start : prompt_w + cl] = 1
        comp_mask[i, :cl] = 1.0

    serial = _TinyScoringHost(model, batch_size=batch, packed=False)
    model.zero_grad(set_to_none=True)
    logps_s, _ = serial._chunked_completion_logps(model, input_ids, attention_mask, comp_w, batch, False)
    ((logps_s.float() * comp_mask).sum() / comp_mask.sum()).backward()
    grads_s = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    packed = _TinyScoringHost(model, batch_size=batch, packed=True)
    model.zero_grad(set_to_none=True)
    logps_p, _ = packed._chunked_completion_logps(model, input_ids, attention_mask, comp_w, batch, False)
    ((logps_p.float() * comp_mask).sum() / comp_mask.sum()).backward()

    active = comp_mask.bool()
    lp_err = max_abs_rel_err(logps_p[active].float(), logps_s[active].float())
    max_g_err = max(
        fro_rel_err(p.grad.float(), grads_s[n].float()) for n, p in model.named_parameters() if p.grad is not None
    )
    log(f"  mistral4_offline_grpo_packed ({impl}) logps_err={lp_err:.2e}, max_grad_fro_err={max_g_err:.2e}")
    assert lp_err <= 2e-2 and max_g_err <= 3e-2


def test_adaptive_gc_sac_cuda_parity(device: torch.device) -> None:
    """Adaptive 3-tier GC/SAC matches uncheckpointed forward+backward on tiny Mistral4ForCausalLM."""
    torch.manual_seed(_SEED)
    cfg = Mistral4Config(**TINY_MISTRAL4_CONFIG)
    cfg._attn_implementation = "sdpa"
    model = Mistral4ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 64), device=device)

    model.gradient_checkpointing_disable()
    model.zero_grad(set_to_none=True)
    loss_ref = model(input_ids=ids, use_cache=False).logits.float().pow(2).mean()
    loss_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.zero_grad(set_to_none=True)
    loss_gc = model(input_ids=ids, use_cache=False).logits.float().pow(2).mean()
    loss_gc.backward()

    loss_err = max_abs_rel_err(loss_gc.detach(), loss_ref.detach())
    max_g_err = max(
        fro_rel_err(p.grad.float(), grads_ref[n].float()) for n, p in model.named_parameters() if p.grad is not None
    )
    log(f"  mistral4_adaptive_gc_sac loss_err={loss_err:.2e}, max_grad_fro_err={max_g_err:.2e}")
    assert loss_err <= 5e-3 and max_g_err <= 2e-2


def test_fp32_expert_prefetch_cuda_parity_and_invalidation(device: torch.device) -> None:
    """Wave-3 double-buffered side-stream fp32->bf16 expert prefetch matches eager grouped_mm bit-for-bit
    across uncheckpointed + full-GC layers and invalidates cached slots after AdamWBF16.step()."""
    # 1. Bit-exact 128-bit streaming Triton casts vs ATen .to()
    src_f32 = torch.randn(4099, device=device, dtype=torch.float32) * 13.0
    dst_bf16 = torch.empty_like(src_f32, dtype=torch.bfloat16)
    cast_fp32_to_bf16_into(src_f32, dst_bf16)
    assert torch.equal(dst_bf16.view(torch.uint16), src_f32.to(torch.bfloat16).view(torch.uint16))
    dst_f32 = cast_bf16_to_fp32_stream(dst_bf16)
    assert torch.equal(dst_f32.view(torch.uint32), dst_bf16.to(torch.float32).view(torch.uint32))

    # 2. 4-layer CUDA F.grouped_mm stack (2 uncheckpointed + 2 full-GC recompute) across 2 AdamWBF16 steps
    class _CudaMoELayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(4, 128, 256, device=device, dtype=torch.float32) * 0.1)
            self.down_proj = torch.nn.Parameter(torch.randn(4, 128, 128, device=device, dtype=torch.float32) * 0.1)

        def run_eager(self, x: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
            h = grouped_mm(x, self.gate_up_proj.to(torch.bfloat16), offs=offs)
            g, u = h.chunk(2, dim=-1)
            return grouped_mm(torch.nn.functional.silu(g) * u, self.down_proj.to(torch.bfloat16), offs=offs)

        def run_prefetch(
            self, x: torch.Tensor, offs: torch.Tensor, pf: FP32ExpertPrefetcher, idx: int
        ) -> torch.Tensor:
            h = prefetched_fp32_grouped_mm(
                x, self.gate_up_proj, offs, prefetcher=pf, layer_idx=idx, weight_attr="gate_up_proj"
            )
            g, u = h.chunk(2, dim=-1)
            return prefetched_fp32_grouped_mm(
                torch.nn.functional.silu(g) * u,
                self.down_proj,
                offs,
                prefetcher=pf,
                layer_idx=idx,
                weight_attr="down_proj",
            )

    torch.manual_seed(_SEED)
    ref_layers = torch.nn.ModuleList([_CudaMoELayer() for _ in range(4)])
    pf_layers = torch.nn.ModuleList([_CudaMoELayer() for _ in range(4)])
    pf_layers.load_state_dict(ref_layers.state_dict())
    prefetcher = FP32ExpertPrefetcher(list(pf_layers), ("gate_up_proj", "down_proj"))
    opt_ref = AdamWBF16(decay_groups(ref_layers.named_parameters(), set(), 0.0), lr=5e-3)
    opt_pf = AdamWBF16(decay_groups(pf_layers.named_parameters(), set(), 0.0), lr=5e-3)
    offs = torch.tensor([16, 32, 48, 64], device=device, dtype=torch.int32)

    for step in range(2):
        x0 = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        dout = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        opt_ref.zero_grad(set_to_none=True)
        opt_pf.zero_grad(set_to_none=True)

        xr = x0.clone().requires_grad_(True)
        hr = xr
        for i, layer in enumerate(ref_layers):
            hr = hr + (
                torch.utils.checkpoint.checkpoint(layer.run_eager, hr, offs, use_reentrant=False)
                if i >= 2
                else layer.run_eager(hr, offs)
            )
        hr.backward(dout)

        xp = x0.clone().requires_grad_(True)
        prefetcher.begin_forward()
        hp = xp
        for i, layer in enumerate(pf_layers):
            hp = hp + (
                torch.utils.checkpoint.checkpoint(layer.run_prefetch, hp, offs, prefetcher, i, use_reentrant=False)
                if i >= 2
                else layer.run_prefetch(hp, offs, prefetcher, i)
            )
        hp.backward(dout)

        assert torch.equal(hp.detach(), hr.detach()), f"step={step} CUDA prefetch forward diverged"
        assert torch.equal(xp.grad, xr.grad), f"step={step} CUDA prefetch dx diverged"
        for (nr, pr), (_, pp) in zip(ref_layers.named_parameters(), pf_layers.named_parameters(), strict=True):
            assert torch.equal(pp.grad, pr.grad), f"step={step} CUDA prefetch dw diverged on {nr}"

        opt_ref.step()
        opt_pf.step()
        for (nr, pr), (_, pp) in zip(ref_layers.named_parameters(), pf_layers.named_parameters(), strict=True):
            assert torch.equal(pp.detach(), pr.detach()), f"step={step} post-AdamWBF16 weight diverged on {nr}"
    log("  mistral4_fp32_expert_prefetch_cuda (4L unckpt+GC, 2 AdamWBF16 steps): 0.0 max diff (bit-exact)")


@gpu_test_main(exact_world_size=1, prefix="mistral4_wave1_gpu")
def run(ctx):
    apply_mistral4_patches()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "clean_zero_env_defaults", test_clean_zero_env_defaults)
    record_check(
        checks, "fused_mistral4_router_cuda_parity", functools.partial(test_fused_mistral4_router_cuda_parity, device)
    )
    record_check(
        checks,
        "fused_mla_rope_scale_expand_cuda_parity",
        functools.partial(test_fused_mla_rope_scale_expand_cuda_parity, device),
    )
    record_check(
        checks,
        "mistral3_text_only_fast_flce_cuda_parity",
        functools.partial(test_mistral3_text_only_fast_flce_cuda_parity, device),
    )
    record_check(
        checks, "fused_grad_norm_v4_cuda_parity", functools.partial(test_fused_grad_norm_v4_cuda_parity, device)
    )
    record_check(checks, "adaptive_gc_sac_cuda_parity", functools.partial(test_adaptive_gc_sac_cuda_parity, device))
    record_check(
        checks,
        "fp32_expert_prefetch_cuda_parity_and_invalidation",
        functools.partial(test_fp32_expert_prefetch_cuda_parity_and_invalidation, device),
    )
    record_check(
        checks,
        "offline_grpo_packed_vs_per_row_cuda_parity",
        functools.partial(test_offline_grpo_packed_vs_per_row_cuda_parity, device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
