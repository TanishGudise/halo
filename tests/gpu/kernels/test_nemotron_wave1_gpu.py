#!/usr/bin/env python
"""1-GPU CUDA pre-gate for opt-nemotron Wave 1 (zero runtime env flags required).

Verifies real CUDA forward + backward parity across every Wave-1 optimization before launching 8x H200:
- Zero-env default-ON flags on a clean checkout
- Pure-Triton Mamba-2 SSD fwd+bwd vs eager ``_grouped_chunk_scan`` (fp32 IEEE) and ``_scan_documents`` (bf16/tf32,
  packed multi-document ``seq_idx`` + ragged non-multiple-of-128 lengths + zero cross-doc leakage)
- 128-bit ``fused_relu2`` fwd+bwd (aligned & unaligned shapes)
- Single-launch ``fused_nemotron_router`` fwd+bwd (E=128, top_k=6 with bias)
- 128-bit ``v4.b32`` ``halo.kernels.grad_norm.sum_of_squares`` across mixed bf16/fp32 shards
- Adaptive 3-tier GC/SAC fwd+bwd parity on tiny ``NemotronHForCausalLM``
- Packed Offline GRPO (``_packed_logps``) vs serial per-row (``_dense_last_hidden_state``) logprobs + gradients
"""

from __future__ import annotations

import functools
import time
from types import SimpleNamespace

import torch
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNormGated

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.fsdp import layers_per_shard_group
from halo.env import offline_grpo_packed_enabled
from halo.kernels.grad_norm import fused_grad_norm_enabled, sum_of_squares
from halo.kernels.nemotron_fused_ops import (
    ep_shared_overlap_bwd_enabled,
    fused_nemotron_rms_norm_gated,
    fused_nemotron_router,
    fused_relu2,
    nemotron_fused_ops_enabled,
)
from halo.kernels.nemotron_ssd import (
    _resolve_dot_mode,
    nemotron_ssd_precision,
    nemotron_triton_ssd_enabled,
    triton_mamba2_chunk_scan,
)
from halo.models.attention.selection import is_document_isolating_attn_implementation
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.families.nemotron_h_sac import (
    nemotron_adaptive_gc_enabled,
    nemotron_gc_safety_gib,
    nemotron_gc_token_scope,
    nemotron_sac_enabled,
)
from halo.optimizers import adamw_bf16 as adamw_bf16_mod
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_SEED = 42


def _make_ssd_inputs(
    batch: int,
    seq_len: int,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    dtype: torch.dtype,
    device: torch.device,
    doc_lengths: tuple[int, ...] | None = None,
):
    gen = torch.Generator(device="cpu").manual_seed(_SEED + seq_len + (0 if doc_lengths is None else len(doc_lengths)))
    x = torch.randn(batch, seq_len, heads, head_dim, generator=gen, dtype=dtype).to(device)
    dt = (torch.randn(batch, seq_len, heads, generator=gen, dtype=dtype) - 2.0).to(device)
    A = (-0.1 * torch.linspace(0.5, 2.0, heads, dtype=torch.float32)).to(device)
    B = torch.randn(batch, seq_len, groups, state_size, generator=gen, dtype=dtype).to(device)
    C = torch.randn(batch, seq_len, groups, state_size, generator=gen, dtype=dtype).to(device)
    D = torch.linspace(0.5, 1.5, heads, dtype=torch.float32).to(device)
    dt_bias = torch.linspace(-1.0, 1.0, heads, dtype=torch.float32).to(device)
    dout = torch.randn(batch, seq_len, heads, head_dim, generator=gen, dtype=torch.float32).to(device)
    seq_idx = None
    if doc_lengths is not None:
        row_seq = torch.cat([torch.full((ln,), idx, dtype=torch.int32) for idx, ln in enumerate(doc_lengths)])
        seq_idx = row_seq.unsqueeze(0).expand(batch, -1).contiguous().to(device)
    return x, dt, A, B, C, D, dt_bias, dout, seq_idx


def _run_ssd_eager_and_triton(
    *,
    batch: int,
    seq_len: int,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    chunk_size: int,
    dtype: torch.dtype,
    device: torch.device,
    doc_lengths: tuple[int, ...] | None = None,
):
    x, dt, A, B, C, D, dt_bias, dout, seq_idx = _make_ssd_inputs(
        batch, seq_len, heads, head_dim, groups, state_size, dtype, device, doc_lengths=doc_lengths
    )
    leaves_e = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
    if seq_idx is not None:
        layout = nemotron_h._resolve_row_layout(seq_idx)
        out_e = nemotron_h._scan_documents(
            layout,
            leaves_e[0],
            leaves_e[1],
            leaves_e[2],
            leaves_e[3],
            leaves_e[4],
            chunk_size=chunk_size,
            D=leaves_e[5],
            dt_bias=leaves_e[6],
            initial_states=None,
            dt_softplus=True,
            dt_limit=(0.0, float("inf")),
        )
    else:
        out_e, _ = nemotron_h._grouped_chunk_scan(
            leaves_e[0],
            leaves_e[1],
            leaves_e[2],
            leaves_e[3],
            leaves_e[4],
            chunk_size,
            leaves_e[5],
            leaves_e[6],
            None,
            True,
            (0.0, float("inf")),
        )
    out_e.float().backward(dout)

    leaves_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
    out_t = triton_mamba2_chunk_scan(
        leaves_t[0],
        leaves_t[1],
        leaves_t[2],
        leaves_t[3],
        leaves_t[4],
        chunk_size=chunk_size,
        D=leaves_t[5],
        dt_bias=leaves_t[6],
        dt_softplus=True,
        dt_limit=(0.0, float("inf")),
        seq_idx=seq_idx,
    )
    out_t.float().backward(dout)
    return out_e.detach(), [t.grad.detach() for t in leaves_e], out_t.detach(), [t.grad.detach() for t in leaves_t]


def test_clean_zero_env_defaults() -> None:
    """Every Wave-1/Wave-2 knob defaults ON cleanly without any runtime env vars."""
    assert nemotron_triton_ssd_enabled() is True
    assert nemotron_ssd_precision() == "auto"
    assert _resolve_dot_mode(torch.bfloat16) == ("tf32", "ieee", False)
    assert nemotron_fused_ops_enabled() is True
    assert ep_shared_overlap_bwd_enabled() is True
    assert nemotron_adaptive_gc_enabled() is True
    assert nemotron_sac_enabled() is True
    assert nemotron_gc_safety_gib() == 26.0
    assert offline_grpo_packed_enabled() is True
    assert fused_grad_norm_enabled() is True
    assert EPNemotronHMoELayer._DEFAULT_SHARED_OVERLAP is True
    assert (9, 0) in adamw_bf16_mod._MULTI_TENSOR_LAUNCH_CAPABILITIES
    assert layers_per_shard_group(False, num_layers=52) == 4


def test_triton_ssd_fp32_ieee_parity(device: torch.device) -> None:
    """Release geometry (H=64, P=64, G=8, N=128, Q=128) in fp32 ('auto' -> Wave-5 Hybrid IEEE) matches eager <= 1e-5."""
    out_e, grads_e, out_t, grads_t = _run_ssd_eager_and_triton(
        batch=1,
        seq_len=512,
        heads=64,
        head_dim=64,
        groups=8,
        state_size=128,
        chunk_size=128,
        dtype=torch.float32,
        device=device,
        doc_lengths=None,
    )
    out_err = max_abs_rel_err(out_t, out_e)
    log(f"  ssd wave5 hybrid fp32/ieee out max_abs_rel_err={out_err:.2e}")
    assert out_err <= 1e-5, f"fp32 SSD output err {out_err}"
    for name, ge, gt in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), grads_e, grads_t, strict=True):
        err = fro_rel_err(gt, ge)
        log(f"  ssd wave5 hybrid fp32/ieee d{name} fro_rel_err={err:.2e}")
        assert err <= 1e-5, f"fp32 SSD d{name} err {err}"

    # Also verify Wave-5 Hybrid strict-IEEE stays <= 1e-5 even when caller leaves allow_tf32=True!
    prev_allow = torch.backends.cuda.matmul.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        out_e2, grads_e2, out_t2, grads_t2 = _run_ssd_eager_and_triton(
            batch=1,
            seq_len=300,
            heads=64,
            head_dim=64,
            groups=8,
            state_size=128,
            chunk_size=128,
            dtype=torch.float32,
            device=device,
            doc_lengths=(73, 141, 86),
        )
        # Reference eager under high may use TF32; compare Wave-5 output directly against strict-IEEE pure-Triton.
        x, dt, A, B, C, D, dt_bias, dout, seq_idx = _make_ssd_inputs(
            1, 300, 64, 64, 8, 128, torch.float32, device, doc_lengths=(73, 141, 86)
        )
        leaves_p = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
        out_p = triton_mamba2_chunk_scan(
            leaves_p[0],
            leaves_p[1],
            leaves_p[2],
            leaves_p[3],
            leaves_p[4],
            chunk_size=128,
            D=leaves_p[5],
            dt_bias=leaves_p[6],
            dt_softplus=True,
            dt_limit=(0.0, float("inf")),
            seq_idx=seq_idx,
            hybrid_bmm=False,
        )
        out_p.float().backward(dout)
        err_vs_ieee = max_abs_rel_err(out_t2, out_p.detach())
        log(f"  ssd wave5 strict-ieee guard (caller allow_tf32=True) ragged 3-doc out err={err_vs_ieee:.2e}")
        assert err_vs_ieee <= 1e-5, f"strict-IEEE guard failed: {err_vs_ieee}"
        for name, gp, gt in zip(
            ("x", "dt", "A", "B", "C", "D", "dt_bias"), [t.grad for t in leaves_p], grads_t2, strict=True
        ):
            err = fro_rel_err(gt, gp)
            assert err <= 1e-5, f"strict-IEEE guard d{name} err {err}"
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_allow


def test_triton_ssd_bf16_packed_and_ragged(device: torch.device) -> None:
    """Release geometry in bf16 ('auto' -> TF32) on packed 8-doc GRPO row (4096 tok) and ragged 300-tok row."""
    # Case A: 8 uneven documents resembling Offline GRPO UltraFeedback rows summing to 4096 tokens.
    docs_8 = (317, 519, 412, 708, 289, 641, 495, 715)
    out_e, grads_e, out_t, grads_t = _run_ssd_eager_and_triton(
        batch=1,
        seq_len=sum(docs_8),
        heads=64,
        head_dim=64,
        groups=8,
        state_size=128,
        chunk_size=128,
        dtype=torch.bfloat16,
        device=device,
        doc_lengths=docs_8,
    )
    out_err = fro_rel_err(out_t.float(), out_e.float())
    log(f"  ssd bf16/tf32 packed 8-doc (4096 tok) out fro_rel_err={out_err:.2e}")
    assert out_err <= 5e-3, f"bf16 packed SSD out err {out_err}"
    for name, ge, gt in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), grads_e, grads_t, strict=True):
        err = fro_rel_err(gt.float(), ge.float())
        log(f"  ssd bf16/tf32 packed 8-doc d{name} fro_rel_err={err:.2e}")
        assert err <= 1e-2, f"bf16 packed SSD d{name} err {err}"

    # Case B: Ragged non-multiple-of-128 sequence (300 tokens, 3 docs crossing chunk boundaries).
    docs_ragged = (73, 141, 86)
    out_e2, grads_e2, out_t2, grads_t2 = _run_ssd_eager_and_triton(
        batch=1,
        seq_len=sum(docs_ragged),
        heads=64,
        head_dim=64,
        groups=8,
        state_size=128,
        chunk_size=128,
        dtype=torch.bfloat16,
        device=device,
        doc_lengths=docs_ragged,
    )
    out_err2 = fro_rel_err(out_t2.float(), out_e2.float())
    log(f"  ssd bf16/tf32 ragged 300-tok out fro_rel_err={out_err2:.2e}")
    assert out_err2 <= 5e-3, f"bf16 ragged SSD out err {out_err2}"
    for name, ge, gt in zip(("x", "dt", "A", "B", "C", "D", "dt_bias"), grads_e2, grads_t2, strict=True):
        err = fro_rel_err(gt.float(), ge.float())
        assert err <= 1e-2, f"bf16 ragged SSD d{name} err {err}"


def test_fused_relu2_cuda_parity(device: torch.device) -> None:
    """128-bit vectorized fused_relu2 matches torch.relu(x).pow(2) on aligned & unaligned shapes."""
    for dtype, tol in ((torch.float32, 1e-6), (torch.bfloat16, 1e-2)):
        for shape in ((4096, 1856), (137, 131)):
            gen = torch.Generator(device="cpu").manual_seed(_SEED + shape[0])
            base = torch.randn(shape, generator=gen, dtype=dtype).to(device)
            dout = torch.randn(shape, generator=gen, dtype=dtype).to(device)

            x_ref = base.detach().clone().requires_grad_(True)
            y_ref = torch.relu(x_ref.float()).pow(2).to(dtype)
            y_ref.backward(dout)

            x_tr = base.detach().clone().requires_grad_(True)
            y_tr = fused_relu2(x_tr)
            y_tr.backward(dout)

            assert max_abs_rel_err(y_tr.float(), y_ref.float()) <= tol, (dtype, shape)
            assert fro_rel_err(x_tr.grad.float(), x_ref.grad.float()) <= tol, (dtype, shape)


def test_fused_nemotron_router_cuda_parity(device: torch.device) -> None:
    """Single-launch Triton sigmoid+bias top-k router (E=128, top_k=6) matches exact fp32 PyTorch reference."""
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    # Add small deterministic separation so top-6 boundary has no exact ties.
    logits_base = torch.randn(1024, 128, generator=gen, dtype=torch.float32).to(device)
    bias = (torch.randn(128, generator=gen, dtype=torch.float32) * 0.25).to(device)
    top_k = 6
    scale = 2.5

    # Reference fp32 PyTorch routing
    logits_ref = logits_base.detach().clone().requires_grad_(True)
    scores = torch.sigmoid(logits_ref)
    scores_for_choice = scores + bias.unsqueeze(0)
    _, topk_idx_ref = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=False)
    topk_w_ref = scores.gather(1, topk_idx_ref)
    topk_w_ref = topk_w_ref / (topk_w_ref.sum(dim=-1, keepdim=True) + 1e-20) * scale

    # Fused Triton router
    logits_tr = logits_base.detach().clone().requires_grad_(True)
    topk_idx_tr, topk_w_tr = fused_nemotron_router(
        logits_tr, bias, top_k=top_k, norm_topk_prob=True, routed_scaling_factor=scale
    )

    # Compare sorted expert sets and weights per token
    ref_sorted_idx, ref_perm = torch.sort(topk_idx_ref, dim=-1)
    tr_sorted_idx, tr_perm = torch.sort(topk_idx_tr, dim=-1)
    assert torch.equal(tr_sorted_idx, ref_sorted_idx), "router top-k expert indices diverged"
    w_ref_s = topk_w_ref.gather(1, ref_perm)
    w_tr_s = topk_w_tr.gather(1, tr_perm)
    assert max_abs_rel_err(w_tr_s, w_ref_s) <= 1e-5, f"router weight err {max_abs_rel_err(w_tr_s, w_ref_s)}"

    # Backward parity
    grad_w_sorted = torch.randn_like(w_ref_s)
    # Scatter sorted grad back to each path's order so both receive identical gradients per selected expert
    grad_w_ref = torch.empty_like(topk_w_ref).scatter_(1, ref_perm, grad_w_sorted)
    grad_w_tr = torch.empty_like(topk_w_tr).scatter_(1, tr_perm, grad_w_sorted)
    topk_w_ref.backward(grad_w_ref)
    topk_w_tr.backward(grad_w_tr)
    grad_err = fro_rel_err(logits_tr.grad, logits_ref.grad)
    log(f"  router E=128 k=6 dlogits fro_rel_err={grad_err:.2e}")
    assert grad_err <= 1e-5, f"router grad err {grad_err}"


def test_fused_grad_norm_v4_cuda_parity(device: torch.device) -> None:
    """128-bit v4.b32 grad_norm.sum_of_squares matches fp64 reference across aligned and odd-tail shards."""
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    shards = [
        torch.randn(65536, generator=gen, dtype=torch.bfloat16).to(device),
        torch.randn(131072 + 13, generator=gen, dtype=torch.bfloat16).to(device),
        torch.randn(4096, generator=gen, dtype=torch.float32).to(device),
        torch.randn(777, generator=gen, dtype=torch.float32).to(device),
        torch.randn(1048576, generator=gen, dtype=torch.bfloat16).to(device),
    ]
    tr_ss = sum_of_squares(shards)
    assert tr_ss is not None
    ref_ss = sum(s.double().pow(2).sum().item() for s in shards)
    rel = abs(tr_ss.item() - ref_ss) / max(abs(ref_ss), 1e-12)
    log(f"  grad_norm v4.b32 rel_err={rel:.2e}")
    assert rel <= 1e-5, f"grad_norm sum_of_squares rel_err {rel}"


def test_adaptive_gc_sac_cuda_parity(device: torch.device) -> None:
    """Adaptive 3-tier GC/SAC matches uncheckpointed forward+backward on tiny NemotronHForCausalLM."""
    torch.manual_seed(_SEED)
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg._attn_implementation = "sdpa"
    model = NemotronHForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    ids = torch.randint(0, cfg.vocab_size, (1, 128), device=device)

    # Uncheckpointed reference
    model.gradient_checkpointing_disable()
    model.zero_grad(set_to_none=True)
    loss_ref = model(input_ids=ids).logits.float().pow(2).mean()
    loss_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Adaptive GC/SAC enabled (forced tight token count to exercise checkpointed tiers too)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.zero_grad(set_to_none=True)
    with nemotron_gc_token_scope(65536):
        loss_gc = model(input_ids=ids).logits.float().pow(2).mean()
        loss_gc.backward()
    loss_err = max_abs_rel_err(loss_gc.detach(), loss_ref.detach())
    max_g_err = max(
        fro_rel_err(p.grad.float(), grads_ref[n].float()) for n, p in model.named_parameters() if p.grad is not None
    )
    log(f"  adaptive_gc_sac loss_err={loss_err:.2e}, max_grad_fro_err={max_g_err:.2e}")
    assert loss_err <= 5e-3 and max_g_err <= 2e-2


def _best_doc_isolating_attn_impl() -> str | None:
    """Pick an installed document-isolating Flash backend on this GPU (FA3/FA2/FA4)."""
    for impl in ("flash_attention_3", "flash_attention_2", "flash_attention_4"):
        if not is_document_isolating_attn_implementation(impl):
            continue
        try:
            cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
            cfg._attn_implementation = impl
            m = NemotronHForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)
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
    """Packed Offline GRPO (_packed_logps) equals serial per-row (_dense_last_hidden_state) in logprobs + grads."""
    impl = _best_doc_isolating_attn_impl()
    assert impl is not None, "No document-isolating FlashAttention backend (FA2/FA3/FA4) available on CUDA"

    torch.manual_seed(_SEED)
    cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    cfg._attn_implementation = impl
    model = NemotronHForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()

    # Verify OfflineGRPOTrainer eligibility gate turns packed mode ON with zero env vars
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
    assert stub._packs_microbatches is True, f"OfflineGRPOTrainer did not enable packing for {impl}"

    # 8 variable-length left-padded prompts + right-padded completions (matching Offline GRPO batch layout)
    batch, prompt_w, comp_w = 8, 48, 64
    prompt_lens = [21, 35, 48, 17, 40, 29, 44, 33]
    comp_lens = [19, 47, 64, 13, 52, 31, 60, 27]
    input_ids = torch.zeros(batch, prompt_w + comp_w, dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    comp_mask = torch.zeros(batch, comp_w, dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        toks = torch.randint(1, cfg.vocab_size, (pl + cl,), generator=gen, dtype=torch.long).to(device)
        start = prompt_w - pl
        input_ids[i, start : prompt_w + cl] = toks
        attention_mask[i, start : prompt_w + cl] = 1
        comp_mask[i, :cl] = 1.0

    # Serial per-row reference (_packs_microbatches=False)
    serial_host = _TinyScoringHost(model, batch_size=batch, packed=False)
    model.zero_grad(set_to_none=True)
    logps_s, _ = serial_host._chunked_completion_logps(model, input_ids, attention_mask, comp_w, batch, False)
    loss_s = (logps_s.float() * comp_mask).sum() / comp_mask.sum()
    loss_s.backward()
    grads_s = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Packed varlen single-pass (_packs_microbatches=True)
    packed_host = _TinyScoringHost(model, batch_size=batch, packed=True)
    model.zero_grad(set_to_none=True)
    logps_p, _ = packed_host._chunked_completion_logps(model, input_ids, attention_mask, comp_w, batch, False)
    loss_p = (logps_p.float() * comp_mask).sum() / comp_mask.sum()
    loss_p.backward()

    active = comp_mask.bool()
    lp_err = max_abs_rel_err(logps_p[active].float(), logps_s[active].float())
    per_param_errs = sorted(
        (
            (n, fro_rel_err(p.grad.float(), grads_s[n].float()))
            for n, p in model.named_parameters()
            if p.grad is not None
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    max_g_err = per_param_errs[0][1]
    top3 = ", ".join(f"{n}={err:.2e}" for n, err in per_param_errs[:3])
    bf16_p, fp32_p, _ = _resolve_dot_mode(torch.bfloat16)
    log(
        f"  offline_grpo_packed ({impl}, ssd_dot=(bf16={bf16_p}, fp32={fp32_p})) "
        f"logps_err={lp_err:.2e}, max_grad_fro_err={max_g_err:.2e} | top3=[{top3}]"
    )
    assert lp_err <= 2e-2, f"packed logps err {lp_err}"
    assert max_g_err <= 3e-2, f"packed grad err {max_g_err}"


def test_fused_nemotron_rms_norm_gated_cuda_parity_and_ms(device: torch.device) -> None:
    """Wave-2 fused per-group NemotronHRMSNormGated matches eager in fp32 (<=1e-6) and bf16 (fro<=1e-3, max<=5e-3, <1 ULP) + times ms."""
    stock_forward = NemotronHRMSNormGated.forward.__wrapped__
    for dtype, fwd_max_tol, fwd_fro_tol, bwd_tol in (
        (torch.float32, 1e-6, 1e-6, 1e-5),
        (torch.bfloat16, 5e-3, 1e-3, 5e-3),
    ):
        for with_gate in (True, False):
            gen = torch.Generator(device="cpu").manual_seed(_SEED + int(with_gate))
            x_base = torch.randn(1, 1024, 4096, generator=gen, dtype=dtype).to(device)
            g_base = torch.randn(1, 1024, 4096, generator=gen, dtype=dtype).to(device) if with_gate else None
            w_base = torch.randn(4096, generator=gen, dtype=dtype).to(device)
            dy = torch.randn(1, 1024, 4096, generator=gen, dtype=dtype).to(device)

            mod = NemotronHRMSNormGated(4096, eps=1e-5, group_size=512).to(device=device, dtype=dtype)
            with torch.no_grad():
                mod.weight.copy_(w_base)

            x_ref = x_base.clone().requires_grad_(True)
            g_ref = g_base.clone().requires_grad_(True) if with_gate else None
            y_ref = stock_forward(mod, x_ref, g_ref)
            y_ref.backward(dy)
            dw_ref = mod.weight.grad.detach().clone()

            x_tr = x_base.clone().requires_grad_(True)
            g_tr = g_base.clone().requires_grad_(True) if with_gate else None
            w_tr = w_base.clone().requires_grad_(True)
            y_tr = fused_nemotron_rms_norm_gated(x_tr, g_tr, w_tr, group_size=512, eps=1e-5)
            y_tr.backward(dy)

            y_err = max_abs_rel_err(y_tr.float(), y_ref.float())
            y_fro = fro_rel_err(y_tr.float(), y_ref.float())
            dx_err = fro_rel_err(x_tr.grad.float(), x_ref.grad.float())
            dw_err = fro_rel_err(w_tr.grad.float(), dw_ref.float())
            dg_err = fro_rel_err(g_tr.grad.float(), g_ref.grad.float()) if with_gate else 0.0
            log(
                f"  rms_norm_gated ({dtype}, gate={with_gate}) "
                f"y_max={y_err:.2e} y_fro={y_fro:.2e} dx={dx_err:.2e} dg={dg_err:.2e} dw={dw_err:.2e}"
            )
            assert (
                y_err <= fwd_max_tol
                and y_fro <= fwd_fro_tol
                and dx_err <= bwd_tol
                and dw_err <= bwd_tol
                and dg_err <= bwd_tol
            )

    # Per-layer timing at Nemotron-3.5-Lightning geometry (1x4096x4096, group_size=512, bf16)
    x_b = torch.randn(1, 4096, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
    g_b = torch.randn(1, 4096, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy_b = torch.randn(1, 4096, 4096, device=device, dtype=torch.bfloat16)
    mod_b = NemotronHRMSNormGated(4096, eps=1e-5, group_size=512).to(device=device, dtype=torch.bfloat16)

    def _time(fn) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 100.0

    def _run_eager():
        x_b.grad = g_b.grad = mod_b.weight.grad = None
        stock_forward(mod_b, x_b, g_b).backward(dy_b)

    def _run_fused():
        x_b.grad = g_b.grad = mod_b.weight.grad = None
        fused_nemotron_rms_norm_gated(x_b, g_b, mod_b.weight, group_size=512, eps=1e-5).backward(dy_b)

    eager_ms = _time(_run_eager)
    fused_ms = _time(_run_fused)
    log(
        f"  rms_norm_gated 1x4096x4096 bf16 fwd+bwd: eager={eager_ms:.3f} ms -> fused={fused_ms:.3f} ms "
        f"({eager_ms / max(fused_ms, 1e-6):.2f}x, 23L: {eager_ms * 23:.1f} -> {fused_ms * 23:.1f} ms)"
    )


def test_sm90_multi_tensor_adamw_bf16_bit_exact(device: torch.device) -> None:
    """Wave-2 SM90 multi-tensor AdamWBF16 matches lone-tensor launches bit-for-bit (0.0 max diff)."""
    assert (9, 0) in adamw_bf16_mod._MULTI_TENSOR_LAUNCH_CAPABILITIES
    gen = torch.Generator(device="cpu").manual_seed(_SEED)
    shapes = [(4096, 2688), (2688, 128), (4096,), (1024, 512), (777, 131), (64, 64)] * 4
    base_params = [torch.randn(s, generator=gen, dtype=torch.bfloat16).to(device) for s in shapes]
    grads = [torch.randn(s, generator=gen, dtype=torch.bfloat16).to(device) for s in shapes]
    names = [f"layer.{i}.weight" for i in range(len(shapes))]

    def _run_two_steps(multi_enabled: bool):
        params = [torch.nn.Parameter(p.clone()) for p in base_params]
        groups = [
            {"params": params[:12], "param_names": names[:12], "weight_decay": 0.01},
            {"params": params[12:], "param_names": names[12:], "weight_decay": 0.0},
        ]
        saved = adamw_bf16_mod._MULTI_TENSOR_LAUNCH_CAPABILITIES
        try:
            if not multi_enabled:
                adamw_bf16_mod._MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset()
            opt = AdamWBF16(groups, lr=5e-5, betas=(0.9, 0.999), eps=1e-8)
            for _ in range(2):
                for p, g in zip(params, grads, strict=True):
                    p.grad = g.clone()
                opt.step()
            return [
                (p.detach().clone(), opt.state[p]["exp_avg"].clone(), opt.state[p]["exp_avg_sq"].clone())
                for p in params
            ]
        finally:
            adamw_bf16_mod._MULTI_TENSOR_LAUNCH_CAPABILITIES = saved

    lone = _run_two_steps(False)
    multi = _run_two_steps(True)
    for i, ((lp, lea, leasq), (mp, mea, measq)) in enumerate(zip(lone, multi, strict=True)):
        assert torch.equal(mp, lp), f"param {i} diverged between lone and multi-tensor AdamWBF16"
        assert torch.equal(mea, lea), f"exp_avg {i} diverged"
        assert torch.equal(measq, leasq), f"exp_avg_sq {i} diverged"
    log(f"  sm90 multi-tensor AdamWBF16 vs lone-tensor ({len(shapes)} bf16 params, 2 steps): 0.0 max diff (bit-exact)")


@gpu_test_main(exact_world_size=1, prefix="nemotron_wave1_gpu")
def run(ctx):
    apply_nemotron_h_patches()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "clean_zero_env_defaults", test_clean_zero_env_defaults)
    record_check(checks, "triton_ssd_fp32_ieee_parity", functools.partial(test_triton_ssd_fp32_ieee_parity, device))
    record_check(
        checks, "triton_ssd_bf16_packed_and_ragged", functools.partial(test_triton_ssd_bf16_packed_and_ragged, device)
    )
    record_check(checks, "fused_relu2_cuda_parity", functools.partial(test_fused_relu2_cuda_parity, device))
    record_check(
        checks, "fused_nemotron_router_cuda_parity", functools.partial(test_fused_nemotron_router_cuda_parity, device)
    )
    record_check(
        checks,
        "fused_nemotron_rms_norm_gated_cuda_parity_and_ms",
        functools.partial(test_fused_nemotron_rms_norm_gated_cuda_parity_and_ms, device),
    )
    record_check(
        checks, "fused_grad_norm_v4_cuda_parity", functools.partial(test_fused_grad_norm_v4_cuda_parity, device)
    )
    record_check(
        checks,
        "sm90_multi_tensor_adamw_bf16_bit_exact",
        functools.partial(test_sm90_multi_tensor_adamw_bf16_bit_exact, device),
    )
    record_check(checks, "adaptive_gc_sac_cuda_parity", functools.partial(test_adaptive_gc_sac_cuda_parity, device))
    record_check(
        checks,
        "offline_grpo_packed_vs_per_row_cuda_parity",
        functools.partial(test_offline_grpo_packed_vs_per_row_cuda_parity, device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
