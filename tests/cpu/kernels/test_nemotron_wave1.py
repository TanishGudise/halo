"""CPU + Triton-interpret + sm_90a/sm_100a/sm_103a PTX verification for opt-nemotron Wave 1."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import OFFLINE_GRPO_PACKED_ENV, offline_grpo_packed_enabled
from halo.kernels import nemotron_fused_ops as fops
from halo.kernels import nemotron_ssd as ssd
from halo.kernels.grad_norm import fused_grad_norm_enabled
from halo.kernels.nemotron_fused_ops import (
    EP_SHARED_OVERLAP_BWD_ENV,
    NEMOTRON_FUSED_OPS_ENV,
    ep_shared_overlap_bwd_enabled,
    fused_relu2,
    nemotron_fused_ops_enabled,
    supports_fused_nemotron_router,
)
from halo.kernels.nemotron_ssd import (
    NEMOTRON_SSD_PRECISION_ENV,
    NEMOTRON_TRITON_SSD_ENV,
    nemotron_ssd_precision,
    nemotron_triton_ssd_enabled,
    supports_triton_ssd,
)
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.families.nemotron_h_sac import (
    NEMOTRON_ADAPTIVE_GC_ENV,
    NEMOTRON_GC_SAFETY_GIB_ENV,
    NEMOTRON_SAC_ENV,
    current_nemotron_gc_plan_tokens,
    nemotron_adaptive_gc_enabled,
    nemotron_gc_safety_gib,
    nemotron_gc_token_scope,
    nemotron_sac_enabled,
    plan_nemotron_gc_tiers,
)
from tests.common.models import TINY_NEMOTRON_H_CONFIG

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

_LIGHTNING_BLOCKS = tuple(["mamba"] * 23 + ["moe"] * 23 + ["attention"] * 6)


def test_rank_uniform_settings_register_all_wave1_knobs():
    settings = rank_uniform_settings()
    for key in (
        "HALO_FUSED_GRAD_NORM",
        NEMOTRON_TRITON_SSD_ENV,
        NEMOTRON_SSD_PRECISION_ENV,
        NEMOTRON_FUSED_OPS_ENV,
        EP_SHARED_OVERLAP_BWD_ENV,
        NEMOTRON_ADAPTIVE_GC_ENV,
        NEMOTRON_SAC_ENV,
        NEMOTRON_GC_SAFETY_GIB_ENV,
        OFFLINE_GRPO_PACKED_ENV,
    ):
        assert key in settings, f"Missing rank-uniform key: {key}"


def test_clean_checkout_zero_env_defaults_all_wave1_on(monkeypatch):
    """All Wave-1 optimizations default ON cleanly with zero runtime env vars set."""
    for var in (
        NEMOTRON_TRITON_SSD_ENV,
        NEMOTRON_SSD_PRECISION_ENV,
        NEMOTRON_FUSED_OPS_ENV,
        EP_SHARED_OVERLAP_BWD_ENV,
        NEMOTRON_ADAPTIVE_GC_ENV,
        NEMOTRON_SAC_ENV,
        NEMOTRON_GC_SAFETY_GIB_ENV,
        OFFLINE_GRPO_PACKED_ENV,
        "HALO_FUSED_GRAD_NORM",
        "HALO_EP_SHARED_OVERLAP",
    ):
        monkeypatch.delenv(var, raising=False)

    assert nemotron_triton_ssd_enabled() is True
    assert nemotron_ssd_precision() == "auto"
    assert nemotron_fused_ops_enabled() is True
    assert ep_shared_overlap_bwd_enabled() is True
    assert nemotron_adaptive_gc_enabled() is True
    assert nemotron_sac_enabled() is True
    assert nemotron_gc_safety_gib() == 26.0
    assert offline_grpo_packed_enabled() is True
    assert fused_grad_norm_enabled() is True
    assert EPNemotronHMoELayer._DEFAULT_SHARED_OVERLAP is True


def test_nemotron_ssd_precision_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv(NEMOTRON_SSD_PRECISION_ENV, "fp8_bogus")
    with pytest.raises(ValueError, match=NEMOTRON_SSD_PRECISION_ENV):
        nemotron_ssd_precision()


def test_supports_triton_ssd_and_router_guards():
    x = torch.randn(1, 32, 64, 64)
    b = torch.randn(1, 32, 8, 128)
    assert supports_triton_ssd(x, b, chunk_size=128)
    assert not supports_triton_ssd(x, b, chunk_size=96)
    assert not supports_triton_ssd(x, torch.randn(1, 32, 7, 128), chunk_size=128)

    logits = torch.randn(16, 128)
    assert supports_fused_nemotron_router(logits, n_group=1, top_k=6, routing_replay=False)
    assert not supports_fused_nemotron_router(logits, n_group=8, top_k=6, routing_replay=False)
    assert not supports_fused_nemotron_router(logits, n_group=1, top_k=6, routing_replay=True)


def test_fused_relu2_cpu_fallback_parity():
    x = torch.randn(128, 64, requires_grad=True)
    y = fused_relu2(x)
    ref = torch.relu(x.detach().clone().requires_grad_(True)).pow(2)
    assert torch.allclose(y, ref, atol=1e-6, rtol=1e-6)
    g_y = torch.autograd.grad(y.sum(), x)[0]
    x_ref = x.detach().clone().requires_grad_(True)
    g_ref = torch.autograd.grad(torch.relu(x_ref).pow(2).sum(), x_ref)[0]
    assert torch.allclose(g_y, g_ref, atol=1e-6, rtol=1e-6)


def test_nemotron_ep_layer_defaults_shared_overlap_on():
    assert EPNemotronHMoELayer._DEFAULT_SHARED_OVERLAP is True


def test_adaptive_gc_tiers_h200_and_priority_order():
    # Offline GRPO packed (~6.4k-13k tokens) on 141 GiB H200 -> 100% uncheckpointed.
    unckpt, sac, full = plan_nemotron_gc_tiers(_LIGHTNING_BLOCKS, n_tokens=10000, total_mem_gib=141.0, safety_gib=26.0)
    assert len(unckpt) == 52 and not sac and not full

    # Tighter 32k token budget -> MoE layers prioritized for uncheckpointed, then Mamba, then SAC/full.
    unckpt32, sac32, full32 = plan_nemotron_gc_tiers(
        _LIGHTNING_BLOCKS, n_tokens=32768, total_mem_gib=141.0, safety_gib=26.0, sac_enabled=True
    )
    assert len(unckpt32) + len(sac32) + len(full32) == 52
    assert unckpt32.isdisjoint(sac32) and unckpt32.isdisjoint(full32) and sac32.isdisjoint(full32)
    # MoE layers dominate the uncheckpointed budget before Attention layers are uncheckpointed.
    if unckpt32:
        moe_indices = {i for i, t in enumerate(_LIGHTNING_BLOCKS) if t == "moe"}
        attn_indices = {i for i, t in enumerate(_LIGHTNING_BLOCKS) if t == "attention"}
        assert len(unckpt32 & moe_indices) > len(unckpt32 & attn_indices)
        assert not (unckpt32 & attn_indices)
    # Deterministic / rank-uniform.
    assert (unckpt32, sac32, full32) == plan_nemotron_gc_tiers(
        _LIGHTNING_BLOCKS, n_tokens=32768, total_mem_gib=141.0, safety_gib=26.0, sac_enabled=True
    )

    # Zero remaining budget -> all layers full-checkpointed.
    u0, s0, f0 = plan_nemotron_gc_tiers(_LIGHTNING_BLOCKS, n_tokens=65536, total_mem_gib=80.0, safety_gib=40.0)
    assert not u0 and not s0 and len(f0) == 52

    # Token scope override restores cleanly.
    assert current_nemotron_gc_plan_tokens(4096) == 4096
    with nemotron_gc_token_scope(12345):
        assert current_nemotron_gc_plan_tokens(4096) == 12345
    assert current_nemotron_gc_plan_tokens(4096) == 4096


def test_offline_grpo_packed_eligibility_gate(monkeypatch):
    if OfflineGRPOTrainer is None:
        pytest.skip("OfflineGRPOTrainer dependencies not installed in this image")

    def _make_stub(attn_impl: str, *, batch_size: int = 8, chunked: bool = True, cp: bool = False, pp: bool = False):
        cfg = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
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

    assert _make_stub("flash_attention_3") is True
    assert _make_stub("flash_attention_4") is True
    assert _make_stub("flash_attention_2") is True
    assert _make_stub("sdpa") is False
    assert _make_stub("eager") is False
    assert _make_stub("flash_attention_3", batch_size=1) is False
    assert _make_stub("flash_attention_3", chunked=False) is False
    assert _make_stub("flash_attention_3", cp=True) is False
    assert _make_stub("flash_attention_3", pp=True) is False

    monkeypatch.setenv(OFFLINE_GRPO_PACKED_ENV, "0")
    assert _make_stub("flash_attention_3") is False


def test_packed_offline_grpo_matches_per_row_logprobs_and_grads_on_tiny_nemotron():
    """Verify `_packed_logps` produces identical logprobs and gradients to per-row `_dense_last_hidden_state`
    on variable-length left-padded prompts + right-padded completions through a tiny Nemotron-H model."""
    if LogprobScoringMixin is None:
        pytest.skip("LogprobScoringMixin dependencies not installed in this image")

    apply_nemotron_h_patches()
    torch.manual_seed(7)
    cfg = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "layers_block_type": ["mamba", "moe", "mamba"]})
    cfg._attn_implementation = "eager"

    model_dense = NemotronHForCausalLM(cfg).train()
    model_packed = NemotronHForCausalLM(cfg).train()
    model_packed.load_state_dict(model_dense.state_dict())

    # 3 variable-length rows: left-padded prompts (width 8) + right-padded completions (width 10).
    prompts = [[0, 0, 5, 6, 7, 8, 9, 10], [0, 0, 0, 0, 11, 12, 13, 14], [15, 16, 17, 18, 19, 20, 21, 22]]
    p_mask = [[0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]]
    comps = [
        [23, 24, 25, 26, 27, 0, 0, 0, 0, 0],
        [28, 29, 30, 31, 32, 33, 34, 35, 36, 0],
        [37, 38, 39, 0, 0, 0, 0, 0, 0, 0],
    ]
    c_mask = [
        [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    ]
    input_ids = torch.cat([torch.tensor(prompts), torch.tensor(comps)], dim=1)
    attention_mask = torch.cat([torch.tensor(p_mask), torch.tensor(c_mask)], dim=1)
    comp_mask_t = torch.tensor(c_mask, dtype=torch.float32)
    logits_to_keep = 10

    class _Scorer(LogprobScoringMixin):
        def __init__(self, model, pack: bool):
            self.model = model
            self.temperature = 1.0
            self._use_chunked_grpo_logprobs = True
            self._packs_microbatches = pack
            self.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
            self.args = SimpleNamespace(per_device_train_batch_size=3, per_device_eval_batch_size=1)

    scorer_dense = _Scorer(model_dense, pack=False)
    scorer_packed = _Scorer(model_packed, pack=True)

    head_dense = scorer_dense._head_projector(model_dense)
    spans, n_comps = scorer_dense._row_spans_for(attention_mask, logits_to_keep)
    widths = [max(c, 1) for c in n_comps]
    hidden_dense, _ = scorer_dense._dense_last_hidden_state(
        model_dense, input_ids, attention_mask, logits_to_keep, spans=(spans, n_comps)
    )
    row_targets = torch.cat([row[:w] for row, w in zip(input_ids[:, -logits_to_keep:], widths, strict=True)])
    logps_d_flat, _ = head_dense.logprobs(head_dense.head_inputs(hidden_dense), row_targets, 1.0, False)
    logps_dense = torch.stack(
        [torch.nn.functional.pad(p, (0, logits_to_keep - p.size(0))) for p in logps_d_flat.split(widths)]
    )

    head_packed = scorer_packed._head_projector(model_packed)
    logps_packed, _ = scorer_packed._packed_logps(
        model_packed, input_ids, attention_mask, logits_to_keep, False, head_packed
    )

    torch.testing.assert_close(logps_packed * comp_mask_t, logps_dense * comp_mask_t, rtol=1e-4, atol=1e-4)

    (logps_dense * comp_mask_t).sum().backward()
    (logps_packed * comp_mask_t).sum().backward()
    for (name, p_d), (_, p_p) in zip(model_dense.named_parameters(), model_packed.named_parameters(), strict=True):
        if p_d.grad is None:
            assert p_p.grad is None, name
        else:
            torch.testing.assert_close(p_p.grad, p_d.grad, rtol=1e-4, atol=1e-4, msg=name)


def _find_ptxas_binaries() -> list[tuple[str, int, str]]:
    if triton is None:
        return []
    tdir = os.path.dirname(triton.__file__)
    hopper = os.path.join(tdir, "backends/nvidia/bin/ptxas")
    bw = os.path.join(tdir, "backends/nvidia/bin/ptxas-blackwell")
    out: list[tuple[str, int, str]] = []
    if os.path.exists(hopper):
        out.append(("sm_90a", 90, hopper))
    elif shutil.which("ptxas"):
        out.append(("sm_90a", 90, shutil.which("ptxas")))
    if os.path.exists(bw):
        out.append(("sm_100a", 100, bw))
        out.append(("sm_103a", 103, bw))
    return out


def test_nemotron_wave1_triton_kernels_ptx_zero_spills():
    """Compile all Wave 1 Triton kernels to sm_90a / sm_100a / sm_103a cubins and assert 0 register spills."""
    targets = _find_ptxas_binaries()
    if not targets or GPUTarget is None:
        pytest.skip("Triton NVIDIA ptxas compiler not present in this CPU image")

    kernel_specs = [
        (
            "relu2_fwd",
            fops._relu2_fwd_kernel,
            {"x_ptr": "*bf16", "y_ptr": "*bf16", "n_elements": "i32"},
            {"BLOCK_SIZE": 1024},
            4,
            2,
        ),
        (
            "relu2_bwd",
            fops._relu2_bwd_kernel,
            {"x_ptr": "*bf16", "dy_ptr": "*bf16", "dx_ptr": "*bf16", "n_elements": "i32"},
            {"BLOCK_SIZE": 1024},
            4,
            2,
        ),
        (
            "router_fwd",
            fops._nemotron_router_fwd_kernel,
            {
                "logits_ptr": "*fp32",
                "bias_ptr": "*fp32",
                "indices_ptr": "*i64",
                "weights_ptr": "*fp32",
                "n_tokens": "i32",
                "n_experts": "i32",
                "routed_scaling": "fp32",
            },
            {"TOP_K": 6, "BLOCK_E": 128, "HAS_BIAS": True, "NORM_TOPK_PROB": True},
            4,
            2,
        ),
        (
            "router_bwd",
            fops._nemotron_router_bwd_kernel,
            {
                "logits_ptr": "*fp32",
                "indices_ptr": "*i64",
                "weights_ptr": "*fp32",
                "dweights_ptr": "*fp32",
                "dlogits_ptr": "*fp32",
                "n_tokens": "i32",
                "n_experts": "i32",
                "routed_scaling": "fp32",
            },
            {"TOP_K": 6, "BLOCK_E": 128, "NORM_TOPK_PROB": True},
            4,
            2,
        ),
        (
            "ssd_chunk_scan_fwd",
            ssd._ssd_chunk_scan_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "cb_ptr": "*fp32",
                "c_ptr": "*bf16",
                "prev_states_ptr": "*fp32",
                "dt_ptr": "*fp32",
                "da_cs_ptr": "*fp32",
                "d_ptr": "*fp32",
                "seq_idx_ptr": "*i32",
                "out_ptr": "*fp32",
                "stride_x_b": "i32",
                "stride_x_l": "i32",
                "stride_x_h": "i32",
                "stride_x_p": "i32",
                "stride_cb_b": "i32",
                "stride_cb_c": "i32",
                "stride_cb_g": "i32",
                "stride_cb_m": "i32",
                "stride_cb_k": "i32",
                "stride_c_b": "i32",
                "stride_c_l": "i32",
                "stride_c_g": "i32",
                "stride_c_n": "i32",
                "stride_st_b": "i32",
                "stride_st_c": "i32",
                "stride_st_h": "i32",
                "stride_st_p": "i32",
                "stride_st_n": "i32",
                "stride_seq_b": "i32",
                "stride_seq_l": "i32",
                "stride_o_b": "i32",
                "stride_o_l": "i32",
                "stride_o_h": "i32",
                "stride_o_p": "i32",
                "seq_len": "i32",
                "n_chunks": "i32",
                "head_dim": "i32",
                "state_size": "i32",
            },
            {
                "HEADS_PER_GROUP": 8,
                "CHUNK_SIZE": 128,
                "HAS_SEQ_IDX": True,
                "BLOCK_M": 64,
                "BLOCK_P": 64,
                "BLOCK_K": 32,
                "BLOCK_N": 32,
                "INPUT_PRECISION": "tf32",
                "USE_BF16_DOT": False,
            },
            4,
            2,
        ),
        (
            "ssd_bwd_dx_partials",
            ssd._ssd_bwd_dx_partials_kernel,
            {
                "x_ptr": "*bf16",
                "dout_ptr": "*fp32",
                "out_ptr": "*fp32",
                "cb_ptr": "*fp32",
                "b_ptr": "*bf16",
                "dchunk_states_ptr": "*fp32",
                "dt_ptr": "*fp32",
                "da_cs_ptr": "*fp32",
                "d_ptr": "*fp32",
                "seq_idx_ptr": "*i32",
                "dx_ptr": "*fp32",
                "ddt_direct_ptr": "*fp32",
                "dda_pos_ptr": "*fp32",
                "dd_partial_ptr": "*fp32",
                "dda_state_end_ptr": "*fp32",
                "stride_x_b": "i32",
                "stride_x_l": "i32",
                "stride_x_h": "i32",
                "stride_x_p": "i32",
                "stride_do_b": "i32",
                "stride_do_l": "i32",
                "stride_do_h": "i32",
                "stride_do_p": "i32",
                "stride_o_b": "i32",
                "stride_o_l": "i32",
                "stride_o_h": "i32",
                "stride_o_p": "i32",
                "stride_cb_b": "i32",
                "stride_cb_c": "i32",
                "stride_cb_g": "i32",
                "stride_cb_m": "i32",
                "stride_cb_k": "i32",
                "stride_b_b": "i32",
                "stride_b_l": "i32",
                "stride_b_g": "i32",
                "stride_b_n": "i32",
                "stride_st_b": "i32",
                "stride_st_c": "i32",
                "stride_st_h": "i32",
                "stride_st_p": "i32",
                "stride_st_n": "i32",
                "stride_seq_b": "i32",
                "stride_seq_l": "i32",
                "stride_dx_b": "i32",
                "stride_dx_l": "i32",
                "stride_dx_h": "i32",
                "stride_dx_p": "i32",
                "seq_len": "i32",
                "n_chunks": "i32",
                "n_heads": "i32",
                "head_dim": "i32",
                "state_size": "i32",
                "n_p_tiles": "i32",
            },
            {
                "HEADS_PER_GROUP": 8,
                "CHUNK_SIZE": 128,
                "HAS_SEQ_IDX": True,
                "BLOCK_K": 32,
                "BLOCK_M": 32,
                "BLOCK_P": 64,
                "BLOCK_N": 32,
                "INPUT_PRECISION": "tf32",
                "USE_BF16_DOT": False,
            },
            4,
            2,
        ),
    ]

    for arch, cap, ptxas_bin in targets:
        target = GPUTarget("cuda", cap, 32)
        for name, fn, sig, consts, nw, ns in kernel_specs:
            compiled = triton_compile(
                ASTSource(fn=fn, signature=sig, constexprs=consts),
                target=target,
                options={"num_warps": nw, "num_stages": ns},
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
