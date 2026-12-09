"""CPU + Triton-interpret + sm_90a/sm_100a/sm_103a PTX verification for opt-nemotron Wave 1."""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE, NemotronHRMSNormGated

from halo.distributed.expert_parallel.families import nemotron_h as ep_nemotron_mod
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.fsdp import FSDP2_LAYERS_PER_UNIT_ENV, layers_per_shard_group
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import OFFLINE_GRPO_PACKED_ENV, offline_grpo_packed_enabled
from halo.kernels import nemotron_fused_ops as fops
from halo.kernels import nemotron_ssd as ssd
from halo.kernels.grad_norm import fused_grad_norm_enabled
from halo.kernels.nemotron_fused_ops import (
    EP_SHARED_OVERLAP_BWD_ENV,
    NEMOTRON_FUSED_OPS_ENV,
    ep_shared_overlap_bwd_enabled,
    fused_nemotron_rms_norm_gated,
    fused_relu2,
    nemotron_fused_ops_enabled,
    supports_fused_nemotron_rms_norm_gated,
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
from halo.optimizers.adamw_bf16 import _MULTI_TENSOR_LAUNCH_CAPABILITIES
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config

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
    assert FSDP2_LAYERS_PER_UNIT_ENV in rank_uniform_settings()


def test_wave2_strict_ieee_ssd_precision_sm90_adamw_and_52l_fsdp2(monkeypatch):
    """Wave 2: strict IEEE on all 10 FP32-operand SSD dots, SM90 multi-tensor AdamWBF16, and 52L ZeRO-2 grouping."""
    monkeypatch.delenv(NEMOTRON_SSD_PRECISION_ENV, raising=False)
    monkeypatch.delenv(FSDP2_LAYERS_PER_UNIT_ENV, raising=False)

    # Under auto: pure-BF16 dots use lossless TF32, ALL FP32-intermediate dots use strict IEEE-754!
    assert ssd._resolve_dot_mode(torch.bfloat16) == ("tf32", "ieee", False)
    assert ssd._resolve_dot_mode(torch.float32) == ("ieee", "ieee", False)
    assert ssd._resolve_dot_mode(torch.bfloat16, "ieee") == ("ieee", "ieee", False)
    assert ssd._resolve_dot_mode(torch.bfloat16, "tf32") == ("tf32", "tf32", False)

    # H200 (SM90) enabled in multi-tensor AdamWBF16
    assert (9, 0) in _MULTI_TENSOR_LAUNCH_CAPABILITIES

    # Deep 52L ZeRO-2 models group 4 layers/unit; smaller models stay 2; ZeRO-3 stays 1.
    assert layers_per_shard_group(False, num_layers=52) == 4
    assert layers_per_shard_group(False, num_layers=24) == 2
    assert layers_per_shard_group(True, num_layers=52) == 1

    # Guard for fused per-group RMSNormGated
    assert supports_fused_nemotron_rms_norm_gated(torch.randn(8, 4096), group_size=512)
    assert not supports_fused_nemotron_rms_norm_gated(torch.randn(8, 4096), group_size=500)


@pytest.mark.parametrize("with_gate", [True, False])
def test_triton_interpret_nemotron_rms_norm_gated_parity(with_gate):
    if triton is None or os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Run with TRITON_INTERPRET=1 in a Triton-enabled image")

    gen = torch.Generator().manual_seed(303 + int(with_gate))
    x_base = torch.randn(2, 7, 256, generator=gen, dtype=torch.float32)
    g_base = torch.randn(2, 7, 256, generator=gen, dtype=torch.float32) if with_gate else None
    w_base = torch.randn(256, generator=gen, dtype=torch.float32)
    dy = torch.randn(2, 7, 256, generator=gen, dtype=torch.float32)

    mod = NemotronHRMSNormGated(256, eps=1e-5, group_size=64)
    with torch.no_grad():
        mod.weight.copy_(w_base)

    x_ref = x_base.clone().requires_grad_(True)
    g_ref = g_base.clone().requires_grad_(True) if with_gate else None
    y_ref = mod(x_ref, g_ref)
    y_ref.backward(dy)
    dw_ref = mod.weight.grad.detach().clone()

    x_tr = x_base.clone().requires_grad_(True)
    g_tr = g_base.clone().requires_grad_(True) if with_gate else None
    w_tr = w_base.clone().requires_grad_(True)
    y_tr = fused_nemotron_rms_norm_gated(x_tr, g_tr, w_tr, group_size=64, eps=1e-5)
    y_tr.backward(dy)

    assert torch.allclose(y_tr, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_tr.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_tr.grad, dw_ref, atol=1e-5, rtol=1e-5)
    if with_gate:
        assert torch.allclose(g_tr.grad, g_ref.grad, atol=1e-5, rtol=1e-5)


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
                "INPUT_PRECISION": "ieee",
                "USE_BF16_DOT": False,
            },
            8,
            1,
        ),
        (
            "ssd_chunk_state_fwd",
            ssd._ssd_chunk_state_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "b_ptr": "*bf16",
                "dt_ptr": "*fp32",
                "da_cs_ptr": "*fp32",
                "seq_idx_ptr": "*i32",
                "states_ptr": "*fp32",
                "stride_x_b": "i32",
                "stride_x_l": "i32",
                "stride_x_h": "i32",
                "stride_x_p": "i32",
                "stride_b_b": "i32",
                "stride_b_l": "i32",
                "stride_b_g": "i32",
                "stride_b_n": "i32",
                "stride_seq_b": "i32",
                "stride_seq_l": "i32",
                "stride_st_b": "i32",
                "stride_st_c": "i32",
                "stride_st_h": "i32",
                "stride_st_p": "i32",
                "stride_st_n": "i32",
                "seq_len": "i32",
                "n_chunks": "i32",
                "head_dim": "i32",
                "state_size": "i32",
            },
            {
                "HEADS_PER_GROUP": 8,
                "CHUNK_SIZE": 128,
                "HAS_SEQ_IDX": True,
                "BLOCK_P": 64,
                "BLOCK_N": 64,
                "BLOCK_K": 32,
                "INPUT_PRECISION": "ieee",
                "USE_BF16_DOT": False,
            },
            8,
            1,
        ),
        (
            "ssd_bwd_dprev_states",
            ssd._ssd_bwd_dprev_states_kernel,
            {
                "dout_ptr": "*fp32",
                "c_ptr": "*bf16",
                "da_cs_ptr": "*fp32",
                "seq_idx_ptr": "*i32",
                "dprev_local_ptr": "*fp32",
                "stride_do_b": "i32",
                "stride_do_l": "i32",
                "stride_do_h": "i32",
                "stride_do_p": "i32",
                "stride_c_b": "i32",
                "stride_c_l": "i32",
                "stride_c_g": "i32",
                "stride_c_n": "i32",
                "stride_seq_b": "i32",
                "stride_seq_l": "i32",
                "stride_st_b": "i32",
                "stride_st_c": "i32",
                "stride_st_h": "i32",
                "stride_st_p": "i32",
                "stride_st_n": "i32",
                "seq_len": "i32",
                "n_chunks": "i32",
                "head_dim": "i32",
                "state_size": "i32",
            },
            {
                "HEADS_PER_GROUP": 8,
                "CHUNK_SIZE": 128,
                "HAS_SEQ_IDX": True,
                "BLOCK_P": 64,
                "BLOCK_N": 64,
                "BLOCK_M": 32,
                "INPUT_PRECISION": "ieee",
                "USE_BF16_DOT": False,
            },
            8,
            1,
        ),
        (
            "ssd_bwd_dcb",
            ssd._ssd_bwd_dcb_kernel,
            {
                "dout_ptr": "*fp32",
                "x_ptr": "*bf16",
                "dt_ptr": "*fp32",
                "da_cs_ptr": "*fp32",
                "seq_idx_ptr": "*i32",
                "dcb_ptr": "*fp32",
                "stride_do_b": "i32",
                "stride_do_l": "i32",
                "stride_do_h": "i32",
                "stride_do_p": "i32",
                "stride_x_b": "i32",
                "stride_x_l": "i32",
                "stride_x_h": "i32",
                "stride_x_p": "i32",
                "stride_seq_b": "i32",
                "stride_seq_l": "i32",
                "stride_dcb_b": "i32",
                "stride_dcb_c": "i32",
                "stride_dcb_g": "i32",
                "stride_dcb_m": "i32",
                "stride_dcb_k": "i32",
                "seq_len": "i32",
                "n_chunks": "i32",
                "n_heads": "i32",
                "head_dim": "i32",
            },
            {
                "HEADS_PER_GROUP": 8,
                "CHUNK_SIZE": 128,
                "HAS_SEQ_IDX": True,
                "BLOCK_M": 64,
                "BLOCK_K": 64,
                "BLOCK_P": 32,
                "INPUT_PRECISION": "ieee",
                "USE_BF16_DOT": False,
            },
            8,
            1,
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
                "dx_ptr": "*bf16",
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
                "BLOCK_K": 64,
                "BLOCK_M": 32,
                "BLOCK_P": 64,
                "BLOCK_N": 32,
                "INPUT_PRECISION": "ieee",
                "USE_BF16_DOT": False,
            },
            8,
            1,
        ),
        (
            "ssd_bwd_dc_bf16",
            ssd._ssd_bwd_dc_kernel,
            {
                "dcb_ptr": "*fp32",
                "b_ptr": "*bf16",
                "dout_ptr": "*fp32",
                "prev_states_ptr": "*fp32",
                "da_cs_ptr": "*fp32",
                "seq_idx_ptr": "*i32",
                "dc_ptr": "*bf16",
                "stride_dcb_b": "i32",
                "stride_dcb_c": "i32",
                "stride_dcb_g": "i32",
                "stride_dcb_m": "i32",
                "stride_dcb_k": "i32",
                "stride_b_b": "i32",
                "stride_b_l": "i32",
                "stride_b_g": "i32",
                "stride_b_n": "i32",
                "stride_do_b": "i32",
                "stride_do_l": "i32",
                "stride_do_h": "i32",
                "stride_do_p": "i32",
                "stride_st_b": "i32",
                "stride_st_c": "i32",
                "stride_st_h": "i32",
                "stride_st_p": "i32",
                "stride_st_n": "i32",
                "stride_seq_b": "i32",
                "stride_seq_l": "i32",
                "stride_dc_b": "i32",
                "stride_dc_l": "i32",
                "stride_dc_g": "i32",
                "stride_dc_n": "i32",
                "seq_len": "i32",
                "n_chunks": "i32",
                "n_heads": "i32",
                "head_dim": "i32",
                "state_size": "i32",
            },
            {
                "HEADS_PER_GROUP": 8,
                "CHUNK_SIZE": 128,
                "HAS_SEQ_IDX": True,
                "BLOCK_Q": 64,
                "BLOCK_N": 64,
                "BLOCK_K": 32,
                "BLOCK_P": 32,
                "INPUT_PRECISION": "ieee",
                "USE_BF16_DOT": False,
            },
            8,
            1,
        ),
        (
            "ssd_bwd_db_bf16",
            ssd._ssd_bwd_db_kernel,
            {
                "dcb_ptr": "*fp32",
                "c_ptr": "*bf16",
                "x_ptr": "*bf16",
                "dchunk_states_ptr": "*fp32",
                "dt_ptr": "*fp32",
                "da_cs_ptr": "*fp32",
                "seq_idx_ptr": "*i32",
                "db_ptr": "*bf16",
                "stride_dcb_b": "i32",
                "stride_dcb_c": "i32",
                "stride_dcb_g": "i32",
                "stride_dcb_m": "i32",
                "stride_dcb_k": "i32",
                "stride_c_b": "i32",
                "stride_c_l": "i32",
                "stride_c_g": "i32",
                "stride_c_n": "i32",
                "stride_x_b": "i32",
                "stride_x_l": "i32",
                "stride_x_h": "i32",
                "stride_x_p": "i32",
                "stride_st_b": "i32",
                "stride_st_c": "i32",
                "stride_st_h": "i32",
                "stride_st_p": "i32",
                "stride_st_n": "i32",
                "stride_seq_b": "i32",
                "stride_seq_l": "i32",
                "stride_db_b": "i32",
                "stride_db_l": "i32",
                "stride_db_g": "i32",
                "stride_db_n": "i32",
                "seq_len": "i32",
                "n_chunks": "i32",
                "n_heads": "i32",
                "head_dim": "i32",
                "state_size": "i32",
            },
            {
                "HEADS_PER_GROUP": 8,
                "CHUNK_SIZE": 128,
                "HAS_SEQ_IDX": True,
                "BLOCK_Q": 64,
                "BLOCK_N": 64,
                "BLOCK_K": 32,
                "BLOCK_P": 32,
                "INPUT_PRECISION": "ieee",
                "USE_BF16_DOT": False,
            },
            8,
            1,
        ),
        (
            "nemotron_rms_norm_gated_fwd",
            fops._nemotron_rms_norm_gated_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "w_ptr": "*bf16",
                "y_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "stride_x_t": "i32",
                "stride_g_t": "i32",
                "stride_y_t": "i32",
                "n_tokens": "i32",
                "n_groups": "i32",
                "group_size": "i32",
                "eps": "fp32",
            },
            {"HAS_GATE": True, "BLOCK_G": 512},
            4,
            2,
        ),
        (
            "nemotron_rms_norm_gated_bwd_dx",
            fops._nemotron_rms_norm_gated_bwd_dx_kernel,
            {
                "x_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dy_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "dgate_ptr": "*bf16",
                "dw_partial_ptr": "*fp32",
                "stride_x_t": "i32",
                "stride_g_t": "i32",
                "stride_dy_t": "i32",
                "stride_dx_t": "i32",
                "stride_dg_t": "i32",
                "n_tokens": "i32",
                "n_groups": "i32",
                "group_size": "i32",
                "total_dim": "i32",
            },
            {"HAS_GATE": True, "CHUNK_T": 64, "BLOCK_G": 512},
            4,
            2,
        ),
        (
            "nemotron_rms_norm_gated_bwd_dw",
            fops._nemotron_rms_norm_gated_bwd_dw_kernel,
            {
                "dw_partial_ptr": "*fp32",
                "dw_ptr": "*fp32",
                "n_chunks": "i32",
                "total_dim": "i32",
            },
            {"BLOCK_D": 256},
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


def test_nemotron_gc_planner_matches_transformers_linear_attention_spelling():
    """transformers 5.24 normalizes 'mamba'/'attention' to 'linear_attention'/'full_attention' on NemotronHConfig."""
    mamba_types = ("mamba", "moe", "mamba", "moe", "attention") * 10
    norm_types = ("linear_attention", "moe", "linear_attention", "moe", "full_attention") * 10
    assert plan_nemotron_gc_tiers(mamba_types, 12000, 141.0) == plan_nemotron_gc_tiers(norm_types, 12000, 141.0)
    # Under a tight budget where MoE+Mamba fit partially, linear_attention must outrank full_attention.
    unckpt, sac, full = plan_nemotron_gc_tiers(
        ("full_attention", "linear_attention", "moe"), 1000, 50.0, safety_gib=0.0, static_gib=48.85
    )
    assert 2 in unckpt  # moe highest priority
    assert 1 in unckpt  # linear_attention before full_attention
    assert 0 not in unckpt


def test_ep_nemotron_h_moe_layer_route_unwraps_native_balancing_target(monkeypatch):
    """Regression for 8x H200 lock crash on 63fb745a: ``_native_balancing_target()`` returns ``(owner, attr)``,
    so ``EPNemotronHMoELayer.route_tokens_to_experts`` MUST unwrap ``getattr(*target)`` before passing
    ``selection_bias`` to ``fused_nemotron_router`` (and preserve exact fwd+bwd parity with ``NemotronHMoE``)."""
    torch.manual_seed(0)
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        layers_block_type=["mamba", "moe"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_num_heads=4,
        mamba_head_dim=8,
        ssm_state_size=8,
        n_groups=1,
        chunk_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        moe_latent_size=16,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    ref_block = NemotronHMoE(cfg, layer_idx=1).float()
    for p in ref_block.parameters():
        torch.nn.init.normal_(p, std=0.2)
    ref_block.gate.e_score_correction_bias.copy_(torch.linspace(-0.2, 0.2, cfg.n_routed_experts))

    ep_layer = EPNemotronHMoELayer(copy.deepcopy(ref_block), single_process_ep_config(cfg.n_routed_experts)).cpu()
    target = ep_layer._native_balancing_target()
    assert isinstance(target, tuple) and target == (ep_layer.gate, "e_score_correction_bias")

    seen_calls: list[dict[str, object]] = []

    def eager_fused_router_spy(
        router_logits: torch.Tensor,
        selection_bias: torch.Tensor | None,
        *,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(selection_bias, torch.Tensor), f"Expected Tensor selection_bias, got {type(selection_bias)}"
        # Calling .contiguous() reproduces the exact call site in _FusedNemotronRouter.forward that crashed on tuple.
        bias_c = selection_bias.contiguous()
        seen_calls.append(
            {
                "bias_is_native": selection_bias is ep_layer.gate.e_score_correction_bias,
                "top_k": top_k,
                "norm_topk_prob": norm_topk_prob,
                "routed_scaling_factor": routed_scaling_factor,
            }
        )
        scores = router_logits.sigmoid()
        topk_idx = torch.topk(scores + bias_c, k=top_k, dim=-1, sorted=False)[1]
        topk_w = scores.gather(1, topk_idx)
        if norm_topk_prob:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_idx, topk_w * routed_scaling_factor

    monkeypatch.setattr(ep_nemotron_mod, "fused_nemotron_router", eager_fused_router_spy)

    # Subclass Tensor locally so router_logits.is_cuda is True without requiring a physical GPU on CPU CI.
    class _CudaFlagTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    x = torch.randn(2, 16, cfg.hidden_size, requires_grad=True)
    logits = ep_layer._router_logits(x.view(-1, cfg.hidden_size))
    cuda_flag_logits = logits.as_subclass(_CudaFlagTensor)
    idx_fused, w_fused = ep_layer.route_tokens_to_experts(cuda_flag_logits)

    assert len(seen_calls) == 1
    assert seen_calls[0]["bias_is_native"] is True
    assert seen_calls[0]["top_k"] == cfg.num_experts_per_tok

    # Verify exact forward + backward parity against EPNemotronHMoELayer's eager super() router AND NemotronHMoE.
    idx_ref, w_ref = super(EPNemotronHMoELayer, ep_layer).route_tokens_to_experts(logits)
    assert torch.equal(idx_fused.sort(dim=-1).values, idx_ref.sort(dim=-1).values)
    assert torch.allclose(w_fused.sort(dim=-1).values, w_ref.sort(dim=-1).values, atol=1e-6, rtol=1e-6)

    # Backward gradient through router weights via fused route matches reference.
    (w_fused.sum()).backward()
    grad_gate_fused = ep_layer.gate.weight.grad.clone()
    ep_layer.zero_grad()
    x_ref = x.detach().clone().requires_grad_(True)
    _, w_ref_bwd = super(EPNemotronHMoELayer, ep_layer).route_tokens_to_experts(
        ep_layer._router_logits(x_ref.view(-1, cfg.hidden_size))
    )
    (w_ref_bwd.sum()).backward()
    assert torch.allclose(grad_gate_fused, ep_layer.gate.weight.grad, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
