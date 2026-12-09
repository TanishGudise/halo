#!/usr/bin/env python
"""Lossless BF16 B300 stack tests: FSDP2 native forward/backward prefetch, cached grad-norm index tables, coalesced
EP2 grad-norm AllReduce, async expert grad-norm guard, AdamWBF16 GPU-step graph kernel PTX/parity, and full-step
CUDA graph lifecycle."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import fused_glu, grad_norm, moe_permute, moe_route_sort
from halo.kernels.moe_tail_mask import (
    _TAIL_MASK_BLOCK_H,
    _zero_tail_rows_kernel,
    mask_past_end,
    mask_past_end_backward,
)
from halo.models.families import gemma4_dense_graphs as dg
from halo.models.families import gemma4_full_step_graph as fsg
from halo.optimizers.adamw_bf16 import (
    _ADAM_MAX_REGISTERS,
    _ADAM_NUM_WARPS,
    _BLOCKS_PER_PROGRAM,
    _MAX_TENSORS_PER_LAUNCH,
    _adam_bf16_sr_graph_kernel,
    _specialization,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE
from tests.common.repo import probe_findings

_GRAPH_STEP_MARKER = "ADAMW_GRAPH_STEP_FINDINGS:"
_GRAPH_STEP_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update, _launch_tables, _launch_fused

findings = []
torch.manual_seed(42)
p1 = torch.nn.Parameter(torch.randn(1056, dtype=torch.bfloat16))
p2 = torch.nn.Parameter(torch.randn(64, dtype=torch.bfloat16))
q1 = torch.nn.Parameter(p1.detach().clone())
q2 = torch.nn.Parameter(p2.detach().clone())

opt_ref = AdamWBF16(
    [
        {{"params": [p1], "param_names": ["layer.0.w"], "weight_decay": 0.1}},
        {{"params": [p2], "param_names": ["layer.0.norm"], "weight_decay": 0.0}},
    ],
    lr=3e-4,
    betas=(0.9, 0.95),
    eps=1e-8,
)
opt_g = AdamWBF16(
    [
        {{"params": [q1], "param_names": ["layer.0.w"], "weight_decay": 0.1}},
        {{"params": [q2], "param_names": ["layer.0.norm"], "weight_decay": 0.0}},
    ],
    lr=3e-4,
    betas=(0.9, 0.95),
    eps=1e-8,
)

step_t = torch.tensor(0, dtype=torch.int64)
for s in range(1, 5):
    lr = 3e-4 * (1.0 - 0.1 * s)
    for grp in opt_ref.param_groups:
        grp["lr"] = lr
    g1 = torch.randn_like(p1) * 0.2
    g2 = torch.randn_like(p2) * 0.2
    p1.grad, p2.grad = g1.clone(), g2.clone()
    q1.grad, q2.grad = g1.clone(), g2.clone()
    scale = torch.tensor(0.75, dtype=torch.float32) if s in (2, 4) else None
    skip = torch.tensor(s == 3)
    if scale is not None:
        opt_ref.defer_grad_scale(scale)
        opt_g.defer_grad_scale(scale)
    opt_ref.skip_next_step_if(skip)
    opt_g.skip_next_step_if(skip)

    ref_skip = opt_ref._take_step_skip(opt_ref.param_groups)
    for grp in opt_ref.param_groups:
        for p, _ in zip(grp["params"], grp["param_names"], strict=True):
            st = opt_ref.state[p]
            if not st:
                st["step"] = 0
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
            st["step"] += 1
    upds = [
        _fused_update(p1, "layer.0.w", opt_ref.state[p1], opt_ref.param_groups[0]),
        _fused_update(p2, "layer.0.norm", opt_ref.state[p2], opt_ref.param_groups[1]),
    ]
    idx, hp, nprog = _launch_tables(upds)
    _launch_fused(upds, idx, hp, nprog, scale, ref_skip, 2)
    opt_ref.settle_step(bool(skip.item()))

    opt_g.graph_step(step_t, [torch.tensor(lr, dtype=torch.float32)] * 2, zero_grads=True, use_triton_override=True)
    opt_g.sync_graph_step_host_state(applied_steps=1, record_skip_snapshot=True)
    opt_g.settle_step(bool(skip.item()))

    if not torch.equal(p1.data, q1.data):
        findings.append(f"step {{s}}: p1 mismatch")
    if not torch.equal(p2.data, q2.data):
        findings.append(f"step {{s}}: p2 mismatch")
    if not torch.equal(opt_ref.state[p1]["exp_avg"], opt_g.state[q1]["exp_avg"]):
        findings.append(f"step {{s}}: ea1 mismatch")
    if not torch.equal(opt_ref.state[p1]["exp_avg_sq"], opt_g.state[q1]["exp_avg_sq"]):
        findings.append(f"step {{s}}: easq1 mismatch")
    if not torch.equal(q1.grad, torch.zeros_like(q1)) or not torch.equal(q2.grad, torch.zeros_like(q2)):
        findings.append(f"step {{s}}: grads not zeroed in-kernel")
    if opt_g.state[q1]["step"] != step_t.item():
        findings.append(f"step {{s}}: host step {{opt_g.state[q1]['step']}} != gpu step {{step_t.item()}}")
if step_t.item() != 3:
    findings.append(f"expected final step=3, got {{step_t.item()}}")
print({_GRAPH_STEP_MARKER!r} + "|".join(findings))
"""


class _FakeFSDPModule(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self._state = object()
        self.fwd_prefetch: list[nn.Module] = []
        self.bwd_prefetch: list[nn.Module] = []

    def _get_fsdp_state(self):
        return self._state

    def set_modules_to_forward_prefetch(self, modules: list[nn.Module]) -> None:
        self.fwd_prefetch = list(modules)

    def set_modules_to_backward_prefetch(self, modules: list[nn.Module]) -> None:
        self.bwd_prefetch = list(modules)


def test_fsdp2_native_forward_and_backward_prefetch_wiring(monkeypatch):
    pytest.importorskip("peft")
    from halo.distributed import fsdp as fsdp_mod  # noqa: PLC0415

    monkeypatch.setattr(fsdp_mod, "FSDPModule", _FakeFSDPModule)
    monkeypatch.setenv(fsdp_mod.FSDP_FORWARD_PREFETCH_ENV, "1")
    monkeypatch.setenv(fsdp_mod.FSDP_BACKWARD_PREFETCH_ENV, "1")
    root = _FakeFSDPModule("root")
    embed = _FakeFSDPModule("embed")
    layers = [_FakeFSDPModule(f"l{i}") for i in range(4)]
    units = [[0, 1], [2, 3]]
    splits: list[list[nn.Module]] = [[] for _ in layers]

    fwd_n, bwd_n = fsdp_mod._install_fsdp_prefetch(root, embed, units, layers, splits)
    assert fwd_n == 3
    assert bwd_n == 2
    assert root.fwd_prefetch == [embed]
    assert embed.fwd_prefetch == [layers[0]]
    assert layers[0].fwd_prefetch == [layers[2]]
    assert layers[2].fwd_prefetch == []
    assert layers[2].bwd_prefetch == [layers[0]]
    assert layers[0].bwd_prefetch == [embed]
    assert embed.bwd_prefetch == []

    monkeypatch.setenv(fsdp_mod.FSDP_FORWARD_PREFETCH_ENV, "0")
    monkeypatch.setenv(fsdp_mod.FSDP_BACKWARD_PREFETCH_ENV, "1")
    root2, embed2 = _FakeFSDPModule("root"), _FakeFSDPModule("embed")
    layers2 = [_FakeFSDPModule(f"l{i}") for i in range(4)]
    fwd_n2, bwd_n2 = fsdp_mod._install_fsdp_prefetch(root2, embed2, units, layers2, splits, reshard_after_forward=True)
    assert fwd_n2 == 0 and bwd_n2 == 2
    assert root2.fwd_prefetch == [] and embed2.fwd_prefetch == []
    assert layers2[2].bwd_prefetch == [layers2[0]] and layers2[0].bwd_prefetch == [embed2]


def test_fsdp2_prefetch_and_pinning_adapt_to_lpu10_lpu2_and_4096x5_hbm(monkeypatch):
    pytest.importorskip("peft")
    from halo.distributed import fsdp as fsdp_mod  # noqa: PLC0415

    monkeypatch.setenv(fsdp_mod.FSDP_FORWARD_PREFETCH_ENV, "1")
    monkeypatch.setenv(fsdp_mod.FSDP_BACKWARD_PREFETCH_ENV, "1")
    monkeypatch.setenv(fsg.FULL_STEP_GRAPH_ENV, "1")
    monkeypatch.setenv(fsg.FULL_STEP_GRAPH_MAX_TOKENS_ENV, "4096")

    gemma_model = nn.Module()
    gemma_model.config = SimpleNamespace(model_type="gemma4")
    units_lpu10 = [list(range(0, 10)), list(range(10, 20)), list(range(20, 30))]
    units_lpu2 = [list(range(i, i + 2)) for i in range(0, 30, 2)]

    # LPU=10 on 2048x1 / 4096x1 (ZeRO-2, 110-170 GiB free): fwd prefetch ON, bwd no-op OFF, pin storage ON.
    assert fsdp_mod._resolve_fsdp_prefetch_depths(units_lpu10, reshard_after_forward=False, batch_tokens=4096) == (
        1,
        0,
    )
    assert fsdp_mod._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=4096) is True

    # LPU=2 on 4096x5 (20480 tok, 220.7 GiB): fwd prefetch ON (2-layer ~220 MB), bwd OFF, pin storage OFF (saves 4.8 GiB).
    assert fsdp_mod._resolve_fsdp_prefetch_depths(units_lpu2, reshard_after_forward=False, batch_tokens=20480) == (
        1,
        0,
    )
    assert (
        fsdp_mod._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=20480) is False
    )

    # Explicit LPU=10 on 4096x5 (20480 tok): wide-unit HBM guard disables fwd prefetch (prevents 1.1 GiB spike).
    assert fsdp_mod._resolve_fsdp_prefetch_depths(units_lpu10, reshard_after_forward=False, batch_tokens=20480) == (
        0,
        0,
    )

    # ZeRO-3 (reshard_after_forward=True): both forward and backward prefetch ON, storage pinning OFF.
    units_lpu1 = [[i] for i in range(30)]
    assert fsdp_mod._resolve_fsdp_prefetch_depths(units_lpu1, reshard_after_forward=True, batch_tokens=20480) == (1, 1)
    assert fsdp_mod._should_pin_unsharded_storage(gemma_model, reshard_after_forward=True, batch_tokens=1024) is False


def test_grad_norm_device_index_cache_reuses_same_layout(monkeypatch):
    grad_norm.clear_grad_norm_cache()
    builds = 0
    orig_build = grad_norm._index_table

    def counting_build(shards):
        nonlocal builds
        builds += 1
        return orig_build(shards)

    monkeypatch.setattr(grad_norm, "_index_table", counting_build)
    shards = [torch.randn(64, dtype=torch.bfloat16), torch.randn(128, dtype=torch.bfloat16)]
    first = grad_norm._cached_index_table(shards, torch.device("cpu"))
    second = grad_norm._cached_index_table(shards, torch.device("cpu"))
    assert first is not None and second is not None
    assert first[0] is second[0] and first[1] == second[1]
    assert builds == 1

    # Moving a shard to a fresh allocation triggers a fresh table build.
    moved = [shards[0].clone(), shards[1]]
    third = grad_norm._cached_index_table(moved, torch.device("cpu"))
    assert third is not None and builds == 2
    grad_norm.clear_grad_norm_cache()


def test_coalesced_same_group_all_reduce_and_async_stale_guard(monkeypatch):
    pytest.importorskip("peft")
    from halo.trainers.parallelism import grad_clipping  # noqa: PLC0415

    all_reduce_calls: list[tuple[object, float]] = []

    class _FakeDist:
        ReduceOp = torch.distributed.ReduceOp

        @staticmethod
        def get_process_group_ranks(group):
            return list(group)

        @staticmethod
        def get_world_size():
            return 2

        @staticmethod
        def all_reduce(tensor, op=None, group=None):
            all_reduce_calls.append((group, float(tensor.item())))
            tensor.mul_(2.0)

    monkeypatch.setattr(grad_clipping, "dist", _FakeDist)
    monkeypatch.setattr(grad_clipping, "current_device", lambda: torch.device("cpu"))

    class _FakeDTensor(torch.Tensor):
        pass

    monkeypatch.setattr(grad_clipping, "DTensor", _FakeDTensor)

    p_fsdp = nn.Parameter(torch.zeros(4))
    p_fsdp.grad = torch.full((4,), 2.0).as_subclass(_FakeDTensor)
    p_fsdp.grad._local_tensor = torch.full((4,), 2.0)  # type: ignore[attr-defined]
    p_fsdp_param = p_fsdp.detach().as_subclass(_FakeDTensor)
    p_fsdp_param.device_mesh = SimpleNamespace(ndim=1, get_group=lambda: [0, 1])  # type: ignore[attr-defined]

    p_exp = nn.Parameter(torch.zeros(4))
    p_exp.grad = torch.full((4,), 3.0)

    class _DummyTrainer(grad_clipping.GradientClippingMixin):
        def __init__(self, ep_group):
            self._device_mesh = None
            self._fsdp_wrapped = True
            self._pp_stage_group = None
            self._pp_chain_group = None
            self._ep_config = SimpleNamespace(
                expert_tp_size=1,
                expert_tp_group=None,
                dispatch_ep_group=ep_group,
                sweep_reduces_across_replicas=False,
            )
            self.state = SimpleNamespace(global_step=1)
            self._deferred_expert_divide = (self.state, 1, 2)

        def _get_sharded_expert_param_ids(self):
            return {id(p_exp)}

        def _tp_sharded_plain_param_ids(self):
            return set()

        def _fsdp_shard_group(self, mesh):
            return mesh.get_group()

    monkeypatch.setattr(
        grad_clipping,
        "live_named_parameters",
        lambda trainer: [("fsdp", p_fsdp_param), ("exp", p_exp)],
    )

    # Same rank list [0, 1] -> ONE coalesced AllReduce!
    trainer_same = _DummyTrainer(ep_group=[0, 1])
    norm = trainer_same._compute_global_grad_norm([p_fsdp, p_exp])
    assert len(all_reduce_calls) == 1
    # fsdp_sq = 4*4 = 16; exp_sq = 4*9 = 36, divided by 2^2 = 9 -> local sum = 25, *2 = 50 -> sqrt(50)
    assert float(norm.item()) == pytest.approx(50.0**0.5, rel=1e-6)

    # Multi-chunk streaming async expert norm matches exact sum when all chunks are fresh.
    p_exp2 = nn.Parameter(torch.zeros(4))
    p_exp2.grad = torch.full((4,), 4.0)
    trainer_same._get_sharded_expert_param_ids = lambda: {id(p_exp), id(p_exp2)}
    trainer_same._async_expert_norm_chunks = [
        (frozenset(grad_clipping._grad_shards_signature([p_exp2.grad])), torch.tensor(64.0), None),
        (frozenset(grad_clipping._grad_shards_signature([p_exp.grad])), torch.tensor(36.0), None),
    ]
    all_reduce_calls.clear()
    norm_streamed = trainer_same._compute_global_grad_norm([p_fsdp, p_exp, p_exp2])
    assert len(all_reduce_calls) == 1
    # fsdp_sq = 16; exp_sq = (36 + 64)/4 = 25 -> local 41 -> *2 = 82 -> sqrt(82)
    assert float(norm_streamed.item()) == pytest.approx(82.0**0.5, rel=1e-6)

    # Stale async precomputed expert norm (mutated grad version) must be ignored!
    trainer_same._get_sharded_expert_param_ids = lambda: {id(p_exp)}
    stale_sig = frozenset(grad_clipping._grad_shards_signature([p_exp.grad]))
    p_exp.grad.add_(1.0)  # bumps _version; now all 4.0 -> sq = 64 -> /4 = 16 -> local 32 -> *2 = 64 -> norm = 8.0
    trainer_same._async_expert_norm_chunks = [(stale_sig, torch.tensor(9999.0), None)]
    all_reduce_calls.clear()
    norm_fresh = trainer_same._compute_global_grad_norm([p_fsdp, p_exp])
    assert len(all_reduce_calls) == 1
    assert float(norm_fresh.item()) == pytest.approx(8.0, rel=1e-6)

    # Disjoint rank groups -> TWO separate AllReduces.
    all_reduce_calls.clear()
    trainer_diff = _DummyTrainer(ep_group=[0, 2])
    norm_diff = trainer_diff._compute_global_grad_norm([p_fsdp, p_exp])
    assert len(all_reduce_calls) == 2
    assert float(norm_diff.item()) == pytest.approx(8.0, rel=1e-6)


@pytest.mark.parametrize("arch", [100, 103], ids=["sm_100", "sm_103"])
@pytest.mark.parametrize("zero_grad", [False, True], ids=["keep_grad", "zero_grad"])
@pytest.mark.parametrize("has_skip", [False, True], ids=["no_skip", "skip"])
@pytest.mark.parametrize("has_scale", [False, True], ids=["no_scale", "scale"])
def test_adamw_bf16_graph_kernel_compiles_clean_ptx(arch, zero_grad, has_skip, has_scale):
    spec = _specialization([(True, True, True, True, True)])
    sig = {
        "p_base": "*bf16",
        "grad_base": "*bf16",
        "ea_base": "*bf16",
        "easq_base": "*bf16",
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "step_ptr": "*i64",
        "num_tensors": "i32",
        "grad_scale_ptr": "*fp32" if has_scale else "*bf16",
        "skip_ptr": "*i1",
        **dict.fromkeys(
            (
                "HAS_GRAD_SCALE",
                "HAS_SKIP",
                "ZERO_GRAD",
                *spec,
                "TABLE_SIZE",
                "BLOCKS_PER_PROGRAM",
                "BLOCK_SIZE",
            ),
            "constexpr",
        ),
    }
    constexprs = {
        "HAS_GRAD_SCALE": has_scale,
        "HAS_SKIP": has_skip,
        "ZERO_GRAD": zero_grad,
        "TABLE_SIZE": _MAX_TENSORS_PER_LAUNCH,
        "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": SR_BLOCK_SIZE,
        **spec,
    }
    asm = triton.compile(
        ASTSource(fn=_adam_bf16_sr_graph_kernel, signature=sig, constexprs=constexprs),
        target=GPUTarget("cuda", arch, 32),
        options={"num_warps": _ADAM_NUM_WARPS, "maxnreg": _ADAM_MAX_REGISTERS},
    ).asm
    ptx = asm["ptx"]
    assert f'ttg.target = "cuda:{arch}"' in asm["ttgir"]
    for forbidden in ("ld.local", "st.local", "rsqrt.approx", "fma.rn.bf16"):
        assert forbidden not in ptx, f"sm_{arch} PTX contains {forbidden}"


def test_adamw_bf16_graph_step_is_bit_exact_interpreted():
    assert probe_findings(_GRAPH_STEP_PROBE, _GRAPH_STEP_MARKER) == []


def test_full_step_graph_zero_grad_guard_and_auto_sync_free_ep2(monkeypatch):
    pytest.importorskip("peft")
    from halo.distributed.expert_parallel import sync_free_ep2  # noqa: PLC0415
    from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer  # noqa: PLC0415

    model = nn.Linear(8, 8)
    model.weight.grad = torch.ones_like(model.weight)
    gfs = fsg.get_full_step_graph(model)
    gfs._install_zero_grad_guard(model)

    # Post-replay zero_grad is suppressed once so persistent buffers stay intact.
    gfs.skip_next_zero_grad = True
    model.zero_grad(set_to_none=True)
    assert model.weight.grad is not None and not gfs.skip_next_zero_grad

    # Next zero_grad (non-replay) delegates normally.
    model.zero_grad(set_to_none=True)
    assert model.weight.grad is None

    # Release restores original zero_grad cleanly.
    gfs.release()
    assert fsg._ORIG_ZERO_GRAD_ATTR not in model.__dict__

    # Active-grad preallocation keeps unused multimodal params at grad=None (zero spurious weight decay).
    multimodal = nn.Module()
    multimodal.text = nn.Linear(4, 4, bias=False)
    multimodal.vision = nn.Linear(4, 4, bias=False)
    allocated = fsg.Gemma4FullStepGraph._preallocate_active_grads(multimodal, frozenset({id(multimodal.text.weight)}))
    assert allocated == [multimodal.text.weight]
    assert multimodal.text.weight.grad is not None
    assert multimodal.vision.weight.grad is None

    # Default is OFF so per-layer dense graphs stay active at 1024x1 unless explicitly opted in.
    monkeypatch.delenv(fsg.FULL_STEP_GRAPH_ENV, raising=False)
    monkeypatch.delenv(sync_free_ep2.EP2_SYNC_FREE_ENV, raising=False)
    monkeypatch.delenv(sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV, raising=False)
    assert fsg.full_step_graph_enabled() is False

    # EPGemma4MoELayer auto-enables sync-free EP2 up to 4096 tokens when HALO_GEMMA4_FULL_STEP_GRAPH=1 —
    # both when HALO_EP2_SYNC_FREE is unset AND when HALO_EP2_SYNC_FREE=1 is passed explicitly without a token cap.
    monkeypatch.setenv(fsg.FULL_STEP_GRAPH_ENV, "1")
    monkeypatch.delenv(fsg.FULL_STEP_GRAPH_MAX_TOKENS_ENV, raising=False)
    monkeypatch.setattr(sync_free_ep2, "_check_equal_tokens", lambda n, group: None)
    dummy_ep = object.__new__(EPGemma4MoELayer)
    dummy_ep.ep_size = 2
    dummy_ep.expert_tp_size = 1
    dummy_ep._use_grouped_mm = True
    dummy_ep.dispatcher = SimpleNamespace(dispatch_group=None)
    assert dummy_ep.sync_free_token_cap() == 4096
    assert dummy_ep.takes_sync_free_exchange(1024) is True
    assert dummy_ep.takes_sync_free_exchange(2048) is True
    assert dummy_ep.takes_sync_free_exchange(4096) is True
    assert dummy_ep.takes_sync_free_exchange(8192) is False

    # Explicit HALO_EP2_SYNC_FREE=1 (as Gate A7 launches pass) also scales to 4096 when full-step graph is opted in.
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_ENV, "1")
    assert dummy_ep.sync_free_token_cap() == 4096
    assert dummy_ep.takes_sync_free_exchange(2048) is True
    assert dummy_ep.takes_sync_free_exchange(4096) is True

    # Explicit HALO_EP2_SYNC_FREE_TOKENS=1024 still overrides the raised cap.
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV, "1024")
    assert dummy_ep.sync_free_token_cap() == 1024
    assert dummy_ep.takes_sync_free_exchange(2048) is False
    monkeypatch.delenv(sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV, raising=False)

    # Explicit HALO_EP2_SYNC_FREE=0 overrides auto-enable.
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_ENV, "0")
    assert dummy_ep.takes_sync_free_exchange(1024) is False
    assert dummy_ep.takes_sync_free_exchange(2048) is False

    # When both dense graphs and full-step graphs are OFF, sync_free_token_cap stays at 1024 with HALO_EP2_SYNC_FREE=1.
    from halo.models.families import gemma4_dense_graphs as graphs  # noqa: PLC0415

    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "0")
    monkeypatch.setenv(fsg.FULL_STEP_GRAPH_ENV, "0")
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_ENV, "1")
    assert dummy_ep.sync_free_token_cap() == 1024
    assert dummy_ep.takes_sync_free_exchange(1024) is True
    assert dummy_ep.takes_sync_free_exchange(2048) is False


@pytest.mark.parametrize("arch", [100, 103], ids=["sm_100", "sm_103"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp32"])
def test_moe_tail_mask_kernel_compiles_clean_ptx(arch, dtype):
    sig = {
        "x_ptr": f"*{dtype}",
        "end_ptr": "*i32",
        "hidden_size": "i32",
        "stride_row": "i32",
        "BLOCK_H": "constexpr",
    }
    asm = triton.compile(
        ASTSource(fn=_zero_tail_rows_kernel, signature=sig, constexprs={"BLOCK_H": _TAIL_MASK_BLOCK_H}),
        target=GPUTarget("cuda", arch, 32),
        options={"num_warps": 4},
    ).asm
    ptx = asm["ptx"]
    assert f'ttg.target = "cuda:{arch}"' in asm["ttgir"]
    for forbidden in ("ld.local", "st.local", "rsqrt.approx", "fma.rn.bf16"):
        assert forbidden not in ptx, f"sm_{arch} {dtype} PTX contains {forbidden}"


_TAIL_MASK_MARKER = "TAIL_MASK_FINDINGS:"
_TAIL_MASK_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.moe_tail_mask import _zero_tail_rows_kernel, _TAIL_MASK_BLOCK_H

findings = []
torch.manual_seed(7)
x = torch.randn(32, 704, dtype=torch.bfloat16)
x[19:] = float("nan")
ref = x.clone()
ref[19:] = 0
end_row = torch.tensor(19, dtype=torch.int32)
_zero_tail_rows_kernel[(x.shape[0],)](x, end_row, x.shape[1], x.stride(0), BLOCK_H=_TAIL_MASK_BLOCK_H, num_warps=4)
if not torch.equal(x, ref):
    findings.append("interpreted _zero_tail_rows_kernel mismatch vs reference (including NaN sentinel rows)")
print({_TAIL_MASK_MARKER!r} + "|".join(findings))
"""


def test_moe_tail_mask_is_bit_exact_interpreted():
    assert probe_findings(_TAIL_MASK_PROBE, _TAIL_MASK_MARKER) == []


def test_moe_tail_mask_autograd_and_chunked_capture_ce_parity():
    from halo.kernels.gemma4_fused_ops import capture_safe_chunked_lm_head_ce  # noqa: PLC0415

    # 1. mask_past_end + mask_past_end_backward match torch.where on forward and backward (including NaN tails).
    torch.manual_seed(11)
    end_row = torch.tensor(7, dtype=torch.int32)
    x1 = torch.randn(12, 16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    raw_out = torch.randn(12, 16)
    raw_out[7:] = float("nan")
    y_fast = mask_past_end(mask_past_end_backward(x1, end_row) + torch.nan_to_num(raw_out), end_row)
    rows = torch.arange(12)
    in_group = (rows < end_row).unsqueeze(-1)
    y_ref = torch.where(in_group, torch.where(in_group, x2, 0.0) + torch.nan_to_num(raw_out), 0.0)
    assert torch.equal(y_fast, y_ref)
    g = torch.randn_like(y_fast)
    y_fast.backward(g)
    y_ref.backward(g)
    assert torch.equal(x1.grad, x2.grad)

    # 2. capture_safe_chunked_lm_head_ce matches exact F.linear -> tanh softcap -> F.cross_entropy across chunks.
    h_ref = torch.randn(40, 32, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(64, 32, dtype=torch.float32, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 64, (40,))
    labels[::3] = -100
    softcap = 30.0

    logits_ref = torch.tanh(torch.nn.functional.linear(h_ref, w_ref) / softcap) * softcap
    loss_ref = torch.nn.functional.cross_entropy(logits_ref, labels, ignore_index=-100, reduction="mean")
    loss_ref.backward()

    loss_chk, acc_chk = capture_safe_chunked_lm_head_ce(
        h_chk, w_chk, labels, softcap=softcap, ignore_index=-100, return_token_accuracy=True, chunk_size=13
    )
    loss_chk.backward()

    torch.testing.assert_close(loss_chk, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_chk.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w_chk.grad, w_ref.grad, rtol=1e-5, atol=1e-5)
    valid = labels != -100
    expected_acc = ((logits_ref.detach().argmax(dim=-1) == labels) & valid).sum(dtype=torch.float32) / valid.sum(
        dtype=torch.float32
    )
    assert acc_chk is not None
    torch.testing.assert_close(acc_chk, expected_acc, rtol=1e-6, atol=1e-6)

    # All-ignored labels must produce exact finite 0.0 loss and 0.0 gradients (zero NaN).
    h_zero = torch.randn(8, 32, dtype=torch.float32, requires_grad=True)
    w_zero = torch.randn(64, 32, dtype=torch.float32, requires_grad=True)
    all_ignored = torch.full((8,), -100, dtype=torch.long)
    loss_z, acc_z = capture_safe_chunked_lm_head_ce(
        h_zero, w_zero, all_ignored, softcap=softcap, ignore_index=-100, return_token_accuracy=True, chunk_size=4
    )
    loss_z.backward()
    assert loss_z.item() == 0.0 and acc_z is not None and acc_z.item() == 0.0
    assert torch.equal(h_zero.grad, torch.zeros_like(h_zero))
    assert torch.equal(w_zero.grad, torch.zeros_like(w_zero))


def test_prepare_graph_step_caches_divided_expert_layout_and_failed_capture_rolls_back():
    pytest.importorskip("peft")
    from halo.optimizers.adamw_bf16 import AdamWBF16  # noqa: PLC0415
    from halo.trainers.parallelism.grad_sync import claim_optimizer_step  # noqa: PLC0415

    # 1. prepare_graph_step(divided_params=...) must cache BOTH undivided and divided layouts so graph_step
    # hits cache 100% after _run_deferred_grad_sweep calls defer_grad_divide inside CUDA graph capture.
    p_dense = nn.Parameter(torch.randn(32, dtype=torch.bfloat16))
    p_expert = nn.Parameter(torch.randn(32, dtype=torch.bfloat16))
    p_dense.grad = torch.ones_like(p_dense)
    p_expert.grad = torch.ones_like(p_expert)
    opt = AdamWBF16([("dense.w", p_dense), ("experts.w", p_expert)], lr=1e-3, use_triton=False)
    opt.prepare_graph_step(divided_params=[p_expert])
    assert len(opt._graph_caches) == 2

    # Calling _build_graph_launches with divided={id(p_expert)} must hit the existing cache without adding a 3rd entry.
    opt._build_graph_launches(frozenset({id(p_expert)}))
    assert len(opt._graph_caches) == 2

    # 2. _geometry_key ignores varying scalar num_items_in_batch values so steps 1..N share one static geometry.
    inp = {"input_ids": torch.zeros((1, 16), dtype=torch.long), "labels": torch.zeros((1, 16), dtype=torch.long)}
    assert fsg._geometry_key(inp, torch.tensor(12)) == fsg._geometry_key(inp, torch.tensor(9))
    assert fsg._geometry_key(inp, 12) == fsg._geometry_key(inp, 9)
    assert fsg._geometry_key(inp, 12) != fsg._geometry_key(inp, None)

    # 3. Simulated failed capture after clip_fn claims _deferred_sweep_last_step and sets deferred divide/scale:
    # rollback must restore clean state so the eager fallback on the same global_step succeeds with exact gradients.
    model = nn.Module()
    model.dense = nn.Linear(4, 4, bias=False)
    model.expert = nn.Linear(4, 4, bias=False)
    fake_trainer = SimpleNamespace(
        state=SimpleNamespace(global_step=3),
        _deferred_sweep_last_step=None,
        _deferred_expert_divide=None,
    )
    opt_fb = AdamWBF16(
        [("dense.weight", model.dense.weight), ("expert.weight", model.expert.weight)], lr=1e-3, use_triton=False
    )
    gfs = fsg.Gemma4FullStepGraph()
    prev_sweep = fake_trainer._deferred_sweep_last_step
    prev_div = fake_trainer._deferred_expert_divide

    def rollback() -> None:
        fake_trainer._deferred_sweep_last_step = prev_sweep
        fake_trainer._deferred_expert_divide = prev_div
        opt_fb._grad_scale = None
        opt_fb._grad_divide = None
        opt_fb._armed_skip = None

    def failing_capture_via_cpu() -> None:
        # Simulate clip_fn claiming the step's sweep right before capture aborts.
        assert claim_optimizer_step(fake_trainer, "_deferred_sweep_last_step") is True
        fake_trainer._deferred_expert_divide = (fake_trainer.state, 3, 2)
        opt_fb.defer_grad_divide([model.expert.weight], 2)
        opt_fb.defer_grad_scale(torch.tensor(0.5))

    # Run 2 warmup steps, then step 3 triggers _capture_and_replay on CPU -> raises -> invokes rollback.
    for _ in range(fsg.FULL_STEP_WARMUP_STEPS):
        res = gfs.try_step(
            model=model,
            inputs=inp,
            optimizer=opt_fb,
            forward_backward_fn=lambda i, n: torch.tensor(1.0),
            clip_fn=lambda: torch.tensor(1.0),
            lr_values=[1e-3],
            current_step=2,
            num_items_in_batch=torch.tensor(10),
            divided_params=[model.expert.weight],
            on_capture_failed=rollback,
        )
        assert res is None

    # Step 3: simulate clip_fn claiming the sweep inside the aborted capture before rollback executes.
    def rollback_after_claim() -> None:
        failing_capture_via_cpu()
        rollback()

    res3 = gfs.try_step(
        model=model,
        inputs=inp,
        optimizer=opt_fb,
        forward_backward_fn=lambda i, n: torch.tensor(1.0),
        clip_fn=lambda: torch.tensor(1.0),
        lr_values=[1e-3],
        current_step=3,
        num_items_in_batch=torch.tensor(10),
        divided_params=[model.expert.weight],
        on_capture_failed=rollback_after_claim,
    )
    assert res3 is None
    assert gfs.refused is not None
    assert not fsg.full_step_graph_active_for_tokens(1024)
    assert fake_trainer._deferred_sweep_last_step is None
    assert fake_trainer._deferred_expert_divide is None
    assert opt_fb._grad_scale is None and opt_fb._grad_divide is None
    assert model.expert.weight.grad is None

    # Eager fallback on the exact same global_step=3 now claims the sweep cleanly once (no double-sweep RuntimeError!).
    assert claim_optimizer_step(fake_trainer, "_deferred_sweep_last_step") is True
    model.expert.weight.grad = torch.full_like(model.expert.weight, 4.0)
    model.expert.weight.grad.div_(2)
    assert torch.equal(model.expert.weight.grad, torch.full_like(model.expert.weight, 2.0))


@pytest.mark.parametrize("arch", [100, 103])
@pytest.mark.parametrize("has_valid_rows", [False, True])
def test_zero_sentinel_moe_and_glu_kernels_compile_sm100_and_sm103_clean(arch, has_valid_rows):
    """All 5 zero-sentinel MoE/GLU Triton kernels compile clean PTX + cubin on sm_100 and sm_103 (0 spills, no
    approx rsqrt, no bf16 FMA) for both HAS_VALID_ROWS=False (DeepEP) and HAS_VALID_ROWS=True (sync-free EP2)."""
    target = GPUTarget("cuda", arch, 64)
    cases = [
        (
            moe_permute._gather_permute_kernel,
            {
                "tokens_ptr": "*bf16",
                "token_idx_ptr": "*i64",
                "out_ptr": "*bf16",
                "valid_rows_ptr": "*i32" if has_valid_rows else "*bf16",
                "n_sorted": "i32",
                "hidden": "i32",
                "tokens_stride_units": "i32",
            },
            {"HAS_VALID_ROWS": has_valid_rows, "BLOCK_H": 512, "STRIDE_SCALE": 8},
            2,
        ),
        (
            moe_permute._gather_reduce_kernel,
            {
                "src_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "inv_map_ptr": "*i64",
                "out_ptr": "*bf16",
                "valid_rows_ptr": "*i32" if has_valid_rows else "*bf16",
                "n_src": "i32",
                "hidden": "i32",
            },
            {"TOP_K": 8, "HAS_WEIGHT": True, "HAS_VALID_ROWS": has_valid_rows, "BLOCK_H": 512},
            2,
        ),
        (
            moe_permute._weighted_unpermute_bwd_kernel,
            {
                "grad_out_ptr": "*bf16",
                "expert_out_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "token_idx_ptr": "*i64",
                "grad_expert_ptr": "*bf16",
                "grad_weight_ptr": "*fp32",
                "valid_rows_ptr": "*i32" if has_valid_rows else "*bf16",
                "hidden": "i32",
                "grad_out_stride_units": "i32",
                "weight_grad": "i32",
            },
            {"HAS_VALID_ROWS": has_valid_rows, "BLOCK_H": 256, "STRIDE_SCALE": 8},
            2,
        ),
        (
            fused_glu._glu_fwd_kernel,
            {
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "out_ptr": "*bf16",
                "valid_rows_ptr": "*i32" if has_valid_rows else "*bf16",
                "n_rows": "i32",
                "width": "i32",
                "stride_gate": "i32",
                "stride_up": "i32",
                "alpha": "fp32",
                "limit": "fp32",
            },
            {
                "ACTIVATION": 1,
                "CLAMP_ACTIVATED": False,
                "UP_PLUS_ONE": False,
                "USE_FAST_TANH": False,
                "HAS_VALID_ROWS": has_valid_rows,
                "BLOCK_M": 64,
                "ROWS": 16,
            },
            4,
        ),
        (
            fused_glu._glu_bwd_kernel,
            {
                "gate_ptr": "*bf16",
                "up_ptr": "*bf16",
                "dout_ptr": "*bf16",
                "dgate_ptr": "*bf16",
                "dup_ptr": "*bf16",
                "valid_rows_ptr": "*i32" if has_valid_rows else "*bf16",
                "n_rows": "i32",
                "width": "i32",
                "stride_gate": "i32",
                "stride_up": "i32",
                "stride_dout": "i32",
                "stride_dgate": "i32",
                "stride_dup": "i32",
                "alpha": "fp32",
                "limit": "fp32",
            },
            {
                "ACTIVATION": 1,
                "CLAMP_ACTIVATED": False,
                "UP_PLUS_ONE": False,
                "USE_FAST_TANH": False,
                "HAS_VALID_ROWS": has_valid_rows,
                "BLOCK_M": 64,
                "ROWS": 16,
            },
            4,
        ),
    ]
    for fn, sig, consts, num_warps in cases:
        compiled = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts), target=target, options={"num_warps": num_warps}
        )
        ptx = compiled.asm["ptx"]
        assert "ld.local" not in ptx and "st.local" not in ptx, (fn.__name__, arch, has_valid_rows)
        assert "rsqrt.approx" not in ptx and "fma.rn.bf16" not in ptx, (fn.__name__, arch, has_valid_rows)
        assert compiled.asm.get("cubin"), (fn.__name__, arch, has_valid_rows)


_ZERO_SENTINEL_MARKER = "ZERO_SENTINEL_FINDINGS:"
_ZERO_SENTINEL_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels import fused_glu, moe_permute

findings = []
torch.manual_seed(17)
n_tokens, top_k, hidden, width = 12, 4, 256, 704
n_sorted = n_tokens * top_k  # 48 rows
valid = 23  # intentionally crosses ROWS=16 boundary and leaves 25 sentinel rows
valid_t = torch.tensor(valid, dtype=torch.int32)

# Build routing: every token has exactly top_k slots, shuffled across sorted rows; first `valid` rows are local
# experts and remaining rows are sentinel slots with inv_map entries >= valid.
token_idx = torch.arange(n_tokens, dtype=torch.long).repeat_interleave(top_k)[torch.randperm(n_sorted)]
inv_map = moe_permute.build_inv_map(token_idx, n_tokens, top_k)
# Force weights[valid:] = 0 and poison sentinel tensors with NaN/Inf.
tokens = torch.randn((n_tokens, hidden), dtype=torch.bfloat16)
weights = torch.rand((n_sorted,), dtype=torch.float32)
weights[valid:] = 0.0

# 1. _gather_permute_kernel with HAS_VALID_ROWS=True writes [0:valid) and leaves [valid:] untouched.
sentinel_magic = torch.tensor(-123.5, dtype=torch.bfloat16)
perm_out = torch.full((n_sorted, hidden), sentinel_magic, dtype=torch.bfloat16)
moe_permute._gather_permute_kernel[(n_sorted, 1)](
    tokens, token_idx, perm_out, valid_t, n_sorted, hidden, tokens.stride(0),
    HAS_VALID_ROWS=True, BLOCK_H=256, num_warps=2,
)
if not torch.equal(perm_out[:valid], tokens.index_select(0, token_idx[:valid])):
    findings.append("gather_permute_valid_mismatch")
if not torch.equal(perm_out[valid:], torch.full((n_sorted - valid, hidden), sentinel_magic, dtype=torch.bfloat16)):
    findings.append("gather_permute_touched_sentinel_tail")

# 2. _gather_reduce_kernel with HAS_VALID_ROWS=True ignores NaN/Inf in src[valid:] (weighted & unweighted).
src = torch.randn((n_sorted, hidden), dtype=torch.bfloat16)
src_poison = src.clone()
src_poison[valid::2] = float("nan")
src_poison[valid + 1 :: 2] = float("inf")
ref_unw = moe_permute.padded_gather_reduce(src_poison, inv_map, None, valid_rows=valid_t)
ref_w = moe_permute.padded_gather_reduce(src_poison, inv_map, weights, valid_rows=valid_t)
out_unw = torch.empty((n_tokens, hidden), dtype=torch.bfloat16)
out_w = torch.empty((n_tokens, hidden), dtype=torch.bfloat16)
moe_permute._gather_reduce_kernel[(n_tokens, 1)](
    src_poison, src_poison, inv_map, out_unw, valid_t, n_sorted, hidden,
    TOP_K=top_k, HAS_WEIGHT=False, HAS_VALID_ROWS=True, BLOCK_H=256, num_warps=2,
)
moe_permute._gather_reduce_kernel[(n_tokens, 1)](
    src_poison, weights, inv_map, out_w, valid_t, n_sorted, hidden,
    TOP_K=top_k, HAS_WEIGHT=True, HAS_VALID_ROWS=True, BLOCK_H=256, num_warps=2,
)
if not torch.isfinite(out_unw).all() or not torch.allclose(out_unw.float(), ref_unw.float(), atol=1e-2, rtol=1e-2):
    findings.append("gather_reduce_unweighted_mismatch")
if not torch.isfinite(out_w).all() or not torch.allclose(out_w.float(), ref_w.float(), atol=1e-2, rtol=1e-2):
    findings.append("gather_reduce_weighted_mismatch")

# 3. _weighted_unpermute_bwd_kernel with HAS_VALID_ROWS=True ignores NaN expert_out[valid:], zeros grad_weights[valid:],
#    and leaves grad_expert[valid:] untouched.
grad_out = torch.randn((n_tokens, hidden), dtype=torch.bfloat16)
grad_expert = torch.full((n_sorted, hidden), sentinel_magic, dtype=torch.bfloat16)
grad_weights = torch.full((n_sorted,), 999.0, dtype=torch.float32)
moe_permute._weighted_unpermute_bwd_kernel[(n_sorted,)](
    grad_out, src_poison, weights, token_idx, grad_expert, grad_weights, valid_t,
    hidden, grad_out.stride(0), 1, HAS_VALID_ROWS=True, BLOCK_H=256, num_warps=2,
)
ref_g = grad_out.index_select(0, token_idx[:valid])
ref_ge = (ref_g.float() * weights[:valid, None]).to(torch.bfloat16)
ref_gw = (ref_g.float() * src[:valid].float()).sum(-1)
if not torch.allclose(grad_expert[:valid].float(), ref_ge.float(), atol=2e-2, rtol=2e-2):
    findings.append("unpermute_bwd_grad_expert_mismatch")
if not torch.equal(grad_expert[valid:], torch.full((n_sorted - valid, hidden), sentinel_magic, dtype=torch.bfloat16)):
    findings.append("unpermute_bwd_touched_sentinel_grad_expert")
if not torch.allclose(grad_weights[:valid], ref_gw, atol=1e-2, rtol=1e-2):
    findings.append("unpermute_bwd_grad_weights_valid_mismatch")
if not torch.equal(grad_weights[valid:], torch.zeros(n_sorted - valid, dtype=torch.float32)):
    findings.append("unpermute_bwd_grad_weights_sentinel_nonzero")

# 4. _glu_fwd_kernel + _glu_bwd_kernel with HAS_VALID_ROWS=True (Gemma 4 width=704 tanh-GELU) skip sentinel rows and
#    survive NaN/Inf-poisoned sentinel gate_up & dout rows.
#    Triton's CPU interpreter stubs libdevice.tanh to None; supply exact 2*sigmoid(2x)-1 for the interpreter only.
import triton
import triton.language as tl

@triton.jit
def _interp_tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0

fused_glu.tanh = _interp_tanh
gate_up = torch.randn((n_sorted, 2 * width), dtype=torch.bfloat16)
gate_up[valid:] = float("nan")
glu_out = torch.full((n_sorted, width), sentinel_magic, dtype=torch.bfloat16)
grid, tile = fused_glu._glu_launch(n_sorted, width)
fused_glu._glu_fwd_kernel[grid](
    gate_up[:, :width], gate_up[:, width:], glu_out, valid_t, n_sorted, width,
    gate_up.stride(0), gate_up.stride(0),
    alpha=1.0, limit=0.0, ACTIVATION=1, CLAMP_ACTIVATED=False, UP_PLUS_ONE=False,
    USE_FAST_TANH=False, HAS_VALID_ROWS=True, **tile,
)
ref_gate = gate_up[:valid, :width].float().requires_grad_(True)
ref_up = gate_up[:valid, width:].float().requires_grad_(True)
ref_glu = F.gelu(ref_gate, approximate="tanh") * ref_up
if not torch.allclose(glu_out[:valid].float(), ref_glu.detach(), atol=2e-2, rtol=2e-2):
    findings.append("glu_fwd_valid_mismatch")
if not torch.equal(glu_out[valid:], torch.full((n_sorted - valid, width), sentinel_magic, dtype=torch.bfloat16)):
    findings.append("glu_fwd_touched_sentinel_tail")

dout = torch.randn((n_sorted, width), dtype=torch.bfloat16)
dout[valid:] = float("inf")
dgate_up = torch.full((n_sorted, 2 * width), sentinel_magic, dtype=torch.bfloat16)
fused_glu._glu_bwd_kernel[grid](
    gate_up[:, :width], gate_up[:, width:], dout, dgate_up[:, :width], dgate_up[:, width:],
    valid_t, n_sorted, width,
    gate_up.stride(0), gate_up.stride(0), dout.stride(0), dgate_up.stride(0), dgate_up.stride(0),
    alpha=1.0, limit=0.0, ACTIVATION=1, CLAMP_ACTIVATED=False, UP_PLUS_ONE=False,
    USE_FAST_TANH=False, HAS_VALID_ROWS=True, **tile,
)
(ref_glu * dout[:valid].float()).sum().backward()
if not torch.allclose(dgate_up[:valid, :width].float(), ref_gate.grad, atol=3e-2, rtol=3e-2):
    findings.append("glu_bwd_dgate_mismatch")
if not torch.allclose(dgate_up[:valid, width:].float(), ref_up.grad, atol=3e-2, rtol=3e-2):
    findings.append("glu_bwd_dup_mismatch")
if not torch.equal(dgate_up[valid:], torch.full((n_sorted - valid, 2 * width), sentinel_magic, dtype=torch.bfloat16)):
    findings.append("glu_bwd_touched_sentinel_tail")

print("{_ZERO_SENTINEL_MARKER}" + "|".join(findings))
"""


def test_zero_sentinel_permute_unpermute_glu_interpreted():
    """TRITON_INTERPRET=1 parity with NaN/Inf-poisoned sentinel tails across all 5 zero-sentinel kernels."""
    assert probe_findings(_ZERO_SENTINEL_PROBE, _ZERO_SENTINEL_MARKER) == []


def test_gemma4_perlayer_sync_free_cap_and_dense_graphs_at_2048_and_4096(monkeypatch):
    """With zero custom env vars, Gemma 4 per-layer dense graphs and Gemma 4 sync-free EP2 default ON through 4096
    tokens (unit graphs and full-step graphs default OFF), while honoring explicit opt-out and token-cap overrides."""
    pytest.importorskip("peft")
    from halo.distributed.expert_parallel import sync_free_ep2  # noqa: PLC0415
    from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer  # noqa: PLC0415
    from halo.models.families import gemma4_dense_graphs as graphs  # noqa: PLC0415

    for env in (
        fsg.FULL_STEP_GRAPH_ENV,
        sync_free_ep2.EP2_SYNC_FREE_ENV,
        sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV,
        graphs.DENSE_GRAPHS_ENV,
        graphs.UNIT_GRAPHS_ENV,
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(sync_free_ep2, "_check_equal_tokens", lambda n, group: None)

    assert graphs.dense_graphs_enabled() is True
    assert graphs.unit_graphs_enabled() is False
    assert fsg.full_step_graph_enabled() is False
    assert sync_free_ep2.ep2_sync_free_enabled() is False

    layer = EPGemma4MoELayer.__new__(EPGemma4MoELayer)
    layer.ep_size = 2
    layer.expert_tp_size = 1
    layer._use_grouped_mm = True
    layer.dispatcher = SimpleNamespace(dispatch_group=None)
    assert layer.sync_free_token_cap() == 4096
    for n in (1024, 2048, 4096):
        assert layer.takes_sync_free_exchange(n) is True, n
    assert layer.takes_sync_free_exchange(4097) is False
    assert layer.takes_sync_free_exchange(8192) is False

    # Explicit HALO_EP2_SYNC_FREE_TOKENS override always wins (e.g. A/B testing 2048 vs 4096 on B300).
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV, "2048")
    assert layer.sync_free_token_cap() == 2048
    assert layer.takes_sync_free_exchange(2048) is True
    assert layer.takes_sync_free_exchange(4096) is False
    monkeypatch.delenv(sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV, raising=False)

    # Explicit HALO_EP2_SYNC_FREE=0 cleanly opts out even with dense graphs ON.
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_ENV, "0")
    assert layer.takes_sync_free_exchange(1024) is False


def test_fsdp2_adaptive_large_batch_lpu_prefetch_and_storage_unpinning(monkeypatch):
    """P0: ZeRO-2 uses LPU=10 at <=4096 tokens and restores LPU=2 above 4096 tokens (Gate B9: avoids LPU=5 NVLink
    contention with DeepEP), keeps forward prefetch ON at LPU=2, caps LPU=10 off above 8192, and unpins dense-graph
    storage above 4096 tokens (saving ~2.4 GiB reserved on 4096x5 with zero allocator thrash)."""
    pytest.importorskip("peft")
    from halo.distributed import fsdp as fsdp_mod  # noqa: PLC0415
    from halo.models.families import gemma4_dense_graphs as graphs  # noqa: PLC0415

    monkeypatch.delenv(fsdp_mod.LAYERS_PER_UNIT_ENV, raising=False)
    monkeypatch.setenv(fsdp_mod.FSDP_FORWARD_PREFETCH_ENV, "1")
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "1")
    monkeypatch.delenv(fsg.FULL_STEP_GRAPH_ENV, raising=False)

    try:
        fsdp_mod.set_batch_tokens(None)
        assert fsdp_mod.zero2_layers_per_unit() == 2
        for tokens, expected in ((1024, 10), (2048, 10), (4096, 10), (4097, 2), (8192, 2), (16384, 2), (20480, 2)):
            fsdp_mod.set_batch_tokens(tokens)
            assert fsdp_mod.zero2_layers_per_unit() == expected, (tokens, expected)
            assert fsdp_mod.layers_per_shard_group(reshard_after_forward=True) == 1

        monkeypatch.setenv(fsdp_mod.LAYERS_PER_UNIT_ENV, "3")
        assert fsdp_mod.zero2_layers_per_unit() == 3
    finally:
        fsdp_mod.set_batch_tokens(None)

    # LPU=2 keeps forward prefetch ON on 4096x5 (20480 tokens); LPU=10 disables forward prefetch there.
    units_lpu2 = [list(range(i, i + 2)) for i in range(0, 30, 2)]
    units_lpu10 = [list(range(i, i + 10)) for i in range(0, 30, 10)]
    assert fsdp_mod._resolve_fsdp_prefetch_depths(units_lpu2, reshard_after_forward=False, batch_tokens=20480) == (
        1,
        0,
    )
    assert fsdp_mod._resolve_fsdp_prefetch_depths(units_lpu10, reshard_after_forward=False, batch_tokens=20480) == (
        0,
        0,
    )

    # With zero custom env vars (HALO_GEMMA4_DENSE_GRAPHS defaults ON), unsharded storage is pinned only on Gemma 4
    # at <=4096 tokens, unpinned on large Gemma 4 batches, and never pinned on non-Gemma families.
    monkeypatch.delenv(graphs.DENSE_GRAPHS_ENV, raising=False)
    gemma_model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4_text"))
    other_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3"))
    assert fsdp_mod._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=1024) is True
    assert fsdp_mod._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=4096) is True
    assert fsdp_mod._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=8192) is False
    assert (
        fsdp_mod._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=20480) is False
    )
    assert fsdp_mod._should_pin_unsharded_storage(other_model, reshard_after_forward=False, batch_tokens=1024) is False


def _tiny_gemma4_text_model(seed: int = 7):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: PLC0415
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel  # noqa: PLC0415

    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=8,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        hidden_size_per_layer_input=0,
        rms_norm_eps=1e-6,
        use_cache=False,
        _attn_implementation="eager",
    )
    model = Gemma4TextModel(cfg).float()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.normal_(1.0, 0.05) if "norm" in name or "scale" in name else param.normal_(0.0, 0.02)
    return model


def _install_sync_free_marker(model) -> None:
    """Mark every decoder layer's experts as sync-free eligible so unit-graph gating admits them on CPU."""
    for layer in model.layers:
        layer.experts._perf = torch.profiler.record_function
        layer.experts.takes_sync_free_exchange = lambda num_tokens=None: num_tokens is None or num_tokens <= 4096


def test_unit_graphs_discover_fsdp2_units_capture_and_train_bit_for_bit(tmp_path, monkeypatch):
    """Unit-level graphs align 1-to-1 with FSDP2 multi-layer units, capture 1 graph per unit (not per layer),
    train bit-for-bit identical to eager FSDP2, and release cleanly."""
    pytest.importorskip("peft")
    import torch.distributed as dist  # noqa: PLC0415
    from torch.distributed.device_mesh import init_device_mesh  # noqa: PLC0415

    from halo.distributed import fsdp as fsdp_mod  # noqa: PLC0415
    from halo.models.families import gemma4 as gemma4_family  # noqa: PLC0415
    from halo.models.families import gemma4_dense_graphs as graphs  # noqa: PLC0415

    monkeypatch.setattr(graphs, "_capture_failed", None)
    monkeypatch.setattr(graphs, "_unit_capture_failed", None)
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "1")
    monkeypatch.setenv(graphs.UNIT_GRAPHS_ENV, "1")
    monkeypatch.delenv(fsg.FULL_STEP_GRAPH_ENV, raising=False)
    monkeypatch.setattr(gemma4_family, "_can_use_fused_moe_chain", lambda layer, h: True)
    # Bypass CUDA device checks in CPU unit tests while exercising the real FSDP2 hooks + autograd path.
    monkeypatch.setattr(gemma4_family, "unit_refusal", lambda layers, h, c, kw: None if len(layers) >= 2 else "single")

    captured = []

    def fake_capture(module, samples, **kwargs):
        captured.append((module, len(samples), len(list(module.parameters()))))
        return module

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", fake_capture)
    monkeypatch.setattr(graphs, "_side_stream_warmup", lambda seg, samples: None)

    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg_unit'}")
    try:
        mesh = init_device_mesh("cpu", (1,))
        policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)

        ref_model = _tiny_gemma4_text_model(seed=13).train()
        unit_model = _tiny_gemma4_text_model(seed=13).train()
        _install_sync_free_marker(ref_model)
        _install_sync_free_marker(unit_model)

        fsdp_mod.apply_fsdp2_per_layer(ref_model, mesh, policy, False, fsdp_mod.IdentityParamSet(), layers_per_unit=2)
        fsdp_mod.apply_fsdp2_per_layer(unit_model, mesh, policy, False, fsdp_mod.IdentityParamSet(), layers_per_unit=2)

        assert graphs.unit_fsdp_groups(list(unit_model.layers)) == [(0, 2), (2, 4)]
        assert all(graphs.has_only_fsdp_unit_hooks(layer) for layer in unit_model.layers)

        # Both models run the same fused decoder-layer forward; ref runs per-layer, unit runs unit-level graphs.
        patched_layer_fwd = gemma4_family._decoder_layer_forward(gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD)
        for layer in (*ref_model.layers, *unit_model.layers):
            layer.forward = patched_layer_fwd.__get__(layer, type(layer))
        unit_text_fwd = gemma4_family._text_model_forward(gemma4_family.UPSTREAM_TEXT_MODEL_FORWARD)
        unit_model.forward = unit_text_fwd.__get__(unit_model, type(unit_model))
        orig_emb_fwd = unit_model.embed_tokens.forward
        monkeypatch.setattr(
            unit_model.embed_tokens, "forward", lambda x, _f=orig_emb_fwd: _f(x.as_subclass(torch.Tensor))
        )

        class _CudaLikeInput(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

        torch.manual_seed(99)
        for step in range(graphs.WARMUP_CALLS + 2):
            ids = torch.randint(0, 64, (1, 6))
            ref_model.zero_grad(set_to_none=True)
            unit_model.zero_grad(set_to_none=True)

            ref_out = ref_model(input_ids=ids, use_cache=False).last_hidden_state
            ref_out.sum().backward()

            unit_out = unit_model(input_ids=ids.as_subclass(_CudaLikeInput), use_cache=False).last_hidden_state
            unit_out.sum().backward()

            assert torch.equal(unit_out, ref_out)
            for (n_ref, p_ref), (n_u, p_u) in zip(
                ref_model.named_parameters(), unit_model.named_parameters(), strict=True
            ):
                assert n_ref == n_u and p_ref.grad is not None and p_u.grad is not None, n_u
                assert torch.equal(p_u.grad.to_local(), p_ref.grad.to_local()), n_u

            expected_captures = 0 if step < graphs.WARMUP_CALLS else 2
            assert len(captured) == expected_captures, (step, len(captured))

        assert graphs.captured_unit_graphs(unit_model) == 2
        assert graphs.captured_segments(unit_model) == 2
        # Each 2-layer unit graph owns parameters from both layers in its unit.
        per_layer_params = len(graphs.segment_parameters(unit_model.layers[0], with_experts=True))
        assert all(n_params == 2 * per_layer_params for _, _, n_params in captured)
        assert graphs.release_dense_graphs(unit_model) == 2
        assert graphs.captured_unit_graphs(unit_model) == 0
    finally:
        dist.destroy_process_group()


def test_unit_graphs_capture_failure_falls_back_cleanly_to_per_layer_graphs(tmp_path, monkeypatch):
    """A unit-level capture failure trips only _unit_capture_failed (never _capture_failed), completes the current
    step bit-for-bit via per-layer execution with zero duplicate FSDP2 hooks, and leaves per-layer graphs intact."""
    pytest.importorskip("peft")
    import torch.distributed as dist  # noqa: PLC0415
    from torch.distributed.device_mesh import init_device_mesh  # noqa: PLC0415

    from halo.distributed import fsdp as fsdp_mod  # noqa: PLC0415
    from halo.models.families import gemma4 as gemma4_family  # noqa: PLC0415
    from halo.models.families import gemma4_dense_graphs as graphs  # noqa: PLC0415

    monkeypatch.setattr(graphs, "_capture_failed", None)
    monkeypatch.setattr(graphs, "_unit_capture_failed", None)
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "1")
    monkeypatch.setenv(graphs.UNIT_GRAPHS_ENV, "1")
    monkeypatch.delenv(fsg.FULL_STEP_GRAPH_ENV, raising=False)
    monkeypatch.setattr(gemma4_family, "_can_use_fused_moe_chain", lambda layer, h: True)
    monkeypatch.setattr(gemma4_family, "unit_refusal", lambda layers, h, c, kw: None if len(layers) >= 2 else "single")
    monkeypatch.setattr(graphs, "_side_stream_warmup", lambda seg, samples: None)
    monkeypatch.setattr(graphs, "_release_failed_capture", lambda: None)

    def fail_capture(module, samples, **kwargs):
        raise RuntimeError("simulated unit capture error")

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", fail_capture)

    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg_fb'}")
    try:
        mesh = init_device_mesh("cpu", (1,))
        policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)

        ref_model = _tiny_gemma4_text_model(seed=21).train()
        fb_model = _tiny_gemma4_text_model(seed=21).train()
        _install_sync_free_marker(ref_model)
        _install_sync_free_marker(fb_model)

        fsdp_mod.apply_fsdp2_per_layer(ref_model, mesh, policy, False, fsdp_mod.IdentityParamSet(), layers_per_unit=2)
        fsdp_mod.apply_fsdp2_per_layer(fb_model, mesh, policy, False, fsdp_mod.IdentityParamSet(), layers_per_unit=2)

        patched_layer_fwd = gemma4_family._decoder_layer_forward(gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD)
        for layer in (*ref_model.layers, *fb_model.layers):
            layer.forward = patched_layer_fwd.__get__(layer, type(layer))
        unit_text_fwd = gemma4_family._text_model_forward(gemma4_family.UPSTREAM_TEXT_MODEL_FORWARD)
        fb_model.forward = unit_text_fwd.__get__(fb_model, type(fb_model))
        orig_emb_fwd = fb_model.embed_tokens.forward
        monkeypatch.setattr(
            fb_model.embed_tokens, "forward", lambda x, _f=orig_emb_fwd: _f(x.as_subclass(torch.Tensor))
        )

        class _CudaLikeInput(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

        ids = torch.randint(0, 64, (1, 6))
        for _step in range(graphs.WARMUP_CALLS + 2):
            ref_model.zero_grad(set_to_none=True)
            fb_model.zero_grad(set_to_none=True)
            ref_out = ref_model(input_ids=ids, use_cache=False).last_hidden_state
            ref_out.sum().backward()

            fb_out = fb_model(input_ids=ids.as_subclass(_CudaLikeInput), use_cache=False).last_hidden_state
            fb_out.sum().backward()

            assert torch.equal(fb_out, ref_out)
            for (_, p_ref), (_, p_fb) in zip(ref_model.named_parameters(), fb_model.named_parameters(), strict=True):
                assert torch.equal(p_fb.grad.to_local(), p_ref.grad.to_local())

        assert graphs.unit_capture_failed() is True
        assert graphs._capture_failed is None, "unit capture failure must not disable per-layer dense graphs"
        assert graphs.captured_unit_graphs(fb_model) == 0
    finally:
        dist.destroy_process_group()


def test_unit_graphs_respect_env_knob_and_refusals(monkeypatch):
    """HALO_GEMMA4_UNIT_GRAPHS defaults OFF (Gate A11: per-layer beat unit graphs at 1024x1), opts in with =1, and
    refuses non-FSDP hooks or >4096 tokens."""
    pytest.importorskip("peft")
    from halo.models.families import gemma4_dense_graphs as graphs  # noqa: PLC0415

    monkeypatch.setattr(graphs, "_capture_failed", None)
    monkeypatch.setattr(graphs, "_unit_capture_failed", None)
    monkeypatch.delenv(graphs.UNIT_GRAPHS_ENV, raising=False)
    monkeypatch.delenv(graphs.DENSE_GRAPHS_ENV, raising=False)
    monkeypatch.delenv(fsg.FULL_STEP_GRAPH_ENV, raising=False)
    assert graphs.dense_graphs_enabled() is True
    assert graphs.unit_graphs_enabled() is False

    class _CudaLike(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    model = _tiny_gemma4_text_model(seed=5)
    _install_sync_free_marker(model)
    pair = tuple(model.layers[:2])
    h_ok = torch.zeros(1, 6, 32).as_subclass(_CudaLike)
    h_big = torch.zeros(1, graphs.MAX_TOKENS + 1, 32).as_subclass(_CudaLike)
    assert graphs.unit_refusal(pair, h_ok, None, {}) == "disabled"

    monkeypatch.setenv(graphs.UNIT_GRAPHS_ENV, "1")
    assert graphs.unit_graphs_enabled() is True
    assert graphs.unit_refusal(pair, h_ok, None, {}) is None
    assert "tokens" in graphs.unit_refusal(pair, h_big, None, {})
    assert graphs.unit_refusal((pair[0],), h_ok, None, {}) == "single-layer unit"

    # A non-FSDP user hook on any layer in the unit causes unit_refusal to decline cleanly.
    handle = pair[1].register_forward_pre_hook(lambda m, a: None)
    try:
        assert graphs.has_only_fsdp_unit_hooks(pair[1]) is False
        assert "hook" in graphs.unit_refusal(pair, h_ok, None, {})
    finally:
        handle.remove()

    monkeypatch.setenv(graphs.UNIT_GRAPHS_ENV, "0")
    assert graphs.unit_graphs_enabled() is False
    assert graphs.unit_refusal(pair, h_ok, None, {}) == "disabled"


_REAL_FSDP2_UNIT_GRAPHS_MARKER = "REAL_FSDP2_UNIT_GRAPHS_FINDINGS:"
_REAL_FSDP2_UNIT_GRAPHS_PROBE = f"""
import logging
import os
import tempfile
import torch
import torch.distributed as dist
from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from transformers import Gemma4Config, Gemma4ForConditionalGeneration
from transformers.models.gemma4 import modeling_gemma4 as gm

from halo.distributed import fsdp as fsdp_mod
from halo.models.families import gemma4 as gemma4_family
from halo.models.families import gemma4_dense_graphs as graphs

findings = []
records = []

class _CaptureHandler(logging.Handler):
    def emit(self, record):
        records.append(record.getMessage())

log = logging.getLogger("halo.models.families.gemma4_dense_graphs")
log.setLevel(logging.INFO)
log.addHandler(_CaptureHandler())

os.environ[graphs.DENSE_GRAPHS_ENV] = "1"
os.environ[graphs.UNIT_GRAPHS_ENV] = "1"
os.environ.pop("HALO_GEMMA4_FULL_STEP_GRAPH", None)
# Keep real _can_use_fused_moe_chain and real unit_refusal completely unmocked; only skip CUDA-only RMSNorm/head bind.
gemma4_family._FUSED_RMS_NORM_ENABLED = False
gemma4_family._FUSED_HEAD_ENABLED = False

# Exact trainer startup order: apply_gemma4_patches BEFORE model creation and BEFORE apply_fsdp2_per_layer.
gemma4_family.apply_gemma4_patches()
if gm.Gemma4TextModel.forward is gemma4_family.UPSTREAM_TEXT_MODEL_FORWARD:
    findings.append("text_model_forward_not_patched")

class _CudaLikeTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True

unit_captured = []
layer_captured = []
def fake_capture(module, samples, **kwargs):
    entry = (len(samples), len(list(module.parameters())))
    if isinstance(module, graphs._UnitSegment):
        unit_captured.append(entry)
    else:
        layer_captured.append(entry)
    return module

# Strip _CudaLikeTensor inside CPU-fallback kernel wrappers so CPU PyTorch fallbacks run instead of Triton GPU
# kernels, while _text_model_forward, unit_refusal, and post-unshard _can_use_fused_moe_chain run 100% unmocked.
def _strip_cuda_tag(obj):
    return obj.as_subclass(torch.Tensor) if isinstance(obj, _CudaLikeTensor) else obj

orig_tri = gemma4_family.fused_post_attn_add_tri_norm
gemma4_family.fused_post_attn_add_tri_norm = lambda *a, **kw: orig_tri(*(_strip_cuda_tag(x) for x in a), **kw)
orig_dual = gemma4_family.fused_post_ffn_dual_norm_residual
gemma4_family.fused_post_ffn_dual_norm_residual = lambda *a, **kw: orig_dual(*(_strip_cuda_tag(x) for x in a), **kw)
orig_router = gemma4_family.fused_gemma4_router_gate
gemma4_family.fused_gemma4_router_gate = lambda *a, **kw: orig_router(*(_strip_cuda_tag(x) for x in a), **kw)

orig_run_unit = gemma4_family.run_unit_segment
def tag_run_unit(*args, **kwargs):
    out, fell_back = orig_run_unit(*args, **kwargs)
    if out is not None and isinstance(out, torch.Tensor):
        out = out.as_subclass(_CudaLikeTensor)
    return out, fell_back

torch.cuda.make_graphed_callables = fake_capture
graphs._side_stream_warmup = lambda seg, samples: None
gemma4_family.run_unit_segment = tag_run_unit

def build_model(seed):
    torch.manual_seed(seed)
    cfg = Gemma4Config(
        text_config={{
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "moe_intermediate_size": 16,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "global_head_dim": 8,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "sliding_window": 8, "enable_moe_block": True, "num_experts": 4, "top_k_experts": 2,
            "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0, "rms_norm_eps": 1e-6,
            "use_cache": True, "_attn_implementation": "eager",
        }},
        vision_config={{
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "patch_size": 16,
        }},
    )
    m = Gemma4ForConditionalGeneration(cfg).float().train()
    with torch.no_grad():
        for name, param in m.named_parameters():
            param.normal_(1.0, 0.05) if "norm" in name or "scale" in name else param.normal_(0.0, 0.02)
    for layer in m.model.language_model.layers:
        layer.experts._perf = torch.profiler.record_function
        layer.experts.takes_sync_free_exchange = lambda num_tokens=None: num_tokens is None or num_tokens <= 4096
    return m

with tempfile.TemporaryDirectory() as tmp:
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{{tmp}}/pg_full_g4")
    try:
        mesh = init_device_mesh("cpu", (1,))
        policy = fsdp_mod.mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=False)
        fsdp_mod.set_batch_tokens(1024)

        ref_model = build_model(37)
        unit_model = build_model(37)
        for m in (ref_model, unit_model):
            gemma4_family.apply_gemma4_model_policies(m, m.config)
            fsdp_mod.apply_fsdp2_per_layer(m, mesh, policy, False, fsdp_mod.IdentityParamSet(), layers_per_unit=2)
            _apply_liger_kernel_to_instance(
                m, rope=False, cross_entropy=False, fused_linear_cross_entropy=False,
                rms_norm=False, geglu=False, layer_norm=False,
            )

        lm = unit_model.model.language_model
        if graphs.unit_fsdp_groups(list(lm.layers)) != [(0, 2), (2, 4)]:
            findings.append(f"bad_groups:{{graphs.unit_fsdp_groups(list(lm.layers))}}")
        if not all(graphs.has_only_fsdp_unit_hooks(layer) for layer in lm.layers):
            findings.append("unexpected_non_fsdp_hook")
        # Prove Gate A10 root cause: pre-unshard FSDP2 weights are DTensors, so _can_use_fused_moe_chain is False
        # before first_pre_forward runs and MUST only be checked post-unshard inside layer[start].forward.
        if not isinstance(lm.layers[0].post_attention_layernorm.weight, DTensor):
            findings.append("expected_dtensor_pre_unshard")
        if gemma4_family._can_use_fused_moe_chain(lm.layers[0], torch.zeros(1, 6, 32).as_subclass(_CudaLikeTensor)):
            findings.append("fused_chain_unexpectedly_true_pre_unshard")

        orig_embed = lm.embed_tokens.forward
        lm.embed_tokens.forward = lambda x, _f=orig_embed: _f(x).as_subclass(_CudaLikeTensor)
        # Also make ref_model run the same fused _segment_a path (unit graphs disabled) for bit-exact parity.
        ref_lm = ref_model.model.language_model
        ref_orig_embed = ref_lm.embed_tokens.forward
        ref_lm.embed_tokens.forward = lambda x, _f=ref_orig_embed: _f(x).as_subclass(_CudaLikeTensor)
        orig_run_seg = gemma4_family.run_segment
        def tag_run_seg(*args, **kwargs):
            out = orig_run_seg(*args, **kwargs)
            if isinstance(out, torch.Tensor):
                return out.as_subclass(_CudaLikeTensor)
            return out
        gemma4_family.run_segment = tag_run_seg

        torch.manual_seed(101)
        for step in range(graphs.WARMUP_CALLS + 2):
            ids = torch.randint(0, 64, (1, 6))
            labels = ids.clone()
            ref_model.zero_grad(set_to_none=True)
            unit_model.zero_grad(set_to_none=True)

            os.environ[graphs.UNIT_GRAPHS_ENV] = "0"
            ref_out = ref_model(input_ids=ids, labels=labels, use_cache=False)
            ref_out.loss.backward()

            os.environ[graphs.UNIT_GRAPHS_ENV] = "1"
            unit_out = unit_model(input_ids=ids, labels=labels, use_cache=False)
            unit_out.loss.backward()

            if not torch.equal(unit_out.loss, ref_out.loss):
                findings.append(f"loss_mismatch_step_{{step}}")
            for (n_ref, p_ref), (n_u, p_u) in zip(ref_model.named_parameters(), unit_model.named_parameters(), strict=True):
                if (p_ref.grad is None) != (p_u.grad is None):
                    findings.append(f"grad_presence_mismatch_{{n_u}}")
                elif p_ref.grad is not None and not torch.equal(p_u.grad.to_local(), p_ref.grad.to_local()):
                    findings.append(f"grad_mismatch_{{n_u}}")

            expected_unit_captures = 0 if step < graphs.WARMUP_CALLS else 2
            expected_layer_captures = 0 if step < graphs.WARMUP_CALLS else 4
            if len(unit_captured) != expected_unit_captures:
                findings.append(f"unit_captures_step_{{step}}_got_{{len(unit_captured)}}_exp_{{expected_unit_captures}}")
            if len(layer_captured) != expected_layer_captures:
                findings.append(f"layer_captures_step_{{step}}_got_{{len(layer_captured)}}_exp_{{expected_layer_captures}}")

        if graphs.captured_unit_graphs(unit_model) != 2:
            findings.append(f"captured_unit_graphs_{{graphs.captured_unit_graphs(unit_model)}}")
        if graphs.captured_segments(unit_model) != 2:
            findings.append(f"captured_segments_unit_model_{{graphs.captured_segments(unit_model)}}")
        if not any("Gemma 4 unit graphs: active (2 units x 2 layers, max_tokens=4096)" in m for m in records):
            findings.append(f"missing_active_log:{{records}}")
        if not any("Gemma 4 unit graphs: capturing 2-layer FSDP2 unit graph at (1, 6, 32)" in m for m in records):
            findings.append(f"missing_capture_log:{{records}}")
        if graphs.release_dense_graphs(unit_model) != 2:
            findings.append("release_count_mismatch")

        # Mandatory rank-0 decline logging across early-return gates (never silent).
        records.clear()
        graphs._logged.clear()
        ids_small = torch.randint(0, 64, (1, 6))
        unit_model(input_ids=ids_small)  # use_cache=True from text_config
        os.environ[graphs.UNIT_GRAPHS_ENV] = "0"
        unit_model(input_ids=ids_small, use_cache=False)
        os.environ[graphs.UNIT_GRAPHS_ENV] = "1"
        handle = lm.layers[1].register_forward_pre_hook(lambda m, a: None)
        try:
            unit_model(input_ids=ids_small, use_cache=False)
        finally:
            handle.remove()
        lm.embed_tokens.forward = orig_embed  # non-CUDA input
        unit_model(input_ids=ids_small, use_cache=False)

        for expected in (
            "Gemma 4 unit graphs: declined (use_cache=True)",
            "Gemma 4 unit graphs: declined (HALO_GEMMA4_UNIT_GRAPHS=0)",
            "Gemma 4 unit graphs: declined (a non-FSDP hook on unit layer 1",
            "Gemma 4 unit graphs: declined (non-CUDA input)",
        ):
            if not any(expected in m for m in records):
                findings.append(f"missing_decline_log:{{expected}}")
    finally:
        fsdp_mod.set_batch_tokens(None)
        dist.destroy_process_group()

print("{_REAL_FSDP2_UNIT_GRAPHS_MARKER}" + "|".join(findings))
"""


def test_real_fsdp2_full_gemma4_conditional_gen_unit_graphs_and_diagnostics():
    """End-to-end Gate A10 regression test in a clean process: real Gemma4ForConditionalGeneration +
    apply_gemma4_patches + apply_gemma4_model_policies + apply_fsdp2_per_layer (DTensor sharded weights & real
    _install_unit_hooks) + Liger instance apply engages unit graphs WITHOUT mocking _can_use_fused_moe_chain or
    unit_refusal, matches per-layer execution bit-for-bit, and logs rank-0 active + decline diagnostics."""
    pytest.importorskip("peft")
    assert probe_findings(_REAL_FSDP2_UNIT_GRAPHS_PROBE, _REAL_FSDP2_UNIT_GRAPHS_MARKER) == []


_ALLOW_NONLOCAL_SORT_MARKER = "ALLOW_NONLOCAL_SORT_FINDINGS:"
_ALLOW_NONLOCAL_SORT_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import moe_route_sort

findings = []
torch.manual_seed(77)
n_rows, top_k, n_local = 64, 8, 64
raw_ids = torch.randint(-32, 96, (n_rows, top_k), dtype=torch.long)
w_ref = torch.randn((n_rows, top_k), dtype=torch.float32, requires_grad=True)
w_tri = w_ref.detach().clone().requires_grad_(True)

n_tok, n_wt, n_eid, n_offs, n_inv = moe_route_sort._argsort_routing(raw_ids, w_ref, n_local, None, allow_nonlocal=True)
t_tok, t_wt, t_eid, t_offs, t_inv = moe_route_sort._counting_sort(raw_ids, w_tri, n_local, None, allow_nonlocal=True)
end = int(n_offs[-1].item())

if not torch.equal(t_offs, n_offs):
    findings.append("offs_mismatch")
if not torch.equal(t_tok[:end], n_tok[:end]):
    findings.append("tok_mismatch")
if not torch.equal(t_wt[:end], n_wt[:end]):
    findings.append("wt_mismatch")
if not torch.equal(t_eid[:end], n_eid[:end]):
    findings.append("eid_mismatch")
if not torch.equal(t_inv, n_inv):
    findings.append("inv_mismatch")
if int(t_eid.min().item()) < 0 or int(t_eid.max().item()) >= n_local:
    findings.append("eid_out_of_bounds")

grad_sorted = torch.randn_like(t_wt)
grad_sorted[end:] = 999.0
mask = (torch.arange(t_wt.numel()) < end).to(t_wt.dtype)
n_wt.backward(grad_sorted * mask)
t_wt.backward(grad_sorted * mask)
if not torch.equal(w_tri.grad, w_ref.grad):
    findings.append("bwd_grad_mismatch")

print("{_ALLOW_NONLOCAL_SORT_MARKER}" + "|".join(findings))
"""


def test_moe_route_sort_allow_nonlocal_parity():
    """Native allow_nonlocal=True sort keeps exact E_PAD=experts_per_rank and matches sentinel-group sort bit-for-bit
    in forward and backward on CPU and under TRITON_INTERPRET=1."""
    torch.manual_seed(77)
    n_rows, top_k, n_local = 64, 8, 64
    raw_ids = torch.randint(-32, 96, (n_rows, top_k), dtype=torch.long)
    w_ref = torch.randn((n_rows, top_k), dtype=torch.float32, requires_grad=True)
    w_new = w_ref.detach().clone().requires_grad_(True)

    # Legacy sentinel-group reference (experts_per_rank + 1 = 65 -> E_PAD = 128).
    is_local = (raw_ids >= 0) & (raw_ids < n_local)
    ref_ids = torch.where(is_local, raw_ids, torch.full_like(raw_ids, n_local))
    ref_w = torch.where(is_local, w_ref, torch.zeros_like(w_ref))
    r_tok, r_wt, r_eid, r_offs, r_inv = moe_route_sort.sort_routing_by_expert(ref_ids, ref_w, n_local + 1, None)
    r_expert_offs = r_offs[:n_local]
    end = int(r_expert_offs[-1].item())

    # Wave 6 native allow_nonlocal=True (num_local_experts = 64 -> E_PAD = 64).
    n_tok, n_wt, n_eid, n_offs, n_inv = moe_route_sort.sort_routing_by_expert(
        raw_ids, w_new, n_local, None, allow_nonlocal=True
    )

    assert torch.equal(n_offs, r_expert_offs)
    assert torch.equal(n_tok[:end], r_tok[:end])
    assert torch.equal(n_wt[:end], r_wt[:end])
    assert torch.equal(n_eid[:end], r_eid[:end])
    assert int(n_eid.min().item()) >= 0 and int(n_eid.max().item()) < n_local
    r_valid_inv = torch.sort(torch.where(r_inv < end, r_inv, n_rows * top_k), dim=1).values
    assert torch.equal(n_inv, r_valid_inv)

    grad_sorted = torch.randn_like(n_wt)
    grad_sorted[end:] = 999.0
    r_wt.backward(grad_sorted * (torch.arange(r_wt.numel()) < end).to(r_wt.dtype))
    n_wt.backward(grad_sorted * (torch.arange(n_wt.numel()) < end).to(n_wt.dtype))
    assert torch.equal(w_new.grad, w_ref.grad)
    assert torch.equal(w_new.grad[~is_local], torch.zeros_like(w_new.grad[~is_local]))
    assert probe_findings(_ALLOW_NONLOCAL_SORT_PROBE, _ALLOW_NONLOCAL_SORT_MARKER) == []


@pytest.mark.parametrize("arch", [100, 103])
def test_moe_route_sort_allow_nonlocal_ptx_blackwell_zero_spill(arch: int):
    """Compile Wave 6 E_PAD=64 allow_nonlocal counting-sort scan kernel for Blackwell sm_100/sm_103 with 0 spills."""
    target = GPUTarget("cuda", arch, 32)
    sig = {
        "hist_ptr": "*i32",
        "offs_ptr": "*i32",
        "shift_ptr": "*i32",
        "ok_ptr": "*i32",
        "n_blocks": "i32",
        "n_local": "i32",
        "n_valid": "i32",
        "allow_nonlocal": "i32",
        "E_PAD": "constexpr",
        "CHUNK": "constexpr",
    }
    compiled = triton.compile(
        ASTSource(
            fn=moe_route_sort._scan_kernel,
            signature=sig,
            constexprs={"E_PAD": 64, "CHUNK": 32},
        ),
        target=target,
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    assert "ld.local" not in ptx and "st.local" not in ptx


def test_wave6_high_vram_decoupled_caps_lpu_and_pinning(monkeypatch):
    """On >=200 GiB GPUs (B300), dense graphs + storage pinning stay capped at 4,096 (avoiding 30-pool OOM without
    expandable_segments), FSDP2 LPU=10 extends to 8,192, and Gemma 4 sync-free EP2 decouples independently to 16,384
    (leaving 4096x5 at 20,480 on DeepEP); <200 GiB keeps the 4,096 cap everywhere."""
    pytest.importorskip("peft")
    from halo.distributed import fsdp  # noqa: PLC0415
    from halo.distributed.expert_parallel import sync_free_ep2  # noqa: PLC0415
    from halo.distributed.expert_parallel.families import gemma4 as ep_gemma4  # noqa: PLC0415

    for var in (
        dg.DENSE_GRAPHS_ENV,
        dg.MAX_TOKENS_ENV,
        sync_free_ep2.EP2_SYNC_FREE_ENV,
        sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV,
        fsdp.LAYERS_PER_UNIT_ENV,
    ):
        monkeypatch.delenv(var, raising=False)

    gemma_model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4"))
    qwen_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3"))
    ep_layer = object.__new__(ep_gemma4.EPGemma4MoELayer)

    # Standard GPU / CPU (<200 GiB): preserves 4,096 cap everywhere.
    monkeypatch.setattr(dg, "is_high_vram_device", lambda device=None: False)
    monkeypatch.setattr(ep_gemma4, "is_high_vram_device", lambda device=None: False)
    monkeypatch.setattr(fsdp, "is_high_vram_device", lambda device=None: False)
    assert dg.dense_graphs_max_tokens() == 4096
    assert ep_layer.sync_free_token_cap() == 4096
    assert fsdp.small_batch_tokens() == 4096
    try:
        fsdp.set_batch_tokens(8192)
        assert fsdp.zero2_layers_per_unit() == fsdp.LAYERS_PER_UNIT
        assert not fsdp._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=8192)
    finally:
        fsdp.set_batch_tokens(None)

    # High-VRAM B300 (>=200 GiB): graphs/pinning=4,096, LPU=10=8,192, sync-free EP2=20,480 (tail-compacted >8,192).
    monkeypatch.setattr(dg, "is_high_vram_device", lambda device=None: True)
    monkeypatch.setattr(ep_gemma4, "is_high_vram_device", lambda device=None: True)
    monkeypatch.setattr(fsdp, "is_high_vram_device", lambda device=None: True)
    assert dg.dense_graphs_max_tokens() == 4096
    assert ep_layer.sync_free_token_cap() == 20480
    assert fsdp.small_batch_tokens() == 8192
    try:
        fsdp.set_batch_tokens(4096)
        assert fsdp.zero2_layers_per_unit() == fsdp.SMALL_BATCH_LAYERS_PER_UNIT
        assert fsdp._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=4096)
        assert not fsdp._should_pin_unsharded_storage(qwen_model, reshard_after_forward=False, batch_tokens=4096)

        fsdp.set_batch_tokens(8192)
        assert fsdp.zero2_layers_per_unit() == fsdp.SMALL_BATCH_LAYERS_PER_UNIT
        assert not fsdp._should_pin_unsharded_storage(gemma_model, reshard_after_forward=False, batch_tokens=8192)

        for large_tok in (16384, 20480):
            fsdp.set_batch_tokens(large_tok)
            assert fsdp.zero2_layers_per_unit() == fsdp.LAYERS_PER_UNIT
            assert not fsdp._should_pin_unsharded_storage(
                gemma_model, reshard_after_forward=False, batch_tokens=large_tok
            )

        # Explicit HALO_EP2_SYNC_FREE_TOKENS override is respected on high-VRAM GPUs too.
        monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_TOKENS_ENV, "8192")
        assert ep_layer.sync_free_token_cap() == 8192
    finally:
        fsdp.set_batch_tokens(None)


def test_sync_free_ep2_compact_tail_bit_exact_fwd_bwd(monkeypatch):
    """Tail compaction (used above 8,192 tokens on B300 to save ~56.8 GiB) trims sorted buffers to exact ``offs[-1]``
    rows and produces bit-exact forward outputs and input/weight gradients vs uncompacted sync-free EP2."""
    from halo.distributed.expert_parallel import sync_free_ep2  # noqa: PLC0415

    torch.manual_seed(2026)
    n_tok, hidden, top_k, n_local = 32, 16, 8, 64
    x_ref = torch.randn((n_tok, hidden), dtype=torch.float32, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)
    w_ref = torch.randn((n_tok, top_k), dtype=torch.float32, requires_grad=True)
    w_cmp = w_ref.detach().clone().requires_grad_(True)
    # Mix of local [0, 64) and remote [64, 128) experts (~50% local, matching EP=2).
    topk_idx = torch.randint(0, 128, (n_tok, top_k), dtype=torch.long)

    # Single-process stub for 2-rank EP collectives: duplicate input on gather, split-sum on reduce-scatter.
    monkeypatch.setattr(sync_free_ep2, "_check_equal_tokens", lambda _n, _g: None)
    monkeypatch.setattr(sync_free_ep2.dist, "get_world_size", lambda _g: 2)
    monkeypatch.setattr(sync_free_ep2, "_all_gather", lambda t, _g, _w: torch.cat([t, t], dim=0))
    monkeypatch.setattr(
        sync_free_ep2,
        "_reduce_scatter",
        lambda t, _g, _w: t[: t.shape[0] // 2] + t[t.shape[0] // 2 :],
    )

    seen_rows: list[tuple[int, int]] = []

    def fake_ffn(tokens: torch.Tensor, offs: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        seen_rows.append((int(tokens.shape[0]), int(offs[-1].item())))
        scale = (expert_ids.to(tokens.dtype) * 0.01 + 1.0).unsqueeze(-1)
        return tokens * scale

    out_ref = sync_free_ep2.sync_free_expert_exchange(
        x_ref,
        topk_idx,
        w_ref,
        group=object(),
        expert_start=0,
        experts_per_rank=n_local,
        expert_ffn=fake_ffn,
        out_dtype=torch.float32,
        max_tokens=n_tok,
        compact_tail=False,
    )
    out_cmp = sync_free_ep2.sync_free_expert_exchange(
        x_cmp,
        topk_idx,
        w_cmp,
        group=object(),
        expert_start=0,
        experts_per_rank=n_local,
        expert_ffn=fake_ffn,
        out_dtype=torch.float32,
        max_tokens=n_tok,
        compact_tail=True,
    )

    # Uncompacted sees full 2*N*K rows; compacted trims to exact offs[-1] valid rows.
    assert seen_rows[0][0] == 2 * n_tok * top_k
    assert seen_rows[1][0] == seen_rows[1][1] < 2 * n_tok * top_k
    assert torch.equal(out_cmp, out_ref)

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_cmp.backward(grad_out)
    assert torch.equal(x_cmp.grad, x_ref.grad)
    assert torch.equal(w_cmp.grad, w_ref.grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
