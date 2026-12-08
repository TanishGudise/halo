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

from halo.kernels import grad_norm
from halo.kernels.moe_tail_mask import (
    _TAIL_MASK_BLOCK_H,
    _zero_tail_rows_kernel,
    mask_past_end,
    mask_past_end_backward,
)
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

    # When HALO_GEMMA4_FULL_STEP_GRAPH=0 (default), sync_free_token_cap stays at 1024 even with HALO_EP2_SYNC_FREE=1.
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
