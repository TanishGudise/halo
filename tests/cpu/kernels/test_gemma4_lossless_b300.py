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
    fwd_n2, bwd_n2 = fsdp_mod._install_fsdp_prefetch(root2, embed2, units, layers2, splits)
    assert fwd_n2 == 0 and bwd_n2 == 2
    assert root2.fwd_prefetch == [] and embed2.fwd_prefetch == []
    assert layers2[2].bwd_prefetch == [layers2[0]] and layers2[0].bwd_prefetch == [embed2]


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

    # EPGemma4MoELayer auto-enables sync-free EP2 at <=1024 tokens unless HALO_EP2_SYNC_FREE=0.
    monkeypatch.delenv(sync_free_ep2.EP2_SYNC_FREE_ENV, raising=False)
    monkeypatch.setenv(fsg.FULL_STEP_GRAPH_ENV, "1")
    monkeypatch.setattr(sync_free_ep2, "_check_equal_tokens", lambda n, group: None)
    dummy_ep = object.__new__(EPGemma4MoELayer)
    dummy_ep.ep_size = 2
    dummy_ep.expert_tp_size = 1
    dummy_ep._use_grouped_mm = True
    dummy_ep.dispatcher = SimpleNamespace(dispatch_group=None)
    assert dummy_ep.takes_sync_free_exchange(1024) is True
    assert dummy_ep.takes_sync_free_exchange(2048) is False

    # Explicit HALO_EP2_SYNC_FREE=0 overrides auto-enable.
    monkeypatch.setenv(sync_free_ep2.EP2_SYNC_FREE_ENV, "0")
    assert dummy_ep.takes_sync_free_exchange(1024) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
