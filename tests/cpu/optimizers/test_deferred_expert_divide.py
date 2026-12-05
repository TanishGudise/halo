#!/usr/bin/env python
"""The single-EP-group expert divide handed from the post-backward sweep to AdamWBF16's step (and to the clip's norm)
instead of a ``div_`` pass over every expert gradient: bit for bit divide-then-step, eager and fused, with the clip
scale present or absent, and kept in place wherever a reader of the gradients would miss it."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism import grad_sync
from halo.trainers.parallelism.grad_clipping import SCALES_DEFERRED_EXPERT_DIVIDE, GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from tests.common.repo import probe_findings

MAX_NORM = 0.5
_MARKER = "DEFERRED_DIVIDE_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.deferred_divide_reference import divided_launch_mismatches
print({_MARKER!r} + "|".join(divided_launch_mismatches("cpu")))
"""


def _params(dtype: torch.dtype, seed: int = 0, n: int = 4) -> list[nn.Parameter]:
    """Gradients well inside the normal range, where a power-of-two divide is exact."""
    generator = torch.Generator().manual_seed(seed)
    params = [nn.Parameter(torch.randn(16, 8, generator=generator).to(dtype)) for _ in range(n)]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 3).to(dtype)
    return params


def _named(params):
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _assert_same_steps(got: AdamWBF16, want: AdamWBF16) -> None:
    for p, ref in zip(got.param_groups[0]["params"], want.param_groups[0]["params"], strict=True):
        assert torch.equal(p.detach(), ref.detach())
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(got.state[p][key], want.state[ref][key]), key


def test_the_fused_kernel_takes_the_divide_through_its_scale_bit_for_bit():
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("clip", [None, 0.3], ids=["unclipped", "clipped"])
@pytest.mark.parametrize("divisor", [2, 4, 8])
def test_the_step_matches_divide_then_step(dtype, clip, divisor):
    """Half the parameters divided, beside a deferred clip scale whose bf16 rounding matters (0.3)."""
    reference_params, deferred_params = _params(dtype), _params(dtype)
    reference, deferred = AdamWBF16(_named(reference_params), lr=1e-2), AdamWBF16(_named(deferred_params), lr=1e-2)
    for p in reference_params[::2]:
        p.grad.div_(divisor)
    if clip is not None:
        reference.defer_grad_scale(torch.tensor(clip))
        deferred.defer_grad_scale(torch.tensor(clip))
    deferred.defer_grad_divide(deferred_params[::2], divisor)
    reference.step()
    deferred.step()
    _assert_same_steps(deferred, reference)
    # The divide is spent by the step that took it: fresh gradients step undivided on both sides.
    for params in (reference_params, deferred_params):
        for p, fresh in zip(params, _params(dtype, seed=1), strict=True):
            p.grad = fresh.grad
    reference.step()
    deferred.step()
    _assert_same_steps(deferred, reference)


def test_the_comparison_sees_a_missing_divide():
    reference_params, deferred_params = _params(torch.bfloat16), _params(torch.bfloat16)
    reference, deferred = AdamWBF16(_named(reference_params)), AdamWBF16(_named(deferred_params))
    for p in reference_params:
        p.grad.div_(2)
    reference.step()
    deferred.step()
    with pytest.raises(AssertionError):
        _assert_same_steps(deferred, reference)


def test_zero_grad_drops_a_pending_divide():
    optimizer = AdamWBF16(_named(_params(torch.bfloat16)))
    optimizer.defer_grad_divide(optimizer.param_groups[0]["params"], 2)
    optimizer.zero_grad()
    assert optimizer._grad_divide is None


@pytest.mark.parametrize("divisor", [0, 3, 6])
def test_a_divisor_that_is_not_a_power_of_two_is_refused(divisor):
    with pytest.raises(ValueError, match="power of two"):
        AdamWBF16(_named(_params(torch.bfloat16))).defer_grad_divide([], divisor)


def test_divided_and_undivided_gradients_never_share_a_fused_launch(monkeypatch):
    launches = []
    monkeypatch.setattr(AdamWBF16, "_fuses", lambda self, p: True)
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda device: 3)
    monkeypatch.setattr(
        adamw_bf16,
        "_fused_adam_bf16_step",
        lambda updates, scale, skip: launches.append(([id(u.param) for u in updates], scale)),
    )
    params = _params(torch.bfloat16, n=7)
    optimizer = AdamWBF16(_named(params))
    optimizer.defer_grad_scale(torch.tensor(0.25))
    divided = {id(p) for p in params[:4]}
    optimizer.defer_grad_divide(params[:4], 2)
    optimizer.step()
    assert sorted(i for ids, _ in launches for i in ids) == sorted(id(p) for p in params)
    for ids, scale in launches:
        kinds = {i in divided for i in ids}
        assert len(kinds) == 1, "a launch mixed divided and undivided gradients"
        assert scale.item() == (0.125 if kinds.pop() else 0.25)


class _Trainer(GradientSyncMixin, GradientClippingMixin):
    """One rank of a single EP group of two: the experts take the divide by 2, the rest nothing."""

    def __init__(self, params: list[nn.Parameter], experts: list[nn.Parameter], optimizer_cls=AdamWBF16):
        model = nn.Module()
        model.params = nn.ParameterList(params)
        expert_ids = {id(p) for p in experts}
        self.optimizer = optimizer_cls(_named(params), lr=1e-2)
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self.state = SimpleNamespace(global_step=0)
        self._ep_layers = lambda: [object()]
        self._ep_config = SimpleNamespace(
            runs_post_backward_sweep=True,
            sweep_reduces_across_replicas=False,
            expert_replica_group=None,
            stage_world_size=2,
            expert_tp_size=1,
            expert_tp_group=None,
            dispatch_ep_group=None,
            fp32_grad_reduce=False,
            is_deferred_dp=False,
        )
        self._get_sharded_expert_param_ids = lambda: expert_ids
        self._get_ep_param_ids = lambda: expert_ids
        self._tp_sharded_plain_param_ids = set
        self._top_level_model = lambda: model
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_chain_group = None
        self._install_ep_clip()

    def train_step(self) -> torch.Tensor:
        norm = self.accelerator.clip_grad_norm_(self.optimizer.param_groups[0]["params"], MAX_NORM)
        self.optimizer.step()
        self.state.global_step += 1
        return norm


def _run(defer: bool, monkeypatch, steps: int = 2) -> tuple[_Trainer, list[torch.Tensor]]:
    monkeypatch.setattr(grad_sync, "_DEFER_EXPERT_DIVIDE", defer)
    params = _params(torch.bfloat16, n=6)
    trainer = _Trainer(params, experts=params[:4])
    norms = []
    for step in range(steps):
        if step:
            for p, fresh in zip(params, _params(torch.bfloat16, seed=step, n=6), strict=True):
                p.grad = fresh.grad
        norms.append(trainer.train_step())
    return trainer, norms


def test_sweep_clip_and_step_match_the_in_place_divide(monkeypatch):
    """The norm (so the clip coefficient) and every weight and moment, over two steps."""
    deferred, deferred_norms = _run(True, monkeypatch)
    in_place, in_place_norms = _run(False, monkeypatch)
    for got, want in zip(deferred_norms, in_place_norms, strict=True):
        assert torch.equal(got, want)
    _assert_same_steps(deferred.optimizer, in_place.optimizer)


def test_the_sweep_leaves_the_expert_gradients_to_the_step(monkeypatch):
    monkeypatch.setattr(grad_sync, "_DEFER_EXPERT_DIVIDE", True)
    params = _params(torch.bfloat16, n=3)
    before = [p.grad.clone() for p in params]
    trainer = _Trainer(params, experts=params[:2])
    trainer._run_deferred_grad_sweep()
    assert all(torch.equal(p.grad, b) for p, b in zip(params, before, strict=True))
    assert trainer.optimizer._grad_divide == (frozenset(id(p) for p in params[:2]), 2)
    assert trainer._deferred_expert_divisor() == 2
    trainer.state.global_step += 1
    assert trainer._deferred_expert_divisor() is None, "a divide marked for one step leaked into the next"


def _expert_grads_after_sweep(trainer: _Trainer, experts: list[nn.Parameter]) -> list[torch.Tensor]:
    trainer._run_deferred_grad_sweep()
    return [p.grad for p in experts]


@pytest.mark.parametrize(
    "case", ["flag_off", "optimizer_without_deferral", "odd_divisor", "clip_unaware", "expert_outside_optimizer"]
)
def test_the_divide_stays_in_place_where_a_reader_would_miss_it(case, monkeypatch):
    monkeypatch.setattr(grad_sync, "_DEFER_EXPERT_DIVIDE", case != "flag_off")
    params = _params(torch.float32, n=3)
    experts = params[:2]
    expected = [p.grad / (3 if case == "odd_divisor" else 2) for p in experts]
    optimizer_cls = torch.optim.AdamW if case == "optimizer_without_deferral" else AdamWBF16
    trainer = _Trainer(params, experts, optimizer_cls=optimizer_cls)
    if case == "odd_divisor":
        trainer._ep_config.stage_world_size = 3
    if case == "clip_unaware":
        trainer.accelerator.clip_grad_norm_ = lambda *args, **kwargs: None
    if case == "expert_outside_optimizer":
        trainer.optimizer = AdamWBF16(_named(params[1:]), lr=1e-2)
    got = _expert_grads_after_sweep(trainer, experts)
    for g, e in zip(got, expected, strict=True):
        torch.testing.assert_close(g, e, rtol=0, atol=0)
    assert trainer._deferred_expert_divisor() is None
    assert getattr(trainer.optimizer, "_grad_divide", None) is None


def test_only_the_global_norm_clip_claims_the_expert_divide():
    params = _params(torch.bfloat16, n=2)
    trainer = _Trainer(params, experts=params[:1])
    assert getattr(trainer.accelerator.clip_grad_norm_, SCALES_DEFERRED_EXPERT_DIVIDE, False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
