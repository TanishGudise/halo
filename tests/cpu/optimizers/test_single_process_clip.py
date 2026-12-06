#!/usr/bin/env python
"""The single-process clip (``HALO_SINGLE_PROCESS_CLIP``, ``GradientClippingMixin._install_single_process_clip``): a run
on one process with no wrap takes the global-norm clip, so the norm is the fused fp32 one and AdamWBF16 applies the
coefficient inside its step. The step equals clip-then-step bit for bit at that coefficient; the norm sits within bf16
rounding of torch's ``clip_grad_norm_``, whose per-gradient norms are bf16; ``0`` keeps accelerate's clip."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient
from halo.trainers.parallelism.mode_setup import ModeSetupMixin

MAX_NORM = 1.0


def _stock_clip(parameters, max_norm, norm_type=2):
    return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type)


class _OneProcessTrainer(GradientClippingMixin, ModeSetupMixin):
    """A trainer on one process: no mesh, no FSDP2, no EP, no PP, accelerate managing no wrap."""

    _accelerate_manages_wrap = False
    _pp_chain_group = None

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.accelerator = SimpleNamespace(clip_grad_norm_=_stock_clip)
        self.parallelism_config = SimpleNamespace(
            is_pp_mode=False,
            has_ep_group=False,
            is_cp_mode=False,
            is_tp_mode=False,
            needs_ep_layers=False,
            stage_world_size=1,
        )
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._ep_config = None

    def _ep_layers(self):
        return []

    def _get_sharded_expert_param_ids(self) -> set[int]:
        return set()

    def _tp_sharded_plain_param_ids(self) -> set[int]:
        return set()


def _params(dtype: torch.dtype, seed: int = 0) -> list[nn.Parameter]:
    """Shapes like a decoder's, gradients well past ``MAX_NORM`` so the clip scales."""
    generator = torch.Generator().manual_seed(seed)
    shapes = [(64, 32), (32,), (96, 32), (32, 96), (5, 7), (1,)]
    params = [nn.Parameter(torch.randn(shape, generator=generator).to(dtype)) for shape in shapes]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 2).to(dtype)
    return params


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _installed(optimizer) -> _OneProcessTrainer:
    trainer = _OneProcessTrainer(optimizer)
    trainer._wrap_for_parallel_mode()
    return trainer


def test_one_process_takes_the_global_norm_clip():
    trainer = _installed(torch.optim.SGD(_params(torch.float32), lr=1e-2))
    assert trainer.accelerator.clip_grad_norm_ is not _stock_clip


def test_the_flag_off_keeps_accelerates_clip(monkeypatch):
    monkeypatch.setenv(grad_clipping.SINGLE_PROCESS_CLIP_ENV, "0")
    trainer = _installed(torch.optim.SGD(_params(torch.float32), lr=1e-2))
    assert trainer.accelerator.clip_grad_norm_ is _stock_clip


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16), ids=("fp32", "bf16"))
def test_adamw_bf16_steps_as_clip_then_step_at_the_fp32_norm(dtype):
    """The gradients stay unscaled until the step, which then lands where an in-place clip by the same coefficient
    followed by a step lands, bit for bit."""
    params = _params(dtype)
    grads = [p.grad.clone() for p in params]
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _installed(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    want = torch.linalg.vector_norm(torch.cat([g.double().flatten() for g in grads]))
    assert abs(float(norm) - float(want)) <= 1e-6 * float(want), (float(norm), float(want))
    assert torch.equal(optimizer._grad_scale, clip_coefficient(MAX_NORM, norm).reshape(()))
    for p, g in zip(params, grads, strict=True):
        assert torch.equal(p.grad, g), "the deferred clip scaled a gradient in place"
    optimizer.step()

    reference = _params(dtype)
    for p in reference:
        p.grad.mul_(clip_coefficient(MAX_NORM, norm))
    reference_optimizer = AdamWBF16(_named(reference), lr=1e-2)
    reference_optimizer.step()
    for p, ref in zip(params, reference, strict=True):
        assert torch.equal(p.detach(), ref.detach())
        assert torch.equal(optimizer.state[p]["exp_avg"], reference_optimizer.state[ref]["exp_avg"])


def test_the_norm_matches_torchs_clip_within_its_bf16_rounding():
    """torch's ``clip_grad_norm_`` rounds each gradient's norm and their total to bf16; the fused norm stays fp32."""
    params = _params(torch.bfloat16)
    stock = [p.detach().clone().requires_grad_() for p in params]
    for s, p in zip(stock, params, strict=True):
        s.grad = p.grad.clone()
    torch_norm = torch.nn.utils.clip_grad_norm_(stock, MAX_NORM)
    norm = _installed(AdamWBF16(_named(params), lr=1e-2)).accelerator.clip_grad_norm_(params, MAX_NORM)
    assert torch_norm.dtype == torch.bfloat16 and norm.dtype == torch.float32
    assert abs(float(norm) - float(torch_norm)) <= 2**-7 * float(norm), (float(norm), float(torch_norm))


@pytest.mark.parametrize("optimizer_cls", (torch.optim.AdamW, torch.optim.SGD))
def test_another_optimizer_gets_the_in_place_pass(optimizer_cls):
    params = _params(torch.float32)
    grads = [p.grad.clone() for p in params]
    trainer = _installed(optimizer_cls(params, lr=1e-2))

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    coefficient = clip_coefficient(MAX_NORM, norm)
    for p, g in zip(params, grads, strict=True):
        torch.testing.assert_close(p.grad, g * coefficient, rtol=0, atol=0)


def test_an_optimizer_stepping_other_parameters_gets_the_in_place_pass():
    """A frozen or extra parameter makes the stepped set differ from the clipped one, so the scale cannot ride along."""
    params = _params(torch.float32)
    optimizer = AdamWBF16(_named(params[:-1]), lr=1e-2)
    trainer = _installed(optimizer)
    grads = [p.grad.clone() for p in params]

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert optimizer._grad_scale is None
    for p, g in zip(params, grads, strict=True):
        torch.testing.assert_close(p.grad, g * clip_coefficient(MAX_NORM, norm), rtol=0, atol=0)


@pytest.mark.parametrize("max_norm", (0.0, float("inf")), ids=("zero", "inf"))
def test_no_clip_threshold_returns_the_norm_and_scales_nothing(max_norm):
    """HF asks for the norm alone with ``inf`` (``max_grad_norm <= 0``)."""
    params = _params(torch.float32)
    grads = [p.grad.clone() for p in params]
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    norm = _installed(optimizer).accelerator.clip_grad_norm_(params, max_norm)
    assert float(norm) > MAX_NORM
    assert optimizer._grad_scale is None
    for p, g in zip(params, grads, strict=True):
        assert torch.equal(p.grad, g)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
