#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU as a fused GLU combine: its eager form is upstream's module to the bit, the kernel's
forward and backward formulas reproduce the float64 autograd of that form, the interpreted kernel reproduces those
formulas, the combine hands the kernel its two caps, and the Inkling 2 EP layers latch it once the module computes the
eager form. The compiled kernel runs in `tests/gpu/kernels/test_fused_glu.py`."""

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, softcapped_swiglu_mul_eager
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

# Inkling 2's `mlp_gate_softcap` and `mlp_up_softcap`.
GATE_CAP, UP_CAP = 4.0, 25.0
_MODULES = (inkling2_modeling.Inkling2SoftcappedSwiGLU, inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU)
_INTERPRETED_MARKER = "SOFTCAPPED_SWIGLU_INTERPRETED_MISMATCHES:"
_INTERPRETED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_softcapped_swiglu import interpreted_kernel_mismatches
print({_INTERPRETED_MARKER!r} + "|".join(interpreted_kernel_mismatches()))
"""


def _grid() -> tuple[torch.Tensor, torch.Tensor]:
    """Both tails of both caps, zero and near-zero, every gate against every up."""
    values = torch.tensor(
        [-90.0, -30.0, -25.0, -9.0, -4.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 4.0, 9.0, 25.0, 30.0, 90.0], dtype=torch.float64
    )
    return values.repeat_interleave(values.numel()), values.repeat(values.numel())


def _module(cls):
    config = type("Config", (), {"mlp_gate_softcap": GATE_CAP, "mlp_up_softcap": UP_CAP})()
    return cls(config)


def _kernel_math(gate, up, dout):
    """The kernel's formulas in float64, written apart from the eager form they are checked against."""
    tanh_gate, tanh_up = torch.tanh(gate / GATE_CAP), torch.tanh(up / UP_CAP)
    capped_gate, capped_up, sigmoid = tanh_gate * GATE_CAP, tanh_up * UP_CAP, torch.sigmoid(gate)
    out = capped_gate * sigmoid * capped_up
    dgate = dout * capped_up * ((1.0 - tanh_gate * tanh_gate) * sigmoid + capped_gate * sigmoid * (1.0 - sigmoid))
    dup = dout * capped_gate * sigmoid * (1.0 - tanh_up * tanh_up)
    return out, dgate, dup


@pytest.mark.parametrize("cls", _MODULES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_the_eager_form_is_upstreams_module_bit_for_bit(cls, dtype):
    gate, up = (t.to(dtype) for t in _grid())
    torch.testing.assert_close(
        softcapped_swiglu_mul_eager(gate, up, GATE_CAP, UP_CAP), _module(cls)(gate, up), rtol=0, atol=0
    )


def test_the_kernel_formulas_reproduce_the_float64_autograd_of_the_eager_form():
    gate, up = _grid()
    dout = torch.linspace(-1.0, 1.0, gate.numel(), dtype=torch.float64)
    out, dgate, dup = _kernel_math(gate, up, dout)
    eager_gate, eager_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    eager_out = (torch.tanh(eager_gate / GATE_CAP) * GATE_CAP) * torch.sigmoid(eager_gate)
    eager_out = eager_out * (torch.tanh(eager_up / UP_CAP) * UP_CAP)
    (eager_out * dout).sum().backward()
    torch.testing.assert_close(out, eager_out.detach(), rtol=0, atol=1e-12)
    torch.testing.assert_close(dgate, eager_gate.grad, rtol=0, atol=1e-12)
    torch.testing.assert_close(dup, eager_up.grad, rtol=0, atol=1e-12)


class _RecordedKernel:
    def __init__(self):
        self.calls: list[GluCombine] = []

    def apply(self, *args):
        *tensors, combine = args
        self.calls.append(combine)
        gate, up = tensors if len(tensors) == 2 else tensors[0].chunk(2, dim=-1)
        return _kernel_math(gate.as_subclass(torch.Tensor), up.as_subclass(torch.Tensor), torch.ones_like(gate))[0]


def test_the_combine_hands_the_kernel_its_two_caps_in_both_forms(monkeypatch):
    """A combine keyed to another activation still returns a plausible tensor; only this tuple says which ran."""
    separate, packed = _RecordedKernel(), _RecordedKernel()
    monkeypatch.setattr(fused_glu, "_FusedGLU", separate)
    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", packed)
    # fp32, the precision the eager form computes in: on a float64 grid it would round to fp32 where the recorded
    # kernel's float64 math does not, a gap of up to 6e-6 that says nothing about which combine ran.
    gate, up = (t.float() for t in _grid())
    combine = GluCombine.softcapped_swiglu(GATE_CAP, UP_CAP)
    expected = GluCombine(fused_glu._SOFTCAPPED_SWIGLU, alpha=GATE_CAP, limit=UP_CAP)
    got = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    got_packed = combine.packed(torch.cat([gate, up], dim=-1).as_subclass(CudaLike))
    assert separate.calls == packed.calls == [expected]
    assert combine.name == "softcapped_swiglu"
    reference = softcapped_swiglu_mul_eager(gate, up, GATE_CAP, UP_CAP)
    torch.testing.assert_close(got, reference, rtol=0, atol=0)
    torch.testing.assert_close(got_packed, reference, rtol=0, atol=0)


def test_off_cuda_the_combine_is_the_eager_form():
    gate, up = (t.to(torch.bfloat16) for t in _grid())
    got = GluCombine.softcapped_swiglu(GATE_CAP, UP_CAP)(gate, up)
    assert torch.equal(got, softcapped_swiglu_mul_eager(gate, up, GATE_CAP, UP_CAP))


def _adopted(act_fn) -> EPInkling2MoELayer:
    layer = EPInkling2MoELayer.__new__(EPInkling2MoELayer)
    torch.nn.Module.__init__(layer)
    experts = torch.nn.Module()
    experts.act_fn = act_fn
    layer._adopt_expert_compute(None, experts)
    return layer


@pytest.mark.parametrize("cls", _MODULES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("caps", [(GATE_CAP, UP_CAP), (3.0, 20.0)], ids=["release caps", "other caps"])
def test_the_ep_layer_latches_the_combine_at_the_modules_own_caps(cls, caps):
    config = type("Config", (), {"mlp_gate_softcap": caps[0], "mlp_up_softcap": caps[1]})()
    assert _adopted(cls(config))._fused_glu_mul == GluCombine.softcapped_swiglu(*caps)


def test_the_ep_layer_refuses_an_activation_with_no_caps():
    with pytest.raises(TypeError, match="names no gate_softcap.softcap"):
        _adopted(torch.nn.SiLU())


class _ClampedInsteadOfCapped(inkling2_modeling.Inkling2SoftcappedSwiGLU):
    """Holds the caps but clamps where the release softcaps: the probe, not the class, must catch it."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return gate.clamp(-GATE_CAP, GATE_CAP) * torch.sigmoid(gate) * up.clamp(-UP_CAP, UP_CAP)


def test_the_ep_layer_refuses_an_activation_computing_another_function_at_its_caps():
    with pytest.raises(TypeError, match="is not the softcapped SwiGLU"):
        _adopted(_module(_ClampedInsteadOfCapped))


# The largest absolute error of an fp32 tanh near |tanh| = 1, past the gate cap: _interpreter_tanh is off by up to
# 8.6e-8 there and torch's fp32 tanh by 5.1e-8, against float64 on this probe's draw.
_TANH_ABS_ERR = 1e-7


@triton.jit
def _interpreter_tanh(x):
    """tanh for Triton's interpreter, whose libdevice ``tanh`` returns None: odd, through ``exp(-2|x|)``, which stays
    finite at every input."""
    e = tl.exp(-2.0 * tl.abs(x))
    magnitude = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0, magnitude, -magnitude)


def interpreted_kernel_mismatches() -> list[str]:
    """The Triton forward and backward under the interpreter, in fp32, against the float64 formulas; ragged rows and
    width, both tails of both caps. Call with ``TRITON_INTERPRET=1`` set before ``fused_glu`` is imported. The kernel's
    ``tanh`` is swapped for :func:`_interpreter_tanh`, so this checks the kernel's formulas, masks and strides; the
    compiled kernel's libdevice ``tanh`` is held to the eager form in ``tests/gpu/kernels/test_fused_glu.py``."""
    fused_glu.tanh = _interpreter_tanh
    generator = torch.Generator().manual_seed(0)
    gate = torch.randn(37, 40, generator=generator, dtype=torch.float64) * 12
    up = torch.randn(37, 40, generator=generator, dtype=torch.float64) * 40
    dout = torch.randn(37, 40, generator=generator, dtype=torch.float64)
    found = []
    if not ((gate.abs() > GATE_CAP).any() and (up.abs() > UP_CAP).any()):
        found.append("the draw reaches neither cap's tail")
    combine = GluCombine.softcapped_swiglu(GATE_CAP, UP_CAP)
    out = fused_glu._glu_forward(gate.float(), up.float(), combine)
    dgate, dup = torch.empty_like(gate.float()), torch.empty_like(up.float())
    fused_glu._glu_backward(gate.float(), up.float(), dout.float(), dgate, dup, combine)
    # dgate carries 1 - tanh(gate / cap)^2, which cancels toward 0 past the gate cap: an fp32 tanh off by
    # _TANH_ABS_ERR, then squared and subtracted from 1 (two roundings of u = eps / 2 near 1), leaves it off by up to
    # 2 * _TANH_ABS_ERR + 2u, and the capped up's own error adds _TANH_ABS_ERR at the bracket's peak (under 1). Both
    # scale by |dout| * UP_CAP. At this draw that bound is 3.8e-5; the fp32 formulas reach 1.5e-5 with this tanh and
    # 1.0e-5 with torch's, while a wrong term is off by O(1).
    unit_roundoff = torch.finfo(torch.float32).eps / 2
    dgate_bound = dout.abs().max().item() * UP_CAP * (3 * _TANH_ABS_ERR + 2 * unit_roundoff)
    bounds = {"out": 1e-5, "dgate": dgate_bound, "dup": 1e-5}
    for name, got, expected in zip(
        ("out", "dgate", "dup"), (out, dgate, dup), _kernel_math(gate, up, dout), strict=True
    ):
        gap = ((got.double() - expected).abs() / expected.abs().clamp(min=1.0)).max().item()
        if not gap <= bounds[name]:
            found.append(f"{name}: {gap:.2e} over {bounds[name]:.1e}")
    return found


def test_the_interpreted_kernel_matches_the_float64_formulas():
    """A fresh process, as ``TRITON_INTERPRET`` is read when the kernel is defined."""
    assert probe_findings(_INTERPRETED_PROBE, _INTERPRETED_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
