"""The fused fp32 AdamWBF16 step against the eager one, both through ``AdamWBF16.step`` (``use_triton`` on and off). On
CUDA the two match bit for bit. Under ``TRITON_INTERPRET=1`` on CPU the interpreter rounds ``tl.fma``'s product apart
from its sum, so the fused step matches bit for bit only where every fused product is exact (:data:`EXACT`), and
within :data:`INTERPRETER_ULPS` of each tensor's largest magnitude elsewhere."""

import copy
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from halo.optimizers.adamw_bf16 import AdamWBF16

# (element count, storage offset of the param and of its grad, group). Empty, one-element, sub-block, block-boundary,
# multi-block and multi-program tensors; the odd offsets take the launch's unaligned specializations.
SHAPES = (
    (0, 0, 0, 0),
    (1, 1, 3, 1),
    (3, 0, 1, 0),
    (17, 0, 0, 1),
    (1023, 1, 1, 0),
    (1024, 0, 0, 0),
    (1025, 0, 2, 1),
    (4099, 3, 0, 0),
    (2 * 1024 + 7, 0, 0, 1),
    ((2 * 16 + 3) * 1024 + 5, 0, 0, 0),
)
# Its grad is absent on odd steps, so its step count runs ahead of the steps it takes.
INTERMITTENT = 3
STEPS = 6
SCALED_STEPS = (2, 5)
# Armed with a True flag: the step must write nothing.
SKIPPED_STEPS = (4,)
# Armed with a False flag: the step must write as unflagged.
ARMED_STEPS = (3,)
# Every fused product exact, so an FMA and its unfused pair round alike: no momentum (beta 0, so the bias corrections
# are 1 and the step size is lr, a power of two), 7-bit gradients (squares fit 24 bits) and a power-of-two clip scale.
EXACT = {"lr": 2.0**-4, "betas": (0.0, 0.0), "eps": 2.0**-10, "weight_decay": (0.5, 0.0), "scale": 0.5}
REALISTIC = {"lr": 1e-2, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": (0.1, 0.0), "scale": 0.3}
# The interpreter's two roundings per tl.fma, compounded over STEPS; a wrong row, formula or offset is off by far more.
INTERPRETER_ULPS = 64


class CudaParameter(nn.Parameter):
    """A CPU parameter routed as a CUDA one, so the interpreter runs the fused launch."""

    @property
    def is_cuda(self) -> bool:
        return True


def _params(device: str, parameter_cls: type[nn.Parameter]) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(0)
    params = []
    for n, offset, _, _ in SHAPES:
        storage = torch.randn(n + offset, generator=generator).to(device)
        params.append(parameter_cls(storage[offset:]))
    return params


def _groups(params: Sequence[nn.Parameter], config: dict, betas_second: tuple[float, float]) -> list[dict]:
    """Group 0 decays; group 1 does not, on its own betas and lr."""
    decay, no_decay = config["weight_decay"]
    members = [[i for i, shape in enumerate(SHAPES) if shape[3] == group] for group in (0, 1)]
    return [
        {
            "params": [params[i] for i in members[0]],
            "param_names": [f"p{i}" for i in members[0]],
            "weight_decay": decay,
        },
        {
            "params": [params[i] for i in members[1]],
            "param_names": [f"p{i}" for i in members[1]],
            "weight_decay": no_decay,
            "betas": betas_second,
            "lr": config["lr"] * 2.0,
        },
    ]


def _grads(step: int, device: str, exact: bool) -> list[Tensor | None]:
    generator = torch.Generator().manual_seed(100 + step)
    grads = []
    for i, (n, _, offset, _) in enumerate(SHAPES):
        if i == INTERMITTENT and step % 2:
            grads.append(None)
            continue
        if exact:
            values = torch.randint(-64, 65, (n + offset,), generator=generator).float() / 256.0
        else:
            values = torch.randn(n + offset, generator=generator)
        grads.append(values.to(device)[offset:])
    return grads


def _bits(t: Tensor) -> Tensor:
    return t.detach().contiguous().view(torch.int32)


def _ulps(expected: Tensor, got: Tensor) -> float:
    """Largest difference in units in the last place of the tensor's largest magnitude: per element it would blow up
    where the step cancels the weight."""
    if not expected.numel():
        return 0.0
    scale = expected.detach().abs().max().item()
    return (got.detach() - expected.detach()).abs().max().item() / max(scale * 2.0**-23, 2.0**-149)


def _differences(expected: Sequence[Tensor], got: Sequence[Tensor], what: str, max_ulps: int) -> list[str]:
    found = []
    for i, (e, g) in enumerate(zip(expected, got, strict=True)):
        if max_ulps == 0:
            if not torch.equal(_bits(e), _bits(g)):
                found.append(f"{what}[{i}] ({SHAPES[i][0]} elements) differs in bits")
        elif (ulps := _ulps(e, g)) > max_ulps:
            found.append(f"{what}[{i}] ({SHAPES[i][0]} elements) is {ulps:.1f} ulps off")
    return found


def _state(optimizer: AdamWBF16, params: Sequence[nn.Parameter], key: str) -> list[Tensor]:
    return [optimizer.state[p][key] if p in optimizer.state else torch.zeros_like(p) for p in params]


def fp32_step_mismatches(
    device: str, *, exact: bool, max_ulps: int = 0, parameter_cls: type[nn.Parameter] = nn.Parameter
) -> list[str]:
    """Step :data:`SHAPES` :data:`STEPS` times through the fused and the eager fp32 step, naming each param or moment
    further than ``max_ulps`` apart, each write on a skipped step, and a param that never moved."""
    config = EXACT if exact else REALISTIC
    betas_second = (0.0, 0.0) if exact else (0.8, 0.99)
    fused_params, eager_params = _params(device, parameter_cls), _params(device, parameter_cls)
    initial = [p.detach().clone() for p in fused_params]
    kwargs = {"lr": config["lr"], "betas": config["betas"], "eps": config["eps"]}
    fused = AdamWBF16(_groups(fused_params, config, betas_second), **kwargs)
    eager = AdamWBF16(_groups(eager_params, config, betas_second), use_triton=False, **kwargs)
    found = []
    for step in range(1, STEPS + 1):
        grads = _grads(step, device, exact)
        for params in (fused_params, eager_params):
            for p, grad in zip(params, grads, strict=True):
                p.grad = None if grad is None else grad.clone()
        skipped = step in SKIPPED_STEPS
        for optimizer in (fused, eager):
            if step in SCALED_STEPS:
                optimizer.defer_grad_scale(torch.tensor(config["scale"], device=device))
            if skipped or step in ARMED_STEPS:
                optimizer.skip_next_step_if(torch.tensor(skipped, device=device))
        before = [[t.clone() for t in _state(fused, fused_params, key)] for key in ("exp_avg", "exp_avg_sq")]
        weights = [p.detach().clone() for p in fused_params]
        state_before = copy.deepcopy(fused.state_dict()) if skipped else None
        fused.step()
        eager.step()
        if skipped:
            found += _differences(weights, fused_params, f"skipped step {step} param", 0)
            for key, values in zip(("exp_avg", "exp_avg_sq"), before, strict=True):
                found += _differences(values, _state(fused, fused_params, key), f"skipped step {step} {key}", 0)
        for optimizer in (fused, eager):
            if skipped or step in ARMED_STEPS:
                optimizer.settle_step(skipped=skipped)
        if skipped and fused.state_dict()["state"].keys() != state_before["state"].keys():
            found.append(f"skipped step {step}: settling left other params with state")
        found += _differences(eager_params, fused_params, f"step {step} param", max_ulps)
        for key in ("exp_avg", "exp_avg_sq"):
            found += _differences(
                _state(eager, eager_params, key), _state(fused, fused_params, key), f"step {step} {key}", max_ulps
            )
    unmoved = [
        i for i, (p, p0) in enumerate(zip(fused_params, initial, strict=True)) if p.numel() and torch.equal(p, p0)
    ]
    if unmoved:
        found.append(f"params {unmoved} never moved, so their match proves nothing")
    return found
