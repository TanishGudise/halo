"""The fused AdamWBF16 kernel given a power-of-two divide through its launch scale against the same kernel stepping
gradients divided in place first. Runs under ``TRITON_INTERPRET=1`` set before Triton is imported, or on CUDA."""

import math

import torch

from halo.optimizers.adamw_bf16 import (
    _MAX_TENSORS_PER_LAUNCH,
    _SR_KEY,
    _divisibility,
    _FusedUpdate,
    _launch_fused,
    _launch_tables,
)
from halo.optimizers.stochastic_rounding import sr_param_index, sr_seed_pair
from tests.common.adamw_bf16_reference import BETAS, CASE, EPS, LR, _case_tensors


def _step(tensors: list[list[torch.Tensor]], grad_scale: torch.Tensor | None, device: str) -> None:
    updates = []
    for i, (n, step, wd, _aligned) in enumerate(CASE):
        if not n:
            continue
        role_tensors = tuple(role[i] for role in tensors)
        hparams = (
            BETAS[0],
            BETAS[1],
            LR / (1.0 - BETAS[0] ** step),
            math.sqrt(1.0 - BETAS[1] ** step),
            EPS,
            1.0 - LR * wd,
            1.0 - BETAS[0],
            1.0 - BETAS[1],
        )
        seed = sr_seed_pair(_SR_KEY, step, sr_param_index(f"p{i}"))[0]
        updates.append(_FusedUpdate(role_tensors[0], role_tensors, hparams, seed, _divisibility(role_tensors)))
    by_key: dict[tuple, list[_FusedUpdate]] = {}
    for update in updates:
        by_key.setdefault(update.group_key, []).append(update)
    for live in by_key.values():
        index, hparams, num_programs = _launch_tables(live)
        _launch_fused(
            live, index.to(device), hparams.to(device), num_programs, grad_scale, None, _MAX_TENSORS_PER_LAUNCH
        )


def divided_launch_mismatches(device: str) -> list[str]:
    """Each output of a launch at ``scale / d`` over undivided gradients against a launch at ``scale`` (or none) over
    gradients divided by ``d`` in place, for the clip scale present and absent and ``d`` in 2, 4 and 8."""
    mismatches = []
    for divisor in (2, 4, 8):
        for clip in (None, 0.3):
            reference, deferred = _case_tensors(device), _case_tensors(device)
            for grad in reference[1]:
                grad.div_(divisor)
            scale = None if clip is None else torch.tensor(clip, device=device)
            unscaled = torch.ones((), device=device)
            _step(reference, scale, device)
            _step(deferred, (scale if scale is not None else unscaled) * (1.0 / divisor), device)
            for role, name in ((0, "param"), (2, "exp_avg"), (3, "exp_avg_sq")):
                for i, (want, got) in enumerate(zip(reference[role], deferred[role], strict=True)):
                    if not torch.equal(want, got):
                        mismatches.append(f"d={divisor} clip={clip} {name}[{i}]")
    return mismatches
