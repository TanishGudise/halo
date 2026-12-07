#!/usr/bin/env python
"""``sweep_ep_grads`` (``tests/common/ep_reference.py``), the trainer's post-backward EP sweep for GPU tests with no
trainer, runs the single-group expert sweep through to the in-place divide: Gate A's EP2 test died in it on
``_defer_expert_divide``, which the stand-in trainer lacked."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from tests.common import ep_reference


class _Layer(nn.Module):
    def __init__(self, ep_config):
        super().__init__()
        self.ep_config = ep_config
        self.expert = nn.Parameter(torch.zeros(2, 2))

    def expert_named_params(self):
        return [("expert", self.expert)]


@pytest.mark.parametrize("has_grad", [True, False], ids=["tokens", "zero_tokens"])
def test_the_single_group_sweep_divides_the_expert_gradients_in_place(has_grad):
    config = SimpleNamespace(
        sweep_reduces_across_replicas=False,
        runs_post_backward_sweep=True,
        expert_replica_group=None,
        stage_world_size=2,
        expert_tp_size=1,
        fp32_grad_reduce=False,
    )
    layer = _Layer(config)
    layer.expert.grad = torch.full((2, 2), 8.0) if has_grad else None
    with patch.object(ep_reference, "ep_layers", return_value=[layer]):
        ep_reference.sweep_ep_grads(layer)
    if has_grad:
        assert torch.equal(layer.expert.grad, torch.full((2, 2), 4.0)), layer.expert.grad
    else:
        assert layer.expert.grad is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
