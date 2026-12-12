#!/usr/bin/env python
"""The trainer skips its per-step ``model.train()`` only when the call is a no-op (``halo/trainers/loop/train_mode.py``):
every module already training and every ``train`` in the tree torch's or transformers' own."""

from __future__ import annotations

import pytest
import torch.nn as nn

from halo.trainers.loop.train_mode import skipping_noop_train, train_call_is_noop
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def _tree() -> nn.Module:
    return nn.Sequential(nn.Linear(2, 2), nn.Sequential(nn.Dropout(0.1), nn.Linear(2, 2))).train()


def test_a_model_already_training_skips_the_walk_and_returns_itself():
    model = _tree()
    assert train_call_is_noop(model)
    with skipping_noop_train(model):
        assert "train" in vars(model)
        model[1][0].training = False  # a flip after entry stays: the call no longer walks
        assert model.train() is model
        assert model[1][0].training is False
    assert "train" not in vars(model)
    model.train()
    assert model[1][0].training is True


def test_a_module_out_of_mode_runs_the_walk():
    model = _tree()
    model[1][0].eval()
    assert not train_call_is_noop(model)
    with skipping_noop_train(model):
        assert "train" not in vars(model)
        model.train()
    assert all(module.training for module in model.modules())


def test_a_train_override_with_its_own_effect_runs_the_walk():
    class Counting(nn.Linear):
        calls = 0

        def train(self, mode: bool = True):
            Counting.calls += 1
            return super().train(mode)

    model = nn.Sequential(nn.Linear(2, 2), Counting(2, 2)).train()
    Counting.calls = 0
    assert not train_call_is_noop(model)
    with skipping_noop_train(model):
        model.train()
    assert Counting.calls == 1


def test_eval_inside_still_runs():
    model = _tree()
    with skipping_noop_train(model):
        model.train(False)
        assert not any(module.training for module in model.modules())
    with skipping_noop_train(model):
        assert "train" not in vars(model)  # not a no-op now: the next call walks


def test_anything_but_a_module_passes_through():
    stand_in = object()
    with skipping_noop_train(stand_in):
        pass


def test_a_transformers_model_counts_as_on_change_only():
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    assert train_call_is_noop(model)
    assert not train_call_is_noop(model, mode=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
