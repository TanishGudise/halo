#!/usr/bin/env python
"""Budgeted checkpointing: the layer count a forward's tokens fit, the flags it holds only through the forward, the
runs it leaves alone, and a step with some layers uncheckpointed landing on full checkpointing's bits."""

import copy
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models import budgeted_checkpointing as bc
from halo.models.budgeted_checkpointing import CheckpointBudget, budget_refusals, layer_saved_bytes_per_token

GIB = 2**30


def _tiny(**overrides):
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        attn_implementation="sdpa",
        **overrides,
    )
    return Qwen3ForCausalLM(config).train()


def _budget(model, budget_bytes=100 * GIB, layer_bytes=1000):
    return CheckpointBudget(
        layers=tuple(model.model.layers),
        layer_bytes_per_token=layer_bytes,
        budget_bytes=budget_bytes,
        gradient_bytes=0,
    )


def _args(**overrides):
    fields = {
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "gradient_checkpointing_plan": "off",
        "torch_compile": False,
    }
    return types.SimpleNamespace(**{**fields, **overrides})


def test_qwen3_4b_layer_price():
    """4 x 2,560 + 3 x 4,096 + 3 x 1,024 + 3 x 9,728 elements at 2 bytes, with the 1.25 margin."""
    config = Qwen3Config(
        hidden_size=2560, intermediate_size=9728, num_attention_heads=32, num_key_value_heads=8, head_dim=128
    )
    assert layer_saved_bytes_per_token(config) == 54_784 * 2 * 5 // 4


def test_count_follows_the_room_left():
    budget = _budget(_tiny(), budget_bytes=20 * GIB, layer_bytes=GIB // 1000)
    # Room = 20 GiB - allocated - (transient + one replayed layer + 4 GiB); each layer costs `tokens` MiB-ish.
    assert budget.uncheckpointed_count(1000, 0, 0) == 4
    assert budget.uncheckpointed_count(1000, 0, 13 * GIB) == 2
    assert budget.uncheckpointed_count(1000, 0, 16 * GIB) == 0
    assert budget.uncheckpointed_count(1000, 20 * GIB, 0) == 0
    assert budget.uncheckpointed_count(0, 0, 0) == 0


def test_flags_hold_only_through_the_forward(monkeypatch):
    model = _tiny()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.model.layers[3].gradient_checkpointing = False
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    budget = _budget(model, budget_bytes=6 * GIB, layer_bytes=GIB // 64)
    with budget.forward(64, 0) as count:
        assert count == 1
        assert [layer.gradient_checkpointing for layer in model.model.layers] == [False, True, True, False]
    assert [layer.gradient_checkpointing for layer in model.model.layers] == [True, True, True, False]


def test_partly_uncheckpointed_step_lands_on_full_checkpointings_bits(monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    base = _tiny().to(torch.bfloat16)
    ids = torch.randint(0, 128, (2, 48), generator=torch.Generator().manual_seed(1))
    grads = {}
    for name, layer_bytes in (("full", 10**15), ("partial", int(1.25 * GIB) // 96), ("none", 1)):
        model = copy.deepcopy(base)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        with _budget(model, budget_bytes=8 * GIB, layer_bytes=layer_bytes).forward(ids.numel(), 0) as count:
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        grads[name] = (count, loss.detach(), [p.grad for p in model.parameters()])
    assert [grads[name][0] for name in ("full", "partial", "none")] == [0, 2, 4]
    for name in ("partial", "none"):
        assert torch.equal(grads[name][1], grads["full"][1])
        assert all(torch.equal(a, b) for a, b in zip(grads[name][2], grads["full"][2], strict=True))


def test_refusals_name_each_reason(monkeypatch):
    model = _tiny()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert budget_refusals(model, _args()) == []
    explicit = budget_refusals(model, _args(gradient_checkpointing_kwargs={"every_n_layers": 2}))
    assert any("every_n_layers" in reason for reason in explicit)
    assert any("plan" in reason for reason in budget_refusals(model, _args(gradient_checkpointing_plan="auto")))
    assert any("off" in reason for reason in budget_refusals(model, _args(gradient_checkpointing=False)))
    monkeypatch.setattr(bc, "get_global_world_size", lambda: 2)
    assert any("more than one process" in reason for reason in budget_refusals(model, _args()))


def test_env_switch_and_routed_experts_refuse(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv(bc.BUDGETED_CHECKPOINTING_ENV, "0")
    assert budget_refusals(_tiny(), _args()) == [f"{bc.BUDGETED_CHECKPOINTING_ENV}=0"]
    monkeypatch.delenv(bc.BUDGETED_CHECKPOINTING_ENV)
    moe = _tiny()
    moe.config.num_experts = 8
    assert any("routed experts" in reason for reason in budget_refusals(moe, _args()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
