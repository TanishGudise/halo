#!/usr/bin/env python
"""Whole-layer CUDA graphs for dense Qwen3 (``halo/models/decoder_layer_graphs.py``) on CPU, with the capture faked by
the module it would capture: only Qwen3's decoder layers are bound; a bound model trains bit for bit as an unbound
copy through warm-up, capture and replay, keyword arguments included (the rotary tables, the varlen set); each
layer captures once per geometry; and every refusal runs the eager forward. The capture itself runs on CUDA
(``tests/gpu/models/test_qwen3_layer_graphs.py``)."""

import copy
import warnings

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models import decoder_layer_graphs as graphs

_LAYERS = 3
_SEQ = 12


def _model(**overrides) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attn_implementation="eager",
        **overrides,
    )
    return Qwen3ForCausalLM(config).train()


class _FakeCapture:
    """``make_graphed_callables`` that records its call and returns the module: a replay then runs the layer's eager
    forward through the flat inputs, so every path but the CUDA capture itself is exercised."""

    def __init__(self, fail: bool = False):
        self.calls = []
        self.fail = fail

    def __call__(self, module, samples, **kwargs):
        self.calls.append((module, samples, kwargs))
        if self.fail:
            raise RuntimeError("operation not permitted when stream is capturing")
        return module


@pytest.fixture
def fake_capture(monkeypatch):
    capture = _FakeCapture()
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    # CPU tensors stand in for the CUDA training call the graphs take.
    monkeypatch.setattr(
        graphs, "_cuda_training_call", lambda layer, hidden: layer.training and torch.is_grad_enabled()
    )
    return capture


def _batch(seed: int, seq: int = _SEQ) -> dict:
    ids = torch.randint(0, 97, (1, seq), generator=torch.Generator().manual_seed(seed))
    cu = torch.tensor([0, seq], dtype=torch.int32)
    # The row's single-document varlen set: tensors and ints, as Halo's collator adds it.
    return {
        "input_ids": ids,
        "labels": ids,
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": seq,
        "max_length_k": seq,
    }


def _train(model: nn.Module, steps: int, seq: int = _SEQ) -> tuple[list[float], list[torch.Tensor]]:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    losses = []
    for step in range(steps):
        loss = model(**_batch(step, seq), use_cache=False).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        del loss
    return losses, [p.detach().clone() for p in model.parameters()]


def test_only_qwen3_decoder_layers_are_bound(monkeypatch):
    model = _model()
    assert graphs.install_layer_graphs(model, model.config) == _LAYERS
    assert graphs.install_layer_graphs(model, model.config) == 0, "binding twice"
    other = _model()
    assert graphs.install_layer_graphs(other, type("C", (), {"model_type": "llama"})()) == 0
    monkeypatch.setenv(graphs.LAYER_GRAPHS_ENV, "0")
    assert graphs.install_layer_graphs(_model(), model.config) == 0


def test_a_bound_model_trains_bit_for_bit_as_eager_through_capture_and_replay(fake_capture):
    eager = _model()
    bound = copy.deepcopy(eager)
    assert graphs.install_layer_graphs(bound, bound.config) == _LAYERS
    steps = graphs.WARMUP_CALLS + 4
    eager_losses, eager_weights = _train(eager, steps)
    bound_losses, bound_weights = _train(bound, steps)
    assert bound_losses == eager_losses
    assert all(torch.equal(a, b) for a, b in zip(bound_weights, eager_weights, strict=True))
    # One capture per layer, after the warm-up calls, and replays from then on.
    assert len(fake_capture.calls) == _LAYERS and graphs.captured_layers(bound) == _LAYERS
    assert graphs.refusals(bound) == []
    module, samples, kwargs = fake_capture.calls[0]
    layer = bound.model.layers[0]
    assert list(module.parameters()) == list(layer.parameters())
    assert list(module.buffers()) == [] and not graphs._has_hooks(module)
    # hidden_states, then the keyword tensors by name; the ints key the graph. Only the hidden states carry a gradient.
    kinds = {name: (kind, value) for name, kind, value in module._spec}
    assert kinds["max_length_q"] == ("scalar", _SEQ) and kinds["use_cache"] == ("scalar", False)
    assert kinds["position_embeddings"] == ("tensors", 2)
    assert kinds["cu_seq_lens_q"][0] == kinds["position_ids"][0] == "tensor"
    assert [s.requires_grad for s in samples] == [True] + [False] * (len(samples) - 1)
    assert kwargs["allow_unused_input"] is True


def test_another_geometry_or_scalar_captures_on_its_own(fake_capture):
    model = _model()
    graphs.install_layer_graphs(model, model.config)
    _train(model, graphs.WARMUP_CALLS + 1)
    _train(model, graphs.WARMUP_CALLS + 1, seq=_SEQ - 4)
    assert graphs.captured_layers(model) == 2 * _LAYERS


def test_a_geometry_that_changes_every_call_drops_the_layer_to_eager(monkeypatch, fake_capture):
    """A scalar keyword argument that counts something keys a new graph every call; the cap stops the warm-up."""
    monkeypatch.setattr(graphs, "MAX_GEOMETRIES", 3)
    model = _model()
    graphs.install_layer_graphs(model, model.config)
    layer = model.model.layers[0]
    x = torch.randn(1, _SEQ, 32, requires_grad=True)
    pos = model.model.rotary_emb(x, torch.arange(_SEQ)[None])
    for count in range(5):
        layer(x, position_embeddings=pos, items=count)
    assert len(fake_capture.calls) == 0
    assert graphs.refusals(model) == ["more than 3 input geometries"]


def test_a_parameter_that_moved_drops_the_layer_to_eager(fake_capture):
    model = _model()
    graphs.install_layer_graphs(model, model.config)
    _train(model, graphs.WARMUP_CALLS + 1)
    proj = model.model.layers[1].mlp.down_proj
    proj.weight = nn.Parameter(proj.weight.detach().clone())
    _train(model, 1)
    assert graphs.refusals(model) == ["parameters moved between steps"]


def test_a_failed_capture_keeps_the_layer_eager_and_training_on(monkeypatch, fake_capture):
    fake_capture.fail = True
    eager = _model()
    bound = copy.deepcopy(eager)
    graphs.install_layer_graphs(bound, bound.config)
    steps = graphs.WARMUP_CALLS + 2
    assert _train(bound, steps)[0] == _train(eager, steps)[0]
    assert graphs.captured_layers(bound) == 0
    assert all(reason.startswith("capture failed: RuntimeError") for reason in graphs.refusals(bound))


def test_a_capture_failing_after_a_stale_accumulate_grad_says_what_to_drop(monkeypatch, fake_capture):
    """The 1x H200 gate on 76ed6da4: torch warned that an AccumulateGrad node from an earlier step was alive (the GPU
    test kept its loss), then the capture failed. The refusal names that cause."""

    def capture(module, samples, **kwargs):
        warnings.warn(
            "The AccumulateGrad node's stream does not match the stream of the node that produced it", stacklevel=2
        )
        raise RuntimeError("operation failed due to a previous error during capture")

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    bound = _model()
    graphs.install_layer_graphs(bound, bound.config)
    _train(bound, graphs.WARMUP_CALLS + 1)
    reasons = graphs.refusals(bound)
    assert reasons and all("AccumulateGrad node made before the capture was alive" in r for r in reasons)


def test_each_capture_collects_cycles_first(monkeypatch, fake_capture):
    """A graph a reference cycle holds outlives the caller's dels; the manager collects it before capturing."""
    collected = []
    monkeypatch.setattr(graphs.gc, "collect", lambda *a: collected.append(len(fake_capture.calls)) or 0)
    _captures_after_warmup(_model(), fake_capture, steps=graphs.WARMUP_CALLS + 1)
    assert collected == list(range(_LAYERS))


def _captures_after_warmup(model: nn.Module, fake_capture, *, steps: int = graphs.WARMUP_CALLS + 2) -> int:
    graphs.install_layer_graphs(model, model.config)
    _train(model, steps)
    return len(fake_capture.calls)


def test_gradient_checkpointing_runs_eager(fake_capture):
    model = _model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert _captures_after_warmup(model, fake_capture) == 0


def test_attention_dropout_runs_eager(fake_capture):
    assert _captures_after_warmup(_model(attention_dropout=0.1), fake_capture) == 0


def test_a_hook_inside_the_layer_runs_eager_and_fires(fake_capture):
    model = _model()
    fired = []
    model.model.layers[0].self_attn.register_forward_hook(lambda *args: fired.append(1))
    graphs.install_layer_graphs(model, model.config)
    _train(model, graphs.WARMUP_CALLS + 2)
    assert graphs.captured_layers(model) == _LAYERS - 1
    assert len(fired) == graphs.WARMUP_CALLS + 2


def test_a_hook_on_the_layer_itself_still_graphs(fake_capture):
    model = _model()
    fired = []
    model.model.layers[0].register_forward_hook(lambda *args: fired.append(1))
    assert _captures_after_warmup(model, fake_capture) == _LAYERS
    assert len(fired) == graphs.WARMUP_CALLS + 2


def test_a_global_hook_runs_eager(fake_capture):
    handle = nn.modules.module.register_module_forward_hook(lambda *args: None)
    try:
        assert _captures_after_warmup(_model(), fake_capture) == 0
    finally:
        handle.remove()


def test_a_cache_runs_eager_and_says_so(fake_capture, caplog):
    model = _model()
    graphs.install_layer_graphs(model, model.config)
    graphs._logged.discard("refusal:a cache")
    with caplog.at_level("INFO", logger=graphs.__name__):
        for step in range(graphs.WARMUP_CALLS + 2):
            model(**_batch(step), use_cache=True).loss.backward()
    assert len(fake_capture.calls) == 0
    assert graphs.call_refusals(model) == ["a cache"] * _LAYERS
    assert sum("runs eager for a cache" in record.message for record in caplog.records) == 1
    # A later call with no cache clears the record.
    model(**_batch(0), use_cache=False).loss.backward()
    assert graphs.call_refusals(model) == []


def test_an_fsdp2_wrapped_layer_or_more_than_one_process_runs_eager(monkeypatch, fake_capture):
    """FSDP2 re-gathers a layer's parameters between its forward and backward; an FSDPModule has unshard/reshard."""
    model = _model()
    layer = model.model.layers[0]
    layer.unshard = lambda *args: None
    layer.reshard = lambda *args: None
    assert _captures_after_warmup(model, fake_capture) == _LAYERS - 1
    monkeypatch.setattr(graphs, "get_global_world_size", lambda: 2)
    assert graphs.call_refusal(model.model.layers[1], torch.randn(1, 4, 32), (), {}) == "more than one process"


def test_more_than_the_token_cap_runs_eager(monkeypatch, fake_capture):
    monkeypatch.setattr(graphs, "MAX_TOKENS", _SEQ - 1)
    assert _captures_after_warmup(_model(), fake_capture) == 0


def test_evaluation_and_no_grad_run_eager(fake_capture):
    model = _model()
    graphs.install_layer_graphs(model, model.config)
    with torch.no_grad():
        for step in range(graphs.WARMUP_CALLS + 2):
            model(**_batch(step))
    model.eval()
    for step in range(graphs.WARMUP_CALLS + 2):
        model(**_batch(step)).loss.backward()
    assert len(fake_capture.calls) == 0


def test_the_flag_off_at_call_time_runs_eager(monkeypatch, fake_capture):
    model = _model()
    graphs.install_layer_graphs(model, model.config)
    monkeypatch.setenv(graphs.LAYER_GRAPHS_ENV, "0")
    _train(model, graphs.WARMUP_CALLS + 2)
    assert len(fake_capture.calls) == 0


def test_a_keyword_argument_a_graph_cannot_take_runs_eager(fake_capture):
    model = _model()
    graphs.install_layer_graphs(model, model.config)
    layer = model.model.layers[0]
    x = torch.randn(1, _SEQ, 32, requires_grad=True)
    for _ in range(graphs.WARMUP_CALLS + 2):
        layer(x, position_embeddings=model.model.rotary_emb(x, torch.arange(_SEQ)[None]), extra={"a": 1})
    assert len(fake_capture.calls) == 0
    assert graphs.call_refusals(model)[0].startswith("keyword arguments a graph cannot take")


def test_flatten_and_unflatten_round_trip():
    cos, sin, cu = torch.randn(2), torch.randn(2), torch.tensor([0, 4])
    kwargs = {"position_embeddings": (cos, sin), "max_length_q": 4, "cu_seq_lens_q": cu, "attention_mask": None}
    spec, tensors = graphs._flatten(kwargs)
    assert tensors == [cu, cos, sin]
    rebuilt = graphs._unflatten(spec, tensors)
    assert rebuilt.keys() == kwargs.keys() and rebuilt["position_embeddings"] == (cos, sin)
    assert rebuilt["max_length_q"] == 4 and rebuilt["attention_mask"] is None
    assert graphs._flatten({"cache": object()}) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
