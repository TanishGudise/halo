"""CPU unit tests for M2 unified shared-pool Gemma 4 decoder CUDA graphs under Replicated Non-Expert DDP."""

from __future__ import annotations

import torch
import torch.nn as nn

import halo.models.families.gemma4_dense_graphs as gdg


class _FakeLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.experts = nn.Module()
        self.experts.weight = nn.Parameter(torch.randn(dim, dim) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) + x @ self.experts.weight


class _FakeNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class _FakeTextModel(nn.Module):
    def __init__(self, n_layers: int = 6, dim: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_FakeLayer(dim) for _ in range(n_layers)])
        self.norm = _FakeNorm(dim)


def _reset_unified_globals(monkeypatch) -> None:
    monkeypatch.setattr(gdg, "_unified_capture_failed", None)
    monkeypatch.setattr(gdg, "_logged", set())


def test_unified_chunk_spans_and_high_vram_max_tokens(monkeypatch) -> None:
    assert gdg.unified_chunk_spans(30, 3) == [(0, 10), (10, 20), (20, 30)]
    assert gdg.unified_chunk_spans(30, 1) == [(0, 30)]
    assert gdg.unified_chunk_spans(7, 3) == [(0, 3), (3, 5), (5, 7)]
    assert gdg.unified_chunk_spans(2, 5) == [(0, 1), (1, 2)]

    monkeypatch.delenv(gdg.MAX_TOKENS_ENV, raising=False)
    monkeypatch.setattr(gdg, "is_high_vram_device", lambda _dev=None: True)
    assert gdg.unified_graph_max_tokens() == 4096

    monkeypatch.setattr(gdg, "is_high_vram_device", lambda _dev=None: False)
    assert gdg.unified_graph_max_tokens() == 4096

    monkeypatch.setenv(gdg.MAX_TOKENS_ENV, "2048")
    monkeypatch.setattr(gdg, "is_high_vram_device", lambda _dev=None: True)
    assert gdg.unified_graph_max_tokens() == 2048


def test_run_unified_decoder_graph_single_tuple_capture_replay_and_release(monkeypatch) -> None:
    _reset_unified_globals(monkeypatch)
    model = _FakeTextModel(n_layers=6, dim=8)
    layers = list(model.layers)
    spans = gdg.unified_chunk_spans(len(layers), 3)

    capture_calls: list[tuple[int, int]] = []

    def fake_make_graphed_callables(callables, sample_args, *, num_warmup_iters=0, allow_unused_input=False):
        assert isinstance(callables, tuple)
        assert isinstance(sample_args, tuple)
        assert len(callables) == len(sample_args) == 3
        assert num_warmup_iters == 0
        assert allow_unused_input is True
        # Chunks > 0 must have requires_grad=True on their sample hidden_states input.
        assert sample_args[1][0].requires_grad is True
        assert sample_args[2][0].requires_grad is True
        capture_calls.append((len(callables), sum(len(list(c.parameters())) for c in callables)))
        return tuple(callables)

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", fake_make_graphed_callables)

    def make_chunk_fn(with_norm: bool):
        def _fn(chunk_layers, h, pos):
            for ly in chunk_layers:
                h = ly(h) + pos * 0.0
            if with_norm:
                h = model.norm(h)
            return h

        return _fn

    chunk_fns = (make_chunk_fn(False), make_chunk_fn(False), make_chunk_fn(True))
    pos = torch.zeros(1, 4, 8)

    # Eager reference output.
    torch.manual_seed(7)
    x0 = torch.randn(1, 4, 8, requires_grad=True)
    ref = x0
    for ly in layers:
        ref = ly(ref)
    ref = model.norm(ref)

    # Calls 1..WARMUP_CALLS run eager, call WARMUP_CALLS+1 captures all 3 chunks in ONE tuple call, call +2 replays.
    for step in range(gdg.WARMUP_CALLS + 2):
        x = x0.detach().clone().requires_grad_(True)
        out, fell_back = gdg.run_unified_decoder_graph(
            model, layers, chunk_fns, spans, x, (pos,), final_norm=model.norm
        )
        assert fell_back is False
        assert out is not None
        assert torch.allclose(out, ref, atol=1e-6, rtol=1e-6)
        if step == gdg.WARMUP_CALLS + 1:
            out.sum().backward()
            assert x.grad is not None
            assert model.norm.weight.grad is not None
            assert all(ly.proj.weight.grad is not None for ly in layers)

    # All 3 chunks captured in ONE single make_graphed_callables call (1 shared pool) covering all 6*2 + 1 = 13 params.
    assert capture_calls == [(3, 13)]
    assert gdg.captured_unified_graphs(model) == 1
    assert gdg.captured_segments(model) == 1

    # release_dense_graphs drops unified graphs cleanly.
    released = gdg.release_dense_graphs(model)
    assert released == 1
    assert gdg.captured_unified_graphs(model) == 0


def test_run_unified_decoder_graph_falls_back_cleanly_on_capture_error(monkeypatch) -> None:
    _reset_unified_globals(monkeypatch)
    model = _FakeTextModel(n_layers=4, dim=4)
    layers = list(model.layers)
    spans = gdg.unified_chunk_spans(len(layers), 2)

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated CUDA capture failure")

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", boom)
    chunk_fns = (lambda cl, h: h, lambda cl, h: model.norm(h))
    x = torch.randn(1, 2, 4, requires_grad=True)

    # Warmup passes succeed eagerly.
    for _ in range(gdg.WARMUP_CALLS):
        out, fell_back = gdg.run_unified_decoder_graph(model, layers, chunk_fns, spans, x, (), final_norm=model.norm)
        assert fell_back is False and out is not None

    # Capture failure latches and falls back cleanly without raising.
    out, fell_back = gdg.run_unified_decoder_graph(model, layers, chunk_fns, spans, x, (), final_norm=model.norm)
    assert fell_back is True and out is None
    assert gdg.unified_capture_failed() is True
