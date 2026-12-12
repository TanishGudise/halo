#!/usr/bin/env python
"""Unified whole-decoder CUDA graph + multi-row offline GRPO bucketing tests (CPU with fake capture)."""

import copy

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models import decoder_layer_graphs as graphs
from halo.trainers.grpo.offline.completion_packing import (
    MULTI_ROW_BUCKETS,
    MULTI_ROW_MAX_SEQLEN,
    multi_row_bucket,
    pack_completion_rows,
    pad_to_bucket,
)

_LAYERS = 3


def _model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(cfg).train()


class _FakeCapture:
    def __init__(self, fail: bool = False):
        self.calls = []
        self.fail = fail

    def __call__(self, module, samples, **kwargs):
        self.calls.append((module, samples, kwargs))
        if self.fail:
            raise RuntimeError("capture failed")
        return module


@pytest.fixture
def fake_capture(monkeypatch):
    cap = _FakeCapture()
    pools = []

    def _pool():
        handle = f"pool-{len(pools)}"
        pools.append(handle)
        return handle

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", cap)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", _pool)
    monkeypatch.setattr(graphs, "_cuda_training_call", lambda mod, h: mod.training and torch.is_grad_enabled())
    return cap, pools


def test_unified_graph_captures_all_layers_in_one_call_sharing_one_pool(fake_capture):
    cap, pools = fake_capture
    ref = _model()
    unified = copy.deepcopy(ref)
    assert graphs.install_layer_graphs(unified, unified.config) == _LAYERS
    graphs.scope_layer_graphs(unified)
    assert graphs.install_unified_decoder_graph(unified, unified.config) is True

    opt_ref = torch.optim.SGD(ref.parameters(), lr=0.1)
    opt_uni = torch.optim.SGD(unified.parameters(), lr=0.1)

    for seq in (16, 12):
        for step in range(graphs.WARMUP_CALLS + 2):
            ids = torch.randint(0, 97, (1, seq), generator=torch.Generator().manual_seed(seq * 10 + step))
            cu = torch.tensor([0, seq], dtype=torch.int32)
            kw = {
                "input_ids": ids,
                "labels": ids,
                "cu_seq_lens_q": cu,
                "cu_seq_lens_k": cu,
                "max_length_q": seq,
                "max_length_k": seq,
                "use_cache": False,
            }

            loss_r = ref(**kw).loss
            loss_r.backward()
            opt_ref.step()
            opt_ref.zero_grad(set_to_none=True)

            with graphs.graph_scope():
                loss_u = unified(**kw).loss
            loss_u.backward()
            opt_uni.step()
            opt_uni.zero_grad(set_to_none=True)

            torch.testing.assert_close(loss_u, loss_r)

    # 2 buckets -> ONLY 2 unified captures total (not 2 * _LAYERS = 6!), sharing ONE pool!
    assert len(cap.calls) == 2
    assert len(pools) == 1
    assert cap.calls[0][2]["pool"] == cap.calls[1][2]["pool"] == "pool-0"
    # rotary_emb runs inside the unified graph (no eager cos/sin tensors copied into the graph input surface).
    assert all(name != "position_embeddings" for name, _, _ in cap.calls[0][0]._spec)
    # captured_layers reports 2 buckets * 3 layers = 6 for telemetry parity!
    assert graphs.captured_layers(unified) == 2 * _LAYERS
    for pr, pu in zip(ref.parameters(), unified.parameters(), strict=True):
        torch.testing.assert_close(pu, pr)


def test_unified_graph_falls_back_when_layer_checkpointed(fake_capture):
    cap, _ = fake_capture
    model = _model()
    assert graphs.install_unified_decoder_graph(model, model.config) is True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.randint(0, 97, (1, 12))
    cu = torch.tensor([0, 12], dtype=torch.int32)
    with graphs.graph_scope():
        for _ in range(graphs.WARMUP_CALLS + 2):
            out = model(
                input_ids=ids, cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=12, max_length_k=12, use_cache=False
            )
            out.logits.sum().backward()
            model.zero_grad(set_to_none=True)
    assert cap.calls == []
    assert "gradient checkpointing" in graphs.call_refusals(model)


def test_multi_row_bucket_and_pad_to_bucket_for_batch_8():
    assert multi_row_bucket(2000) == MULTI_ROW_BUCKETS[0] == 2048
    assert multi_row_bucket(3983) == 4096
    assert multi_row_bucket(4100) == 4352
    assert multi_row_bucket(5097) == 5120
    assert multi_row_bucket(7168) == 7680
    assert multi_row_bucket(8192) is None

    # Pack 8 variable-length rows and pad to a multi-row bucket -> cu_seq_lens has fixed length 8 + 2 = 10.
    rows, prompt_w, comp_w = 8, 12, 20
    ids = torch.randint(1, 97, (rows, prompt_w + comp_w))
    mask = torch.zeros_like(ids)
    for i in range(rows):
        p = 4 + (i % 5)
        c = 6 + (i % 7)
        mask[i, prompt_w - p : prompt_w + c] = 1
    packed = pack_completion_rows(ids, mask, comp_w)
    assert packed is not None and packed.varlen["cu_seq_lens_q"].shape == (rows + 1,)
    padded = pad_to_bucket(packed, 512)
    assert padded.tokens == 512
    assert padded.input_ids.shape == (1, 512)
    assert padded.varlen["cu_seq_lens_q"].shape == (rows + 2,)
    assert int(padded.varlen["cu_seq_lens_q"][-1]) == 512
    assert padded.varlen["max_length_q"] == 512

    # Multi-row bucket > 1600 with every real row and tail <= 1600 caps max_length_q/k at MULTI_ROW_MAX_SEQLEN (1600).
    long_p, long_c = 256, 300
    long_ids = torch.ones((rows, long_p + long_c), dtype=torch.long)
    long_mask = torch.ones_like(long_ids)
    long_packed = pack_completion_rows(long_ids, long_mask, long_c)
    assert long_packed is not None and long_packed.tokens == rows * (long_p + long_c)
    capped = pad_to_bucket(long_packed, 4608)
    assert capped.varlen["max_length_q"] == MULTI_ROW_MAX_SEQLEN == 1600
    assert capped.varlen["max_length_k"] == MULTI_ROW_MAX_SEQLEN == 1600
    # When tail exceeds 1600, max_length safely falls back to bucket.
    uncapped = pad_to_bucket(packed, 2560)
    assert uncapped.varlen["max_length_q"] == 2560


def test_shared_dw_reuses_one_buffer_across_buckets_and_handles_grad_accum(fake_capture):
    """Unified and scoped per-layer captures share ONE dW buffer per linear across buckets and stay exact for GA > 1."""
    cap, _ = fake_capture
    ref = _model()
    unified = copy.deepcopy(ref)
    assert graphs.install_unified_decoder_graph(unified, unified.config) is True

    # Capture two distinct buckets (seq=16 and seq=12).
    for seq in (16, 12):
        for step in range(graphs.WARMUP_CALLS + 1):
            ids = torch.randint(0, 97, (1, seq), generator=torch.Generator().manual_seed(100 + seq * 10 + step))
            cu = torch.tensor([0, seq], dtype=torch.int32)
            with graphs.graph_scope():
                loss = unified(
                    input_ids=ids,
                    labels=ids,
                    cu_seq_lens_q=cu,
                    cu_seq_lens_k=cu,
                    max_length_q=seq,
                    max_length_k=seq,
                    use_cache=False,
                ).loss
            loss.backward()
            unified.zero_grad(set_to_none=True)

    assert len(cap.calls) == 2
    dw_0 = cap.calls[0][0]._shared_dw
    dw_1 = cap.calls[1][0]._shared_dw
    assert dw_0 is not None and dw_0 is dw_1
    assert len(dw_0) > 0

    # Verify exact gradient accumulation across 3 consecutive microbatches (GA=3) before optimizer step!
    ref.zero_grad(set_to_none=True)
    unified.zero_grad(set_to_none=True)
    for micro in range(3):
        seq = 16 if micro % 2 == 0 else 12
        ids = torch.randint(0, 97, (1, seq), generator=torch.Generator().manual_seed(700 + micro))
        cu = torch.tensor([0, seq], dtype=torch.int32)
        kw = {
            "input_ids": ids,
            "labels": ids,
            "cu_seq_lens_q": cu,
            "cu_seq_lens_k": cu,
            "max_length_q": seq,
            "max_length_k": seq,
            "use_cache": False,
        }
        (ref(**kw).loss / 3.0).backward()
        with graphs.graph_scope():
            loss_u = unified(**kw).loss / 3.0
        loss_u.backward()

    for (nr, pr), (_, pu) in zip(ref.named_parameters(), unified.named_parameters(), strict=True):
        assert pr.grad is not None and pu.grad is not None, nr
        torch.testing.assert_close(pu.grad, pr.grad, atol=1e-5, rtol=1e-5)


def test_scoped_per_layer_graphs_share_dw_across_buckets(fake_capture):
    """Per-layer scoped graphs (as exercised by GPU offline GRPO tests) share one dW buffer per linear across buckets."""
    cap, _ = fake_capture
    model = _model()
    assert graphs.install_layer_graphs(model, model.config) == _LAYERS
    assert graphs.scope_layer_graphs(model) == _LAYERS

    for seq in (16, 12):
        for step in range(graphs.WARMUP_CALLS + 1):
            ids = torch.randint(0, 97, (1, seq), generator=torch.Generator().manual_seed(200 + seq * 10 + step))
            cu = torch.tensor([0, seq], dtype=torch.int32)
            with graphs.graph_scope():
                loss = model(
                    input_ids=ids,
                    labels=ids,
                    cu_seq_lens_q=cu,
                    cu_seq_lens_k=cu,
                    max_length_q=seq,
                    max_length_k=seq,
                    use_cache=False,
                ).loss
            loss.backward()
            model.zero_grad(set_to_none=True)

    assert len(cap.calls) == 2 * _LAYERS
    for layer_idx in range(_LAYERS):
        dw_bucket0 = cap.calls[layer_idx][0]._shared_dw
        dw_bucket1 = cap.calls[_LAYERS + layer_idx][0]._shared_dw
        assert dw_bucket0 is not None and dw_bucket0 is dw_bucket1
        assert len(dw_bucket0) > 0
