#!/usr/bin/env python
"""Gemma 4's dense decoder segments and their CUDA graphs (``halo/models/families/gemma4_dense_graphs.py``) on CPU:
the segmented forward is bit for bit the forward it replaced; the manager warms up, captures once per geometry,
replays, and falls back to eager on every refusal; FSDP2's decoder groups keep their unsharded parameters at one
address across steps (``keep_unsharded_storage``) and train bit for bit as without. The capture itself runs on CUDA
(``tests/gpu/models/test_gemma4_dense_graphs.py``)."""

import gc
import json
import os
import subprocess
import sys
import warnings
import weakref
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_param
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer, Gemma4TextRotaryEmbedding

from halo.distributed import fsdp
from halo.models.families import gemma4 as gemma4_family
from halo.models.families import gemma4_dense_graphs as graphs
from tests.common.gloo import run_gloo_ranks
from tests.common.repo import REPO_ROOT


def _layer(seed: int = 11) -> tuple[Gemma4TextDecoderLayer, Gemma4TextConfig]:
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=16,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        hidden_size_per_layer_input=0,
        rms_norm_eps=1e-6,
        _attn_implementation="eager",
    )
    layer = Gemma4TextDecoderLayer(cfg, layer_idx=0).float()
    with torch.no_grad():
        for name, param in layer.named_parameters():
            param.normal_(1.0, 0.1) if "norm" in name or "scale" in name else param.normal_(0.0, 0.02)
    return layer, cfg


def _run(layer, cfg, *, overlap_branch: bool):
    """The patched forward through the segments, or through the branch it kept for the MLP-overlap flags (taking its
    plain arm, as with no CUDA stream to overlap on)."""
    torch.manual_seed(3)
    x = torch.randn(2, 6, 64, requires_grad=True)
    pos_emb = Gemma4TextRotaryEmbedding(cfg)(x, torch.arange(6).unsqueeze(0).expand(2, -1), "sliding_attention")
    forward = gemma4_family._decoder_layer_forward(gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD)
    with (
        patch.object(gemma4_family, "_can_use_fused_moe_chain", return_value=True),
        patch.object(gemma4_family, "_MLP_OVERLAP_ENABLED", overlap_branch),
    ):
        out = forward(layer, x, shared_kv_states={}, position_embeddings=pos_emb)
    out.backward(torch.ones_like(out))
    return out.detach(), x.grad, {name: p.grad.clone() for name, p in layer.named_parameters() if p.grad is not None}


def test_the_segmented_forward_is_bit_for_bit_the_branch_it_replaced():
    layer, cfg = _layer()
    out, dx, grads = _run(layer, cfg, overlap_branch=False)
    layer.zero_grad(set_to_none=True)
    ref_out, ref_dx, ref_grads = _run(layer, cfg, overlap_branch=True)
    assert torch.equal(out, ref_out) and torch.equal(dx, ref_dx)
    assert grads.keys() == ref_grads.keys()
    assert all(torch.equal(grads[name], ref_grads[name]) for name in grads)


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.experts = nn.Linear(4, 4)


def _toy_segment(layer, x, mask):
    out = layer.lin(x)
    return (out, out.sum(-1)) if mask is None else (out * mask, out.sum(-1))


class _FakeCapture:
    """``make_graphed_callables`` that records its call and returns the module, which then runs the segment."""

    def __init__(self, fail: bool = False):
        self.calls = []
        self.fail = fail

    def __call__(self, module, samples, **kwargs):
        self.calls.append((module, samples, kwargs))
        if self.fail:
            raise RuntimeError("operation not permitted when stream is capturing")
        return module


@pytest.fixture(autouse=True)
def _fresh_capture_state(monkeypatch):
    """The failed-capture latch is process-wide; each test starts without one."""
    monkeypatch.setattr(graphs, "_capture_failed", None)
    graphs._logged.clear()


@pytest.fixture
def fake_capture(monkeypatch):
    capture = _FakeCapture()
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    return capture


def test_a_geometry_warms_up_eagerly_then_captures_once_and_replays(fake_capture):
    layer = _Toy()
    x = torch.randn(3, 4, requires_grad=True)
    mask = torch.ones(3, 4)
    mask._halo_pure_causal_sliding = True
    expected = _toy_segment(layer, x, mask)
    for call in range(1, 6):
        out = graphs.run_segment(layer, "a", _toy_segment, (x, mask), graphable=True)
        assert all(torch.equal(a, b) for a, b in zip(out, expected, strict=True))
        assert len(fake_capture.calls) == (0 if call <= graphs.WARMUP_CALLS else 1), call
    module, samples, kwargs = fake_capture.calls[0]
    # Only the expert-free parameters are the graph's, and the samples carry the inputs' grad state and tags.
    assert list(module.parameters()) == [layer.lin.weight, layer.lin.bias]
    assert [s.requires_grad for s in samples] == [True, False] and samples[1]._halo_pure_causal_sliding is True
    assert kwargs["allow_unused_input"] is True
    # Another geometry warms up and captures on its own.
    for _ in range(graphs.WARMUP_CALLS + 1):
        graphs.run_segment(layer, "a", _toy_segment, (torch.randn(5, 4), None), graphable=True)
    assert len(fake_capture.calls) == 2 and graphs.captured_segments(layer) == 2


def test_a_parameter_that_moved_drops_the_layer_to_eager(fake_capture):
    layer = _Toy()
    x = torch.randn(3, 4)
    for _ in range(graphs.WARMUP_CALLS + 1):
        graphs.run_segment(layer, "a", _toy_segment, (x, None), graphable=True)
    layer.lin.weight = nn.Parameter(layer.lin.weight.detach().clone())
    out = graphs.run_segment(layer, "a", _toy_segment, (x, None), graphable=True)
    assert torch.equal(out[0], layer.lin(x))
    assert graphs.captured_segments(layer) == 0 and "moved" in layer._halo_dense_graphs.refused


def test_a_failed_capture_keeps_the_layer_eager(monkeypatch):
    capture = _FakeCapture(fail=True)
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    layer = _Toy()
    x = torch.randn(3, 4)
    for _ in range(graphs.WARMUP_CALLS + 3):
        out = graphs.run_segment(layer, "a", _toy_segment, (x, None), graphable=True)
        assert torch.equal(out[0], layer.lin(x))
    assert len(capture.calls) == 1 and "capture failed" in layer._halo_dense_graphs.refused


def test_a_failed_capture_turns_every_layer_eager_and_releases_its_pool(monkeypatch):
    """Gate A2 failed one capture per layer and left their pools reserved (219.5 GiB at 4096x1)."""
    capture = _FakeCapture(fail=True)
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    released = []
    monkeypatch.setattr(graphs, "_release_failed_capture", lambda: released.append(1))
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "1")
    first, second = _Toy(), _Toy()
    x = torch.randn(3, 4)
    for _ in range(graphs.WARMUP_CALLS + 1):
        graphs.run_segment(first, "a", _toy_segment, (x, None), graphable=True)
    assert len(capture.calls) == 1 and released == [1]
    assert graphs._capture_failed is not None and "segment a" in graphs._capture_failed
    # Every later call of any layer is refused before it warms up or captures.
    layer, _ = _layer()
    assert graphs.layer_refusal(layer, _cuda_like(1, 6, 64), None, {}) == "an earlier capture that failed"
    for _ in range(graphs.WARMUP_CALLS + 1):
        graphs.run_segment(second, "a", _toy_segment, (x, None), graphable=False)
    assert len(capture.calls) == 1


def test_a_capture_failing_after_a_stale_accumulate_grad_says_what_to_drop(monkeypatch):
    """Gate A3: torch warned that an AccumulateGrad node from an earlier step was alive (the GPU test kept its loss),
    then the backward capture failed. The failure log names that cause."""

    def capture(module, samples, **kwargs):
        warnings.warn(
            "The AccumulateGrad node's stream does not match the stream of the node that produced it", stacklevel=2
        )
        raise RuntimeError("operation failed due to a previous error during capture")

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    monkeypatch.setattr(graphs, "_release_failed_capture", lambda: None)
    layer = _Toy()
    for _ in range(graphs.WARMUP_CALLS + 1):
        graphs.run_segment(layer, "a", _toy_segment, (torch.randn(3, 4), None), graphable=True)
    assert "AccumulateGrad node made before the capture was alive" in graphs._capture_failed


def test_the_graphs_are_released_before_teardown(fake_capture):
    """Gate A3's whole-layer launches hung at exit while graphs holding NCCL collectives outlived the group;
    ``cleanup_ep`` drops them first."""
    layer = _Toy()
    for _ in range(graphs.WARMUP_CALLS + 1):
        graphs.run_segment(layer, "a", _toy_segment, (torch.randn(3, 4), None), graphable=True)
    assert graphs.captured_segments(layer) == 1
    assert graphs.release_dense_graphs(layer) == 1
    assert graphs.captured_segments(layer) == 0 and layer._halo_dense_graphs.refused is not None
    assert graphs.release_dense_graphs(layer) == 0


def test_the_warmup_graph_is_gone_before_the_capture(fake_capture):
    """torch's make_graphed_callables keeps its last warm-up's outputs, and with them the AccumulateGrad nodes made on
    the warm-up stream, alive through the capture (``for v in [...]: del v``); the backward capture then waits on that
    stream and is invalidated. The warm-up runs here instead and nothing it made survives; torch's is off."""
    layer = _Toy()
    x = torch.randn(3, 4, requires_grad=True)
    warm = []

    def segment(layer, x, mask):
        out = _toy_segment(layer, x, mask)
        if not fake_capture.calls:  # before the capture: our eager calls and the side-stream warm-up
            warm.extend(weakref.ref(o) for o in out)
        return out

    alive_at_capture = []
    record = fake_capture.__call__

    def capture(module, samples, **kwargs):
        gc.collect()
        alive_at_capture.extend(ref for ref in warm if ref() is not None)
        return record(module, samples, **kwargs)

    fake_capture.__call__ = capture
    with patch.object(torch.cuda, "make_graphed_callables", capture):
        for _ in range(graphs.WARMUP_CALLS + 1):
            graphs.run_segment(layer, "a", segment, (x, None), graphable=True)
    _, _, kwargs = fake_capture.calls[0]
    assert kwargs["num_warmup_iters"] == 0, "torch's own warm-up keeps its graph alive into the capture"
    # The eager calls' outputs plus CAPTURE_WARMUP_ITERS warm-up forwards, two outputs each.
    assert len(warm) == 2 * (graphs.WARMUP_CALLS + graphs.CAPTURE_WARMUP_ITERS)
    assert not alive_at_capture, "a warm-up output (and its autograd graph) was alive when the capture began"


def test_an_ungraphable_call_or_a_non_tensor_input_runs_eager(fake_capture):
    layer = _Toy()
    x = torch.randn(3, 4)
    for _ in range(graphs.WARMUP_CALLS + 2):
        graphs.run_segment(layer, "a", _toy_segment, (x, None), graphable=False)
        graphs.run_segment(
            layer, "a", lambda layer, x, mask: _toy_segment(layer, x, None), (x, object()), graphable=True
        )
    assert fake_capture.calls == []


class _ReportsCuda(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _cuda_like(*shape) -> torch.Tensor:
    return torch.zeros(*shape).as_subclass(_ReportsCuda)


def test_the_refusals(monkeypatch):
    layer, _ = _layer()
    hidden = _cuda_like(1, 6, 64)
    monkeypatch.delenv(graphs.DENSE_GRAPHS_ENV, raising=False)
    assert graphs.dense_graphs_enabled() is True
    assert graphs.layer_refusal(layer, hidden, None, {}) is None
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "0")
    assert graphs.layer_refusal(layer, hidden, None, {}) == "disabled"
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "1")
    assert graphs.layer_refusal(layer, hidden, None, {}) is None
    assert graphs.layer_refusal(layer, torch.zeros(1, 6, 64), None, {}) == "not a CUDA training call"
    assert "tokens" in graphs.layer_refusal(layer, _cuda_like(1, graphs.MAX_TOKENS + 1, 64), None, {})
    assert graphs.layer_refusal(layer, hidden, object(), {}) == "a cache"
    # The single-document varlen set the collator adds is graph input and key, not a refusal.
    varlen = {"cu_seq_lens_q": torch.zeros(2), "max_length_q": 6, "output_attentions": False}
    assert graphs.layer_refusal(layer, hidden, None, varlen) is None
    assert "keyword" in graphs.layer_refusal(layer, hidden, None, {"extra": {"a": 1}})
    hooked, _ = _layer()
    hooked.mlp.register_forward_hook(lambda *args: None)
    assert graphs.layer_refusal(hooked, hidden, None, {}) == "a hook on mlp"
    reusing, _ = _layer()
    reusing.self_attn.is_kv_shared_layer = True
    assert graphs.layer_refusal(reusing, hidden, None, {}) == "KV sharing"
    # Storing for no reader (26B-A4B's last two layers) graphs; storing for a reusing layer does not.
    storing, _ = _layer()
    storing.self_attn.store_full_length_kv = True
    assert graphs.layer_refusal(storing, hidden, None, {}) is None
    storing_for_a_reader, _ = _layer()
    storing_for_a_reader.self_attn.store_full_length_kv = True
    storing_for_a_reader.config.num_kv_shared_layers = 1
    assert graphs.layer_refusal(storing_for_a_reader, hidden, None, {}) == "KV sharing"
    # A hook on the experts (the eager MoE) does not refuse.
    experts_hooked, _ = _layer()
    experts_hooked.experts.register_forward_hook(lambda *args: None)
    assert graphs.layer_refusal(experts_hooked, hidden, None, {}) is None


class _StaticExperts(nn.Module):
    def __init__(self, takes: bool = True):
        super().__init__()
        self.bank = nn.Parameter(torch.zeros(2, 4, 4))
        self.takes = takes
        self._perf = torch.profiler.record_function

    def takes_sync_free_exchange(self, num_tokens: int | None = None) -> bool:
        self.asked_tokens = num_tokens
        return self.takes and (num_tokens is None or num_tokens <= 1024)


def _forward_with_varlen(layer, cfg, *, seq: int = 6, max_length: int = 6):
    """The patched forward on one row with the single-document varlen set Halo's collator adds, graphed if the
    manager admits it (refusals patched away: CPU tensors stand in for the CUDA call)."""
    torch.manual_seed(3)
    x = torch.randn(1, seq, 64, requires_grad=True)
    pos_emb = Gemma4TextRotaryEmbedding(cfg)(x, torch.arange(seq).unsqueeze(0), "sliding_attention")
    cu = torch.tensor([0, seq], dtype=torch.int32)
    varlen = {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": max_length, "max_length_k": max_length}
    forward = gemma4_family._decoder_layer_forward(gemma4_family.UPSTREAM_DECODER_LAYER_FORWARD)
    with patch.object(gemma4_family, "_can_use_fused_moe_chain", return_value=True):
        out = forward(layer, x, shared_kv_states={}, position_embeddings=pos_emb, **varlen)
    out.backward(torch.ones_like(out))
    return out.detach(), x.grad


def test_the_varlen_keyword_arguments_ride_into_the_graph_and_replay_bit_for_bit(monkeypatch, fake_capture):
    """Gate A captured nothing: the trainer's varlen set was refused as attention keyword arguments, silently. They
    are graph inputs now, reach the attention on every replay, and the replayed layer trains as eager does."""
    layer, cfg = _layer()
    eager_out, eager_dx = _forward_with_varlen(layer, cfg)
    layer.zero_grad(set_to_none=True)
    seen = []
    layer.self_attn.register_forward_pre_hook(lambda m, args, kwargs: seen.append(sorted(kwargs)), with_kwargs=True)
    monkeypatch.setattr(gemma4_family, "layer_refusal", lambda *args: None)
    for call in range(graphs.WARMUP_CALLS + 3):
        out, dx = _forward_with_varlen(layer, cfg)
        assert torch.equal(out, eager_out) and torch.equal(dx, eager_dx), call
        layer.zero_grad(set_to_none=True)
    # Segment a, captured once; segment b runs eager.
    assert len(fake_capture.calls) == 1 and graphs.captured_segments(layer) == 1
    module, samples, _ = fake_capture.calls[0]
    # hidden_states, cos, sin (no mask, no position_ids here), then the two cu_seq_lens tensors.
    assert len(samples) == 5 and [s.dtype for s in samples[-2:]] == [torch.int32, torch.int32]
    assert all({"cu_seq_lens_q", "max_length_q"} <= set(keys) for keys in seen)
    # Another scalar value keys a graph of its own.
    for _ in range(graphs.WARMUP_CALLS + 1):
        _forward_with_varlen(layer, cfg, max_length=7)
    assert graphs.captured_segments(layer) == 2


def test_every_refusal_is_logged_once(monkeypatch, caplog):
    layer, _ = _layer()
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "1")
    graphs._logged.clear()
    with caplog.at_level("INFO", logger=graphs.__name__):
        for _ in range(3):
            assert graphs.layer_refusal(layer, _cuda_like(1, 6, 64), object(), {}) == "a cache"
    assert sum("runs eager for a cache" in record.message for record in caplog.records) == 1


def test_the_upstream_exits_say_why_they_skip_the_graphs(monkeypatch, caplog):
    """A layer the fused chain does not cover runs the upstream forward, which no graph reaches."""
    layer, cfg = _layer()
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "1")
    graphs._logged.clear()
    x = _cuda_like(1, 6, 64)
    forward = gemma4_family._decoder_layer_forward(lambda *args, **kwargs: "upstream")
    with (
        caplog.at_level("INFO", logger=graphs.__name__),
        patch.object(gemma4_family, "_can_use_fused_moe_chain", return_value=False),
    ):
        assert forward(layer, x) == "upstream"
    assert any("fused MoE chain does not apply" in record.message for record in caplog.records)


def test_the_whole_layer_graphs_only_over_a_static_exchange():
    layer = _Toy()
    assert not graphs.whole_layer_graphable(layer), "a plain experts module has no static exchange"
    layer.experts = _StaticExperts()
    assert graphs.whole_layer_graphable(layer)
    layer.experts.takes = False
    assert not graphs.whole_layer_graphable(layer)
    layer.experts.takes = True
    layer.experts.register_forward_hook(lambda *args: None)
    assert not graphs.whole_layer_graphable(layer), "a hook on the experts would be skipped by a replay"
    timed = _Toy()
    timed.experts = _StaticExperts()
    timed.experts._perf = lambda name: None
    assert not graphs.whole_layer_graphable(timed), "a span timer other than record_function may sync"
    # The micro-batch's token count reaches the exchange's own cap: past it the experts take DeepEP, which a graph
    # cannot hold.
    capped = _Toy()
    capped.experts = _StaticExperts()
    assert graphs.whole_layer_graphable(capped, 1024) and capped.experts.asked_tokens == 1024
    assert not graphs.whole_layer_graphable(capped, 2048)


def test_segment_a_graphs_up_to_4096_tokens_and_the_whole_layer_up_to_the_exchange_cap(monkeypatch):
    """Segment a, which holds no collective, captures at 2048x1 and 4096x1 too; the whole layer follows the
    sync-free exchange's cap, past which DeepEP runs eager after segment a."""
    assert graphs.MAX_TOKENS == 4096
    monkeypatch.setenv(graphs.DENSE_GRAPHS_ENV, "1")
    layer, _ = _layer()
    for tokens in (1024, 2048, 4096):
        assert graphs.layer_refusal(layer, _cuda_like(1, tokens, 64), None, {}) is None, tokens
    assert "tokens" in graphs.layer_refusal(layer, _cuda_like(1, 4097, 64), None, {})
    capped = _Toy()
    capped.experts = _StaticExperts()
    assert graphs.whole_layer_graphable(capped, 1024)
    assert not graphs.whole_layer_graphable(capped, 2048) and not graphs.whole_layer_graphable(capped, 4096)


def test_the_segment_a_cap_is_set_by_its_env():
    probe = "from halo.models.families import gemma4_dense_graphs as g; print(g.MAX_TOKENS)"
    env = {**os.environ, graphs.MAX_TOKENS_ENV: "1024"}
    done = subprocess.run([sys.executable, "-c", probe], env=env, cwd=REPO_ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "1024"


def test_the_whole_layer_segment_captures_the_expert_banks_too(fake_capture):
    layer = _Toy()
    layer.experts = _StaticExperts()
    x = torch.randn(3, 4)
    for _ in range(graphs.WARMUP_CALLS + 1):
        graphs.run_segment(layer, "layer", _toy_segment, (x, None), graphable=True, with_experts=True)
    module = fake_capture.calls[0][0]
    assert list(module.parameters()) == [layer.lin.weight, layer.lin.bias, layer.experts.bank]


def _storage_worker(rank: int, out_dir: str, keep: bool) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(8, 8) for _ in range(3)])
    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    for layer in model:
        fully_shard(layer, mesh=mesh, reshard_after_forward=False)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)
    kept = sum(fsdp.keep_unsharded_storage(layer) for layer in model) if keep else 0
    ptrs = []
    model[1].register_forward_hook(lambda module, args, out: ptrs.append(module.weight.data_ptr()))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    losses, freed = [], []
    for step in range(3):
        x = torch.randn(4, 8, generator=torch.Generator().manual_seed(10 * step + rank))
        loss = model(x).pow(2).mean()
        loss.backward()
        group = model[1]._get_fsdp_state()._fsdp_param_group
        freed.append(all(t.untyped_storage().size() == 0 for p in group.fsdp_params for t in p.all_gather_outputs))
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item().hex())
    weights = [p.to_local().detach().flatten().tolist() for p in model.parameters()]
    Path(out_dir, f"{keep}-{rank}.json").write_text(
        json.dumps({"kept": kept, "ptrs": ptrs, "freed": freed, "losses": losses, "weights": weights})
    )


def test_kept_storage_holds_one_address_and_trains_bit_for_bit(tmp_path):
    for keep in (False, True):
        run_gloo_ranks(_storage_worker, 2, str(tmp_path), keep)
    for rank in range(2):
        plain = json.loads(Path(tmp_path, f"False-{rank}.json").read_text())
        kept = json.loads(Path(tmp_path, f"True-{rank}.json").read_text())
        assert all(plain["freed"]), "a reshard frees the all-gather output when storage is not kept"
        assert kept["kept"] == 6 and not any(kept["freed"]) and len(set(kept["ptrs"])) == 1
        assert kept["losses"] == plain["losses"] and kept["weights"] == plain["weights"]


def test_the_fsdp2_members_storage_keeping_drives_exist():
    assert callable(_fsdp_param.FSDPParam.free_unsharded_param)
    assert callable(_fsdp_param.FSDPParam.alloc_all_gather_outputs)
    assert callable(_fsdp_param.FSDPParam.init_all_gather_outputs)
    tensor = torch.empty(16)
    ptr = tensor.data_ptr()
    _fsdp_param.alloc_storage(tensor)  # an allocated output keeps its memory
    assert tensor.data_ptr() == ptr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
