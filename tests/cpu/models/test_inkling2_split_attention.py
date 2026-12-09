#!/usr/bin/env python
"""Full-attention layers split at the relative extent (``_SplitMerge`` in
``halo/models/attention/inkling2_relative_flex.py``): FlexAttention over the keys within the extent, FlashAttention-3
over the keys past it, merged with the sinks through one log-sum-exp. On CPU a reference attention with
FlashAttention-3's calls (``_flash_attn_forward`` / ``_flash_attn_backward``: ``[batch, seq, heads, dim]``, causal,
the backward taking the output and log-sum-exp it is handed) stands in for it. The split's output and the gradients
of query, key, value, relative states and sinks equal the unsplit kernel's to rounding, kept attention over it equals
it bit for bit, and only full-attention layers of one document past twice the extent take it."""

from __future__ import annotations

import contextlib

import pytest
import torch

from halo.env import env_pinned
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.families import inkling2_sac as sac
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.cpu.models.test_inkling2_attention_keep import _LENGTH, _flex_on_cpu, _make_lora_model, _run


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()
    kernel.register_inkling2_relative_flex()


def _scores(query, key, scale):
    group = query.shape[2] // key.shape[2]
    q = query.float().transpose(1, 2)  # [batch, heads, seq, dim]
    k = key.float().repeat_interleave(group, dim=2).transpose(1, 2)
    scores = scale * q @ k.transpose(-1, -2)
    causal = torch.ones(scores.shape[-2:], dtype=torch.bool).tril()
    return scores.masked_fill(~causal, float("-inf")), group


def _reference_forward(query, key, value, softmax_scale=None, causal=False, **_):
    assert causal
    scores, group = _scores(query, key, softmax_scale)
    lse = torch.logsumexp(scores, dim=-1)
    v = value.float().repeat_interleave(group, dim=2).transpose(1, 2)
    out = (torch.exp(scores - lse.unsqueeze(-1)) @ v).transpose(1, 2).to(query.dtype)
    return out, lse, None, None


def _reference_backward(dout, query, key, value, out, lse, *, dq, dk, dv, softmax_scale=None, is_causal=False, **_):
    """The gradient of the keys' share of a softmax whose output and log-sum-exp are ``out`` and ``lse``."""
    assert is_causal
    scores, group = _scores(query, key, softmax_scale)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    d_out = dout.float().transpose(1, 2)
    v = value.float().repeat_interleave(group, dim=2).transpose(1, 2)
    delta = (d_out * out.float().transpose(1, 2)).sum(-1, keepdim=True)
    d_scores = probs * (d_out @ v.transpose(-1, -2) - delta) * softmax_scale
    k = key.float().repeat_interleave(group, dim=2).transpose(1, 2)
    grad_q = d_scores @ k
    grad_k = (d_scores.transpose(-1, -2) @ query.float().transpose(1, 2)).unflatten(1, (-1, group)).sum(2)
    grad_v = (probs.transpose(-1, -2) @ d_out).unflatten(1, (-1, group)).sum(2)
    dq.copy_(grad_q.transpose(1, 2))
    dk.copy_(grad_k.transpose(1, 2))
    dv.copy_(grad_v.transpose(1, 2))


@contextlib.contextmanager
def _reference_far(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(kernel, "_far_kernels", lambda device, dtype: (_reference_forward, _reference_backward))
        patch.setattr(kernel, "_FA3_HEAD_DIMS", frozenset({16, 32, 128}))
        yield


def _inputs(dtype, *, batch=2, heads=4, kv_heads=2, length=150, head_dim=16, rank=4, extent=24, seed=0):
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    # Query, key and value as the layers hand them over: [batch, seq, heads, dim] storage, transposed.
    query = randn(batch, length, heads, head_dim).transpose(1, 2)
    key = randn(batch, length, kv_heads, head_dim).transpose(1, 2)
    value = randn(batch, length, kv_heads, head_dim).transpose(1, 2)
    states, proj = randn(batch, length, heads, rank, scale=0.5), randn(rank, extent, scale=0.5)
    sinks = randn(batch, heads, length, 1)
    grad = randn(batch, length, heads, head_dim)
    return query, key, value, states, proj, sinks, grad


def _attend(inputs, *, split: bool):
    query, key, value, states, proj, sinks, grad = inputs
    leaves = [t.detach().clone().requires_grad_() for t in (query, key, value, states, sinks)]
    q, k, v, s, sink = leaves
    calls: list = []
    with _flex_on_cpu(calls, compiled=False), env_pinned(kernel.SPLIT_ENV, "1" if split else "0"):
        bias = kernel.relative_logits(s, proj)
        out, _ = kernel.inkling2_relative_flex_attention(
            None, q, k, v, None, q.shape[-1] ** -0.5, sliding_window=None, position_bias=bias, sinks=sink
        )
    out.backward(grad)
    return [out.detach(), *(leaf.grad for leaf in leaves)], calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_split_matches_the_unsplit_kernel(monkeypatch, dtype):
    inputs = _inputs(dtype)
    merges = []
    apply = kernel._SplitMerge.apply
    monkeypatch.setattr(kernel._SplitMerge, "apply", lambda *a: merges.append(1) or apply(*a))
    with _reference_far(monkeypatch):
        split, split_calls = _attend(inputs, split=True)
        assert merges == [1]
        whole, whole_calls = _attend(inputs, split=False)
    # The split runs the kernel once, under the extent's window.
    assert split_calls and whole_calls
    tol = 2e-5 if dtype == torch.float32 else 2e-2
    for name, got, want in zip(("out", "dq", "dk", "dv", "dstates", "dsinks"), split, whole, strict=True):
        scale = want.float().abs().max().item()
        assert (got.float() - want.float()).abs().max().item() <= tol * max(1.0, scale), name


def test_the_merge_keeps_the_sinks_share_not_the_packed_projection(monkeypatch):
    """The layers hand the sinks over as a slice of the packed projection's output (6,552 values a token at Mini's
    dims): a saved view would hold all of it through the backward under kept attention, 13 KiB a token a call (HF job
    6b18a2de measured 35.8 KiB per full-attention call). The merge saves the sinks' fp32 share instead."""
    query, key, value, states, proj, _, _ = _inputs(torch.float32)
    packed = torch.randn(2, 150, 40)
    sinks = packed.requires_grad_()[..., 7:11].transpose(1, 2).unsqueeze(-1)  # a view of the packed storage
    with _reference_far(monkeypatch):
        calls: list = []
        with _flex_on_cpu(calls, compiled=False):
            bias = kernel.relative_logits(states.requires_grad_(), proj)
            out, _ = kernel.inkling2_relative_flex_attention(
                None, query, key, value, None, 0.25, sliding_window=None, position_bias=bias, sinks=sinks
            )
        node = out.grad_fn
        while node is not None and "SplitMerge" not in type(node).__name__:
            node = node.next_functions[0][0] if node.next_functions else None
        assert node is not None, "the call did not split"
        packed_storage = packed.untyped_storage().data_ptr()
        assert all(t.untyped_storage().data_ptr() != packed_storage for t in node.saved_tensors)
        out.sum().backward()
    assert packed.grad is not None and packed.grad[..., 7:11].abs().sum() > 0


def test_only_full_layers_of_one_document_past_twice_the_extent_split(monkeypatch):
    query = torch.zeros(1, 4, 100, 16, dtype=torch.bfloat16)
    canonical = torch.arange(100).unsqueeze(0)
    with _reference_far(monkeypatch):
        assert kernel._split_applies(query, None, None, None, 24)
        assert kernel._split_applies(query, None, None, canonical.clone(), 24)
        assert not kernel._split_applies(query, 1024, None, None, 24)  # a sliding layer
        assert not kernel._split_applies(query, None, torch.ones(1, 100), None, 24)  # padding
        assert not kernel._split_applies(query, None, None, None, 50)  # 100 is not past twice 50
        packed = torch.cat([torch.arange(60), torch.arange(40)]).unsqueeze(0)
        assert not kernel._split_applies(query, None, None, packed, 24)  # two documents
        with env_pinned(kernel.SPLIT_ENV, "0"):
            assert not kernel._split_applies(query, None, None, None, 24)
    # No FlashAttention-3 (CPU, or not installed): the unsplit kernel.
    assert not kernel._split_applies(query, None, None, None, 24)


def test_the_document_check_reads_once_per_position_tensor(monkeypatch):
    positions = torch.arange(100).unsqueeze(0)
    reads = []
    original = torch.Tensor.all

    def counting_all(self, *args, **kwargs):
        reads.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "all", counting_all)
    assert kernel._single_document(positions, 100)
    assert kernel._single_document(positions, 100)
    assert len(reads) == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_split_model_matches_and_keeps_bit_for_bit(monkeypatch, dtype):
    """The tiny looped model (relative extent 16, rows of 160 tokens): split full-attention layers train as the
    unsplit ones to rounding, and kept attention over them equals them bit for bit."""
    monkeypatch.setattr(sac, "_note_kept_attention", lambda keep, held=None, **_: None)
    model = _make_lora_model(dtype)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocab, (2, _LENGTH), generator=torch.Generator().manual_seed(23))
    total = len(wave1._build_call_schedule(model.base_model.model.model))
    with _reference_far(monkeypatch):
        merges = []
        apply = kernel._SplitMerge.apply
        monkeypatch.setattr(kernel._SplitMerge, "apply", lambda *a: merges.append(1) or apply(*a))
        with env_pinned(kernel.SPLIT_ENV, "0"):
            loss_whole, grads_whole, _, _ = _run(model, input_ids, mode="none", compiled=False)
        loss_split, grads_split, fwd, _ = _run(model, input_ids, mode="none", compiled=False)
        assert merges, "no full-attention layer split"
        assert fwd == total
        loss_keep, grads_keep, _, bwd_keep = _run(model, input_ids, mode="full_keep", compiled=False)
    assert bwd_keep == 0
    tol = {"rtol": 2e-4, "atol": 2e-5} if dtype == torch.float32 else {"rtol": 5e-2, "atol": 5e-3}
    torch.testing.assert_close(loss_split.float(), loss_whole.float(), **tol)
    assert grads_split.keys() == grads_whole.keys() and grads_split
    for name, grad in grads_whole.items():
        scale = grad.float().abs().max().item()
        torch.testing.assert_close(
            grads_split[name].float(), grad.float(), rtol=tol["rtol"], atol=tol["atol"] + tol["rtol"] * scale, msg=name
        )
    assert torch.equal(loss_keep, loss_split)
    for name, grad in grads_split.items():
        assert torch.equal(grads_keep[name], grad), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
