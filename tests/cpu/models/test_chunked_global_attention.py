#!/usr/bin/env python
"""Chunked matmul attention, which Gemma 4's 512-wide global layers run past the score budget on an unmasked row: the
output and every input gradient against dense causal attention in fp64, at block sizes that do and do not divide the
length, against the in-budget matmul path in fp32, and in bf16 no further from fp64 than that path."""

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import (
    MATMUL_GLOBAL_BUDGET_BYTES,
    _accumulate_prefix,
    _chunked_global_attention,
    _chunked_serves,
    _matmul_global_attention,
    chunk_queries,
)
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err

GEMMA4_GLOBAL = {"heads": 16, "kv_heads": 2, "dim": 512}


def _inputs(batch, heads, kv_heads, seq, dim, dtype=torch.float64, seed=0, rms_normed=False):
    generator = torch.Generator().manual_seed(seed)

    def make(*shape):
        x = torch.randn(*shape, generator=generator, dtype=torch.float64)
        if rms_normed:  # Gemma 4's q/k/v norms: unit RMS per head, so logits reach the tens at scaling 1.0
            x = x * x.pow(2).mean(-1, keepdim=True).rsqrt()
        return x.to(dtype).requires_grad_()

    q, k, v = make(batch, heads, seq, dim), make(batch, kv_heads, seq, dim), make(batch, kv_heads, seq, dim)
    grad = torch.randn(batch, seq, heads, dim, generator=generator, dtype=torch.float64).to(dtype)
    return q, k, v, grad


def _dense_causal(q, k, v, scaling):
    """Every query head attends its KV head (``h // group``) causally, the whole score plane in the inputs' dtype."""
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
    scores = (q @ k.transpose(-1, -2)) * scaling
    future = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).triu(1)
    return (torch.softmax(scores.masked_fill(future, float("-inf")), -1) @ v).transpose(1, 2)


def _close(got, want, rtol, scale_atol, msg):
    """``rtol`` per element, beside an absolute floor at ``scale_atol`` of the tensor's largest entry."""
    torch.testing.assert_close(got, want, rtol=rtol, atol=scale_atol * want.abs().max().item(), msg=msg)


def _run(fn, q, k, v, grad):
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    out = fn(q, k, v)
    out.backward(grad)
    return out.detach(), q.grad, k.grad, v.grad


@pytest.mark.parametrize(
    ("batch", "heads", "kv_heads", "seq", "dim", "block", "scaling"),
    [
        (1, 16, 2, 37, 32, 8, 1.0),  # five blocks, the last of five positions
        (3, 16, 2, 300, 64, 128, None),  # the default head_dim ** -0.5 scale, a partial last block
        (2, 4, 4, 129, 16, 128, 0.3),  # no GQA, one position past a block
        (2, 8, 1, 64, 32, 64, 1.0),  # one block: the matmul path's computation
        (1, 16, 2, 2, 32, 128, 1.0),  # shorter than a block
        (1, 16, 2, 260, 512, 128, 1.0),  # Gemma 4's global heads
    ],
)
def test_the_output_and_gradients_are_dense_causal_attentions_in_fp64(
    batch, heads, kv_heads, seq, dim, block, scaling
):
    q, k, v, grad = _inputs(batch, heads, kv_heads, seq, dim)
    scale = dim**-0.5 if scaling is None else scaling
    got = _run(lambda *t: _chunked_global_attention(*t, scale, block=block), q, k, v, grad)
    want = _run(lambda *t: _dense_causal(*t, scale), q, k, v, grad)
    for name, g, w in zip(("output", "dq", "dk", "dv"), got, want, strict=True):
        _close(g, w, 1e-10, 1e-12, name)


def test_a_shared_key_and_value_takes_both_gradients():
    """Gemma 4's global layers set ``attention_k_eq_v``: one projection feeds K and V."""
    q, k, _, grad = _inputs(2, 16, 2, 70, 32)
    got_q, got_k = (t.detach().clone().requires_grad_() for t in (q, k))
    _chunked_global_attention(got_q, got_k, got_k, 1.0, block=16).backward(grad)
    want_q, want_k = (t.detach().clone().requires_grad_() for t in (q, k))
    _dense_causal(want_q, want_k, want_k, 1.0).backward(grad)
    _close(got_q.grad, want_q.grad, 1e-10, 1e-12, "dq")
    _close(got_k.grad, want_k.grad, 1e-10, 1e-12, "dk")


def test_the_block_size_changes_nothing_but_rounding():
    q, k, v, grad = _inputs(2, 16, 2, 300, 32, dtype=torch.float32, seed=3)
    reference = _run(lambda *t: _chunked_global_attention(*t, 1.0, block=300), q, k, v, grad)
    for block in (1, 7, 64, 128, 256):
        got = _run(lambda *t, b=block: _chunked_global_attention(*t, 1.0, block=b), q, k, v, grad)
        for name, g, w in zip(("output", "dq", "dk", "dv"), got, reference, strict=True):
            _close(g, w, 1e-4, 1e-5, f"block {block}: {name}")


def test_fp32_matches_the_in_budget_matmul_path():
    q, k, v, grad = _inputs(2, **GEMMA4_GLOBAL, seq=200, dtype=torch.float32, seed=5, rms_normed=True)
    got = _run(lambda *t: _chunked_global_attention(*t, 1.0, block=64), q, k, v, grad)
    want = _run(lambda *t: _matmul_global_attention(*t, None, 1.0, True), q, k, v, grad)
    for name, g, w in zip(("output", "dq", "dk", "dv"), got, want, strict=True):
        _close(g, w, 1e-4, 1e-5, name)


def test_bf16_is_as_close_to_fp64_as_the_matmul_path():
    """At Gemma 4's global shape and logit scale. The in-budget path is itself held to mem-efficient SDPA's error on
    GPU (``tests/gpu/kernels/test_sdpa_flex_sliding.py``)."""
    q, k, v, grad = _inputs(1, **GEMMA4_GLOBAL, seq=300, seed=7, rms_normed=True)
    want = _run(lambda *t: _dense_causal(*t, 1.0), q, k, v, grad)
    half = [t.detach().bfloat16() for t in (q, k, v, grad)]
    chunked = _run(lambda *t: _chunked_global_attention(*t, 1.0, block=128), *half)
    matmul = _run(lambda *t: _matmul_global_attention(*t, None, 1.0, True), *half)
    for name, c, m, w in zip(("output", "dq", "dk", "dv"), chunked, matmul, want, strict=True):
        assert c.dtype == torch.bfloat16, name
        chunked_err, matmul_err = fro_rel_err(c.double(), w), fro_rel_err(m.double(), w)
        print(f"bf16 {name}: chunked {chunked_err:.2e}, matmul {matmul_err:.2e} against fp64")
        assert chunked_err <= 1.25 * matmul_err + 1e-4, f"{name}: chunked {chunked_err:.2e}, matmul {matmul_err:.2e}"


def test_a_forward_without_grad_returns_the_same_output():
    q, k, v, grad = _inputs(2, 16, 2, 90, 32, dtype=torch.float32)
    with_grad = _run(lambda *t: _chunked_global_attention(*t, 1.0, block=32), q, k, v, grad)[0]
    with torch.no_grad():
        without = _chunked_global_attention(q, k, v, 1.0, block=32)
    assert torch.equal(without, with_grad)


def test_each_key_prefix_accumulates_into_a_contiguous_target(monkeypatch):
    """A strided ``[B, :end]`` target makes CUDA's ``baddbmm`` add the product separately (24.5 ms of 63.9 at 16,384
    tokens on a B300); one batch entry's key prefix is contiguous, so its GEMM accumulates in place."""
    targets = []
    real = sdpa_flex_sliding.bmm_fp32

    def recording(a, b, out=None):
        if out is not None:
            targets.append(out.is_contiguous())
        return real(a, b, out=out)

    monkeypatch.setattr(sdpa_flex_sliding, "bmm_fp32", recording)
    a, b = torch.randn(3, 40, 24, dtype=torch.float64), torch.randn(3, 24, 8, dtype=torch.float64)
    out = torch.randn(3, 100, 8, dtype=torch.float64)
    expected = out.clone()
    expected[:, :40] += a @ b
    _accumulate_prefix(a, b, out, 40)
    torch.testing.assert_close(out, expected)
    assert targets == [True] * 3
    q, k, v, grad = _inputs(2, 16, 2, 70, 32)
    targets.clear()
    _run(lambda *t: _chunked_global_attention(*t, 1.0, block=16), q, k, v, grad)
    assert targets and all(targets), "every accumulating GEMM in backward must write a contiguous target"


def test_backward_keeps_no_score_plane():
    """Forward saves its inputs, its output at fp32 and one logsumexp per query row: nothing the size of the
    ``[H, S, S]`` scores."""
    heads, seq, dim = 16, 512, 64
    q, k, v, _ = _inputs(1, heads, 2, seq, dim, dtype=torch.float32)
    saved = {}

    def pack(tensor):
        saved[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        _chunked_global_attention(q, k, v, 1.0, block=128)
    assert max(saved.values()) < heads * seq * seq, max(saved.values())
    assert sum(saved.values()) <= (2 * q.numel() + 2 * k.numel() + heads * seq) * 4


def _tiny_gemma4(attn: str, dtype: torch.dtype) -> Gemma4ForCausalLM:
    config = Gemma4TextConfig(
        **{**TINY_GEMMA4_WIDE_HEAD_CONFIG, "num_hidden_layers": 4},
        layer_types=["sliding_attention", "full_attention"] * 2,
        attention_k_eq_v=True,
    )
    config._attn_implementation = attn
    torch.manual_seed(0)
    return Gemma4ForCausalLM(config).to(dtype).train()


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16], ids=str)
def test_a_tiny_gemma4s_loss_and_gradients_match_sdpa(monkeypatch, dtype):
    """Every global layer of an unpadded batch on the chunked path, in blocks smaller than the row: fp64 to rounding,
    bf16 within a tenth of the kit's 0.5% loss band. The dispatch's CUDA gate keeps ``flex_sliding_attention`` off a
    CPU run, so a stand-in routes the calls it would chunk, and counts them."""
    calls = []

    def chunked_or_sdpa(module, query, key, value, attention_mask, scaling=None, is_causal=None, **kwargs):
        causal = module.is_causal if is_causal is None else is_causal
        if _chunked_serves(query, key, attention_mask, causal):
            calls.append(query.shape)
            return _chunked_global_attention(query, key, value, scaling, block=16), None
        return ALL_ATTENTION_FUNCTIONS["sdpa"](
            module, query, key, value, attention_mask, scaling=scaling, is_causal=is_causal, **kwargs
        )

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, "chunked_test", chunked_or_sdpa)
    monkeypatch.setitem(ALL_MASK_ATTENTION_FUNCTIONS._global_mapping, "chunked_test", sdpa_mask)
    reference, candidate = _tiny_gemma4("sdpa", dtype), _tiny_gemma4("chunked_test", dtype)
    candidate.load_state_dict(reference.state_dict())
    ids = torch.randint(
        0, TINY_GEMMA4_WIDE_HEAD_CONFIG["vocab_size"], (2, 70), generator=torch.Generator().manual_seed(1)
    )

    def loss_and_grads(model):
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
        return loss.detach(), {name: p.grad for name, p in model.named_parameters() if p.grad is not None}

    loss, grads = loss_and_grads(candidate)
    ref_loss, ref_grads = loss_and_grads(reference)
    assert len(calls) == 2 and all(shape[-1] == 512 for shape in calls), calls
    assert grads.keys() == ref_grads.keys()
    if dtype == torch.float64:
        _close(loss, ref_loss, 1e-12, 0, "loss")
        for name, grad in ref_grads.items():
            assert fro_rel_err(grads[name], grad) < 1e-10, name
    else:
        assert abs(loss.item() - ref_loss.item()) / ref_loss.item() < 5e-4, (loss.item(), ref_loss.item())


@pytest.mark.parametrize(
    ("batch", "seq", "block"),
    # The row's chunked points on 2x B300 (largest batches as the base fits them) and 32k.
    [
        (10, 2048, 512),
        (5, 4096, 512),
        (1, 8192, 1024),
        (2, 8192, 512),
        (1, 16384, 512),
        (1, 32768, 256),
        (1, 100, 100),
    ],
)
def test_a_block_is_the_most_queries_the_budget_holds(batch, seq, block):
    heads = GEMMA4_GLOBAL["heads"]
    got = chunk_queries(batch, heads, seq)
    assert got == block
    live = batch * heads * seq * sdpa_flex_sliding._CHUNK_BYTES_PER_SCORE
    if got < seq:
        assert got & (got - 1) == 0 and got * live <= MATMUL_GLOBAL_BUDGET_BYTES < 2 * got * live


def test_only_an_unmasked_wide_causal_call_is_chunked():
    def tensors(q_len, kv_len, dim=512):
        return torch.empty(1, 16, q_len, dim), torch.empty(1, 2, kv_len, dim)

    assert _chunked_serves(*tensors(300, 300), None, True)
    assert not _chunked_serves(*tensors(300, 300), torch.ones(1, 1, 300, 300, dtype=torch.bool), True)
    assert not _chunked_serves(*tensors(300, 300), None, False)
    assert not _chunked_serves(*tensors(300, 300, dim=256), None, True)
    assert not _chunked_serves(*tensors(1, 300), None, True)
    assert not _chunked_serves(*tensors(1, 1), None, True)
    assert not _chunked_serves(*tensors(200, 300), None, True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
