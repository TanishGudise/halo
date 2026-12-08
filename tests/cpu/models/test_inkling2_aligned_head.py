#!/usr/bin/env python
"""The aligned-row LM head (``_AlignedHeadCE`` in ``halo/models/families/inkling2_wave1.py``) against Liger's fused
linear cross-entropy under the Triton interpreter: the same loss and token accuracy bit for bit and the same input
gradient (bit for bit in fp32, to bf16 rounding in bf16), at
an unaligned vocabulary, with softcap or none, mean or sum reduction, an upstream scale and several chunks, while the
padding columns of its logits buffer hold NaN and are never read."""

from __future__ import annotations

import os

import pytest
import torch
import triton
import triton.language as tl

from halo.models.families import inkling2_wave1 as wave1

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")


@triton.jit
def _interpreted_tanh(x):
    # libdevice's tanh has no interpreter implementation; both heads run Liger's kernel with this one in its place.
    return 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0


def test_chunk_size_is_liger_s():
    # inc_factor = cdiv(V, C * H), chunk = min(BT, next_pow2(cdiv(BT, inc_factor))).
    assert wave1._flce_chunk_size(16384, 2304, 200058, 1) == 256
    assert wave1._flce_chunk_size(16384, 2304, 200058, 11) == 2048
    assert wave1._flce_chunk_size(100, 64, 1003, 1) == 8
    assert wave1._flce_chunk_size(5, 64, 1003, 50) == 5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_aligned_head_matches_liger(monkeypatch, dtype, softcap, reduction):
    """Loss and accuracy equal Liger's bit for bit, and so does the input gradient in fp32. In bf16 the input gradient's
    GEMM reads the logits gradient through its padded row stride, which takes another BLAS kernel than Liger's
    contiguous one (on the H200 an sm90 kernel in place of the sm80 ``align2`` one), so it agrees to bf16 rounding of a
    sum in another order. An upstream scale multiplies the gradient as Liger's CUDA scaling kernel does."""
    from liger_kernel.ops import cross_entropy as liger_ce  # noqa: PLC0415
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy  # noqa: PLC0415

    monkeypatch.setattr(liger_ce, "tanh", _interpreted_tanh)
    gen = torch.Generator().manual_seed(4)
    tokens, hidden_size, vocab, mem_const = 37, 64, 1003, 3  # 1003: not a multiple of 8; 3 chunks
    hidden = (torch.randn(tokens, hidden_size, generator=gen) * 0.5).to(dtype)
    weight = (torch.randn(vocab, hidden_size, generator=gen) * 0.2).to(dtype)
    targets = torch.randint(0, vocab, (tokens,), generator=gen)
    chunk = wave1._flce_chunk_size(tokens, hidden_size, vocab, mem_const)
    assert chunk < tokens

    def liger():
        leaf = hidden.clone().requires_grad_()
        result = liger_fused_linear_cross_entropy(
            leaf, weight, targets, None, reduction=reduction, softcap=softcap, accum_dtype=torch.float32,
            return_token_accuracy=True, chunk_mem_const=mem_const,
        )  # fmt: skip
        result.loss.backward()
        return result.loss.detach(), result.token_accuracy.detach(), leaf.grad

    def aligned(scale):
        leaf = hidden.clone().requires_grad_()
        empty = torch.empty

        def poisoned(*args, **kwargs):  # the padding columns hold NaN: reading one would show
            out = empty(*args, **kwargs)
            return out.fill_(float("nan")) if out.is_floating_point() else out

        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", poisoned)
            loss, accuracy = wave1._AlignedHeadCE.apply(
                leaf, weight, targets, -100, reduction, softcap, tokens, chunk, True
            )
        (loss * scale).backward()
        return loss.detach(), accuracy.detach(), leaf.grad

    want = liger()
    got = aligned(torch.tensor(1.0))
    for value in got:
        assert torch.isfinite(value).all()
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    if dtype == torch.float32:
        assert torch.equal(got[2], want[2])
    else:
        # A reordered sum of 1,003 products rounded to bf16: within a bf16 unit of the gradient's scale.
        scale_of = want[2].float().abs().max().item()
        torch.testing.assert_close(got[2].float(), want[2].float(), rtol=2.0**-7, atol=2.0**-7 * scale_of)
    scale = torch.tensor(0.37)
    assert torch.equal(aligned(scale)[2], got[2] * scale)


def test_only_a_frozen_unaligned_cuda_head_takes_it(monkeypatch):
    class _Cuda(torch.Tensor):
        is_cuda = True

    hidden = torch.zeros(4, 8, dtype=torch.bfloat16).as_subclass(_Cuda)
    for vocab, requires_grad, expected in ((1003, False, True), (1024, False, False), (1003, True, False)):
        weight = torch.zeros(vocab, 8, dtype=torch.bfloat16, requires_grad=requires_grad)
        assert wave1._takes_aligned_head(hidden, weight) is expected, (vocab, requires_grad)
    assert not wave1._takes_aligned_head(torch.zeros(4, 8, dtype=torch.bfloat16), torch.zeros(1003, 8).bfloat16())
    monkeypatch.setenv("HALO_INKLING2_ALIGNED_HEAD", "0")
    assert not wave1._takes_aligned_head(hidden, torch.zeros(1003, 8, dtype=torch.bfloat16))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
