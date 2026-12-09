"""The attention sink epilogue's fused backward (``sink_scaled_backward``) against the eager ops it replaces, under
``TRITON_INTERPRET=1``: ``d_out`` bit for bit (the fp32 product rounded to nearest even, as the GPU's cast does), laid
out contiguous as the FlexAttention backward reads it; ``d_share`` the same fp32 sum over the head width, in another
order."""

from __future__ import annotations

import os

import pytest
import torch

from halo.kernels.inkling2_ops import sink_scaled_backward
from halo.models.attention.inkling2_relative_flex import _SinkScaledTransposed

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")


def _eager(grad, out, share):
    grad = grad.transpose(1, 2).float()
    return (grad * share.unsqueeze(-1)).to(out.dtype), (grad * out.float()).sum(-1)


@pytest.mark.parametrize("shape", [(2, 3, 37, 64), (1, 4, 16, 128)])
def test_fused_backward_matches_the_eager_ops(shape):
    batch, heads, length, head_dim = shape
    gen = torch.Generator().manual_seed(0)
    out = torch.randn(shape, generator=gen).bfloat16()
    share = torch.rand(batch, heads, length, generator=gen)
    grad = torch.randn(batch, length, heads, head_dim, generator=gen).bfloat16()
    d_out, d_share = sink_scaled_backward(grad, out, share)
    ref_out, ref_share = _eager(grad, out, share)
    assert d_out.is_contiguous() and d_out.dtype == torch.bfloat16
    assert torch.equal(d_out, ref_out)
    torch.testing.assert_close(d_share, ref_share, rtol=1e-5, atol=1e-6)


def test_rounding_is_to_nearest_even():
    """Products exactly halfway between two bf16 values (ties to the even one, down then up) and one just past
    halfway (up): the interpreter's own cast truncates, so a truncating store would show."""
    share = torch.tensor([[[1.0 + 2**-8, 1.0 + 3 * 2**-8, 1.0 + 2**-8 + 2**-20]]])
    grad = torch.ones(1, 3, 1, 64).bfloat16()
    out = torch.ones(1, 1, 3, 64).bfloat16()
    d_out, _ = sink_scaled_backward(grad, out, share)
    assert d_out[0, 0, :, 0].float().tolist() == [1.0, 1.0 + 2**-6, 1.0 + 2**-7]
    assert torch.equal(d_out, _eager(grad, out, share)[0])


def test_the_epilogue_backward_takes_it_and_matches_autograd():
    gen = torch.Generator().manual_seed(1)
    out = torch.randn(2, 3, 21, 64, generator=gen).bfloat16().requires_grad_()
    share = torch.rand(2, 3, 21, generator=gen).requires_grad_()
    grad = torch.randn(2, 21, 3, 64, generator=gen).bfloat16()
    _SinkScaledTransposed.apply(out, share).backward(grad)
    ref_out, ref_share = _eager(grad, out.detach(), share.detach())
    assert torch.equal(out.grad, ref_out)
    torch.testing.assert_close(share.grad, ref_share, rtol=1e-5, atol=1e-6)


def test_it_declines_what_it_does_not_cover():
    out = torch.randn(1, 2, 4, 48).bfloat16()  # 48: not a power of two
    assert sink_scaled_backward(torch.randn(1, 4, 2, 48).bfloat16(), out, torch.rand(1, 2, 4)) is None
    out = torch.randn(1, 2, 4, 64)  # fp32 output
    assert sink_scaled_backward(torch.randn(1, 4, 2, 64), out, torch.rand(1, 2, 4)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
