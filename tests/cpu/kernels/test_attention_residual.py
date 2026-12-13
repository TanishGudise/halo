#!/usr/bin/env python
"""Inkling 2's attention-residual kernels: the kernels' closed-form formulas reproduce the float64 autograd of the eager
residual, the interpreted kernels reproduce that residual in fp32 and bf16 across stack widths, query counts and ragged
widths, and the Inkling 2 residual patches send a CUDA call to the kernels at the module's own queries and norm
epsilon, keep the eager form elsewhere and under ``HALO_ATTENTION_RESIDUAL_KERNELS=0``, and register the warm-up. The
compiled kernels run in ``tests/gpu/kernels/test_attention_residual.py``; every stack padding compiles to sm_90 PTX
here."""

import os
import re
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

import halo.models.families.inkling2 as family
from halo.kernels import attention_residual as kernels
from halo.models import kernel_warmups
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

HIDDEN = 40
EPS = 1e-6
_INTERPRETED_MARKER = "ATTENTION_RESIDUAL_INTERPRETED_MISMATCHES:"
_INTERPRETED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_attention_residual import interpreted_kernel_mismatches
print({_INTERPRETED_MARKER!r} + "|".join(interpreted_kernel_mismatches()))
"""


def _eager(blocks, partial, queries, eps=EPS):
    """The patch's eager residual, ``[..., queries, hidden]``, in fp32, or in float64 for float64 inputs."""
    stack = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2)
    precision = torch.promote_types(stack.dtype, torch.float32)
    stack = stack.to(precision)
    stack = stack * torch.rsqrt(stack.square().mean(-1, keepdim=True) + eps)
    weights = (stack @ queries.to(precision).T * stack.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stack


def _kernel_math(blocks, partial, queries, dout, eps=EPS):
    """The kernels' formulas in float64, written apart from the eager form: scores from the raw rows scaled by their
    reciprocal RMS, and the closed-form backward of ``_residual_bwd_kernel``."""
    hidden = partial.shape[-1]
    scale = hidden**-0.5
    x = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2)
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    y = x * rstd
    scores = (x @ queries.T) * rstd * scale
    weights = scores.softmax(dim=-2)
    out = weights.transpose(-1, -2) @ y
    g = y @ dout.transpose(-1, -2)
    dscore = weights * (g - (weights * g).sum(-2, keepdim=True))
    y_dot_dy = (weights * g + dscore * scores).sum(-1, keepdim=True)
    dy = weights @ dout + scale * dscore @ queries
    dx = rstd * (dy - y * y_dot_dy / hidden)
    dqueries = scale * torch.einsum("...nq,...nh->qh", dscore, y)
    return out, dx[..., :-1, :], dx[..., -1, :], dqueries


def _draw(finished, n_queries, lead=(2, 3), hidden=HIDDEN, dtype=torch.float64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    blocks = torch.randn(*lead, finished, hidden, generator=generator, dtype=torch.float64) * 3
    partial = torch.randn(*lead, hidden, generator=generator, dtype=torch.float64) * 3
    queries = torch.randn(n_queries, hidden, generator=generator, dtype=torch.float64)
    dout = torch.randn(*lead, n_queries, hidden, generator=generator, dtype=torch.float64)
    return [t.to(dtype) for t in (blocks, partial, queries)] + [dout]


@pytest.mark.parametrize("finished", [0, 1, 4])
@pytest.mark.parametrize("n_queries", [1, 3, 4])
def test_the_kernel_formulas_reproduce_the_float64_autograd_of_the_eager_residual(finished, n_queries):
    blocks, partial, queries, dout = _draw(finished, n_queries)
    leaves = [t.clone().requires_grad_() for t in (blocks, partial, queries)]
    out = _eager(*leaves)
    out.backward(dout)
    expected = (out.detach(), *(leaf.grad for leaf in leaves))
    for got, want in zip(_kernel_math(blocks, partial, queries, dout), expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)


def interpreted_kernel_mismatches() -> list[str]:
    """The Triton forward and backward under the interpreter against the float64 eager residual's autograd: every
    output and gradient within ``bound`` of its peak, where ``bound`` is a few units in the last place of the dtype the
    gradient is stored in (the comment where it is set). Stack widths 1 to 9 (every compiled padding: 2, 4, 8, 16), 1, 3 and 4 queries, a width off the tile, and
    the query gradient on and off. Call with ``TRITON_INTERPRET=1`` set before the kernels are imported."""
    found = []
    for finished, n_queries, dtype, trained, width in (
        (0, 1, torch.float32, False, HIDDEN + 3),
        (1, 3, torch.float32, True, HIDDEN + 3),
        (2, 1, torch.float32, False, HIDDEN + 3),
        (3, 4, torch.bfloat16, True, HIDDEN + 3),
        (4, 4, torch.float32, True, HIDDEN + 3),
        (8, 1, torch.float32, False, HIDDEN + 3),
        (4, 3, torch.bfloat16, False, HIDDEN + 3),
        (3, 4, torch.bfloat16, True, HIDDEN + 8),
        (4, 1, torch.float32, False, HIDDEN + 8),
    ):
        blocks, partial, queries, dout = _draw(finished, n_queries, hidden=width, seed=finished)
        leaves = [t.clone().requires_grad_() for t in (blocks, partial, queries)]
        out = _eager(*leaves)
        out.backward(dout)
        reference = (out.detach(), *(leaf.grad for leaf in leaves))
        inputs = [blocks.to(dtype), partial.to(dtype), queries.float()]
        inputs = [t.detach().requires_grad_(trained or index < 2) for index, t in enumerate(inputs)]
        got = kernels.attention_residual(inputs[0], inputs[1], inputs[2], EPS, width**-0.5)
        got.backward(dout.float())
        results = (got.detach(), inputs[0].grad, inputs[1].grad, inputs[2].grad if trained else None)
        # bf16 inputs are rounded before the kernel sees them: hold that case to a bf16 eager run instead.
        if dtype == torch.bfloat16:
            bf16_leaves = [t.detach().clone().requires_grad_() for t in inputs]
            bf16_out = _eager(*bf16_leaves)
            bf16_out.backward(dout.float())
            reference = (bf16_out.detach(), *(leaf.grad for leaf in bf16_leaves))
        # fp32: a few dozen units in the last place for sums over the stack and the width in another order; bf16:
        # the gradients are stored in bf16, so two orders may round an element one unit apart, twice.
        bound = 32 * torch.finfo(torch.float32).eps if dtype == torch.float32 else 2 * torch.finfo(torch.bfloat16).eps
        for name, value, expected in zip(("out", "dblocks", "dpartial", "dqueries"), results, reference, strict=True):
            if value is None:
                continue
            where = f"{name} at {finished} blocks, {n_queries} queries, {dtype}"
            # A stack with no finished block has an empty blocks gradient, which autograd may leave unset on the
            # reference side: its shape is all there is to hold.
            if expected is None or expected.numel() == 0 or value.numel() == 0:
                if value.numel() != 0 or (expected is not None and value.shape != expected.shape):
                    shape = None if expected is None else tuple(expected.shape)
                    found.append(f"{where}: shape {tuple(value.shape)}, reference {shape}")
                continue
            error = (value.double() - expected.double()).abs().max().item()
            peak = expected.double().abs().max().item()
            # An all-zero reference (a one-row stack's query gradient) is held absolutely: there is no peak to scale by.
            gap = error / peak if peak else error
            if not gap <= bound:
                found.append(f"{where}: {gap:.2e} over {bound:.1e}")
    return found


def test_the_interpreted_kernels_match_the_eager_residual():
    """A fresh process, as ``TRITON_INTERPRET`` is read when the kernels are defined."""
    assert probe_findings(_INTERPRETED_PROBE, _INTERPRETED_MARKER) == []


def _block_residual(num_queries=1, cls=inkling2_modeling.Inkling2BlockAttentionResidual):
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = cls(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query)
    return module


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def stand_in(blocks, partial, queries, eps, scale):
        calls.append((queries.detach().clone(), eps, scale))
        plain = [t.as_subclass(torch.Tensor) for t in (blocks, partial, queries)]
        return _eager(*plain, eps=eps)

    monkeypatch.setattr(family, "attention_residual", stand_in)
    return calls


@pytest.mark.parametrize("num_queries", [1, 3])
def test_a_cuda_block_residual_runs_the_kernels_at_its_own_queries_and_eps(recorded, num_queries):
    module = _block_residual(num_queries)
    blocks, partial = torch.randn(2, 5, 3, HIDDEN), torch.randn(2, 5, HIDDEN)
    eager = family._block_attention_residual_forward(module, blocks, partial)
    assert recorded == []
    routed = family._block_attention_residual_forward(
        module, blocks.as_subclass(CudaLike), partial.as_subclass(CudaLike)
    )
    ((queries, eps, scale),) = recorded
    assert torch.equal(queries, module.query.float().view(-1, HIDDEN))
    assert (eps, scale) == (module.norm.eps, HIDDEN**-0.5)
    assert len(routed) == len(eager) == num_queries
    for got, want in zip(routed, eager, strict=True):
        torch.testing.assert_close(got.as_subclass(torch.Tensor), want, rtol=1e-6, atol=1e-6)


def test_a_cuda_message_read_runs_the_kernels_at_its_layers_queries(recorded):
    config = SimpleNamespace(hidden_size=HIDDEN, loop_layer_index_start=2, loop_layer_index_end=6)
    module = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual(config)
    torch.nn.init.normal_(module.query)
    blocks, partial = torch.randn(2, 5, 2, HIDDEN), torch.randn(2, 5, HIDDEN)
    routed = family._message_attention_residual_forward(
        module, blocks.as_subclass(CudaLike), partial.as_subclass(CudaLike), 3
    )
    ((queries, _, _),) = recorded
    assert torch.equal(queries, module.query[3].float())
    eager = family._message_attention_residual_forward(module, blocks, partial, 3)
    torch.testing.assert_close(routed.as_subclass(torch.Tensor), eager, rtol=1e-6, atol=1e-6)


class _RecordedApply:
    """Stands in for the kernels' autograd function where Triton is absent: records the flat shapes the public function
    hands it and returns the eager residual over them."""

    def __init__(self):
        self.shapes = []

    def apply(self, blocks, partial, queries, eps, scale):
        self.shapes.append((tuple(blocks.shape), tuple(partial.shape), tuple(queries.shape)))
        plain = [t.as_subclass(torch.Tensor) for t in (blocks, partial, queries)]
        return _eager(*plain, eps=eps)


def test_a_stack_with_no_finished_block_reaches_the_kernels(monkeypatch):
    """The first block of every forward: block states of no block, through the patch, at explicit flat shapes, with the
    gradients the eager residual gives."""
    recorded = _RecordedApply()
    monkeypatch.setattr(kernels, "_AttentionResidual", recorded)
    module = _block_residual()
    blocks, partial = torch.randn(2, 5, 0, HIDDEN), torch.randn(2, 5, HIDDEN)
    leaves = [t.clone().requires_grad_() for t in (blocks, partial)]
    (out,) = family._block_attention_residual_forward(
        module, leaves[0].as_subclass(CudaLike), leaves[1].as_subclass(CudaLike)
    )
    assert recorded.shapes == [((10, 0, HIDDEN), (10, HIDDEN), (1, HIDDEN))]
    out.as_subclass(torch.Tensor).sum().backward()
    eager_leaves = [t.clone().requires_grad_() for t in (blocks, partial)]
    (eager,) = family._block_attention_residual_forward(module, *eager_leaves)
    eager.sum().backward()
    torch.testing.assert_close(out.as_subclass(torch.Tensor), eager, rtol=1e-6, atol=1e-6)
    assert leaves[0].grad.shape == (2, 5, 0, HIDDEN)
    torch.testing.assert_close(leaves[1].grad, eager_leaves[1].grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("finished", [0, 3])
def test_no_token_runs_forward_and_backward_without_a_launch(finished):
    """An empty batch never launches a kernel, so the real autograd function runs here, query gradient included."""
    blocks = torch.zeros(0, 5, finished, HIDDEN, requires_grad=True)
    partial = torch.zeros(0, 5, HIDDEN, requires_grad=True)
    queries = torch.zeros(3, HIDDEN, requires_grad=True)
    out = kernels.attention_residual(blocks, partial, queries, EPS, HIDDEN**-0.5)
    assert out.shape == (0, 5, 3, HIDDEN)
    grads = torch.autograd.grad(out, (blocks, partial, queries), torch.ones_like(out))
    assert [tuple(g.shape) for g in grads] == [(0, 5, finished, HIDDEN), (0, 5, HIDDEN), (3, HIDDEN)]
    assert not grads[2].any()


def test_the_knob_keeps_a_cuda_residual_eager(recorded, monkeypatch):
    monkeypatch.setenv("HALO_ATTENTION_RESIDUAL_KERNELS", "0")
    module = _block_residual()
    family._block_attention_residual_forward(
        module, torch.randn(1, 2, 1, HIDDEN).as_subclass(CudaLike), torch.randn(1, 2, HIDDEN).as_subclass(CudaLike)
    )
    assert recorded == []


def test_a_residual_norm_with_a_weight_is_refused(recorded):
    module = _block_residual()
    module.norm.weight = torch.nn.Parameter(torch.ones(HIDDEN))
    with pytest.raises(TypeError, match="holds parameters \\['weight'\\]"):
        family._block_attention_residual_forward(
            module, torch.randn(1, 2, 1, HIDDEN).as_subclass(CudaLike), torch.randn(1, 2, HIDDEN).as_subclass(CudaLike)
        )


def test_the_patches_register_the_warm_up_which_skips_a_cpu_model(monkeypatch):
    family.apply_inkling2_patches()
    assert family.warm_inkling2_attention_residuals in kernel_warmups._warmups
    warmed = []
    monkeypatch.setattr(family, "warm_attention_residual_kernels", lambda *args: warmed.append(args))
    model = torch.nn.Module()
    model.residual = _block_residual()
    family.warm_inkling2_attention_residuals(model)
    assert warmed == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize("stack_pad", [2, 4, 8, 16])
def test_every_stack_padding_compiles_to_sm90_ptx_without_spills(stack_pad):
    """Each padding the stacks take (2, 4 and 8 for a 24-layer model, 16 for a 48-layer one), both query paddings."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires real Triton JIT (not TRITON_INTERPRET=1)")
    import triton  # noqa: PLC0415
    import triton.compiler as tc  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415

    pointers = {"blocks_ptr": "*bf16", "partial_ptr": "*fp32", "query_ptr": "*fp32"}
    counts = {"n_finished": "i32", "n_queries": "i32", "hidden_units": "i32"}
    forward = {**pointers, "out_ptr": "*fp32", "rstd_ptr": "*fp32", "weight_ptr": "*fp32", **counts}
    forward.update(eps="fp32", scale="fp32")
    backward = {**pointers, "grad_ptr": "*fp32", "rstd_ptr": "*fp32", "weight_ptr": "*fp32"}
    backward.update(dblocks_ptr="*bf16", dpartial_ptr="*fp32", dscore_ptr="*fp32", **counts, scale="fp32")
    for query_pad in (1, 4):
        fwd_tiles = {
            "STACK_PAD": stack_pad,
            "QUERY_PAD": query_pad,
            "BLOCK": kernels._columns_fwd(stack_pad, query_pad),
            "STRIDE_SCALE": 8,
        }
        bwd_tiles = {
            "STACK_PAD": stack_pad,
            "QUERY_PAD": query_pad,
            "BLOCK": kernels._columns(stack_pad, query_pad),
            "STRIDE_SCALE": 8,
            "STORE_DSCORE": True,
        }
        for name, fn, signature, constexprs in (
            ("fwd", kernels._residual_fwd_kernel, forward, fwd_tiles),
            ("bwd", kernels._residual_bwd_kernel, backward, bwd_tiles),
        ):
            attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(signature.values()) if ty.startswith("*")}
            source = tc.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
            ptx = triton.compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4}).asm["ptx"]
            assert ".visible .entry" in ptx, (name, stack_pad, query_pad)
            assert not re.search(r"(?:ld|st)\.local", ptx), f"{name} spilled at stack {stack_pad}, queries {query_pad}"
            assert re.search(r"ld\.global[^\n]*\.v4\.b32", ptx), (
                f"{name} did not vectorize loads to v4.b32 at stack {stack_pad}, queries {query_pad}"
            )
            assert not re.search(r"(?:ld|st)\.global[^\n]*\.b16", ptx), (
                f"{name} emitted scalar b16 global ops at stack {stack_pad}, queries {query_pad}"
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
