"""Checks for ``halo/kernels/rotate_half_rotary.py`` run under Triton's interpreter in a fresh process (the caller sets
``TRITON_INTERPRET=1`` before importing): each returns a list of findings, empty when the kernel matches transformers'
eager rotary."""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl
from transformers import Gemma4TextConfig
from transformers.models.gemma4 import modeling_gemma4
from triton.runtime import interpreter

from halo.kernels import rotate_half_rotary as rotary_module
from halo.kernels.rotate_half_rotary import fusable, rotate_half_rotary, rotate_half_rotary_eager


def use_nearest_even_bf16_casts() -> None:
    """Make the interpreter round fp32 to bf16 to nearest even, as the GPU does. Triton lowers ``x.to(tl.bfloat16)``
    with RTNE by default (``semantic.cast``), but the interpreter's ``cast_impl`` truncates that one conversion, which
    a kernel that matches eager rounding cannot pass, and mis-scales bf16 subnormals on the way back. fp16 already
    rounds to nearest even there. Idempotent."""
    builder = interpreter.InterpreterBuilder
    if getattr(builder.cast_impl, "_nearest_even_bf16", False):
        return
    truncating = builder.cast_impl

    def cast_impl(self, src, dst_type):
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            data = torch.from_numpy(np.ascontiguousarray(src.data, dtype=np.float32)).to(torch.bfloat16)
            return interpreter.TensorHandle(data.view(torch.int16).numpy().view(np.uint16), dst_type.scalar)
        if src.dtype.scalar == tl.bfloat16 and dst_type.scalar == tl.float32:  # exact; its subnormals were not
            bits = torch.from_numpy(np.ascontiguousarray(src.data, dtype=np.uint16).view(np.int16))
            return interpreter.TensorHandle(bits.view(torch.bfloat16).float().numpy(), dst_type.scalar)
        return truncating(self, src, dst_type)

    cast_impl._nearest_even_bf16 = True
    builder.cast_impl = cast_impl


use_nearest_even_bf16_casts()


def interpreter_cast_findings() -> list[str]:
    """The patched interpreter rounds fp32 to bf16 and fp16 exactly as torch does, signed zeros and subnormals too."""

    @triton.jit
    def _round_trip(src, dst, n: tl.constexpr, out_dtype: tl.constexpr):
        offs = tl.arange(0, n)
        tl.store(dst + offs, tl.load(src + offs).to(out_dtype).to(tl.float32))

    values = torch.randn(4096, generator=torch.Generator().manual_seed(0)) * 1000
    values[:6] = torch.tensor([0.0, -0.0, 1e-40, -1e-40, 3.0e38, 1.0 + 2.0**-8])
    findings = []
    for dtype, tl_dtype in ((torch.bfloat16, tl.bfloat16), (torch.float16, tl.float16)):
        out = torch.empty_like(values)
        _round_trip[(1,)](values, out, n=4096, out_dtype=tl_dtype)
        expected = values.to(dtype).float()
        if not (torch.equal(out, expected) and torch.equal(torch.signbit(out), torch.signbit(expected))):
            findings.append(f"interpreter fp32->{dtype} differs from torch at {(out != expected).sum().item()}")
    return findings


def _tables(batch: int, seq: int, dim: int, dtype, *, rotated: int | None = None, theta: float = 10_000.0, seed=0):
    """Rotate-half ``cos``/``sin`` of shape ``[batch, seq, dim]`` from random positions; ``rotated`` angles (of
    ``dim // 2``) keep a frequency and the rest get zero, as proportional rotary builds them."""
    gen = torch.Generator().manual_seed(seed)
    half = dim // 2
    rotated = half if rotated is None else rotated
    inv_freq = 1.0 / theta ** (torch.arange(0, 2 * rotated, 2, dtype=torch.float32) / dim)
    inv_freq = torch.cat((inv_freq, torch.zeros(half - rotated)))
    positions = torch.randint(0, 40_000, (batch, seq), generator=gen).float()
    freqs = positions[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _case(shape_bshd, dtype, *, unsqueeze_dim=2, table_batch=None, rotated=None, layout="dense", seed=0):
    """``x`` with its heads at ``unsqueeze_dim`` and a stride pattern named by ``layout``, plus its tables."""
    batch, seq, heads, dim = shape_bshd
    gen = torch.Generator().manual_seed(seed + 1)
    if layout == "dense":
        base = torch.randn(batch, seq, heads, dim, generator=gen)
        x = base if unsqueeze_dim == 2 else base.transpose(1, 2).contiguous()
    elif layout == "transposed":  # a view: [B, S, H, D] storage seen as [B, H, S, D] or the reverse
        base = (
            torch.randn(batch, heads, seq, dim, generator=gen)
            if unsqueeze_dim == 2
            else torch.randn(batch, seq, heads, dim, generator=gen)
        )
        x = base.transpose(1, 2)
    elif layout == "head_slice":  # every other head of a wider tensor, as a view
        wide = torch.randn(batch, seq, 2 * heads, dim, generator=gen)
        x = wide[:, :, ::2] if unsqueeze_dim == 2 else wide[:, :, ::2].transpose(1, 2)
    else:
        raise ValueError(layout)
    x = x.to(dtype)
    # Exact zeros of both signs and a large magnitude, so signed-zero and rounding paths are hit.
    if x.is_contiguous():
        x.view(-1)[:4] = torch.tensor([0.0, -0.0, 3.0e4, -1.0e-3], dtype=dtype)
    cos, sin = _tables(table_batch or batch, seq, dim, dtype, rotated=rotated, seed=seed)
    return x, cos, sin


CASES = {
    # (B, S, H, D) as [B, S, H, D] sizes; Gemma 4 26B-A4B is H 16 / 8 kv at D 256 and H 16 / 2 kv at D 512.
    "sliding_q": {"shape_bshd": (2, 7, 16, 64)},
    "sliding_kv_odd_heads": {"shape_bshd": (1, 9, 3, 64)},
    "global_partial_rotary": {"shape_bshd": (1, 6, 2, 128), "rotated": 16},
    "half_not_pow2": {"shape_bshd": (2, 5, 4, 24)},
    "batch_broadcast_table": {"shape_bshd": (3, 4, 4, 32), "table_batch": 1},
    "heads_at_dim1": {"shape_bshd": (2, 5, 4, 32), "unsqueeze_dim": 1},
    "transposed_view": {"shape_bshd": (2, 5, 4, 32), "layout": "transposed"},
    "transposed_view_dim1": {"shape_bshd": (2, 5, 4, 32), "layout": "transposed", "unsqueeze_dim": 1},
    "head_slice_view": {"shape_bshd": (1, 6, 3, 32), "layout": "head_slice"},
    "single_token": {"shape_bshd": (1, 1, 2, 16)},
}


def _run(fn, x, cos, sin, unsqueeze_dim, grad):
    x = x.detach().clone().requires_grad_(True)
    out = fn(x, cos, sin, unsqueeze_dim)
    out.backward(grad)
    return out.detach(), x.grad


def _grad_for(out_shape, dtype, seed, transposed=False):
    gen = torch.Generator().manual_seed(seed + 7)
    g = torch.randn(*out_shape, generator=gen).to(dtype)
    # A non-contiguous output gradient, as a downstream transpose hands back.
    return g.transpose(1, 2).contiguous().transpose(1, 2) if transposed else g


def bit_exact_findings(dtypes=("bfloat16", "float16")) -> list[str]:
    """Forward and backward equal to the eager expression bit for bit, every case, narrow dtypes."""
    findings = []
    for dtype_name in dtypes:
        dtype = getattr(torch, dtype_name)
        for name, spec in CASES.items():
            unsqueeze_dim = spec.get("unsqueeze_dim", 2)
            x, cos, sin = _case(dtype=dtype, **spec)
            if not fusable(x, cos, sin, unsqueeze_dim):
                findings.append(f"{name}/{dtype_name}: not fusable")
                continue
            for transposed in (False, True):
                g = _grad_for(x.shape, dtype, 3, transposed)
                ref_out, ref_dx = _run(rotate_half_rotary_eager, x, cos, sin, unsqueeze_dim, g)
                out, dx = _run(rotate_half_rotary, x, cos, sin, unsqueeze_dim, g)
                if not torch.equal(out, ref_out):
                    bad = (out != ref_out).sum().item()
                    findings.append(f"{name}/{dtype_name}: forward differs at {bad} elements")
                if not torch.equal(dx, ref_dx):
                    bad = (dx != ref_dx).sum().item()
                    findings.append(f"{name}/{dtype_name}/grad_transposed={transposed}: backward differs at {bad}")
                if out.dtype != dtype or dx.dtype != dtype or out.shape != x.shape:
                    findings.append(f"{name}/{dtype_name}: dtype or shape changed")
    return findings


def wide_dtype_findings() -> list[str]:
    """fp64 to 1e-14 and fp32 to 2 ulp of the eager result, plus fp64 gradcheck of the custom backward."""
    findings = []
    for dtype, rtol, atol in ((torch.float64, 1e-14, 1e-14), (torch.float32, 2.5e-7, 1e-6)):
        for name, spec in CASES.items():
            unsqueeze_dim = spec.get("unsqueeze_dim", 2)
            x, cos, sin = _case(dtype=dtype, **spec)
            g = _grad_for(x.shape, dtype, 3)
            ref_out, ref_dx = _run(rotate_half_rotary_eager, x, cos, sin, unsqueeze_dim, g)
            out, dx = _run(rotate_half_rotary, x, cos, sin, unsqueeze_dim, g)
            if not torch.allclose(out, ref_out, rtol=rtol, atol=atol):
                findings.append(f"{name}/{dtype}: forward max err {(out - ref_out).abs().max().item():.3e}")
            if not torch.allclose(dx, ref_dx, rtol=rtol, atol=atol):
                findings.append(f"{name}/{dtype}: backward max err {(dx - ref_dx).abs().max().item():.3e}")
    for name in ("sliding_kv_odd_heads", "global_partial_rotary", "heads_at_dim1", "head_slice_view"):
        spec = CASES[name]
        x, cos, sin = _case(dtype=torch.float64, **spec)
        x = x.detach().clone().requires_grad_(True)
        unsqueeze_dim = spec.get("unsqueeze_dim", 2)
        if not torch.autograd.gradcheck(
            lambda t: rotate_half_rotary(t, cos, sin, unsqueeze_dim), (x,), eps=1e-6, atol=1e-9, raise_exception=False
        ):
            findings.append(f"{name}: fp64 gradcheck failed")
    return findings


def control_findings() -> list[str]:
    """The comparison catches a wrong kernel: one with the backward's sign flipped, and a forward that rounds once."""
    findings = []
    x, cos, sin = _case(dtype=torch.bfloat16, **CASES["sliding_q"])
    g = _grad_for(x.shape, torch.bfloat16, 3)
    ref_out, ref_dx = _run(rotate_half_rotary_eager, x, cos, sin, 2, g)

    def round_once(x, cos, sin, unsqueeze_dim):  # fp32 math, one final rounding: close, not equal
        return rotate_half_rotary_eager(x.float(), cos.float(), sin.float(), unsqueeze_dim).to(x.dtype)

    out, _ = _run(round_once, x, cos, sin, 2, g)
    if torch.equal(out, ref_out):
        findings.append("single-rounding control matched the eager rotary bit for bit")
    original = rotary_module._launch

    def forward_kernel_for_backward(src, cos, sin, unsqueeze_dim, backward):
        return original(src, cos, sin, unsqueeze_dim, backward=False)

    rotary_module._launch = forward_kernel_for_backward
    try:
        _, dx = _run(rotate_half_rotary, x, cos, sin, 2, g)
    finally:
        rotary_module._launch = original
    if torch.equal(dx, ref_dx):
        findings.append("a backward running the forward map matched the eager gradient")
    return findings


def gemma4_model_findings() -> list[str]:
    """A tiny Gemma 4 text model with sliding and proportional-rotary global layers (wider global heads, K = V):
    bf16 loss and every parameter gradient equal with the module's rotary pointed at the kernel."""
    findings = []
    config = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        sliding_window=4,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25},
        },
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    model = modeling_gemma4.Gemma4ForCausalLM(config).to(torch.bfloat16)
    ids = torch.randint(0, 128, (2, 11))
    calls = []

    def fused_everywhere(x, cos, sin, unsqueeze_dim=1):
        if not fusable(x, cos, sin, unsqueeze_dim):
            raise AssertionError(f"Gemma 4 call not fusable: x {tuple(x.shape)} cos {tuple(cos.shape)}")
        calls.append(x.shape[-1])
        return rotate_half_rotary(x, cos, sin, unsqueeze_dim)

    def loss_and_grads():
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    original = modeling_gemma4.apply_rotary_pos_emb
    ref_loss, ref_grads = loss_and_grads()
    modeling_gemma4.apply_rotary_pos_emb = fused_everywhere
    try:
        loss, grads = loss_and_grads()
    finally:
        modeling_gemma4.apply_rotary_pos_emb = original
    if sorted(set(calls)) != [16, 32] or len(calls) != 6:
        findings.append(f"expected 6 rotary calls over head dims 16 and 32, saw {calls}")
    if not torch.equal(loss, ref_loss):
        findings.append(f"loss {loss.item()!r} != eager {ref_loss.item()!r}")
    for name, ref in ref_grads.items():
        if name not in grads:
            findings.append(f"{name}: no gradient with the kernel")
        elif not torch.equal(grads[name], ref):
            findings.append(f"{name}: gradient differs at {(grads[name] != ref).sum().item()} elements")
    return findings
