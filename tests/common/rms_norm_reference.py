"""Liger's llama-mode RMSNorm backward as it runs with a given number of programs (its ``rms_norm_backward`` takes the
SM count off the device, one on CPU), for ``halo/kernels/rms_norm_backward.py``'s bit-for-bit checks."""

from __future__ import annotations

import math
import types

import numpy as np
import torch
import triton.language as tl
import triton.runtime.interpreter as interpreter
from liger_kernel.ops import rms_norm as liger_rms_norm
from liger_kernel.ops.rms_norm import (
    _CASTING_MODE_LLAMA,
    _block_rms_norm_backward_kernel,
    _rms_norm_backward_kernel,
)
from liger_kernel.ops.utils import calculate_settings, torch_to_triton_dtype

from halo.kernels import rms_norm_backward
from halo.kernels.rms_norm_backward import exact_rms_norm_backward

# (rows, cols): the per-row kernel (wide rows; narrow rows under the block kernel's row floor) and the 16-row block
# kernel, each with a ragged tail: a last program short of rows, a last block short of 16.
CASES = ((37, 2560), (100, 128), (32784, 128), (32768 + 40, 96))
# (programs as the SM count, in_place): some programs take one more row or block than others, and at 132 the small
# cases leave programs idle; Qwen3's llama-mode norms run in place.
LAUNCHES = ((7, True), (132, True), (7, False))


def interpreter_compat() -> None:
    """Two gaps between Triton's interpreter and a compiled launch that Liger's kernels hit: a Python float argument
    passes through as is, where a compiled launch passes an fp32 scalar (they call ``.to`` on it); and a scalar's
    ``__index__`` calls ``int`` on a one-element array, which numpy 2.4 refuses (their loops ``range`` over scalars).
    Only for interpreted probes, in their own process."""
    convert, patch_tensor = interpreter._implicit_cvt, interpreter._patch_lang_tensor

    def implicit_cvt(arg):
        if isinstance(arg, float):
            return tl.tensor(interpreter.TensorHandle(np.array([arg], dtype=np.float32), tl.float32), tl.float32)
        return convert(arg)

    def patch_lang_tensor(tensor, scope):
        patch_tensor(tensor, scope)
        scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.reshape(-1)[0]))

    interpreter._implicit_cvt = implicit_cvt
    interpreter._patch_lang_tensor = patch_lang_tensor


def inputs(rows: int, cols: int, device: str, dtype: torch.dtype = torch.bfloat16, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, cols, generator=generator) * 2).to(dtype)
    w = (1 + torch.randn(cols, generator=generator) * 0.1).to(dtype)
    dy = torch.randn(rows, cols, generator=generator).to(dtype)
    rstd = torch.rsqrt(x.float().pow(2).mean(-1) + 1e-6)
    return dy.to(device), x.to(device), w.to(device), rstd.to(device)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _autograd_reference(dy, x, w):
    """dX and dW of the llama-mode norm through autograd in fp64, for a sanity bound on Liger's own."""
    xr, wr = x.double().requires_grad_(), w.double().requires_grad_()
    y = (xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + 1e-6)) * wr
    y.backward(dy.double())
    return xr.grad, wr.grad


def liger_backward(dY, X, W, RSTD, programs: int, in_place: bool = True):
    """``liger_kernel.ops.rms_norm.rms_norm_backward`` (llama, a weight, no row_mode) with ``programs`` programs."""
    n_rows, n_cols = dY.shape
    block_size, num_warps = calculate_settings(n_cols)
    _dW = torch.empty((programs, n_cols), dtype=torch.float32, device=W.device)
    dX = dY if in_place else torch.zeros_like(dY)
    common = (dY, dY.stride(0), dX, dX.stride(0), X, X.stride(0), torch_to_triton_dtype[X.dtype], W, W.stride(0))
    common += (RSTD, RSTD.stride(0), _dW, _dW.stride(0), n_rows, n_cols, 0.0)
    if block_size > 256 or n_rows < 4096 * 8:
        _rms_norm_backward_kernel[(programs,)](
            *common,
            math.ceil(n_rows / programs),
            _CASTING_MODE_LLAMA.value,
            elementwise_affine=True,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    else:
        _block_rms_norm_backward_kernel[(programs,)](
            *common,
            _CASTING_MODE_LLAMA.value,
            elementwise_affine=True,
            BLOCK_SIZE=block_size,
            BLOCK_ROW=16,
            num_warps=num_warps,
        )
    return dX, _dW.sum(dim=0).to(W.dtype)


def mismatches(device: str = "cpu", dtype: torch.dtype = torch.bfloat16) -> list[str]:
    """Every (case, programs, in_place) whose dX or dW differs from Liger's in any bit, and any case where Liger's own
    gradients are not finite and near autograd's (a comparison of garbage would pass vacuously). Triton's interpreter
    multiplies bf16 by bf16 wrongly, so an interpreted probe passes fp32: the same partition and order."""
    found = []
    for rows, cols in CASES:
        dy, x, w, rstd = inputs(rows, cols, device, dtype)
        block_size, num_warps = calculate_settings(cols)
        want_dx, want_dw = _autograd_reference(dy.cpu(), x.cpu(), w.cpu())
        for programs, in_place in LAUNCHES:
            want = liger_backward(dy.clone(), x, w, rstd, programs, in_place)
            dx_err = (want[0].double().cpu() - want_dx).abs().max().item()
            dw_err = ((want[1].double().cpu() - want_dw).abs().max() / want_dw.abs().max()).item()
            if not (dx_err < 0.05 and dw_err < 0.02):
                found.append(f"{rows}x{cols} programs={programs}: Liger off autograd (dX {dx_err}, dW {dw_err})")
            got = exact_rms_norm_backward(dy.clone(), x, w, rstd, 0.0, block_size, num_warps, in_place, programs)
            for name, a, b in (("dX", got[0], want[0]), ("dW", got[1], want[1])):
                if not torch.equal(_bits(a), _bits(b)):
                    diff = (a.float() - b.float()).abs().max().item()
                    found.append(f"{rows}x{cols} programs={programs} in_place={in_place} {name} max diff {diff}")
    return found


def control_findings(device: str = "cpu", dtype: torch.dtype = torch.float32) -> list[str]:
    """The bit comparison catches a dW added in another order: Liger's own kernel with a different program count."""
    dy, x, w, rstd = inputs(32784, 128, device, dtype)
    seven = liger_backward(dy.clone(), x, w, rstd, 7)[1]
    eight = liger_backward(dy.clone(), x, w, rstd, 8)[1]
    return [] if not torch.equal(_bits(seven), _bits(eight)) else ["7 and 8 programs summed dW to the same bits"]


def apply_findings() -> list[str]:
    """``ExactRMSNormFunction.apply`` against ``LigerRMSNormFunction.apply`` through autograd, fp32 on the per-row and
    block paths: the same output, dX and dW bits. The interpreter has no libdevice ``rsqrt``, so both take a torch
    forward with Liger's return contract, and the exact backward is let through off CUDA with one SM."""

    def torch_forward(X, W, eps, offset, casting_mode, row_mode):
        shape = X.shape
        rows = X.view(-1, shape[-1])
        rstd = torch.rsqrt(rows.float().pow(2).mean(-1) + eps)
        block_size, num_warps = calculate_settings(shape[-1])
        normed = (rows * rstd[:, None]).to(X.dtype) * (W + offset)
        return normed.view(shape), rows, rstd, block_size, num_warps, _CASTING_MODE_LLAMA.value

    liger_rms_norm.rms_norm_forward = torch_forward
    rms_norm_backward._takes_exact_backward = lambda ctx, dY: ctx.casting_mode == _CASTING_MODE_LLAMA.value
    torch.cuda.get_device_properties = lambda device: types.SimpleNamespace(multi_processor_count=1)
    generator = torch.Generator().manual_seed(0)
    found = []
    for shape in ((1, 40, 2560), (1, 2100, 16, 128)):
        x = torch.randn(*shape, generator=generator)
        w = 1 + 0.1 * torch.randn(shape[-1], generator=generator)
        dy = torch.randn(*shape, generator=generator)
        results = []
        for function in (liger_rms_norm.LigerRMSNormFunction, rms_norm_backward.ExactRMSNormFunction):
            xr, wr = x.clone().requires_grad_(), w.clone().requires_grad_()
            function.apply(xr, wr, 1e-6, 0.0, "llama", True, None).backward(dy.clone())
            results.append((xr.grad, wr.grad))
        for name, want, got in zip(("dX", "dW"), results[0], results[1], strict=True):
            if not (torch.equal(_bits(want), _bits(got)) and got.isfinite().all()):
                found.append(f"{shape} {name}")
    return found
