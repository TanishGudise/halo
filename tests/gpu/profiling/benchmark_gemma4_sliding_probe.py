#!/usr/bin/env python
"""5-second B300 probe for Gemma 4 26B-A4B sliding-window attention candidates.

Benchmarks forward, backward, and total fwd+bwd latency (including Gemma 4's
native ``[B, S, H, D]`` layout cost) plus FP32-reference parity across:

  - ``halo_stock``      : Current ``sdpa_flex_sliding.flex_sliding_attention`` path
  - ``flex_pure_32``    : Pure arithmetic causal SWA ``BlockMask`` + current 32x64 bwd tiles
  - ``flex_pure_64``    : Pure arithmetic causal SWA ``BlockMask`` + 64x64 bwd tiles (8 warps)
  - ``flex_pure_64_w4`` : Pure arithmetic causal SWA ``BlockMask`` + 64x64 bwd tiles (4 warps)
  - ``fa2``             : Precompiled FlashAttention-2 directly on ``[B, S, H, D]``
  - ``fa4_fwd_only``    : Probe whether FA4 CuTe SM100 forward accepts ``D=256, W=1024``
  - ``fa4_fwd_fa2_bwd`` : Hybrid FA4 CuTe forward + FA2 backward on ``[B, S, H, D]``
  - ``fa4_full``        : Direct FA4 CuTe forward + backward (``window_size=(W-1, 0)``)
  - ``fa4_two_tri``     : FA4 CuTe sliding fwd + exact two-triangle pure-causal FA4 SM100 bwd
  - ``flex_flash``      : PyTorch 2.11 FlexAttention ``BACKEND="FLASH"`` (``BLOCK_SIZE=128``)
  - ``flex_flash_b256`` : PyTorch 2.11 FlexAttention ``BACKEND="FLASH"`` (``BLOCK_SIZE=(256, 128)``)

Each candidate runs in an isolated subprocess when ``--mode all`` (default) is
used so a kernel rejecting a shape cannot poison another candidate's CUDA context.
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import flex_sliding_attention
from tests.common.attention_stubs import causal_attention

ALL_MODES = (
    "halo_stock",
    "flex_pure_32",
    "flex_pure_64",
    "flex_pure_64_w4",
    "fa2",
    "fa4_fwd_only",
    "fa4_fwd_fa2_bwd",
    "fa4_full",
    "fa4_two_tri",
    "flex_flash",
    "flex_flash_b256",
)


def _fp32_sliding_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 causal sliding-window reference on ``[B, S, H, D]`` inputs."""
    q32 = q.detach().float().requires_grad_(True)
    k32 = k.detach().float().requires_grad_(True)
    v32 = v.detach().float().requires_grad_(True)
    g32 = grad_out.detach().float()

    seq = q32.shape[1]
    hq, hkv = q32.shape[2], k32.shape[2]
    rep = hq // hkv

    qt = q32.transpose(1, 2)
    kt = k32.transpose(1, 2).repeat_interleave(rep, dim=1)
    vt = v32.transpose(1, 2).repeat_interleave(rep, dim=1)

    pos = torch.arange(seq, device=q.device)
    allowed = (pos[None, :] <= pos[:, None]) & ((pos[:, None] - pos[None, :]) < window)
    scores = torch.matmul(qt, kt.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vt).transpose(1, 2)
    out.backward(g32)
    return out.detach(), q32.grad.detach(), k32.grad.detach(), v32.grad.detach()


def _diff_stats(actual: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    diff = (actual.detach().float() - ref.detach().float()).abs()
    return {"max": round(float(diff.max().item()), 6), "mean": round(float(diff.mean().item()), 6)}


def _make_pure_causal_block_mask(
    seq: int,
    window: int,
    device: torch.device,
    *,
    block_size: int | tuple[int, int] = 128,
):
    w = int(window)

    def mask_mod(_b, _h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < w)

    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=seq, KV_LEN=seq, device=device, BLOCK_SIZE=block_size)


def _align_lse_bhs(lse: torch.Tensor, batch: int, seq: int, heads: int) -> torch.Tensor:
    """Ensure ``softmax_lse`` is contiguous fp32 ``[B, H, S]``."""
    lse_f = lse.float()
    if lse_f.ndim == 3 and lse_f.shape == (batch, seq, heads) and seq != heads:
        lse_f = lse_f.transpose(1, 2)
    return lse_f.contiguous()


def _probe_fa4_api_info() -> dict[str, Any]:
    """Capture installed FA4 CuTeDSL version and ``_flash_attn_bwd`` signature for diagnostics."""
    info: dict[str, Any] = {}
    try:
        from flash_attn.cute import interface as cute_iface  # noqa: PLC0415

        bwd_fn = getattr(cute_iface, "_flash_attn_bwd", None)
        fwd_fn = getattr(cute_iface, "_flash_attn_fwd", None)
        if fwd_fn is not None:
            info["fwd_params"] = list(inspect.signature(fwd_fn).parameters)
        if bwd_fn is not None:
            info["bwd_params"] = list(inspect.signature(bwd_fn).parameters)
    except Exception as exc:
        info["import_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _fa4_call_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, window: int, scale: float):
    """Call FA4 CuTe forward and return ``(out, lse)`` regardless of minor API version differences."""
    from flash_attn.cute import interface as cute_iface  # noqa: PLC0415

    fn = getattr(cute_iface, "_flash_attn_fwd", None) or cute_iface.flash_attn_func
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {"softmax_scale": scale, "causal": True, "window_size": (window - 1, 0)}
    if "return_lse" in sig.parameters:
        kwargs["return_lse"] = True
    elif "return_softmax_lse" in sig.parameters:
        kwargs["return_softmax_lse"] = True
    # Filter to accepted kwargs in case a build renames window_size -> window_size_left/right.
    if "window_size" not in sig.parameters and "window_size_left" in sig.parameters:
        kwargs.pop("window_size")
        kwargs["window_size_left"] = window - 1
        kwargs["window_size_right"] = 0
    res = fn(q, k, v, **kwargs)
    if isinstance(res, tuple):
        return res[0], res[1]
    raise RuntimeError("FA4 forward did not return (out, lse); cannot pair with FA2 backward")


def _fa2_call_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call FA2 backward directly using forward ``(out, lse)`` on ``[B, S, H, D]`` tensors."""
    from flash_attn import flash_attn_interface as fa2_iface  # noqa: PLC0415

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dout_c = dout.contiguous()

    # FA2 expects lse shape [B, H, S] in contiguous fp32 (natural log).
    lse_fa2 = lse.float()
    if lse_fa2.ndim == 3 and lse_fa2.shape == (q.shape[0], q.shape[1], q.shape[2]) and q.shape[1] != q.shape[2]:
        lse_fa2 = lse_fa2.transpose(1, 2)
    lse_fa2 = lse_fa2.contiguous()

    bwd_fn = fa2_iface._flash_attn_backward
    try:
        # Matches flash-attn 2.7.4+ torch.ops.flash_attn._flash_attn_backward with separate
        # window_size_left / window_size_right integer arguments.
        bwd_fn(
            dout_c,
            q,
            k,
            v,
            out,
            lse_fa2,
            dq,
            dk,
            dv,
            0.0,
            float(scale),
            True,
            window - 1,
            0,
            0.0,
            None,
            False,
            None,
        )
    except TypeError:
        bwd_fn(
            dout_c,
            q,
            k,
            v,
            out,
            lse_fa2,
            dq,
            dk,
            dv,
            0.0,
            float(scale),
            True,
            (window - 1, 0),
            0.0,
            None,
            False,
            None,
        )
    return dq, dk, dv


class _FA4FwdFA2Bwd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, scale: float):
        out, lse = _fa4_call_fwd(q, k, v, window=window, scale=scale)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.window = window
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = _fa2_call_bwd(grad_out, q, k, v, out, lse, window=ctx.window, scale=ctx.scale)
        return dq, dk, dv, None, None


def _fa4_call_causal_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse_bhs: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call FA4 CuTe pure-causal SM100 backward (``window_size=(-1, -1)``) on ``[B, S, H, D]``."""
    from flash_attn.cute import interface as cute_iface  # noqa: PLC0415

    bwd_fn = cute_iface._flash_attn_bwd
    sig = inspect.signature(bwd_fn)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dout_c = dout.contiguous()
    lse_c = _align_lse_bhs(lse_bhs, q.shape[0], q.shape[1], q.shape[2])

    kwargs: dict[str, Any] = {"softmax_scale": float(scale), "causal": True}
    if "dq" in sig.parameters:
        kwargs["dq"] = dq
    if "dk" in sig.parameters:
        kwargs["dk"] = dk
    if "dv" in sig.parameters:
        kwargs["dv"] = dv
    if "deterministic" in sig.parameters:
        kwargs["deterministic"] = False

    res = bwd_fn(q, k, v, out, dout_c, lse_c, **kwargs)
    if isinstance(res, tuple) and len(res) >= 3 and all(isinstance(t, torch.Tensor) for t in res[:3]):
        return res[0], res[1], res[2]
    return dq, dk, dv


def _two_tri_sliding_bwd_with_fn(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    window: int,
    scale: float,
    causal_bwd_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact sliding-window backward via ONE batched pure-causal backward call (zero ``window_size``).

    Every query in block ``b`` (length ``W``) attends to two disjoint triangles:
      1. Same block ``b``: ``kv_local <= q_local`` (standard causal).
      2. Previous block ``b-1`` (``b >= 1``): ``kv_local >= q_local + 1`` (flipped causal on ``[:-1]`` vs ``[1:]``).

    Both triangles share the exact combined ``(out, lse)`` from forward so ``D_i = <dO_i, O_i>`` and
    ``P_{ij} = exp(S_{ij} - L_i)`` are identical to native sliding-window backward. Packing all
    ``B*N`` same-block and ``B*(N-1)`` flipped cross-block triangles (1-row padded with ``L=64.0``,
    ``Q=K=V=O=dO=0`` so dummy queries contribute exact 0) runs in one pure-causal kernel launch.
    """
    batch, seq, h_q, head_dim = q.shape
    h_kv = k.shape[2]
    w = int(window)
    lse_bhs = _align_lse_bhs(lse, batch, seq, h_q)

    if seq <= w:
        return causal_bwd_fn(
            dout.contiguous(), q.contiguous(), k.contiguous(), v.contiguous(), out.contiguous(), lse_bhs, scale=scale
        )

    pad = (-seq) % w
    seq_pad = seq + pad
    n_blk = seq_pad // w

    def _pad_seq(t: torch.Tensor) -> torch.Tensor:
        if pad == 0:
            return t.contiguous()
        zeros = torch.zeros((batch, pad, t.shape[2], t.shape[3]), device=t.device, dtype=t.dtype)
        return torch.cat((t, zeros), dim=1)

    qp = _pad_seq(q).view(batch, n_blk, w, h_q, head_dim)
    kp = _pad_seq(k).view(batch, n_blk, w, h_kv, head_dim)
    vp = _pad_seq(v).view(batch, n_blk, w, h_kv, head_dim)
    op = _pad_seq(out).view(batch, n_blk, w, h_q, head_dim)
    dop = _pad_seq(dout).view(batch, n_blk, w, h_q, head_dim)
    if pad:
        lse_p = torch.cat(
            (lse_bhs, torch.full((batch, h_q, pad), 64.0, device=lse_bhs.device, dtype=torch.float32)), dim=2
        )
    else:
        lse_p = lse_bhs
    lp = lse_p.view(batch, h_q, n_blk, w).transpose(1, 2).contiguous()

    def _flip_pad_q(t: torch.Tensor) -> torch.Tensor:
        z = torch.zeros((batch, n_blk - 1, 1, t.shape[3], t.shape[4]), device=t.device, dtype=t.dtype)
        return torch.cat((t[:, 1:, :-1].flip(2), z), dim=2)

    def _flip_pad_kv(t: torch.Tensor) -> torch.Tensor:
        z = torch.zeros((batch, n_blk - 1, 1, t.shape[3], t.shape[4]), device=t.device, dtype=t.dtype)
        return torch.cat((t[:, :-1, 1:].flip(2), z), dim=2)

    l_cross = torch.cat(
        (
            lp[:, 1:, :, :-1].flip(3),
            torch.full((batch, n_blk - 1, h_q, 1), 64.0, device=lp.device, dtype=torch.float32),
        ),
        dim=3,
    )

    n_same = batch * n_blk
    n_cross = batch * (n_blk - 1)
    q_all = torch.cat(
        (qp.reshape(n_same, w, h_q, head_dim), _flip_pad_q(qp).reshape(n_cross, w, h_q, head_dim)), dim=0
    )
    k_all = torch.cat(
        (kp.reshape(n_same, w, h_kv, head_dim), _flip_pad_kv(kp).reshape(n_cross, w, h_kv, head_dim)), dim=0
    )
    v_all = torch.cat(
        (vp.reshape(n_same, w, h_kv, head_dim), _flip_pad_kv(vp).reshape(n_cross, w, h_kv, head_dim)), dim=0
    )
    o_all = torch.cat(
        (op.reshape(n_same, w, h_q, head_dim), _flip_pad_q(op).reshape(n_cross, w, h_q, head_dim)), dim=0
    )
    do_all = torch.cat(
        (dop.reshape(n_same, w, h_q, head_dim), _flip_pad_q(dop).reshape(n_cross, w, h_q, head_dim)), dim=0
    )
    l_all = torch.cat((lp.reshape(n_same, h_q, w), l_cross.reshape(n_cross, h_q, w)), dim=0)

    dq_all, dk_all, dv_all = causal_bwd_fn(do_all, q_all, k_all, v_all, o_all, l_all, scale=scale)

    dq_same = dq_all[:n_same].reshape(batch, n_blk, w, h_q, head_dim).clone()
    dk_same = dk_all[:n_same].reshape(batch, n_blk, w, h_kv, head_dim).clone()
    dv_same = dv_all[:n_same].reshape(batch, n_blk, w, h_kv, head_dim).clone()

    dq_same[:, 1:, :-1] += dq_all[n_same:].reshape(batch, n_blk - 1, w, h_q, head_dim)[:, :, :-1].flip(2)
    dk_same[:, :-1, 1:] += dk_all[n_same:].reshape(batch, n_blk - 1, w, h_kv, head_dim)[:, :, :-1].flip(2)
    dv_same[:, :-1, 1:] += dv_all[n_same:].reshape(batch, n_blk - 1, w, h_kv, head_dim)[:, :, :-1].flip(2)

    return (
        dq_same.reshape(batch, seq_pad, h_q, head_dim)[:, :seq].contiguous(),
        dk_same.reshape(batch, seq_pad, h_kv, head_dim)[:, :seq].contiguous(),
        dv_same.reshape(batch, seq_pad, h_kv, head_dim)[:, :seq].contiguous(),
    )


class _FA4SlidingTwoTri(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, scale: float):
        out, lse = _fa4_call_fwd(q, k, v, window=window, scale=scale)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.window = window
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = _two_tri_sliding_bwd_with_fn(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            window=ctx.window,
            scale=ctx.scale,
            causal_bwd_fn=_fa4_call_causal_bwd,
        )
        return dq, dk, dv, None, None


def _build_runner(
    mode: str,
    *,
    seq: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    window: int,
    scale: float,
    device: torch.device,
):
    """Return ``(run_fwd, supports_bwd)`` accepting ``[B, S, H, D]`` tensors."""
    if mode == "halo_stock":
        patch_sdpa_for_wide_heads()
        module = causal_attention(heads, kv_heads, head_dim)
        pos = torch.arange(seq, device=device)
        dense_mask = ((pos[None] <= pos[:, None]) & ((pos[:, None] - pos[None]) < window))[None, None]

        def run_fwd(q, k, v):
            # Matches Gemma4TextAttention.forward: [B, S, H, D] -> transpose(1, 2) into flex_sliding_attention.
            out, _ = flex_sliding_attention(
                module,
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                dense_mask,
                scaling=scale,
                sliding_window=window,
            )
            return out

        return run_fwd, True

    if mode in ("flex_pure_32", "flex_pure_64", "flex_pure_64_w4"):
        block_mask = _make_pure_causal_block_mask(seq, window, device)
        if mode == "flex_pure_32":
            kernel_options = {
                "BLOCK_M": 128,
                "BLOCK_N": 64,
                "BLOCK_M1": 32,
                "BLOCK_N1": 64,
                "BLOCK_M2": 64,
                "BLOCK_N2": 32,
                "num_warps": 8,
                "num_stages": 2,
            }
        elif mode == "flex_pure_64":
            kernel_options = {
                "BLOCK_M": 128,
                "BLOCK_N": 64,
                "BLOCK_M1": 64,
                "BLOCK_N1": 64,
                "BLOCK_M2": 64,
                "BLOCK_N2": 64,
                "num_warps": 8,
                "num_stages": 2,
            }
        else:
            kernel_options = {
                "BLOCK_M": 128,
                "BLOCK_N": 64,
                "BLOCK_M1": 64,
                "BLOCK_N1": 64,
                "BLOCK_M2": 64,
                "BLOCK_N2": 64,
                "num_warps": 4,
                "num_stages": 2,
            }

        compiled_flex = torch.compile(flex_attention, dynamic=True)

        def run_fwd(q, k, v):
            # Include real [B, S, H, D] -> [B, H, S, D] contiguous and output transpose cost.
            qt = q.transpose(1, 2).contiguous()
            kt = k.transpose(1, 2).contiguous()
            vt = v.transpose(1, 2).contiguous()
            out = compiled_flex(
                qt,
                kt,
                vt,
                block_mask=block_mask,
                scale=scale,
                enable_gqa=(heads != kv_heads),
                kernel_options=kernel_options,
            )
            return out.transpose(1, 2).contiguous()

        return run_fwd, True

    if mode == "fa2":
        from flash_attn import flash_attn_func  # noqa: PLC0415

        def run_fwd(q, k, v):
            return flash_attn_func(q, k, v, causal=True, window_size=(window - 1, 0), softmax_scale=scale)

        return run_fwd, True

    if mode == "fa4_fwd_only":
        from flash_attn.cute import flash_attn_func  # noqa: PLC0415

        def run_fwd(q, k, v):
            out = flash_attn_func(q, k, v, causal=True, window_size=(window - 1, 0), softmax_scale=scale)
            return out[0] if isinstance(out, tuple) else out

        return run_fwd, False

    if mode == "fa4_fwd_fa2_bwd":

        def run_fwd(q, k, v):
            return _FA4FwdFA2Bwd.apply(q, k, v, window, scale)

        return run_fwd, True

    if mode == "fa4_full":
        from flash_attn.cute import flash_attn_func  # noqa: PLC0415

        def run_fwd(q, k, v):
            out = flash_attn_func(q, k, v, causal=True, window_size=(window - 1, 0), softmax_scale=scale)
            return out[0] if isinstance(out, tuple) else out

        return run_fwd, True

    if mode == "fa4_two_tri":

        def run_fwd(q, k, v):
            return _FA4SlidingTwoTri.apply(q, k, v, window, scale)

        return run_fwd, True

    if mode in ("flex_flash", "flex_flash_b256"):
        block_size: int | tuple[int, int] = (256, 128) if mode == "flex_flash_b256" else 128
        block_mask = _make_pure_causal_block_mask(seq, window, device, block_size=block_size)
        # dynamic=False specializes the captured window int so Inductor FLASH's CuteDSL template
        # never rejects it via _has_unsupported_captured_scalars.
        compiled_flex = torch.compile(flex_attention, dynamic=False)

        def run_fwd(q, k, v):
            # Pass zero-copy [B, H, S, D] views of [B, S, H, D]; Inductor's flash_attention CuteDSL
            # template transposes back to contiguous [B, S, H, D] and preserves input strides on out.
            out = compiled_flex(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                block_mask=block_mask,
                scale=scale,
                enable_gqa=(heads != kv_heads),
                kernel_options={"BACKEND": "FLASH"},
            )
            out_bshd = out.transpose(1, 2)
            return out_bshd if out_bshd.is_contiguous() else out_bshd.contiguous()

        return run_fwd, True

    raise ValueError(f"Unknown mode: {mode}")


def _run_single_mode(args: argparse.Namespace) -> dict[str, Any]:
    import triton  # noqa: PLC0415 - GPU container dependency

    device = torch.device("cuda")
    record: dict[str, Any] = {
        "mode": args.mode,
        "batch": args.batch,
        "seq": args.seq,
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "window": args.window,
        "layers": args.layers,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }

    try:
        # 1. Parity check on compact sequence (S = min(seq, parity_seq)) vs exact FP32 reference.
        p_seq = min(args.seq, args.parity_seq)
        torch.manual_seed(42)
        pq = torch.randn(args.batch, p_seq, args.heads, args.head_dim, device=device, dtype=torch.bfloat16)
        pk = torch.randn(args.batch, p_seq, args.kv_heads, args.head_dim, device=device, dtype=torch.bfloat16)
        pv = torch.randn(args.batch, p_seq, args.kv_heads, args.head_dim, device=device, dtype=torch.bfloat16)
        pg = torch.randn(args.batch, p_seq, args.heads, args.head_dim, device=device, dtype=torch.bfloat16)
        ref_out, ref_dq, ref_dk, ref_dv = _fp32_sliding_reference(pq, pk, pv, pg, window=args.window, scale=args.scale)

        p_fwd, supports_bwd = _build_runner(
            args.mode,
            seq=p_seq,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            window=args.window,
            scale=args.scale,
            device=device,
        )
        pq_g = pq.detach().clone().requires_grad_(supports_bwd)
        pk_g = pk.detach().clone().requires_grad_(supports_bwd)
        pv_g = pv.detach().clone().requires_grad_(supports_bwd)
        if supports_bwd:
            p_out = p_fwd(pq_g, pk_g, pv_g)
            p_out.backward(pg)
            record["parity"] = {
                "seq": p_seq,
                "out": _diff_stats(p_out, ref_out),
                "dq": _diff_stats(pq_g.grad, ref_dq),
                "dk": _diff_stats(pk_g.grad, ref_dk),
                "dv": _diff_stats(pv_g.grad, ref_dv),
            }
            # Also measure parity at realistic Gemma 4 QK-norm RMS scales (rms(Q)~1.0, rms(K)~0.0625 => std(S)~1.0).
            pk_s = (pk * 0.0625).detach()
            ref_so, ref_sdq, ref_sdk, ref_sdv = _fp32_sliding_reference(
                pq, pk_s, pv, pg, window=args.window, scale=args.scale
            )
            pq_sg = pq.detach().clone().requires_grad_(True)
            pk_sg = pk_s.detach().clone().requires_grad_(True)
            pv_sg = pv.detach().clone().requires_grad_(True)
            p_so = p_fwd(pq_sg, pk_sg, pv_sg)
            p_so.backward(pg)
            record["parity_gemma4_scaled"] = {
                "seq": p_seq,
                "out": _diff_stats(p_so, ref_so),
                "dq": _diff_stats(pq_sg.grad, ref_sdq),
                "dk": _diff_stats(pk_sg.grad, ref_sdk),
                "dv": _diff_stats(pv_sg.grad, ref_sdv),
            }
        else:
            with torch.no_grad():
                p_out = p_fwd(pq_g, pk_g, pv_g)
            record["parity"] = {"seq": p_seq, "out": _diff_stats(p_out, ref_out)}

        # 2. Full-sequence timing at S=args.seq (e.g., 16384), including [B, S, H, D] layout cost.
        torch.manual_seed(123)
        q = torch.randn(args.batch, args.seq, args.heads, args.head_dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(args.batch, args.seq, args.kv_heads, args.head_dim, device=device, dtype=torch.bfloat16)
        v = torch.randn(args.batch, args.seq, args.kv_heads, args.head_dim, device=device, dtype=torch.bfloat16)
        grad = torch.randn(args.batch, args.seq, args.heads, args.head_dim, device=device, dtype=torch.bfloat16)

        run_fwd, supports_bwd = _build_runner(
            args.mode,
            seq=args.seq,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            window=args.window,
            scale=args.scale,
            device=device,
        )

        q.requires_grad_(supports_bwd)
        k.requires_grad_(supports_bwd)
        v.requires_grad_(supports_bwd)

        # Warm up compilation / JIT caches before benchmarking.
        for _ in range(2):
            q.grad = k.grad = v.grad = None
            out = run_fwd(q, k, v)
            if supports_bwd:
                out.backward(grad)
        torch.cuda.synchronize()

        def bench_fwd():
            with torch.no_grad():
                run_fwd(q.detach(), k.detach(), v.detach())

        fwd_ms = float(triton.testing.do_bench(bench_fwd, warmup=args.warmup, rep=args.rep))
        record["fwd_ms"] = round(fwd_ms, 4)
        record["fwd_x25_ms"] = round(fwd_ms * args.layers, 2)

        if supports_bwd:

            def bench_fwd_bwd():
                q.grad = k.grad = v.grad = None
                out = run_fwd(q, k, v)
                out.backward(grad)

            total_ms = float(triton.testing.do_bench(bench_fwd_bwd, warmup=args.warmup, rep=args.rep))
            bwd_ms = max(0.0, total_ms - fwd_ms)
            record["bwd_ms"] = round(bwd_ms, 4)
            record["total_ms"] = round(total_ms, 4)
            record["bwd_x25_ms"] = round(bwd_ms * args.layers, 2)
            record["total_x25_ms"] = round(total_ms * args.layers, 2)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        if args.mode.startswith(("fa4_", "flex_flash")):
            record["fa4_api"] = _probe_fa4_api_info()

    return record


def _print_table(records: list[dict[str, Any]], layers: int) -> None:
    stock = next((r.get("total_x25_ms") for r in records if r["mode"] == "halo_stock"), None)
    header = (
        f"| Mode | Fwd (ms) | Bwd (ms) | Total (ms) | ×{layers} Fwd (ms) | ×{layers} Bwd (ms) | "
        f"×{layers} Total (ms) | vs Stock | Max Diff (out / dQ / dK / dV) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---|"
    print("\n" + header)
    print(sep)
    for r in records:
        if "error" in r:
            print(f"| `{r['mode']}` | — | — | — | — | — | — | ERROR | `{r['error'][:80]}` |")
            continue
        fwd = f"{r['fwd_ms']:.3f}"
        bwd = f"{r['bwd_ms']:.3f}" if "bwd_ms" in r else "—"
        tot = f"{r['total_ms']:.3f}" if "total_ms" in r else "—"
        fx = f"{r['fwd_x25_ms']:.1f}"
        bx = f"{r['bwd_x25_ms']:.1f}" if "bwd_x25_ms" in r else "—"
        tx = f"{r['total_x25_ms']:.1f}" if "total_x25_ms" in r else "—"
        if stock and "total_x25_ms" in r:
            delta = r["total_x25_ms"] - stock
            vs = f"{delta:+.1f} ms ({stock / r['total_x25_ms']:.2f}×)"
        else:
            vs = "—"
        p = r.get("parity", {})
        if "dq" in p:
            diff_str = f"{p['out']['max']:.4f} / {p['dq']['max']:.4f} / {p['dk']['max']:.4f} / {p['dv']['max']:.4f}"
        elif "out" in p:
            diff_str = f"{p['out']['max']:.4f} / — / — / —"
        else:
            diff_str = "—"
        print(f"| `{r['mode']}` | {fwd} | {bwd} | {tot} | {fx} | {bx} | {tx} | {vs} | {diff_str} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", *ALL_MODES), default="all")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=16384)
    parser.add_argument("--parity-seq", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--layers", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rep", type=int, default=25)
    parser.add_argument("--out", help="Optional JSONL output path")
    args = parser.parse_args()

    if args.mode == "all":
        records: list[dict[str, Any]] = []
        for mode in ALL_MODES:
            cmd = [
                sys.executable,
                __file__,
                "--mode",
                mode,
                "--batch",
                str(args.batch),
                "--seq",
                str(args.seq),
                "--parity-seq",
                str(args.parity_seq),
                "--heads",
                str(args.heads),
                "--kv-heads",
                str(args.kv_heads),
                "--head-dim",
                str(args.head_dim),
                "--window",
                str(args.window),
                "--scale",
                str(args.scale),
                "--layers",
                str(args.layers),
                "--warmup",
                str(args.warmup),
                "--rep",
                str(args.rep),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            lines = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")]
            if lines:
                rec = json.loads(lines[-1])
            else:
                err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["subprocess failed"]
                rec = {"mode": mode, "error": f"rc={proc.returncode}: {err_tail[0][:240]}"}
            records.append(rec)
            print(json.dumps(rec), flush=True)
            if args.out:
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
        _print_table(records, args.layers)
        return 0

    record = _run_single_mode(args)
    print(json.dumps(record), flush=True)
    if args.out:
        with open(args.out, "a") as fh:
            fh.write(json.dumps(record) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
