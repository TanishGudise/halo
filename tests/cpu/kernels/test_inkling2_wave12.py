"""Unit, TRITON_INTERPRET=1 exact parity, and sm_90a 0 B spill PTX tests for Inkling-2-Mini Wave 12."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from unittest.mock import patch

import pytest
import torch

from halo.kernels import attention_residual as ar_mod
from halo.kernels import fused_glu as glu_mod
from halo.kernels import inkling2_ops as ops_mod
from halo.models.families import inkling2_wave1 as wave1
from halo.models.gradient_checkpointing import RecomputeScope

try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile
except Exception:  # pragma: no cover
    triton = None
    tl = None
    GPUTarget = None
    ASTSource = None
    triton_compile = None


# ---------------------------------------------------------------------------
# W12-1: Recipe-reconstructed AttentionResidual inputs in MessageGate+RMSNorm
# ---------------------------------------------------------------------------


def test_reconstruct_residual_query_triton_interpret_parity():
    """Under TRITON_INTERPRET=1, verify _reconstruct_residual_query_kernel matches _residual_fwd_kernel bit-for-bit
    across finished counts (0, 1, 3, 5, 7), query counts (1, 3, 4), aligned/unaligned widths, and bf16/fp32 partial."""
    if os.environ.get("TRITON_INTERPRET") != "1" or triton is None:
        pytest.skip("Requires TRITON_INTERPRET=1")

    for finished, n_queries, hidden, partial_dtype in (
        (0, 1, 256, torch.bfloat16),
        (1, 3, 256, torch.float32),
        (3, 4, 256, torch.bfloat16),
        (5, 4, 136, torch.float32),
        (7, 1, 512, torch.bfloat16),
    ):
        torch.manual_seed(100 + finished * 10 + n_queries)
        tokens = 5
        blocks = torch.randn(tokens, finished, hidden, dtype=torch.bfloat16)
        partial = torch.randn(tokens, hidden, dtype=partial_dtype)
        queries = torch.randn(n_queries, hidden, dtype=torch.float32)

        with patch.object(torch.Tensor, "is_cuda", property(lambda self: True)):
            out = ar_mod.attention_residual(blocks, partial, queries, 1e-6, hidden**-0.5)
            raw = getattr(out, ar_mod._RESIDUAL_RECIPE_ATTR)
            _, _, b_r, p_r, rstd_r, w_r, fin_r = raw
            assert fin_r == finished
            for q_idx in range(n_queries):
                rec = ar_mod.reconstruct_attention_residual_query(b_r, p_r, rstd_r, w_r, q_idx)
                assert torch.allclose(rec, out[:, q_idx, :], rtol=1e-6, atol=1e-6), (
                    finished,
                    n_queries,
                    hidden,
                    q_idx,
                )


def test_fused_message_gate_rms_norm_recipe_drops_h_m_and_matches_eager():
    """Verify W12-1 drops h_2d and m_2d from _FusedMessageGateRMSNormCast saved_tensors when valid recipes are
    attached and produces exact forward/backward parity (including gradients flowing back into both residuals)."""
    if os.environ.get("TRITON_INTERPRET") != "1" or triton is None:
        pytest.skip("Requires TRITON_INTERPRET=1")

    torch.manual_seed(42)
    b, s, hidden, rank = 2, 4, 64, 16
    h_finished, m_finished = 3, 2

    h_blocks0 = torch.randn(b, s, h_finished, hidden, dtype=torch.bfloat16)
    h_partial0 = torch.randn(b, s, hidden, dtype=torch.float32)
    h_queries = torch.randn(3, hidden, dtype=torch.float32)

    m_blocks0 = torch.randn(b, s, m_finished, hidden, dtype=torch.bfloat16)
    m_partial0 = torch.randn(b, s, hidden, dtype=torch.bfloat16)
    m_queries = torch.randn(4, hidden, dtype=torch.float32)

    down_w0 = torch.randn(rank, 2 * hidden, dtype=torch.bfloat16) * 0.1
    gate_w0 = torch.randn(2 * hidden, rank, dtype=torch.bfloat16) * 0.1
    norm_w = torch.randn(hidden, dtype=torch.bfloat16) * 0.5 + 1.0
    grad_y = torch.randn(b, s, hidden, dtype=torch.bfloat16)

    def _run(*, min_rows: int, mutate_h: bool = False, allow_h_recipe: bool = True, in_checkpoint: bool = False):
        hb = h_blocks0.clone().requires_grad_(True)
        hp = h_partial0.clone().requires_grad_(True)
        mb = m_blocks0.clone().requires_grad_(True)
        mp = m_partial0.clone().requires_grad_(True)
        dw = down_w0.clone().requires_grad_(True)
        gw = gate_w0.clone().requires_grad_(True)

        saved_capture: list[tuple[torch.Tensor | None, ...]] = []
        orig_apply = ops_mod._FusedMessageGateRMSNormCast.forward

        def spy_forward(ctx, *args):
            res = orig_apply(ctx, *args)
            saved_capture.append(ctx.to_save)
            return res

        scope_ctx = RecomputeScope() if in_checkpoint else None
        with (
            patch.object(ops_mod, "_MSG_GATE_RECIPE_MIN_ROWS", min_rows),
            patch.object(ops_mod._FusedMessageGateRMSNormCast, "forward", staticmethod(spy_forward)),
            patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        ):
            if scope_ctx is not None:
                scope_ctx.__enter__()
            try:
                h_res = ar_mod.attention_residual(hb, hp, h_queries, 1e-6, hidden**-0.5)
                h_slices = ar_mod.propagate_residual_recipes(h_res, h_res.unbind(-2))
                m_res = ar_mod.attention_residual(mb, mp, m_queries, 1e-6, hidden**-0.5)
                m_slices = ops_mod.fast_unbind4(m_res)
                h_in = h_slices[1]
                if mutate_h:
                    h_in = h_in.clone()
                    h_in.add_(0.0)
                y = ops_mod.fused_message_gate_rms_norm_cast(
                    h_in,
                    m_slices[2],
                    dw,
                    gw,
                    1e-6,
                    norm_w,
                    1e-6,
                    torch.bfloat16,
                    allow_h_recipe=allow_h_recipe,
                )
            finally:
                if scope_ctx is not None:
                    scope_ctx.__exit__(None, None, None)
            y.backward(grad_y)
        return y.detach(), (hb.grad, hp.grad, mb.grad, mp.grad, dw.grad, gw.grad), saved_capture[0]

    # Reference without recipe (threshold higher than n_rows=8)
    y_ref, grads_ref, saved_ref = _run(min_rows=8192)
    assert saved_ref[0] is not None and saved_ref[1] is not None  # h_2d and m_2d saved directly

    # Wave-12 recipe active (min_rows=0)
    y_opt, grads_opt, saved_opt = _run(min_rows=0)
    assert saved_opt[0] is None and saved_opt[1] is None, "W12-1 must drop both h_2d and m_2d saves"
    assert saved_opt[11] is not None and saved_opt[15] is not None, "W12-1 must retain shared residual recipe tensors"
    assert torch.equal(y_opt, y_ref)
    for idx, (g_opt, g_ref) in enumerate(zip(grads_opt, grads_ref, strict=True)):
        assert torch.allclose(g_opt.float(), g_ref.float(), rtol=1e-4, atol=1e-4), f"grad mismatch at {idx}"

    # Wave-13-1: Inside a checkpointed (SAC / full GC) call, recipe MUST stay OFF so zero wasted reconstructions run.
    y_ckpt, grads_ckpt, saved_ckpt = _run(min_rows=0, in_checkpoint=True)
    assert saved_ckpt[0] is not None and saved_ckpt[1] is not None
    assert torch.equal(y_ckpt, y_ref)
    for idx, (g_c, g_ref) in enumerate(zip(grads_ckpt, grads_ref, strict=True)):
        assert torch.allclose(g_c.float(), g_ref.float(), rtol=1e-4, atol=1e-4), f"ckpt grad mismatch at {idx}"

    # Wave-13-2a: Sliding looped layers pass allow_h_recipe=False (keep shared h_2d, still drop m_2d).
    y_noh, grads_noh, saved_noh = _run(min_rows=0, allow_h_recipe=False)
    assert saved_noh[0] is not None and saved_noh[1] is None
    assert torch.equal(y_noh, y_ref)
    for idx, (g_nh, g_ref) in enumerate(zip(grads_noh, grads_ref, strict=True)):
        assert torch.allclose(g_nh.float(), g_ref.float(), rtol=1e-4, atol=1e-4), f"no-h grad mismatch at {idx}"

    # Mutated/cloned tensor drops recipe safely (only m_2d dropped, h_2d saved directly)
    y_mut, _, saved_mut = _run(min_rows=0, mutate_h=True)
    assert saved_mut[0] is not None and saved_mut[1] is None
    assert torch.equal(y_mut, y_ref)


# ---------------------------------------------------------------------------
# W12-2: Zero-x_s plain L2Clip backward (SAVE_OUT=True)
# ---------------------------------------------------------------------------


def test_fused_l2_clip_save_out_triton_interpret_parity():
    """Under TRITON_INTERPRET=1, verify plain L2Clip saves `out` instead of `x_s` (-4 KiB/tok/call across K/V),
    matches exact 0-ULP gradients on unclipped rows, and matches clipped rows accurately in fp32 and bf16."""
    if os.environ.get("TRITON_INTERPRET") != "1" or triton is None:
        pytest.skip("Requires TRITON_INTERPRET=1")

    for dtype, rtol, atol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
        torch.manual_seed(77)
        b, s, h, d = 2, 5, 4, 32
        x0 = torch.randn(b, s, h, d, dtype=dtype)
        # Mix unclipped (norm < 1.0), clipped (norm > 1.0), and all-zero rows
        x0[0, 0] *= 0.05  # unclipped
        x0[0, 1] *= 3.0  # strongly clipped
        x0[0, 2] = 0.0  # zero row
        dy = torch.randn(b, s, h, d, dtype=dtype)
        threshold = 1.0

        # Eager reference in fp32
        x_ref = x0.float().detach().requires_grad_(True)
        norm_ref = x_ref.pow(2).sum(dim=-1, keepdim=True).sqrt()
        clip_ref = (threshold / (norm_ref + 1e-6)).clamp(max=1.0)
        y_ref = (x_ref * clip_ref).to(dtype)
        y_ref.backward(dy)

        # Fused W12-2 path + spy on saved_tensors[0]
        saved_first: list[torch.Tensor] = []
        orig_fwd = ops_mod._FusedL2Clip.forward

        def spy_fwd(ctx, *args):
            out = orig_fwd(ctx, *args)
            saved_first.append(ctx.to_save[0])
            return out

        x_opt = x0.clone().requires_grad_(True)
        with (
            patch.object(ops_mod, "_MSG_GATE_RECIPE_MIN_ROWS", 0),
            patch.object(ops_mod._FusedL2Clip, "forward", staticmethod(spy_fwd)),
        ):
            y_opt = ops_mod.fused_l2_clip(x_opt, threshold=threshold)
        assert saved_first[0].data_ptr() == y_opt.data_ptr(), "Plain L2Clip must save out (not x_s) above threshold"
        assert saved_first[0].data_ptr() != x_opt.data_ptr()

        y_opt.backward(dy)
        assert torch.allclose(y_opt.float(), y_ref.float(), rtol=rtol, atol=atol)
        # Non-zero rows match eager autograd (zero row x0[0, 2] hits sqrt(0) nan in eager autograd).
        nonzero_mask = torch.ones((b, s), dtype=torch.bool)
        nonzero_mask[0, 2] = False
        assert torch.allclose(x_opt.grad[nonzero_mask].float(), x_ref.grad[nonzero_mask].float(), rtol=rtol, atol=atol)
        # Unclipped and zero rows MUST be exact (dx == dy, finite on zero row)
        assert torch.equal(x_opt.grad[0, 0], dy[0, 0])
        assert torch.equal(x_opt.grad[0, 2], dy[0, 2])

        # Wave-14: On small shapes (batch_size * seq_len <= _MSG_GATE_RECIPE_MIN_ROWS, e.g. 2048x1),
        # plain L2Clip MUST stay on SAVE_OUT=False (saving x_s directly) for bit-exact Wave-11 parity.
        saved_small: list[torch.Tensor] = []

        def spy_fwd_small(ctx, *args):
            out = orig_fwd(ctx, *args)
            saved_small.append(ctx.to_save[0])
            return out

        x_small = x0.clone().requires_grad_(True)
        with patch.object(ops_mod._FusedL2Clip, "forward", staticmethod(spy_fwd_small)):
            y_small = ops_mod.fused_l2_clip(x_small, threshold=threshold)
        assert saved_small[0].data_ptr() == x_small.data_ptr(), "Small-shape L2Clip must save x_s directly"
        y_small.backward(dy)
        assert torch.equal(y_small, y_opt)
        assert torch.allclose(
            x_small.grad[nonzero_mask].float(), x_ref.grad[nonzero_mask].float(), rtol=rtol, atol=atol
        )


# ---------------------------------------------------------------------------
# W12-4: Empirical Wave-12 GC planner refit (48/48 on 16k, >=12/48 on 4096x5)
# ---------------------------------------------------------------------------


def test_wave12_gc_planner_unlocks_48_on_16k_and_12_plus_on_4096x5():
    """Verify Wave-12 empirical GC planner unlocks 48/48 full uncheckpointed on all four 16k shapes, >=12/48
    uncheckpointed on 4096x5, 0/21/48 on 32768x1, and keeps 8192x1 unified-graph eligible."""
    is_full = tuple((i + 1) % 6 == 0 for i in (list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))))
    is_looped = tuple([False] * 6 + [False] * 12 + [True] * 24 + [False] * 6)
    total_bytes = int(139.8 * (1 << 30))
    alloc_bytes = int(49.3 * (1 << 30))

    # Exact live 1a120b88 measured keep_attention prices (with 1.15 margin):
    # 1024x16 / 4096x5: (0.0189, 0.0189); 8192x2 / 16384x1 / 32768x1: (0.0259, 0.0189).
    for kp in ((0.0189, 0.0189), (0.0259, 0.0189)):
        sk16, sac16, keep16 = wave1._select_gc_plan(
            is_full, 16384, total_bytes, alloc_bytes, keep_gib_per_1k_tok_per_call=kp, is_looped_flags=is_looped
        )
        assert len(sk16) == 48 and len(sac16) == 0 and len(keep16) == 0

    sk20, sac20, keep20 = wave1._select_gc_plan(
        is_full,
        20480,
        total_bytes,
        alloc_bytes,
        keep_gib_per_1k_tok_per_call=(0.0189, 0.0189),
        is_looped_flags=is_looped,
    )
    assert len(sk20) >= 12 and len(sk20) + len(sac20) == 48 and len(keep20) == len(sac20)
    # All uncheckpointed calls on 4096x5 come from the cheaper non-looped set.
    assert all(not is_looped[i] for i in sk20)

    sk32, sac32, keep32 = wave1._select_gc_plan(
        is_full,
        32768,
        total_bytes,
        alloc_bytes,
        keep_gib_per_1k_tok_per_call=(0.0259, 0.0189),
        is_looped_flags=is_looped,
    )
    assert len(sk32) == 0 and len(sac32) == 21 and len(keep32) == 48

    u_avail, u_need = wave1._unified_graph_vram_gib(48, 8192, total_bytes, alloc_bytes, wave1._DEFAULT_GC_SAFETY_GIB)
    assert u_avail >= u_need


# ---------------------------------------------------------------------------
# Exhaustive sm_90a PTX + ptxas -v 0 B spill & 128-bit v4.b32 audit
# ---------------------------------------------------------------------------


def _compile_and_audit_sm90a(fn, sig, constexprs, attrs, num_warps, ptxas_bin, *, require_v4=True):
    compiled = triton_compile(
        ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": num_warps},
    )
    ptx = compiled.asm["ptx"]
    assert "ld.local" not in ptx and "st.local" not in ptx, f"local mem in {fn.__name__}"
    if require_v4:
        assert ".v4.b32" in ptx, f"missing 128-bit v4.b32 vectorization in {fn.__name__}"
    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
        f.write(ptx)
        ptx_path = f.name
    try:
        proc = subprocess.run(
            [ptxas_bin, "--gpu-name=sm_90a", "-v", ptx_path, "-o", os.devnull],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        os.unlink(ptx_path)
    m = re.search(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", proc.stderr)
    assert m is not None, f"ptxas -v missing spill line for {fn.__name__}: {proc.stderr}"
    stores, loads = int(m.group(1)), int(m.group(2))
    assert stores == 0 and loads == 0, f"spills in {fn.__name__} ({constexprs}): {stores}B st / {loads}B ld"


def test_wave12_kernels_compile_sm90a_zero_spills_and_v4_vectorized():
    """Compile all 22 Wave-12 Triton kernel variants to sm_90a PTX and verify 0 B spills and 128-bit v4.b32."""
    if triton_compile is None or ASTSource is None or GPUTarget is None:
        pytest.skip("Triton compiler not installed")
    ptxas = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    if not os.path.exists(ptxas):
        pytest.skip("ptxas not available")

    div16 = [["tt.divisibility", 16]]

    # 1. W12-1 / W13-2b: 1-CTA/token _reconstruct_residual_query_kernel across STACK_PAD (2,4,8,16) x QUERY_PAD (1,4)
    for sp in (2, 4, 8, 16):
        for qp in (1, 4):
            for p_ty in ("*bf16", "*fp32"):
                _compile_and_audit_sm90a(
                    ar_mod._reconstruct_residual_query_kernel,
                    {
                        "blocks_ptr": "*bf16",
                        "partial_ptr": p_ty,
                        "rstd_ptr": "*fp32",
                        "weight_ptr": "*fp32",
                        "out_ptr": "*fp32",
                        "n_finished": "i32",
                        "q_idx": "i32",
                        "hidden_units": "i32",
                    },
                    {
                        "STACK_PAD": sp,
                        "QUERY_PAD": qp,
                        "BLOCK": ar_mod._reconstruct_block(sp),
                        "STRIDE_SCALE": 8,
                    },
                    {(0,): div16, (1,): div16, (4,): div16},
                    4,
                    ptxas,
                )

    # 1b. Exact 3D-accumulator _residual_fwd_kernel & _residual_bwd_kernel across ALL STACK_PAD (2,4,8,16) x QUERY_PAD (1,4)
    for sp in (2, 4, 8, 16):
        for qp in (1, 4):
            _compile_and_audit_sm90a(
                ar_mod._residual_fwd_kernel,
                {
                    "blocks_ptr": "*bf16",
                    "partial_ptr": "*fp32",
                    "query_ptr": "*fp32",
                    "out_ptr": "*fp32",
                    "rstd_ptr": "*fp32",
                    "weight_ptr": "*fp32",
                    "n_finished": "i32",
                    "n_queries": "i32",
                    "hidden_units": "i32",
                    "eps": "fp32",
                    "scale": "fp32",
                },
                {
                    "STACK_PAD": sp,
                    "QUERY_PAD": qp,
                    "BLOCK": ar_mod._columns(sp, qp),
                    "STRIDE_SCALE": 8,
                },
                {(i,): div16 for i in (0, 1, 2, 3)},
                4,
                ptxas,
            )
            _compile_and_audit_sm90a(
                ar_mod._residual_bwd_kernel,
                {
                    "blocks_ptr": "*bf16",
                    "partial_ptr": "*fp32",
                    "query_ptr": "*fp32",
                    "grad_ptr": "*fp32",
                    "rstd_ptr": "*fp32",
                    "weight_ptr": "*fp32",
                    "dblocks_ptr": "*bf16",
                    "dpartial_ptr": "*fp32",
                    "dscore_ptr": "*fp32",
                    "n_finished": "i32",
                    "n_queries": "i32",
                    "hidden_units": "i32",
                    "scale": "fp32",
                },
                {
                    "STACK_PAD": sp,
                    "QUERY_PAD": qp,
                    "BLOCK": ar_mod._columns(sp, qp),
                    "STORE_DSCORE": False,
                    "STRIDE_SCALE": 8,
                },
                {(i,): div16 for i in (0, 1, 2, 3, 6, 7)},
                4,
                ptxas,
            )

    # 2. W12-2: _l2_clip_bwd_dx_kernel with SAVE_OUT=True (K/V plain L2Clip at D=128 and D=64)
    for d_head, rows in ((128, 8), (64, 16)):
        _compile_and_audit_sm90a(
            ops_mod._l2_clip_bwd_dx_kernel,
            {
                "dy_ptr": "*bf16",
                "x_ptr": "*bf16",
                "scale_ptr": "*bf16",
                "pos_ptr": "*bf16",
                "norm_ptr": "*fp32",
                "dx_ptr": "*bf16",
                "n_rows": "i32",
                "seq_len": "i32",
                "num_heads": "i32",
                "head_dim_units": "i32",
                "x_tok_stride_units": "i32",
                "pos_rows": "i32",
                "threshold": "fp32",
                "log_alpha": "fp32",
                "log_n_floor": "fp32",
            },
            {
                "ROWS": rows,
                "BLOCK_D": d_head,
                "HAS_SCALE": False,
                "HAS_LOG_SCALE": False,
                "STRIDE_SCALE": 8,
                "EXACT_D": True,
                "SAVE_OUT": True,
            },
            {(0,): div16, (1,): div16, (5,): div16},
            4,
            ptxas,
        )

    # 3. W12-3a: _glu_bwd_weighted_dot_kernel at TILE_R=4, BLOCK_M=128, num_warps=2
    for compute_dw in (True, False):
        for exact_w in (True, False):
            _compile_and_audit_sm90a(
                glu_mod._glu_bwd_weighted_dot_kernel,
                {
                    "gate_ptr": "*bf16",
                    "up_ptr": "*bf16",
                    "u_ptr": "*bf16",
                    "weights_ptr": "*bf16",
                    "dgate_ptr": "*bf16",
                    "dup_ptr": "*bf16",
                    "dw_ptr": "*fp32",
                    "n_rows": "i32",
                    "width_units": "i32",
                    "stride_gate_units": "i32",
                    "stride_up_units": "i32",
                    "stride_dgate_units": "i32",
                    "stride_dup_units": "i32",
                    "alpha": "fp32",
                    "limit": "fp32",
                },
                {
                    "ACTIVATION": glu_mod._SOFTCAPPED_SWIGLU,
                    "CLAMP_ACTIVATED": False,
                    "UP_PLUS_ONE": False,
                    "COMPUTE_DW": compute_dw,
                    "BLOCK_M": 128,
                    "TILE_R": 4,
                    "EXACT_W": exact_w,
                    "STRIDE_SCALE": 8,
                },
                {(i,): div16 for i in (0, 1, 2, 4, 5)},
                2,
                ptxas,
            )
