"""Wave-9 CPU / TRITON_INTERPRET=1 / PTX zero-spill tests for fast head_logprobs and sync_free_ep8 optimizations."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile

import pytest
import torch
import triton
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

try:
    from triton.backends.compiler import GPUTarget
except ImportError:  # pragma: no cover
    GPUTarget = None

from halo.distributed.expert_parallel.sync_free_ep import (
    bucket_sync_free_tokens,
    estimated_sync_free_peak_gib,
    nemotron_sync_free_ep_cap_factor,
)
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels import head_logprobs, moe_permute
from halo.kernels import nemotron_fused_ops as fops


def _find_ptxas_targets() -> list[tuple[str, str]]:
    """Return available ``(arch, ptxas_path)`` pairs across Hopper (sm_90a) and Blackwell (sm_100a/sm_103a)."""
    triton_root = os.path.dirname(triton.__file__)
    nvidia_bin = os.path.join(triton_root, "backends", "nvidia", "bin")
    candidates = [
        ("sm_90a", os.path.join(nvidia_bin, "ptxas")),
        ("sm_100a", os.path.join(nvidia_bin, "ptxas-blackwell")),
        ("sm_103a", os.path.join(nvidia_bin, "ptxas-blackwell")),
    ]
    return [(arch, path) for arch, path in candidates if os.path.isfile(path) and os.access(path, os.X_OK)]


def test_head_logprobs_defaults_and_rank_uniform_registration(monkeypatch):
    """``HALO_FAST_HEAD_LOGPROBS`` defaults ON with zero env vars and is registered rank-uniform."""
    monkeypatch.delenv(head_logprobs.FAST_HEAD_LOGPROBS_ENV, raising=False)
    assert head_logprobs.fast_head_logprobs_enabled() is True
    assert rank_uniform_settings()[head_logprobs.FAST_HEAD_LOGPROBS_ENV] is True


@pytest.mark.parametrize("zero_frac", [0.0, 0.40, 1.0])
@pytest.mark.parametrize("use_bias", [False, True])
def test_head_logprobs_zero_grad_row_compaction_exact(monkeypatch, zero_frac: float, use_bias: bool):
    """Zero-grad row compaction matches uncompacted backward to machine precision across 0%, 40%, and 100% zero rows."""
    monkeypatch.setattr(head_logprobs, "SEQ_TILE", 128)
    monkeypatch.setattr(head_logprobs, "VOCAB_TILE", 96)
    rng = torch.Generator().manual_seed(202609)
    n_rows, hidden_dim, vocab_size = 320, 24, 257
    hidden = torch.randn((n_rows, hidden_dim), generator=rng)
    weight = torch.randn((vocab_size, hidden_dim), generator=rng) * 0.25
    bias_val = torch.randn((vocab_size,), generator=rng) * 0.1 if use_bias else None
    targets = torch.randint(0, vocab_size, (n_rows,), generator=rng)
    targets[::19] = -100
    upstream = torch.randn((n_rows,), generator=rng)
    if zero_frac == 1.0:
        upstream.zero_()
    elif zero_frac > 0.0:
        mask = torch.rand((n_rows,), generator=rng) < zero_frac
        upstream = torch.where(mask, torch.zeros_like(upstream), upstream)

    def _run(fast_flag: str):
        monkeypatch.setenv(head_logprobs.FAST_HEAD_LOGPROBS_ENV, fast_flag)
        h = hidden.clone().requires_grad_(True)
        w = weight.clone().requires_grad_(True)
        b = bias_val.clone().requires_grad_(True) if bias_val is not None else None
        logps, _ = head_logprobs.chunked_head_logprobs(h, w, targets, b, temperature=0.85)
        (logps * upstream).sum().backward()
        return logps.detach(), h.grad.detach(), w.grad.detach(), (b.grad.detach() if b is not None else None)

    ref = _run("0")
    got = _run("1")
    for g, r in zip(got, ref, strict=True):
        if r is None:
            assert g is None
        else:
            torch.testing.assert_close(g, r, atol=1e-5, rtol=1e-5)


def test_sync_free_token_bucketing_and_cap_factor(monkeypatch):
    """256-token bucketing quantizes realistic step lengths without bloating tiny tests, and cap_factor=1.5 cuts HBM."""
    monkeypatch.delenv("HALO_NEMOTRON_SYNC_FREE_EP_CAP_FACTOR", raising=False)
    assert nemotron_sync_free_ep_cap_factor() == 1.5
    # Tiny test lengths (< 256) stay unbucketed.
    assert bucket_sync_free_tokens(12, max_tokens=8192) == 12
    assert bucket_sync_free_tokens(255, max_tokens=8192) == 255
    # Realistic GRPO packed lengths quantize cleanly to multiples of 256 clamped at max_tokens.
    assert bucket_sync_free_tokens(256, max_tokens=8192) == 256
    assert bucket_sync_free_tokens(4317, max_tokens=8192) == 4352
    assert bucket_sync_free_tokens(4489, max_tokens=8192) == 4608
    assert bucket_sync_free_tokens(8000, max_tokens=8192) == 8192
    assert bucket_sync_free_tokens(9000, max_tokens=8192) == 9000
    # Cap factor 1.5 saves >6 GiB at 5,500 tokens vs 2.0.
    peak_2x = estimated_sync_free_peak_gib(5500, cap_factor=2.0)
    peak_15x = estimated_sync_free_peak_gib(5500, cap_factor=1.5)
    assert peak_2x - peak_15x >= 6.0


def test_head_logprobs_triton_tiles_interpret_parity():
    """Under TRITON_INTERPRET=1, ``_triton_forward_tile`` and ``_triton_backward_tile`` match eager tiles exactly."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires TRITON_INTERPRET=1")
    rng = torch.Generator().manual_seed(42)
    n_rows, vocab = 19, 2 * 1024 + 37
    raw_full = torch.randn((n_rows, vocab), generator=rng, dtype=torch.float32) * 3.0
    targets = torch.randint(0, vocab, (n_rows,), generator=rng)
    targets[0] = -100
    targets[5] = vocab - 1
    upstream = torch.randn((n_rows,), generator=rng, dtype=torch.float32)
    upstream[3] = 0.0
    inv_t = 1.0 / 0.75

    # Forward sweep across 3 tiles (2 full aligned 1024-wide + 1 ragged 37-wide).
    ref_m = torch.full((n_rows,), float("-inf"), dtype=torch.float32)
    ref_s = torch.zeros((n_rows,), dtype=torch.float32)
    ref_tl = torch.zeros((n_rows,), dtype=torch.float32)
    got_m = ref_m.clone()
    got_s = ref_s.clone()
    got_tl = ref_tl.clone()
    for v0 in range(0, vocab, 1024):
        v1 = min(v0 + 1024, vocab)
        tile = raw_full[:, v0:v1].contiguous()
        ref_m, ref_s, _, ref_tl = head_logprobs._forward_tile(
            tile, None, targets, v0, ref_m, ref_s, None, ref_tl, inv_t, None, None
        )
        got_m, got_s, got_tl = head_logprobs._triton_forward_tile(tile, targets, v0, got_m, got_s, got_tl, inv_t)

    ref_log_z = ref_m + torch.log(ref_s)
    got_log_z = got_m + torch.log(got_s)
    torch.testing.assert_close(got_log_z, ref_log_z, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_tl, ref_tl, atol=1e-5, rtol=1e-5)

    # Backward sweep in fp32 (exact) and bf16 (with reusable buffer across aligned + ragged tail).
    for grad_dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        buf = None
        for v0 in range(0, vocab, 1024):
            v1 = min(v0 + 1024, vocab)
            tile = raw_full[:, v0:v1].contiguous()
            ref_gl, _ = head_logprobs._backward_tile(
                tile, None, targets, v0, ref_log_z, upstream, inv_t, None, None, grad_dtype
            )
            got_gl = head_logprobs._triton_backward_tile(
                tile, targets, v0, got_log_z, upstream, inv_t, grad_dtype, out=buf
            )
            if buf is None:
                buf = got_gl
            torch.testing.assert_close(got_gl.float(), ref_gl.float(), atol=tol, rtol=tol)


def test_relu2_valid_rows_triton_interpret_tail_skip():
    """Under TRITON_INTERPRET=1, ``HAS_VALID_ROWS=True`` computes exact relu2 on ``[0, valid_rows)`` and skips NaN tail."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires TRITON_INTERPRET=1")
    rng = torch.Generator().manual_seed(77)
    n_cap, valid_r, hidden = 40, 23, 128
    x = torch.randn((n_cap, hidden), generator=rng, dtype=torch.float32)
    dy = torch.randn((n_cap, hidden), generator=rng, dtype=torch.float32)
    x[valid_r:] = float("nan")
    dy[valid_r:] = float("nan")
    valid_rows = torch.tensor([valid_r], dtype=torch.int32)

    y = torch.full_like(x, -999.0)
    dx = torch.full_like(x, -999.0)
    n = x.numel()
    block = 1024
    fops._relu2_fwd_kernel[(triton.cdiv(n, block),)](
        x, y, valid_rows, n, hidden, HAS_VALID_ROWS=True, BLOCK_SIZE=block, num_warps=4
    )
    fops._relu2_bwd_kernel[(triton.cdiv(n, block),)](
        x, dy, dx, valid_rows, n, hidden, HAS_VALID_ROWS=True, BLOCK_SIZE=block, num_warps=4
    )

    ref_y = torch.relu(x[:valid_r]).square()
    ref_dx = torch.where(x[:valid_r] > 0, 2.0 * x[:valid_r] * dy[:valid_r], 0.0)
    torch.testing.assert_close(y[:valid_r], ref_y, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dx[:valid_r], ref_dx, atol=1e-6, rtol=1e-6)
    # Tail rows beyond the boundary block were completely skipped (untouched sentinel -999.0).
    assert (y[valid_r:] == -999.0).all()
    assert (dx[valid_r:] == -999.0).all()


def test_moe_permute_skip_sentinel_zeros_triton_interpret():
    """Under TRITON_INTERPRET=1, ``SKIP_SENTINEL_ZEROS=True`` matches valid rows bit-for-bit, leaves tail untouched,
    and still zeros ``grad_weight`` on sentinel rows even with NaN-poisoned expert tail outputs."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires TRITON_INTERPRET=1")
    rng = torch.Generator().manual_seed(99)
    n_tok, n_valid, n_cap, hidden = 12, 18, 28, 64
    tokens = torch.randn((n_tok, hidden), generator=rng, dtype=torch.float32)
    token_idx = torch.full((n_cap,), -1, dtype=torch.int64)
    token_idx[:n_valid] = torch.randint(0, n_tok, (n_valid,), generator=rng)
    weights = torch.zeros((n_cap,), dtype=torch.float32)
    weights[:n_valid] = torch.rand((n_valid,), generator=rng)
    grad_out = torch.randn((n_tok, hidden), generator=rng, dtype=torch.float32)
    expert_out = torch.randn((n_cap, hidden), generator=rng, dtype=torch.float32)
    expert_out[n_valid:] = float("nan")

    out_skip = torch.full((n_cap, hidden), -777.0, dtype=torch.float32)
    moe_permute._gather_permute_kernel[(n_cap, 1)](
        tokens,
        token_idx,
        out_skip,
        n_cap,
        hidden,
        hidden // 8,
        BLOCK_H=64,
        STRIDE_SCALE=8,
        SKIP_SENTINEL_ZEROS=True,
        num_warps=2,
    )
    torch.testing.assert_close(out_skip[:n_valid], tokens.index_select(0, token_idx[:n_valid]))
    assert (out_skip[n_valid:] == -777.0).all()

    grad_expert = torch.full((n_cap, hidden), -888.0, dtype=torch.float32)
    grad_weight = torch.full((n_cap,), float("nan"), dtype=torch.float32)
    moe_permute._weighted_unpermute_bwd_kernel[(n_cap,)](
        grad_out,
        expert_out,
        weights,
        token_idx,
        grad_expert,
        grad_weight,
        hidden,
        hidden // 8,
        1,
        BLOCK_H=64,
        STRIDE_SCALE=8,
        SKIP_SENTINEL_ZEROS=True,
        num_warps=2,
    )
    gathered = grad_out.index_select(0, token_idx[:n_valid])
    ref_ge = gathered * weights[:n_valid].unsqueeze(-1)
    ref_gw = (gathered * expert_out[:n_valid]).sum(-1)
    torch.testing.assert_close(grad_expert[:n_valid], ref_ge, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(grad_weight[:n_valid], ref_gw, atol=1e-5, rtol=1e-5)
    assert (grad_expert[n_valid:] == -888.0).all()
    assert (grad_weight[n_valid:] == 0.0).all()


def test_nemotron_wave9_triton_kernels_ptx_zero_spills_and_v4():
    """Compile all Wave-9 Triton kernels across sm_90a/sm_100a/sm_103a; assert 0 B spills and v4.b32 vectorization."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires TRITON_INTERPRET=0")
    targets = _find_ptxas_targets()
    if not targets or GPUTarget is None:
        pytest.skip("Triton NVIDIA ptxas compiler not present in this CPU image")

    specs = [
        (
            "head_logprobs_fwd_tile",
            head_logprobs._head_logprobs_fwd_tile_kernel,
            {
                "raw_ptr": "*fp32",
                "targets_ptr": "*i64",
                "max_ptr": "*fp32",
                "sum_exp_ptr": "*fp32",
                "target_logit_ptr": "*fp32",
                "M": "i32",
                "N": "i32",
                "stride_r_units": "i32",
                "vocab_start": "i64",
                "inv_t": "fp32",
            },
            {"BLOCK_N": 1024, "STRIDE_R_SCALE": 4},
            4,
            True,
        ),
        (
            "head_logprobs_bwd_tile_bf16",
            head_logprobs._head_logprobs_bwd_tile_kernel,
            {
                "raw_ptr": "*fp32",
                "targets_ptr": "*i64",
                "log_z_ptr": "*fp32",
                "grad_ptr": "*fp32",
                "grad_logits_ptr": "*bf16",
                "M": "i32",
                "N": "i32",
                "stride_r_units": "i32",
                "stride_g_units": "i32",
                "vocab_start": "i64",
                "inv_t": "fp32",
            },
            {"BLOCK_N": 1024, "STRIDE_R_SCALE": 4, "STRIDE_G_SCALE": 8},
            4,
            True,
        ),
        (
            "relu2_fwd_valid_rows",
            fops._relu2_fwd_kernel,
            {"x_ptr": "*bf16", "y_ptr": "*bf16", "valid_rows_ptr": "*i32", "n_elements": "i64", "hidden_dim": "i64"},
            {"HAS_VALID_ROWS": True, "BLOCK_SIZE": 1024},
            4,
            True,
        ),
        (
            "relu2_bwd_valid_rows",
            fops._relu2_bwd_kernel,
            {
                "x_ptr": "*bf16",
                "dy_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "valid_rows_ptr": "*i32",
                "n_elements": "i64",
                "hidden_dim": "i64",
            },
            {"HAS_VALID_ROWS": True, "BLOCK_SIZE": 1024},
            4,
            True,
        ),
        (
            "moe_gather_permute_skip_zeros",
            moe_permute._gather_permute_kernel,
            {
                "tokens_ptr": "*bf16",
                "token_idx_ptr": "*i64",
                "out_ptr": "*bf16",
                "n_sorted": "i32",
                "hidden": "i32",
                "tokens_stride_units": "i32",
            },
            {"BLOCK_H": 1024, "STRIDE_SCALE": 8, "SKIP_SENTINEL_ZEROS": True},
            4,
            True,
        ),
        (
            "moe_weighted_unpermute_bwd_skip_zeros",
            moe_permute._weighted_unpermute_bwd_kernel,
            {
                "grad_out_ptr": "*bf16",
                "expert_out_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "token_idx_ptr": "*i64",
                "grad_expert_ptr": "*bf16",
                "grad_weight_ptr": "*fp32",
                "hidden": "i32",
                "grad_out_stride_units": "i32",
                "weight_grad": "i32",
            },
            {"BLOCK_H": 1024, "STRIDE_SCALE": 8, "SKIP_SENTINEL_ZEROS": True},
            4,
            True,
        ),
    ]

    compiled = 0
    for arch, ptxas_bin in targets:
        arch_num = int(re.search(r"sm_(\d+)", arch).group(1))
        gpu_target = GPUTarget("cuda", arch_num, 32)
        for name, kernel, sig, constexprs, num_warps, require_v4 in specs:
            # Match CUDA allocator 16-byte pointer alignment and model hidden_dim divisibility (2688 % 16 == 0).
            attrs = {
                (i,): [["tt.divisibility", 16]]
                for i, (k, v) in enumerate(sig.items())
                if v.startswith("*") or k == "hidden"
            }
            src = ASTSource(fn=kernel, signature=sig, constexprs=constexprs, attrs=attrs)
            res = triton_compile(src, target=gpu_target, options={"num_warps": num_warps, "num_stages": 2})
            ptx = res.asm["ptx"]
            if require_v4:
                assert "v4.b32" in ptx, f"{name} on {arch} did not emit 128-bit v4.b32 vector loads/stores"
            with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as fp:
                fp.write(ptx)
                ptx_path = fp.name
            cubin_path = ptx_path + ".cubin"
            try:
                proc = subprocess.run(
                    [ptxas_bin, "-v", f"--gpu-name={arch}", ptx_path, "-o", cubin_path],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            finally:
                for p in (ptx_path, cubin_path):
                    if os.path.exists(p):
                        os.unlink(p)
            combined = proc.stdout + "\n" + proc.stderr
            m = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", combined)
            assert m is not None, f"Could not parse ptxas spill line for {name} ({arch}):\n{combined}"
            spill_st, spill_ld = int(m.group(1)), int(m.group(2))
            assert spill_st == 0 and spill_ld == 0, f"{name} ({arch}) spilled {spill_st}B/{spill_ld}B:\n{combined}"
            compiled += 1
    assert compiled == len(targets) * len(specs)
