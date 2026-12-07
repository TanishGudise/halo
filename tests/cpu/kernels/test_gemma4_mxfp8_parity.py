#!/usr/bin/env python
"""CPU/simulated 1x32 E4M3 + E8M0 MXFP8 quantization parity, Triton interpreter bit-exactness, env-var toggle,
and 1-step Gemma 4 block loss / dX / dW / grad-norm drift gate against Halo's loss_band."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.lowp import mxfp8_blackwell as mxfp8


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0, eps=1e-30).item())


def _fro_rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double()
    bf = b.double()
    denom = bf.norm().clamp(min=1e-30)
    return float((af - bf).norm().item() / denom.item())


def test_mxfp8_quantize_edge_cases_and_tiny_gradients():
    """Verify exact 1x32 E8M0 scaling on zeros, NaNs, Gemma 4 widths (704/1408/2112/2816), and 1e-10 gradients."""
    torch.manual_seed(0)
    for width in (32, 704, 1408, 2112, 2816):
        x = torch.randn(4, width, dtype=torch.bfloat16) * 0.3
        q, s = mxfp8.mxfp8_quantize_ref(x)
        dq = mxfp8.mxfp8_dequantize_ref(q, s)
        assert q.dtype == torch.float8_e4m3fn
        assert s.dtype == torch.uint8
        assert s.shape == (4, width // 32)
        assert _fro_rel_err(dq, x) < 0.035

    # All-zero block stays exact zero.
    z = torch.zeros(2, 64, dtype=torch.bfloat16)
    qz, sz = mxfp8.mxfp8_quantize_ref(z)
    assert torch.equal(mxfp8.mxfp8_dequantize_ref(qz, sz), torch.zeros_like(z, dtype=torch.float32))

    # Tiny gradients (~1e-10, typical of mean-reduced CE loss) preserve >0.998 cosine similarity (no 1e-4 floor).
    tiny_g = torch.randn(8, 128, dtype=torch.float32) * 1e-10
    qt, st = mxfp8.mxfp8_quantize_ref(tiny_g)
    dqt = mxfp8.mxfp8_dequantize_ref(qt, st)
    assert _cosine_sim(dqt, tiny_g) > 0.998
    assert _fro_rel_err(dqt, tiny_g) < 0.035

    # NaN block propagates 0xFF E8M0 NaN code.
    nan_x = torch.randn(2, 64, dtype=torch.float32)
    nan_x[1, 35] = float("nan")
    qn, sn = mxfp8.mxfp8_quantize_ref(nan_x)
    assert int(sn[1, 1].item()) == mxfp8.MXFP8_E8M0_NAN
    assert mxfp8.mxfp8_dequantize_ref(qn, sn)[1, 32:].isnan().all()


def test_swizzle_32_4_4_matches_reference_index_map():
    """Verify ``to_blocked_swizzle_32_4_4`` matches NVIDIA's 128x4 tile formula for unaligned shapes (137 x 22)."""
    rows, cols = 137, 22  # 22 = 704 // 32 (Gemma 4 MoE down_proj K-blocks, non-multiple of 4)
    raw = torch.arange(rows * cols, dtype=torch.int64).remainder(251).add(1).to(torch.uint8).reshape(rows, cols)
    swizzled = mxfp8.to_blocked_swizzle_32_4_4(raw)
    n_rb = (rows + 127) // 128
    n_cb = (cols + 3) // 4
    assert swizzled.numel() == n_rb * n_cb * 512

    for r in (0, 1, 31, 32, 63, 127, 128, 136):
        for c in (0, 1, 3, 4, 21):
            rb, r4, r32 = r // 128, (r % 128) // 32, r % 32
            cb, c4 = c // 4, c % 4
            flat_idx = (rb * n_cb + cb) * 512 + r32 * 16 + r4 * 4 + c4
            assert int(swizzled[flat_idx].item()) == int(raw[r, c].item())

    # Padding positions (r >= rows or c >= cols) are zeroed.
    for r, c in ((137, 0), (255, 21), (0, 22), (136, 23)):
        rb, r4, r32 = r // 128, (r % 128) // 32, r % 32
        cb, c4 = c // 4, c % 4
        flat_idx = (rb * n_cb + cb) * 512 + r32 * 16 + r4 * 4 + c4
        assert int(swizzled[flat_idx].item()) == 0


def test_mxfp8_dense_linear_and_fused_gate_up_parity():
    """Verify dense ``mxfp8_linear`` and ``mxfp8_fused_gate_up_linear`` fwd, dX, dW parity vs BF16."""
    torch.manual_seed(7)
    t_rows, k, n = 64, 256, 192
    x_bf = (torch.randn(t_rows, k, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    w_bf = (torch.randn(n, k, dtype=torch.bfloat16) * (k**-0.5)).requires_grad_(True)
    grad = torch.randn(t_rows, n, dtype=torch.bfloat16) * 0.1

    y_ref = F.linear(x_bf, w_bf)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_bf, w_bf), grad)

    x_mx = x_bf.detach().clone().requires_grad_(True)
    w_mx = w_bf.detach().clone().requires_grad_(True)
    y_mx = mxfp8.mxfp8_linear(x_mx, w_mx, simulate=True)
    dx_mx, dw_mx = torch.autograd.grad(y_mx, (x_mx, w_mx), grad)

    assert _cosine_sim(y_mx, y_ref) > 0.999
    assert _cosine_sim(dx_mx, dx_ref) > 0.999
    assert _cosine_sim(dw_mx, dw_ref) > 0.999
    assert _fro_rel_err(y_mx, y_ref) < 0.04
    assert _fro_rel_err(dx_mx, dx_ref) < 0.04
    assert _fro_rel_err(dw_mx, dw_ref) < 0.04

    # Fused gate+up matches separate gate/up numerics.
    wg_bf = (torch.randn(n, k, dtype=torch.bfloat16) * (k**-0.5)).requires_grad_(True)
    wu_bf = (torch.randn(n, k, dtype=torch.bfloat16) * (k**-0.5)).requires_grad_(True)
    grad_gu = torch.randn(t_rows, 2 * n, dtype=torch.bfloat16) * 0.1
    y_gu_ref = F.linear(x_bf, torch.cat((wg_bf, wu_bf), dim=0))
    dx_gu_ref, dwg_ref, dwu_ref = torch.autograd.grad(y_gu_ref, (x_bf, wg_bf, wu_bf), grad_gu)

    x_gu = x_bf.detach().clone().requires_grad_(True)
    wg_mx = wg_bf.detach().clone().requires_grad_(True)
    wu_mx = wu_bf.detach().clone().requires_grad_(True)
    y_gu_mx = mxfp8.mxfp8_fused_gate_up_linear(x_gu, wg_mx, wu_mx, simulate=True)
    dx_gu_mx, dwg_mx, dwu_mx = torch.autograd.grad(y_gu_mx, (x_gu, wg_mx, wu_mx), grad_gu)

    assert _cosine_sim(y_gu_mx, y_gu_ref) > 0.999
    assert _cosine_sim(dx_gu_mx, dx_gu_ref) > 0.999
    assert _cosine_sim(dwg_mx, dwg_ref) > 0.999
    assert _cosine_sim(dwu_mx, dwu_ref) > 0.999


def test_mxfp8_grouped_gemm_parity_including_64_experts_and_empty_groups():
    """Verify MoE ``mxfp8_grouped_gemm`` fwd, dX, dW parity at E=64 (>32 chunk boundary) with empty experts."""
    torch.manual_seed(13)
    num_experts, k, n = 64, 128, 96
    counts = [0 if e % 11 == 0 else (16 + (e % 5) * 8) for e in range(num_experts)]
    total_tokens = sum(counts)
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)

    x_bf = (torch.randn(total_tokens, k, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    w_bf = (torch.randn(num_experts, k, n, dtype=torch.bfloat16) * (k**-0.5)).requires_grad_(True)
    grad = torch.randn(total_tokens, n, dtype=torch.bfloat16) * 0.1

    # BF16 per-expert reference.
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    parts = [x_bf[s:e] @ w_bf[g] for g, (s, e) in enumerate(zip(starts, ends, strict=True)) if e > s]
    y_ref = torch.cat(parts, dim=0)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_bf, w_bf), grad)

    # Simulated 1x32 MXFP8 grouped GEMM (forward, dX, dW).
    x_mx = x_bf.detach().clone().requires_grad_(True)
    w_mx = w_bf.detach().clone().requires_grad_(True)
    y_mx = mxfp8.mxfp8_grouped_gemm(x_mx, w_mx, offs=offs, recv_counts=tuple(counts), simulate=True)
    dx_mx, dw_mx = torch.autograd.grad(y_mx, (x_mx, w_mx), grad)

    assert _cosine_sim(y_mx, y_ref) > 0.999
    assert _cosine_sim(dx_mx, dx_ref) > 0.999
    assert _cosine_sim(dw_mx, dw_ref) > 0.999
    assert _fro_rel_err(y_mx, y_ref) < 0.04
    assert _fro_rel_err(dx_mx, dx_ref) < 0.04
    assert _fro_rel_err(dw_mx, dw_ref) < 0.04
    # Empty experts keep exact zero weight gradient.
    for e in range(num_experts):
        if counts[e] == 0:
            assert torch.equal(dw_mx[e], torch.zeros_like(dw_mx[e]))

    # Verify 128-row layout builder handles host recv_counts without modifying counts.
    layout = mxfp8._build_mxfp8_group_layout(offs, total_tokens, num_experts, tuple(counts))
    assert layout.rows % mxfp8.MXFP8_GROUP_M_ALIGN == 0
    assert all(seg % mxfp8.MXFP8_GROUP_M_ALIGN == 0 for seg in layout.segments)
    assert int(layout.offs_pad[-1].item()) == layout.rows


def test_scaled_grouped_mm_2d3d_flattens_3d_weight_scales_to_2d(monkeypatch) -> None:
    """Guard PyTorch 2.11's 2d-3d ``F.scaled_grouped_mm`` contract: ``scale_b`` must be 2D ``(G, N_pad * KB_pad)``."""
    recorded_calls: list[dict[str, object]] = []

    def _fake_scaled_grouped_mm(
        mat_a,
        mat_b,
        *,
        scale_a,
        scale_recipe_a,
        scale_b,
        scale_recipe_b,
        swizzle_a,
        swizzle_b,
        offs,
        output_dtype,
    ):
        assert mat_a.ndim == 2
        assert mat_b.ndim == 3
        g, _k, n = mat_b.shape
        assert g <= mxfp8.MXFP8_MAX_SCALED_GROUPS
        assert scale_a.ndim == 2, f"scale_a must be 2D, got {scale_a.shape}"
        assert scale_b.ndim == 2, (
            f"for block-scaled 2d-3d grouped GEMM, scale_b must be 2D (G, blocked_scale_K * blocked_scale_N), "
            f"got {scale_b.ndim}D {scale_b.shape}"
        )
        assert scale_b.shape[0] == g
        assert scale_a.is_contiguous()
        assert scale_b.is_contiguous()
        recorded_calls.append({"g": g, "rows": mat_a.shape[0], "scale_b_shape": tuple(scale_b.shape)})
        return torch.zeros((mat_a.shape[0], n), dtype=output_dtype)

    monkeypatch.setattr(F, "scaled_grouped_mm", _fake_scaled_grouped_mm)

    for num_experts in (16, 64):
        recorded_calls.clear()
        k, n = 128, 256
        counts = [3 if e % 2 == 0 else 0 for e in range(num_experts)]
        offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
        layout = mxfp8._build_mxfp8_group_layout(offs, sum(counts), num_experts, tuple(counts))
        kb_pad = ((k // 32 + 3) // 4) * 4
        n_pad = ((n + 127) // 128) * 128
        a_q = torch.zeros((layout.rows, k), dtype=torch.float8_e4m3fn)
        a_s = torch.zeros((layout.rows, kb_pad), dtype=torch.uint8)
        b_q_col = torch.zeros((num_experts, n, k), dtype=torch.float8_e4m3fn).transpose(-2, -1)
        b_s = torch.zeros((num_experts, n_pad, kb_pad), dtype=torch.uint8)
        out = mxfp8._scaled_grouped_mm_chunked_2d3d(a_q, a_s, b_q_col, b_s, layout, torch.bfloat16)
        assert out.shape == (layout.rows, n)
        assert len(recorded_calls) == (1 if num_experts <= 32 else 2)
        for call in recorded_calls:
            assert call["scale_b_shape"] == (call["g"], n_pad * kb_pad)


class _MiniGemma4Block(nn.Module):
    """Minimal Gemma 4 decoder+MoE+LM-head model matching the exact MXFP8/BF16 layer split."""

    def __init__(self, hidden: int = 256, dense_inter: int = 192, moe_inter: int = 64, num_experts: int = 16):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = 4
        self.embed = nn.Embedding(512, hidden)
        self.norm1 = nn.RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden // 2, bias=False)
        self.v_proj = nn.Linear(hidden, hidden // 2, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.RMSNorm(hidden)
        self.gate_proj = nn.Linear(hidden, dense_inter, bias=False)
        self.up_proj = nn.Linear(hidden, dense_inter, bias=False)
        self.down_proj = nn.Linear(dense_inter, hidden, bias=False)
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.expert_gate_up = nn.Parameter(torch.randn(num_experts, hidden, 2 * moe_inter) * (hidden**-0.5))
        self.expert_down = nn.Parameter(torch.randn(num_experts, moe_inter, hidden) * (moe_inter**-0.5))
        self.final_norm = nn.RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, 512, bias=False)

    def forward(self, input_ids: torch.Tensor, *, use_mxfp8: bool) -> torch.Tensor:
        # Embeddings & norms stay BF16/FP32.
        h = self.embed(input_ids).to(torch.bfloat16)
        b, s, d = h.shape
        x = self.norm1(h.float()).to(torch.bfloat16)

        # Attention: q_proj & o_proj in MXFP8; k_proj & v_proj stay BF16.
        q = (mxfp8.mxfp8_linear(x, self.q_proj.weight, simulate=True) if use_mxfp8 else self.q_proj(x)).view(
            b, s, 4, d // 4
        )
        k = self.k_proj(x).view(b, s, 2, d // 4).repeat_interleave(2, dim=2)
        v = self.v_proj(x).view(b, s, 2, d // 4).repeat_interleave(2, dim=2)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        attn = attn.transpose(1, 2).reshape(b, s, d)
        attn_out = mxfp8.mxfp8_linear(attn, self.o_proj.weight, simulate=True) if use_mxfp8 else self.o_proj(attn)
        h = h + attn_out

        # Parallel dense MLP (MXFP8) + MoE (router BF16, routed experts MXFP8).
        x2 = self.norm2(h.float()).to(torch.bfloat16)
        if use_mxfp8:
            gu = mxfp8.mxfp8_fused_gate_up_linear(x2, self.gate_proj.weight, self.up_proj.weight, simulate=True)
            g, u = gu.chunk(2, dim=-1)
            mlp_out = mxfp8.mxfp8_linear(F.gelu(g, approximate="tanh") * u, self.down_proj.weight, simulate=True)
        else:
            mlp_out = self.down_proj(F.gelu(self.gate_proj(x2), approximate="tanh") * self.up_proj(x2))

        flat = x2.reshape(-1, d)
        logits = self.router(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_w, top_i = probs.topk(self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

        flat_e = top_i.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_tok = order // self.top_k
        sorted_e = flat_e[order]
        counts = torch.bincount(sorted_e, minlength=self.num_experts)
        offs = counts.cumsum(0).to(torch.int32)
        sorted_x = flat.index_select(0, sorted_tok)

        if use_mxfp8:
            eg_up = mxfp8.mxfp8_grouped_gemm(sorted_x, self.expert_gate_up, offs=offs, simulate=True)
            eg, eu = eg_up.chunk(2, dim=-1)
            e_out = mxfp8.mxfp8_grouped_gemm(
                F.gelu(eg, approximate="tanh") * eu, self.expert_down, offs=offs, simulate=True
            )
        else:
            ends = offs.tolist()
            starts = [0, *ends[:-1]]
            e_parts = []
            for idx, (st, en) in enumerate(zip(starts, ends, strict=True)):
                if en == st:
                    continue
                gu_e = sorted_x[st:en] @ self.expert_gate_up[idx]
                ge, ue = gu_e.chunk(2, dim=-1)
                e_parts.append((F.gelu(ge, approximate="tanh") * ue) @ self.expert_down[idx])
            e_out = torch.cat(e_parts, dim=0)

        weighted = e_out * top_w.reshape(-1)[order].unsqueeze(-1)
        moe_out = torch.zeros_like(flat)
        moe_out.index_add_(0, sorted_tok, weighted)
        h = h + mlp_out + moe_out.reshape(b, s, d)

        # Final norm & lm_head stay BF16/FP32.
        return self.lm_head(self.final_norm(h.float()).to(torch.bfloat16))


def test_gemma4_one_step_loss_band_and_grad_parity():
    """1-step Gemma 4 block loss drift (<1% STEP1_LOSS_FLOOR), dX/dW cosine (>0.995), and grad-norm drift (<2%)."""
    torch.manual_seed(42)
    bf_model = _MiniGemma4Block().to(torch.bfloat16)
    mx_model = _MiniGemma4Block().to(torch.bfloat16)
    mx_model.load_state_dict(bf_model.state_dict())

    input_ids = torch.randint(0, 512, (2, 32))
    labels = torch.randint(0, 512, (2, 32))

    logits_bf = bf_model(input_ids, use_mxfp8=False)
    loss_bf = F.cross_entropy(logits_bf.float().reshape(-1, 512), labels.reshape(-1))
    loss_bf.backward()

    logits_mx = mx_model(input_ids, use_mxfp8=True)
    loss_mx = F.cross_entropy(logits_mx.float().reshape(-1, 512), labels.reshape(-1))
    loss_mx.backward()

    loss_rel_drift = abs(loss_mx.item() - loss_bf.item()) / abs(loss_bf.item())
    # Halo judging.py STEP1_LOSS_FLOOR = 0.01 (1.0%).
    assert loss_rel_drift < 0.01, f"1-step MXFP8 loss drift {loss_rel_drift:.5f} exceeds 1% STEP1_LOSS_FLOOR"

    gn_bf = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in bf_model.parameters() if p.grad is not None)).item()
    gn_mx = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in mx_model.parameters() if p.grad is not None)).item()
    gn_rel_drift = abs(gn_mx - gn_bf) / max(gn_bf, 1e-12)
    assert gn_rel_drift < 0.02, f"grad norm drift {gn_rel_drift:.5f} >= 2%"

    for (name, p_bf), (_, p_mx) in zip(bf_model.named_parameters(), mx_model.named_parameters(), strict=True):
        assert p_bf.grad is not None and p_mx.grad is not None
        cos = _cosine_sim(p_mx.grad, p_bf.grad)
        assert cos > 0.995, f"param {name} grad cosine {cos:.5f} <= 0.995"


def test_env_toggles_and_rank_uniform_registration(monkeypatch):
    """Both MXFP8 env vars default off, toggle cleanly, and appear in ``rank_uniform_settings``."""
    rank_uniform_env = pytest.importorskip("halo.distributed.rank_uniform_env")
    rank_uniform_settings = rank_uniform_env.rank_uniform_settings

    monkeypatch.delenv(mxfp8.GEMMA4_MXFP8_MOE_ENV, raising=False)
    monkeypatch.delenv(mxfp8.GEMMA4_MXFP8_DENSE_ENV, raising=False)
    assert not mxfp8.gemma4_mxfp8_moe_enabled()
    assert not mxfp8.gemma4_mxfp8_dense_enabled()
    settings = rank_uniform_settings()
    assert settings[mxfp8.GEMMA4_MXFP8_MOE_ENV] is False
    assert settings[mxfp8.GEMMA4_MXFP8_DENSE_ENV] is False

    monkeypatch.setenv(mxfp8.GEMMA4_MXFP8_MOE_ENV, "1")
    monkeypatch.setenv(mxfp8.GEMMA4_MXFP8_DENSE_ENV, "1")
    assert mxfp8.gemma4_mxfp8_moe_enabled()
    assert mxfp8.gemma4_mxfp8_dense_enabled()
    settings = rank_uniform_settings()
    assert settings[mxfp8.GEMMA4_MXFP8_MOE_ENV] is True
    assert settings[mxfp8.GEMMA4_MXFP8_DENSE_ENV] is True

    caps = mxfp8.audit_blackwell_mxfp8_capabilities()
    assert caps["alignment"]["block_size"] == 32
    assert caps["alignment"]["group_m_align"] == 128
    assert caps["alignment"]["max_scaled_groups_per_call"] == 32


@pytest.mark.skipif(
    mxfp8.triton is None or os.environ.get("TRITON_INTERPRET") != "1",
    reason="runs when TRITON_INTERPRET=1 and Triton is installed",
)
def test_triton_interpret_all_six_quant_swizzle_kernels():
    """Bit-exactness of all 6 fused Triton MXFP8 quant+swizzle kernels under ``TRITON_INTERPRET=1``."""
    torch.manual_seed(42)

    def _exact_e4m3_bf16(shape: tuple[int, ...]) -> torch.Tensor:
        raw = torch.randn(shape, dtype=torch.bfloat16) * 0.5
        q, s = mxfp8.mxfp8_quantize_ref(raw.reshape(-1, shape[-1]))
        return mxfp8.mxfp8_dequantize_ref(q, s).reshape(shape).to(torch.bfloat16)

    # 1. Rowwise (137 x 704: non-128 M, non-4 K-blocks).
    x = _exact_e4m3_bf16((137, 704))
    q_tri, s_tri = mxfp8.quantize_mxfp8_rowwise_swizzled(x)
    q_ref, s_ref_2d = mxfp8.mxfp8_quantize_ref(x)
    assert torch.equal(q_tri.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_tri.view(torch.uint8), mxfp8.to_blocked_swizzle_32_4_4(s_ref_2d))

    # 2. Colwise transpose (137 x 192 -> 192 x 160).
    x2 = _exact_e4m3_bf16((192, 160)).t()[:137].contiguous()
    q_tri2, s_tri2 = mxfp8.quantize_mxfp8_colwise_transpose_swizzled(x2)
    x2_pad = F.pad(x2, (0, 0, 0, 160 - 137)).t().contiguous()
    q_ref2, s_ref2_2d = mxfp8.mxfp8_quantize_ref(x2_pad)
    assert torch.equal(q_tri2.view(torch.uint8), q_ref2.view(torch.uint8))
    assert torch.equal(s_tri2.view(torch.uint8), mxfp8.to_blocked_swizzle_32_4_4(s_ref2_2d))

    # 3. Grouped rows ([0, 35, 130, 64] x 704).
    counts = (0, 35, 130, 64)
    total = sum(counts)
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    layout = mxfp8._build_mxfp8_group_layout(offs, total, len(counts), counts)
    xg = _exact_e4m3_bf16((total, 704))
    qg_tri, sg_tri = mxfp8.quantize_mxfp8_grouped_rows_swizzled(xg, layout.src)
    xg_pad = torch.zeros(layout.rows, 704, dtype=torch.bfloat16)
    xg_pad[layout.dst] = xg
    qg_ref, sg_ref_2d = mxfp8.mxfp8_quantize_ref(xg_pad)
    assert torch.equal(qg_tri.view(torch.uint8), qg_ref.view(torch.uint8))
    assert torch.equal(sg_tri.view(torch.uint8).reshape(-1), mxfp8.to_blocked_swizzle_32_4_4(sg_ref_2d))

    # 4. 3D expert weights fwd & dgrad (E=3, K=704, N=256).
    w3_fwd = _exact_e4m3_bf16((3, 256, 704)).transpose(-2, -1).contiguous()
    wf_q, wf_s = mxfp8.quantize_mxfp8_expert_weight_fwd(w3_fwd)
    for e in range(3):
        qr, sr = mxfp8.mxfp8_quantize_ref(w3_fwd[e].t().contiguous())
        assert torch.equal(wf_q[e].view(torch.uint8), qr.view(torch.uint8))
        assert torch.equal(wf_s[e].view(torch.uint8).reshape(-1), mxfp8.to_blocked_swizzle_32_4_4(sr))

    w3_dgrad = _exact_e4m3_bf16((3, 704, 256))
    wd_q, wd_s = mxfp8.quantize_mxfp8_expert_weight_dgrad(w3_dgrad)
    for e in range(3):
        qdr, sdr = mxfp8.mxfp8_quantize_ref(w3_dgrad[e].contiguous())
        assert torch.equal(wd_q[e].view(torch.uint8), qdr.view(torch.uint8))
        assert torch.equal(wd_s[e].view(torch.uint8).reshape(-1), mxfp8.to_blocked_swizzle_32_4_4(sdr))

    # 5. Grouped wgrad per-group SWIZZLE_32_4_4.
    xg_w_pad = _exact_e4m3_bf16((192, layout.rows)).t().contiguous()
    xg_w = xg_w_pad[layout.dst].contiguous()
    xg_w_zero = torch.zeros_like(xg_w_pad)
    xg_w_zero[layout.dst] = xg_w
    qw_tri, sw_tri = mxfp8._quantize_chunk_wgrad(xg_w, layout.src, layout.segments)
    qw_ref, _ = mxfp8.mxfp8_quantize_ref(xg_w_zero.t().contiguous())
    assert torch.equal(qw_tri.view(torch.uint8), qw_ref.view(torch.uint8))
    sw_parts = []
    cursor = 0
    for seg in layout.segments:
        if seg == 0:
            continue
        _, s_seg_2d = mxfp8.mxfp8_quantize_ref(xg_w_zero[cursor : cursor + seg].t().contiguous())
        sw_parts.append(mxfp8.to_blocked_swizzle_32_4_4(s_seg_2d))
        cursor += seg
    assert torch.equal(sw_tri.view(torch.uint8).reshape(-1), torch.cat(sw_parts))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
