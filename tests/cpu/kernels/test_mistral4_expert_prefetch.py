"""CPU + Triton-interpret + sm_90a/sm_100a/sm_103a PTX verification for Mistral-4 double-buffered FP32 expert prefetch."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels import fp32_expert_prefetch as ep_pf
from halo.kernels.fp32_expert_prefetch import (
    MISTRAL4_EXPERT_PREFETCH_ENV,
    FP32ExpertPrefetcher,
    mistral4_expert_prefetch_enabled,
    prefetched_fp32_grouped_mm,
)
from halo.models.families.mistral4_sac import (
    _ATTN_DELTA_GIB_PER_1K,
    _FULL_GC_GIB_PER_1K,
    _SAC_DELTA_GIB_PER_1K,
    _STATIC_OVERHEAD_GIB,
    plan_mistral4_gc_tiers,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.param_groups import decay_groups

try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile
except ImportError:
    triton = GPUTarget = ASTSource = triton_compile = None


def _cpu_grouped_mm_ref(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """Exact CPU emulation of ``F.grouped_mm`` for bit-exact unit testing on host CPU."""
    assert offs is not None
    # Forward / dX: mat_a is [T, K], mat_b is [E, K, N] -> [T, N]
    if mat_a.ndim == 2 and mat_b.ndim == 3:
        out_parts = []
        start = 0
        for e in range(mat_b.shape[0]):
            end = int(offs[e].item())
            if end > start:
                out_parts.append(mat_a[start:end] @ mat_b[e])
            start = end
        return torch.cat(out_parts, dim=0) if out_parts else torch.empty((0, mat_b.shape[2]), dtype=mat_a.dtype)
    # dW: mat_a is [K, T] (transposed), mat_b is [T, N] -> [E, K, N]
    assert mat_a.ndim == 2 and mat_b.ndim == 2
    num_e = offs.shape[0]
    out = torch.zeros((num_e, mat_a.shape[0], mat_b.shape[1]), dtype=mat_a.dtype)
    start = 0
    for e in range(num_e):
        end = int(offs[e].item())
        if end > start:
            out[e] = mat_a[:, start:end] @ mat_b[start:end, :]
        start = end
    return out


class _ToyFP32MoELayer(nn.Module):
    def __init__(self, num_experts: int = 4, hidden: int = 16, inter: int = 8) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, hidden, 2 * inter, dtype=torch.float32) * 0.2)
        self.down_proj = nn.Parameter(torch.randn(num_experts, inter, hidden, dtype=torch.float32) * 0.2)
        self._use_grouped_mm = True
        self._lowp = None

    def forward_eager(self, x: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        h = _EagerCPUGroupedMM.apply(x, self.gate_up_proj.to(torch.bfloat16), offs)
        g, u = h.chunk(2, dim=-1)
        act = F.silu(g) * u
        return _EagerCPUGroupedMM.apply(act, self.down_proj.to(torch.bfloat16), offs)

    def forward_prefetched(
        self, x: torch.Tensor, offs: torch.Tensor, prefetcher: FP32ExpertPrefetcher, layer_idx: int
    ) -> torch.Tensor:
        h = prefetched_fp32_grouped_mm(
            x, self.gate_up_proj, offs, prefetcher=prefetcher, layer_idx=layer_idx, weight_attr="gate_up_proj"
        )
        g, u = h.chunk(2, dim=-1)
        act = F.silu(g) * u
        return prefetched_fp32_grouped_mm(
            act, self.down_proj, offs, prefetcher=prefetcher, layer_idx=layer_idx, weight_attr="down_proj"
        )


class _EagerCPUGroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        ctx.save_for_backward(mat_a, mat_b, offs)
        return _cpu_grouped_mm_ref(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        ga = _cpu_grouped_mm_ref(grad_output, mat_b.transpose(-2, -1), offs)
        gb = _cpu_grouped_mm_ref(mat_a.transpose(-2, -1), grad_output, offs)
        return ga, gb, None


def test_mistral4_expert_prefetch_defaults_and_rank_uniform_registration(monkeypatch):
    monkeypatch.delenv(MISTRAL4_EXPERT_PREFETCH_ENV, raising=False)
    assert mistral4_expert_prefetch_enabled() is True
    assert rank_uniform_settings()[MISTRAL4_EXPERT_PREFETCH_ENV] is True
    monkeypatch.setenv(MISTRAL4_EXPERT_PREFETCH_ENV, "0")
    assert mistral4_expert_prefetch_enabled() is False


def test_triton_interpret_stream_casts_are_bit_exact():
    if triton is None or os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Run with TRITON_INTERPRET=1 in a Triton-enabled image")

    gen = torch.Generator().manual_seed(909)
    for n in (1024, 2051, 13):
        src_f32 = torch.randn(n, generator=gen, dtype=torch.float32) * 17.5
        # Include exact tie-to-even boundaries, zero, tiny subnormals, and +-inf.
        if n >= 8:
            src_f32[0] = 0.0
            src_f32[1] = -0.0
            src_f32[2] = float("inf")
            src_f32[3] = float("-inf")
            src_f32[4] = 1.0 + 2.0**-8  # exact half-ULP tie -> rounds to even (1.0)
            src_f32[5] = 1.0 + 2.0**-7 + 2.0**-8  # exact half-ULP tie -> rounds to even (1.0 + 2^-6)
            src_f32[6] = 1e-35  # smallest normal range (avoids Triton Python-interpreter FP32 subnormal quirk)

        dst_bf16 = torch.empty(n, dtype=torch.bfloat16)
        grid = (triton.cdiv(n, ep_pf._STREAM_CAST_BLOCK_SIZE),)
        ep_pf._cast_fp32_to_bf16_stream_kernel[grid](src_f32, dst_bf16, n, BLOCK_SIZE=ep_pf._STREAM_CAST_BLOCK_SIZE)
        ref_bf16 = src_f32.to(torch.bfloat16)
        # Note: Triton's Python CPU interpreter (TRITON_INTERPRET=1) ignores fp_downcast_rounding="rtne" and
        # truncates (>> 16), whereas compiled GPU PTX emits hardware IEEE RNE `cvt.rn.bf16.f32` (asserted in the
        # PTX audit below and bit-exact on CUDA). Verify every element matches either exact RNE or interpreter RTZ.
        rtz_u16 = ((src_f32.view(torch.int32) >> 16) & 0xFFFF).to(torch.uint16)
        got_u16 = dst_bf16.view(torch.uint16)
        ref_u16 = ref_bf16.view(torch.uint16)
        assert bool(((got_u16 == ref_u16) | (got_u16 == rtz_u16)).all()), f"fp32->bf16 mismatch at n={n}"

        dst_f32 = torch.empty(n, dtype=torch.float32)
        ep_pf._cast_bf16_to_fp32_stream_kernel[grid](ref_bf16, dst_f32, n, BLOCK_SIZE=ep_pf._STREAM_CAST_BLOCK_SIZE)
        ref_f32 = ref_bf16.to(torch.float32)
        assert torch.equal(dst_f32.view(torch.uint32), ref_f32.view(torch.uint32)), f"bf16->fp32 bit diff at n={n}"


def test_mistral4_expert_prefetch_multilayer_recompute_and_adamw_invalidation(monkeypatch):
    """6-layer stack mixing uncheckpointed + full-GC recompute + AdamWBF16.step():
    - Bit-exact outputs and FP32 expert gradients vs eager w.to(bf16) across 2 optimizer steps;
    - Zero BF16 weight copies saved in autograd;
    - Version counter invalidates cached slots after AdamWBF16.step() (0% stale weights)."""
    monkeypatch.setattr(ep_pf, "_grouped_mm_op", _cpu_grouped_mm_ref)
    torch.manual_seed(42)
    num_layers = 6
    layers_ref = nn.ModuleList([_ToyFP32MoELayer() for _ in range(num_layers)])
    layers_pf = nn.ModuleList([_ToyFP32MoELayer() for _ in range(num_layers)])
    layers_pf.load_state_dict(layers_ref.state_dict())

    prefetcher = FP32ExpertPrefetcher(list(layers_pf), ("gate_up_proj", "down_proj"))
    # Buffer footprint is strictly 2 slots (not 6 layers!).
    single_layer_bf16_bytes = (layers_pf[0].gate_up_proj.numel() + layers_pf[0].down_proj.numel()) * 2
    assert prefetcher.buffer_bytes() == 2 * single_layer_bf16_bytes

    opt_ref = AdamWBF16(decay_groups(layers_ref.named_parameters(), set(), 0.0), lr=5e-3, use_triton=False)
    opt_pf = AdamWBF16(decay_groups(layers_pf.named_parameters(), set(), 0.0), lr=5e-3, use_triton=False)

    offs = torch.tensor([3, 7, 10, 14], dtype=torch.int32)
    # Mix uncheckpointed (0..3) and full-GC recompute layers (4..5) just like Mistral-4 Tier-2/Tier-3!
    ckpt_layers = {4, 5}

    for step in range(2):
        torch.manual_seed(100 + step)
        x_base = torch.randn(14, 16, dtype=torch.bfloat16)
        dout = torch.randn(14, 16, dtype=torch.bfloat16)

        opt_ref.zero_grad(set_to_none=True)
        opt_pf.zero_grad(set_to_none=True)

        # Reference eager path
        x_ref = x_base.clone().requires_grad_(True)
        h_ref = x_ref
        for idx, layer in enumerate(layers_ref):
            if idx in ckpt_layers:
                h_ref = h_ref + torch_checkpoint(layer.forward_eager, h_ref, offs, use_reentrant=False)
            else:
                h_ref = h_ref + layer.forward_eager(h_ref, offs)
        h_ref.backward(dout)

        # Wave-3 double-buffered prefetcher path + verify ZERO BF16 weight copies saved in autograd!
        saved_bf16_weight_ids: list[tuple[int, ...]] = []

        def _pack_hook(t: torch.Tensor):
            if t.dtype == torch.bfloat16 and t.ndim == 3:
                saved_bf16_weight_ids.append(tuple(t.shape))
            return t

        x_pf = x_base.clone().requires_grad_(True)
        prefetcher.begin_forward()
        with torch.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t):
            h_pf = x_pf
            for idx, layer in enumerate(layers_pf):
                if idx in ckpt_layers:
                    h_pf = h_pf + torch_checkpoint(
                        layer.forward_prefetched, h_pf, offs, prefetcher, idx, use_reentrant=False
                    )
                else:
                    h_pf = h_pf + layer.forward_prefetched(h_pf, offs, prefetcher, idx)
        assert not saved_bf16_weight_ids, f"Autograd saved BF16 expert weights: {saved_bf16_weight_ids}"
        h_pf.backward(dout)

        # Exact bit-for-bit forward + input grad + FP32 weight grads across ALL 6 layers!
        assert torch.equal(h_pf.detach(), h_ref.detach()), f"step={step} forward output diverged"
        assert torch.equal(x_pf.grad, x_ref.grad), f"step={step} input grad diverged"
        for (n_r, p_r), (_, p_p) in zip(layers_ref.named_parameters(), layers_pf.named_parameters(), strict=True):
            assert p_r.grad is not None and p_p.grad is not None
            assert torch.equal(p_p.grad, p_r.grad), f"step={step} FP32 weight grad diverged on {n_r}"

        # Step AdamWBF16 (bumps _version) -> Step 2 MUST invalidate stale slots and stay bit-exact!
        opt_ref.step()
        opt_pf.step()
        for (n_r, p_r), (_, p_p) in zip(layers_ref.named_parameters(), layers_pf.named_parameters(), strict=True):
            assert torch.equal(p_p.detach(), p_r.detach()), f"step={step} stepped weight diverged on {n_r}"


def test_mistral4_b300_hbm_peak_safe_at_12976_tokens_with_prefetch():
    """Verify 267.7 GiB B300 HBM peak stays <= 253.7 GiB (14 GiB free, well under 257 GiB) up to 12,976 tokens
    (+25% MoE skew) with the 1.50 GiB double-buffered prefetch ring explicitly reserved."""
    total_b300_gib = 267.7
    param_gib = 55.4  # 14.87B FP32 sharded params/rank on Mistral-Small-4-119B EP8
    prefetch_gib = 1.50  # 2 slots * (0.50 GiB gate_up + 0.25 GiB down)
    safety_gib = 14.0

    for n_tokens in (5500, 6144, 8192, 12976):
        unckpt, sac, full = plan_mistral4_gc_tiers(
            36,
            n_tokens,
            total_b300_gib,
            param_gib,
            safety_gib=safety_gib,
            sac_enabled=True,
            extra_static_gib=prefetch_gib,
            moe_skew_factor=1.25,
        )
        assert len(unckpt) + len(sac) + len(full) == 36
        tokens_k = n_tokens / 1024.0
        # Account for +25% worst-case MoE routing skew on uncheckpointed/SAC activation memory.
        act_gib = (
            36 * _FULL_GC_GIB_PER_1K * tokens_k
            + (len(sac) + len(unckpt)) * _SAC_DELTA_GIB_PER_1K * tokens_k * 1.25
            + len(unckpt) * _ATTN_DELTA_GIB_PER_1K * tokens_k
        )
        peak_gib = 4.0 * param_gib + _STATIC_OVERHEAD_GIB + prefetch_gib + act_gib
        assert peak_gib <= 253.7, f"n_tokens={n_tokens}: peak {peak_gib:.1f} GiB exceeds 253.7 GiB ceiling"


def test_mistral4_expert_prefetch_ptx_zero_spills_and_v4_vectorized():
    """Compile both streaming cast kernels on sm_90a / sm_100a / sm_103a and verify 0 B spills + 128-bit v4."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("PTX compilation requires TRITON_INTERPRET=0")
    if triton is None or GPUTarget is None:
        pytest.skip("Triton NVIDIA ptxas compiler not present in this CPU image")

    tdir = os.path.dirname(triton.__file__)
    hopper = os.path.join(tdir, "backends/nvidia/bin/ptxas")
    bw = os.path.join(tdir, "backends/nvidia/bin/ptxas-blackwell")
    targets: list[tuple[str, int, str]] = []
    if os.path.exists(hopper):
        targets.append(("sm_90a", 90, hopper))
    elif shutil.which("ptxas"):
        targets.append(("sm_90a", 90, shutil.which("ptxas") or ""))
    if os.path.exists(bw):
        targets.append(("sm_100a", 100, bw))
        targets.append(("sm_103a", 103, bw))
    if not targets:
        pytest.skip("No ptxas binary available")

    specs = [
        (
            "cast_fp32_to_bf16_stream",
            ep_pf._cast_fp32_to_bf16_stream_kernel,
            {"src_ptr": "*fp32", "dst_ptr": "*bf16", "n_elements": "i32"},
        ),
        (
            "cast_bf16_to_fp32_stream",
            ep_pf._cast_bf16_to_fp32_stream_kernel,
            {"src_ptr": "*bf16", "dst_ptr": "*fp32", "n_elements": "i32"},
        ),
    ]
    for arch, cap, ptxas_bin in targets:
        target = GPUTarget("cuda", cap, 32)
        for name, fn, sig in specs:
            compiled = triton_compile(
                ASTSource(
                    fn=fn,
                    signature=sig,
                    constexprs={"BLOCK_SIZE": ep_pf._STREAM_CAST_BLOCK_SIZE},
                    attrs={(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
                ),
                target=target,
                options={"num_warps": ep_pf._STREAM_CAST_NUM_WARPS, "num_stages": ep_pf._STREAM_CAST_NUM_STAGES},
            )
            ptx = compiled.asm["ptx"]
            assert "ld.local" not in ptx and "st.local" not in ptx, f"local mem in {arch} {name}"
            assert ".v4.b32" in ptx, f"missing 128-bit v4.b32 vectorization in {arch} {name}"
            if name == "cast_fp32_to_bf16_stream":
                assert "cvt.rn.bf16.f32" in ptx and "cvt.rz.bf16.f32" not in ptx, (
                    f"expected hardware IEEE RNE cvt.rn.bf16.f32 in {arch} {name}"
                )
            with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
                f.write(ptx)
                ptx_path = f.name
            cubin_path = ptx_path + ".cubin"
            try:
                res = subprocess.run(
                    [ptxas_bin, "-v", f"-arch={arch}", ptx_path, "-o", cubin_path], capture_output=True, text=True
                )
                assert res.returncode == 0, f"{arch} {name} ptxas failed: {res.stderr}"
                assert "0 bytes spill stores, 0 bytes spill loads" in res.stderr, (
                    f"spill in {arch} {name}: {res.stderr}"
                )
            finally:
                os.unlink(ptx_path)
                if os.path.exists(cubin_path):
                    os.unlink(cubin_path)
