"""Fused Triton Gemma-4 MoE router gate (bit-exact softmax/top-k + fused renorm/scale + atomic-free backward).

Preserves stock ``Gemma4TextRouter.forward``'s exact ``F.softmax`` + ``torch.topk`` selection (0% flipped
experts on exact bf16 rank-k/k+1 ties), fuses the post-topk renorm and ``per_expert_scale`` gather into one
Triton launch, and replaces the severely contended bf16 atomic ``index_add_`` backward on
``per_expert_scale[top_k_index]`` (where 131,072 token-expert slots collide on 128 elements per layer) with a
single-pass persistent Triton kernel that accumulates ``d_per_expert_scale`` atomic-free in registers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None

_MAX_PERSISTENT_CTAS = 160
_MIN_ROWS_PER_PERSISTENT_CTA = 32
_MAX_FUSED_EXPERTS = 1024
_RENORM_ROWS_PER_CTA = 32


def _router_persistent_ctas(n_rows: int) -> int:
    return max(
        1, min(_MAX_PERSISTENT_CTAS, (n_rows + _MIN_ROWS_PER_PERSISTENT_CTA - 1) // _MIN_ROWS_PER_PERSISTENT_CTA)
    )


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _gemma4_router_renorm_scale_fwd_kernel(
        topk_probs_ptr,
        indices_ptr,
        scale_ptr,
        weights_ptr,
        topk_sum_ptr,
        n_rows,
        TOP_K: tl.constexpr,
        K_PAD: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        """Fused post-topk renorm and ``per_expert_scale`` multiply using IEEE ``div_rn`` (bit-exact with PyTorch)."""
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        ks = tl.arange(0, K_PAD)
        row_mask = rows < n_rows
        mask = row_mask[:, None] & (ks[None, :] < TOP_K)
        offs = rows[:, None] * TOP_K + ks[None, :]

        p = tl.load(topk_probs_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        idx = tl.load(indices_ptr + offs, mask=mask, other=0)
        topk_sum = tl.sum(p, axis=1)
        tl.store(topk_sum_ptr + rows, topk_sum, mask=row_mask)

        s = tl.load(scale_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.div_rn(p, topk_sum[:, None]) * s
        tl.store(weights_ptr + offs, w, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "num_ctas"])
    def _gemma4_router_gate_bwd_persistent_kernel(
        d_weights_ptr,
        logits_ptr,
        scale_ptr,
        indices_ptr,
        topk_probs_ptr,
        topk_sum_ptr,
        d_logits_ptr,
        partial_d_scale_ptr,
        n_rows,
        num_ctas,
        E: tl.constexpr,
        E_PAD: tl.constexpr,
        TOP_K: tl.constexpr,
        NEED_SCALE_GRAD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        e = tl.arange(0, E_PAD)
        e_mask = e < E

        d_scale_acc = tl.zeros((E_PAD,), dtype=tl.float32)

        for row in range(pid, n_rows, num_ctas):
            # Recompute softmax probabilities in fp32 from the compact [N, E] logits.
            x = tl.load(logits_ptr + row * E + e, mask=e_mask, other=-float("inf"), eviction_policy="evict_first").to(
                tl.float32
            )
            x_max = tl.max(x, axis=0)
            ex = tl.where(e_mask, tl.exp(x - x_max), 0.0)
            probs = ex / tl.sum(ex, axis=0)

            inv_sum = 1.0 / tl.load(topk_sum_ptr + row).to(tl.float32)
            base_k = row * TOP_K

            # Pass 1: accumulate dot_renorm = sum_k (g_k * scale[idx_k]) * (p_k / topk_sum) and d_scale.
            dot_renorm = tl.zeros((), dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                idx = tl.load(indices_ptr + base_k + k)
                p_k = tl.load(topk_probs_ptr + base_k + k).to(tl.float32)
                g_k = tl.load(d_weights_ptr + base_k + k).to(tl.float32)
                w_renorm = p_k * inv_sum
                if NEED_SCALE_GRAD:
                    d_scale_acc += tl.where(e == idx, g_k * w_renorm, 0.0)
                s_k = tl.load(scale_ptr + idx).to(tl.float32)
                dot_renorm += (g_k * s_k) * w_renorm

            # Pass 2: scatter g_p_k = (g_k * s_k - dot_renorm) * inv_sum into sparse d_p[e], then softmax bwd.
            d_p = tl.zeros((E_PAD,), dtype=tl.float32)
            dot_sm = tl.zeros((), dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                idx = tl.load(indices_ptr + base_k + k)
                p_k = tl.load(topk_probs_ptr + base_k + k).to(tl.float32)
                g_k = tl.load(d_weights_ptr + base_k + k).to(tl.float32)
                s_k = tl.load(scale_ptr + idx).to(tl.float32)
                g_p_k = (g_k * s_k - dot_renorm) * inv_sum
                d_p += tl.where(e == idx, g_p_k, 0.0)
                dot_sm += p_k * g_p_k

            d_logits = probs * (d_p - dot_sm)
            tl.store(d_logits_ptr + row * E + e, d_logits, mask=e_mask)

        if NEED_SCALE_GRAD:
            tl.store(partial_d_scale_ptr + pid * E + e, d_scale_acc, mask=e_mask)


def _gemma4_router_gate_eager(
    logits: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    router_probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probs, k=top_k, dim=-1)
    top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * per_expert_scale[top_k_index]
    return top_k_weights, top_k_index


class _FusedGemma4RouterGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        per_expert_scale: torch.Tensor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits2d = logits.contiguous()
        scale = per_expert_scale.contiguous()
        n_rows, num_experts = logits2d.shape

        if n_rows == 0:
            weights = torch.empty((0, top_k), device=logits.device, dtype=torch.float32)
            indices = torch.empty((0, top_k), device=logits.device, dtype=torch.long)
            topk_probs = torch.empty((0, top_k), device=logits.device, dtype=torch.float32)
            topk_sum = torch.empty((0,), device=logits.device, dtype=torch.float32)
        else:
            # Run PyTorch's exact F.softmax + torch.topk so bf16 rank-k/k+1 ties break bit-identically
            # to stock Gemma4TextRouter.forward, then fuse renorm + per_expert_scale into one Triton launch.
            with torch.no_grad():
                router_probs = F.softmax(logits2d, dim=-1, dtype=torch.float32)
                topk_probs, indices = torch.topk(router_probs, k=top_k, dim=-1)
                topk_probs = topk_probs.contiguous()
                indices = indices.contiguous()
                if logits2d.is_cuda and triton is not None:
                    weights = torch.empty_like(topk_probs)
                    topk_sum = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
                    k_pad = _next_pow2(top_k)
                    _gemma4_router_renorm_scale_fwd_kernel[(triton.cdiv(n_rows, _RENORM_ROWS_PER_CTA),)](
                        topk_probs,
                        indices,
                        scale,
                        weights,
                        topk_sum,
                        n_rows,
                        TOP_K=top_k,
                        K_PAD=k_pad,
                        ROWS=_RENORM_ROWS_PER_CTA,
                        num_warps=4,
                    )
                else:
                    topk_sum = topk_probs.sum(dim=-1)
                    weights = (topk_probs / topk_sum.unsqueeze(-1)) * scale[indices].float()

        ctx.save_for_backward(logits2d, scale, indices, topk_probs, topk_sum)
        ctx.top_k = top_k
        ctx.num_experts = num_experts
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        return weights, indices

    @staticmethod
    def backward(ctx, d_weights: torch.Tensor, _d_indices):
        logits2d, scale, indices, topk_probs, topk_sum = ctx.saved_tensors
        n_rows, num_experts = logits2d.shape
        need_scale_grad = ctx.needs_input_grad[1]
        if d_weights is None or n_rows == 0:
            return (
                torch.zeros_like(logits2d) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(scale) if need_scale_grad else None,
                None,
            )

        d_weights2d = d_weights.contiguous()
        d_logits = torch.empty_like(logits2d)
        e_pad = _next_pow2(num_experts)
        num_ctas = _router_persistent_ctas(n_rows)
        partial_d_scale = (
            torch.empty((num_ctas, num_experts), device=logits2d.device, dtype=torch.float32)
            if need_scale_grad
            else d_logits
        )

        _gemma4_router_gate_bwd_persistent_kernel[(num_ctas,)](
            d_weights2d,
            logits2d,
            scale,
            indices,
            topk_probs,
            topk_sum,
            d_logits,
            partial_d_scale,
            n_rows,
            num_ctas,
            E=num_experts,
            E_PAD=e_pad,
            TOP_K=ctx.top_k,
            NEED_SCALE_GRAD=need_scale_grad,
            num_warps=4 if e_pad >= 256 else 2,
        )

        d_scale = partial_d_scale.sum(dim=0).to(scale.dtype) if need_scale_grad else None
        return d_logits, d_scale, None


def fused_gemma4_router_gate(
    logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Gemma 4's ``(top_k_weights, top_k_index)`` in a single Triton kernel on CUDA, or eager fallback."""
    num_experts = logits.shape[-1]
    if (
        triton is not None
        and logits.is_cuda
        and logits.ndim == 2
        and 0 < num_experts <= _MAX_FUSED_EXPERTS
        and 0 < top_k <= num_experts
    ):
        return _FusedGemma4RouterGate.apply(logits, per_expert_scale, int(top_k))
    return _gemma4_router_gate_eager(logits, per_expert_scale, int(top_k))
