"""EP layer for Mistral4 MoE: group-limited routing with a softmax score and no correction bias."""

from __future__ import annotations

import torch

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.mistral4_fused_ops import fused_mistral4_router, supports_fused_mistral4_router
from halo.models.moe.family_specs import MISTRAL4


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the single-launch Triton group-limited softmax router on CUDA when eligible."""
        if router_logits.is_cuda and supports_fused_mistral4_router(
            router_logits,
            self.n_group,
            self.topk_group,
            self.top_k,
            routing_replay=self._forced_topk_indices is not None,
        ):
            transient = self._transient_balancing_bias(router_logits)
            return fused_mistral4_router(
                router_logits,
                transient,
                n_group=self.n_group,
                topk_group=self.topk_group,
                top_k=self.top_k,
                norm_topk_prob=self.norm_topk_prob,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        return super().route_tokens_to_experts(router_logits)
