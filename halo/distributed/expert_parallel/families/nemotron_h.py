"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.nemotron_fused_ops import (
    fused_nemotron_router,
    fused_relu2,
    nemotron_fused_ops_enabled,
    supports_fused_nemotron_router,
)
from halo.models.moe.family_specs import NEMOTRON_H


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True
    # Nemotron-H declares ``moe_shared_expert_overlap: true``; overlap shared expert beside DeepEP unless opted out.
    _DEFAULT_SHARED_OVERLAP = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        if tokens.is_cuda and nemotron_fused_ops_enabled():
            return fused_relu2(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the single-launch Triton sigmoid+bias top-k router on CUDA when eligible (n_group=1, no replay)."""
        if router_logits.is_cuda and supports_fused_nemotron_router(
            router_logits, self.n_group, self.top_k, routing_replay=self._forced_topk_indices is not None
        ):
            target = self._native_balancing_target()
            transient = self._transient_balancing_bias(router_logits)
            if transient is None and (
                target is not None or not self._native_balancing_attr or self._native_slot_absence_is_legal()
            ):
                return fused_nemotron_router(
                    router_logits,
                    target,
                    top_k=self.top_k,
                    norm_topk_prob=self.norm_topk_prob,
                    routed_scaling_factor=self.routed_scaling_factor,
                )
        return super().route_tokens_to_experts(router_logits)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), self.gate.weight.float())

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
