"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.distributed.expert_parallel.sync_free_ep import (
    bucket_sync_free_tokens,
    can_use_sync_free_ep,
    localize_expert_ids,
    pad_rank_tokens,
    sync_free_all_gather,
    sync_free_capacity,
    sync_free_reduce_scatter,
)
from halo.distributed.replicated_ddp import (
    NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB,
    model_uses_replicated_non_expert_ddp,
)
from halo.kernels.nemotron_fused_ops import (
    fused_nemotron_router,
    fused_relu2,
    nemotron_fused_ops_enabled,
    supports_fused_nemotron_router,
)
from halo.models.families.nemotron_h_sac import current_nemotron_gc_plan_tokens
from halo.models.moe.family_specs import NEMOTRON_H
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_router_path_logged: bool = False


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
            offs = self._active_grouped_offs
            valid_rows = offs[-1:] if offs is not None and offs.numel() > 0 else None
            return fused_relu2(tokens, valid_rows=valid_rows)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the single-launch Triton sigmoid+bias top-k router on CUDA when eligible (n_group=1, no replay)."""
        global _router_path_logged
        if router_logits.is_cuda and supports_fused_nemotron_router(
            router_logits, self.n_group, self.top_k, routing_replay=self._forced_topk_indices is not None
        ):
            target = self._native_balancing_target()
            transient = self._transient_balancing_bias(router_logits)
            if transient is None and (
                target is not None or not self._native_balancing_attr or self._native_slot_absence_is_legal()
            ):
                selection_bias = getattr(*target) if target is not None else None
                if selection_bias is None or (
                    isinstance(selection_bias, torch.Tensor)
                    and not isinstance(selection_bias, DTensor)
                    and selection_bias.ndim == 1
                    and selection_bias.shape[0] == router_logits.shape[1]
                    and selection_bias.device == router_logits.device
                ):
                    if not _router_path_logged:
                        _router_path_logged = True
                        if is_global_main_process():
                            logger.info(
                                "EPNemotronHMoELayer router path: fused_nemotron_router "
                                f"(bias={'yes' if selection_bias is not None else 'none'}, top_k={self.top_k})"
                            )
                    return fused_nemotron_router(
                        router_logits,
                        selection_bias,
                        top_k=self.top_k,
                        norm_topk_prob=self.norm_topk_prob,
                        routed_scaling_factor=self.routed_scaling_factor,
                    )
        if not _router_path_logged:
            _router_path_logged = True
            if is_global_main_process():
                logger.info("EPNemotronHMoELayer router path: stock (EPGroupLimitedMoELayerBase)")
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

    def _dispatch_compute_combine_sync_free(
        self,
        latent: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        plan_tokens: int,
    ) -> torch.Tensor:
        """Zero-sync NVLink all_gather -> local grouped GEMM -> reduce_scatter(SUM) MoE transport."""
        self._warm_expert_kernels(latent.device, input_dtype, latent.shape[-1], experts.shape[1])
        self._record_expert_load(experts)
        if self._capture_routing:
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))
        latent = self._rank_uniform_dispatch_input(latent, weights)

        local_tokens = latent.shape[0]
        latent_pad, experts_pad, weights_pad = pad_rank_tokens(latent, experts, weights, plan_tokens)
        dispatch_group = self.ep_config.dispatch_ep_group
        with self._perf("ep.sync_free_all_gather"):
            all_x, all_experts, all_weights = sync_free_all_gather(
                latent_pad, experts_pad, weights_pad, dispatch_group, self.ep_size
            )
        local_experts = localize_expert_ids(all_experts, self.expert_start)
        n_cap = sync_free_capacity(all_x.shape[0], experts.shape[1], self.ep_size)
        with self._perf("ep.expert_compute"):
            partial = self._compute_experts_grouped(
                all_x, local_experts, all_weights, input_dtype, recv_counts=None, max_slots=n_cap
            )
        with self._perf("ep.sync_free_reduce_scatter"):
            combined_pad = sync_free_reduce_scatter(partial, dispatch_group, self.ep_size)
        return combined_pad[:local_tokens] if local_tokens < plan_tokens else combined_pad

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        latent = self.fc1_latent_proj(flat)
        plan_tokens = current_nemotron_gc_plan_tokens(latent.shape[0])
        total_mem_gib = (
            torch.cuda.get_device_properties(latent.device).total_memory / (1024.0**3) if latent.is_cuda else None
        )
        extra_static_gib = (
            NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB if model_uses_replicated_non_expert_ddp(self) else 0.0
        )
        bucketed_tokens = bucket_sync_free_tokens(plan_tokens)
        if can_use_sync_free_ep(
            self, latent.shape[0], bucketed_tokens, total_mem_gib=total_mem_gib, extra_static_gib=extra_static_gib
        ):
            routed = self._dispatch_compute_combine_sync_free(latent, experts, weights, input_dtype, bucketed_tokens)
            return self.fc2_latent_proj(routed)
        if bucketed_tokens != plan_tokens and can_use_sync_free_ep(
            self, latent.shape[0], plan_tokens, total_mem_gib=total_mem_gib, extra_static_gib=extra_static_gib
        ):
            routed = self._dispatch_compute_combine_sync_free(latent, experts, weights, input_dtype, plan_tokens)
            return self.fc2_latent_proj(routed)
        routed = super()._dispatch_compute_combine(latent, experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
