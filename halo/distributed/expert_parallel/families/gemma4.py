"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.sync_free_ep2 import (
    EP2_SYNC_FREE_ENV,
    EP2_SYNC_FREE_TOKENS_ENV,
    ep2_sync_free_enabled,
    ep2_sync_free_tokens,
    fits_sync_free_exchange,
)
from halo.env import env_str
from halo.kernels.lowp.mxfp8_blackwell import (
    can_run_native_mxfp8_moe,
    gemma4_mxfp8_moe_enabled,
    mxfp8_grouped_gemm,
)
from halo.models.families.gemma4_full_step_graph import full_step_graph_enabled, full_step_graph_max_tokens
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import GEMMA4


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Forward host ``recv_counts`` to MXFP8 layout building so EP2 DeepEP avoids any GPU->CPU sync."""
        self._active_recv_counts = recv_counts
        try:
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        finally:
            self._active_recv_counts = None

    def _grouped_mm(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
        lowp: bool = True,
    ) -> torch.Tensor:
        """Dispatch base routed experts to Blackwell native MXFP8 when ``HALO_GEMMA4_MXFP8_MOE=1``."""
        if (
            lowp
            and (self._lowp is None or not self._lowp.enabled)
            and gemma4_mxfp8_moe_enabled()
            and offs is not None
            and not (mat_a.is_cuda and torch.cuda.is_current_stream_capturing())
            and can_run_native_mxfp8_moe(mat_a, mat_b.shape[1], mat_b.shape[2])
        ):
            return mxfp8_grouped_gemm(
                mat_a,
                mat_b,
                offs=offs,
                weight_cacheable=self._lowp_weight_cacheable,
                recv_counts=getattr(self, "_active_recv_counts", None),
            )
        return super()._grouped_mm(mat_a, mat_b, offs=offs, lowp=lowp)

    def sync_free_token_cap(self) -> int:
        """Up to ``full_step_graph_max_tokens()`` (default 4096) when full-step graphs are opted in and no explicit
        ``HALO_EP2_SYNC_FREE_TOKENS`` cap (nor ``HALO_EP2_SYNC_FREE=0``) was set."""
        base_cap = ep2_sync_free_tokens()
        sync_free_env = env_str(EP2_SYNC_FREE_ENV, "")
        sync_free_allowed = sync_free_env == "" or ep2_sync_free_enabled()
        if full_step_graph_enabled() and sync_free_allowed and env_str(EP2_SYNC_FREE_TOKENS_ENV, "") == "":
            return max(base_cap, full_step_graph_max_tokens())
        return base_cap

    def takes_sync_free_exchange(self, num_tokens: int | None = None) -> bool:
        """Auto-enable sync-free EP2 up to :meth:`sync_free_token_cap` when ``HALO_GEMMA4_FULL_STEP_GRAPH=1`` unless
        ``HALO_EP2_SYNC_FREE=0`` was set explicitly."""
        if super().takes_sync_free_exchange(num_tokens):
            return True
        sync_free_env = env_str(EP2_SYNC_FREE_ENV, "")
        if not full_step_graph_enabled() or (sync_free_env != "" and not ep2_sync_free_enabled()):
            return False
        eligible = (
            self.ep_size == 2
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and active_recompute_scope() is None
        )
        if not eligible or num_tokens is None:
            return eligible
        cap = self.sync_free_token_cap()
        return num_tokens <= cap and fits_sync_free_exchange(
            num_tokens, self.dispatcher.dispatch_group, max_tokens=cap
        )

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )
