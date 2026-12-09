"""Per-forward checkpointing under a memory budget (``HALO_BUDGETED_CHECKPOINTING``, on by default): a training
forward whose tokens fit runs its first text decoder layers uncheckpointed, chosen from its token count and the bytes
allocated as it starts. Losses and gradients are full checkpointing's on deterministic kernels. Mechanism:
agent-docs/training-methods/grpo/offline.md#packed-scoring-and-the-checkpointing-budget."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION, plan_layers
from halo.models.introspection.config_access import text_config
from halo.models.introspection.loops import is_looped
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

BUDGETED_CHECKPOINTING_ENV = "HALO_BUDGETED_CHECKPOINTING"
# Scales the counted saved set, for the fp32 side tensors (norm reciprocals, attention's log-sum-exp) and autograd's
# own bookkeeping the count leaves out.
SAVED_SET_MARGIN = 1.25
# Kept free beyond everything priced: allocator fragmentation and the step's small tensors.
FIXED_RESERVE_BYTES = 4 * 2**30
ACTIVATION_BYTES = 2
_EXPERT_COUNT_FIELDS = ("num_experts", "num_local_experts", "n_routed_experts")


def layer_saved_bytes_per_token(config) -> int:
    """What one uncheckpointed dense decoder layer keeps per token for its backward, at 2-byte activations: the
    layer's input and both norms' inputs and outputs (4 x hidden), q, its rotated copy and attention's output
    (3 x q width), k, its rotated copy and v (3 x kv width), and the MLP's gate, up and gated product
    (3 x intermediate), scaled by :data:`SAVED_SET_MARGIN`."""
    cfg = text_config(config)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    q_width = cfg.num_attention_heads * head_dim
    kv_width = cfg.num_key_value_heads * head_dim
    elements = 4 * cfg.hidden_size + 3 * q_width + 3 * kv_width + 3 * cfg.intermediate_size
    return int(elements * ACTIVATION_BYTES * SAVED_SET_MARGIN)


@dataclass(frozen=True)
class CheckpointBudget:
    """``budget_bytes`` is the device share a forward may fill; ``gradient_bytes`` the trainable parameters'
    gradients, priced as if none were allocated yet (with them live the reserve counts them twice)."""

    layers: tuple[GradientCheckpointingLayer, ...]
    layer_bytes_per_token: int
    budget_bytes: int
    gradient_bytes: int

    def uncheckpointed_count(self, tokens: int, transient_bytes: int, allocated_bytes: int) -> int:
        """How many layers, from the first, fit uncheckpointed. The reserve holds the forward's own transients, the
        gradients the backward allocates, and one checkpointed layer's replay."""
        if tokens <= 0:
            return 0
        per_layer = tokens * self.layer_bytes_per_token
        reserve = transient_bytes + self.gradient_bytes + per_layer + FIXED_RESERVE_BYTES
        room = self.budget_bytes - allocated_bytes - reserve
        return max(0, min(len(self.layers), room // per_layer))

    @contextlib.contextmanager
    def forward(self, tokens: int, transient_bytes: int) -> Iterator[int]:
        """Within: the first :meth:`uncheckpointed_count` layers run uncheckpointed (a layer the run does not
        checkpoint stays so); after: every flag as it was. A checkpointed layer's backward replays through the function
        its forward chose, so the flags need hold only through the forward."""
        count = self.uncheckpointed_count(tokens, transient_bytes, torch.cuda.memory_allocated())
        flags = [layer.gradient_checkpointing for layer in self.layers]
        try:
            for index, (layer, flag) in enumerate(zip(self.layers, flags, strict=True)):
                layer.gradient_checkpointing = flag and index >= count
            yield count
        finally:
            for layer, flag in zip(self.layers, flags, strict=True):
                layer.gradient_checkpointing = flag


def budget_refusals(model: torch.nn.Module, training_args) -> list[str]:
    """Why this run keeps the checkpointing it configured; empty when a budget applies."""
    gc_kwargs = training_args.gradient_checkpointing_kwargs or {}
    config = getattr(model, "config", None)
    reasons = []
    if not env_flag(BUDGETED_CHECKPOINTING_ENV, True):
        reasons.append(f"{BUDGETED_CHECKPOINTING_ENV}=0")
    if not torch.cuda.is_available():
        reasons.append("no CUDA device to read allocations from")
    if not training_args.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off")
    if "every_n_layers" in gc_kwargs:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if gc_kwargs.get("offload", False):
        reasons.append("activation offload holds the checkpoints on the host")
    if getattr(training_args, "gradient_checkpointing_plan", "off") != "off":
        reasons.append("gradient_checkpointing_plan sets the layers' policy")
    if training_args.torch_compile:
        reasons.append("torch_compile would retrace a layer whose checkpointing flips")
    if get_global_world_size() > 1:
        reasons.append("more than one process: each rank's own allocations would pick its own layers")
    if config is None or is_looped(config):
        reasons.append("no config, or a looped model keeps one activation set per pass")
    elif any(getattr(text_config(config), name, 0) for name in _EXPERT_COUNT_FIELDS):
        reasons.append("routed experts: a layer's saved set follows its routing, which no config count prices")
    elif not hasattr(text_config(config), "intermediate_size"):
        reasons.append("the config gives no dense MLP width to price a layer by")
    if not plan_layers(model):
        reasons.append("the text decoder layers are not GradientCheckpointingLayer")
    return reasons


def build_checkpoint_budget(model: torch.nn.Module, training_args) -> CheckpointBudget | None:
    """The budget, or ``None`` (logged once, with every reason) when the run keeps its configured checkpointing."""
    reasons = budget_refusals(model, training_args)
    if reasons:
        if is_global_main_process() and training_args.gradient_checkpointing:
            logger.info(f"Budgeted checkpointing is off for this run: {'; '.join(reasons)}.")
        return None
    device = torch.cuda.current_device()
    gradient_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    return CheckpointBudget(
        layers=tuple(plan_layers(model)),
        layer_bytes_per_token=layer_saved_bytes_per_token(model.config),
        budget_bytes=int(torch.cuda.get_device_properties(device).total_memory * DENSE_BUDGET_FRACTION),
        gradient_bytes=gradient_bytes,
    )
