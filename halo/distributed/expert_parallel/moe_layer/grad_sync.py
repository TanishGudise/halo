"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. Expert
grads take no hook; their divide and cross-replica sum run once per optimizer step in the trainer's post-backward
sweep, which every rank enters."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import PendingGradReduce, finish_grad_reduce, reduce_grad, start_grad_reduce


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


class _DeferredDPAverage:
    """One layer's router/replicated grad averages, issued as each grad lands in backward and waited on once that
    backward finishes, so backward's compute runs on instead of stalling on each all-reduce. The collectives, their
    order and the divide are :func:`reduce_grad`'s, so the grads match its result to the bit.

    A grad that lands again while its average is in flight (a reentrant recompute firing the hook once per nested
    backward) first waits for that average and divides, in :meth:`before_accumulate`, so it accumulates onto the
    averaged grad as it did before. Outside a backward, or where the reduce needs a buffer of its own (an fp32 upcast,
    a non-contiguous grad), the hook reduces synchronously, as before."""

    def __init__(self, divisor: int, group: dist.ProcessGroup | None, fp32: bool):
        self.divisor, self.group, self.fp32 = divisor, group, fp32
        self.pending: dict[int, PendingGradReduce] = {}
        self._finish_queued = False

    def __call__(self, param: torch.Tensor) -> None:
        """The post-accumulate hook."""
        if param.grad is None or not should_sync_gradients():
            return
        self._finish(id(param))
        pending = None
        if torch._C._current_graph_task_id() >= 0:
            pending = start_grad_reduce(
                param.grad, op=dist.ReduceOp.SUM, divisor=self.divisor, group=self.group, fp32=self.fp32
            )
        if pending is None:
            reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=self.divisor, group=self.group, fp32=self.fp32)
            return
        self.pending[id(param)] = pending
        if not self._finish_queued:
            self._finish_queued = True
            torch.autograd.Variable._execution_engine.queue_callback(self.finish_all)

    def before_accumulate(self, param: torch.Tensor) -> Callable[[torch.Tensor], None]:
        key = id(param)

        def hook(_grad: torch.Tensor) -> None:
            self._finish(key)

        return hook

    def finish_all(self) -> None:
        self._finish_queued = False
        for key in list(self.pending):
            self._finish(key)

    def _finish(self, key: int) -> None:
        pending = self.pending.pop(key, None)
        if pending is not None:
            finish_grad_reduce(pending)


def build_dp_average_grad_hook(ep_config: EPConfig) -> _DeferredDPAverage:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``. Call it as the post-accumulate hook; register its ``before_accumulate``
    as each param's grad hook too (:class:`_DeferredDPAverage`)."""
    return _DeferredDPAverage(ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce)


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _grad_sync_hooks: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0
        dp_hook = build_dp_average_grad_hook(self.ep_config)
        before_accumulate = getattr(dp_hook, "before_accumulate", None)
        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        for param in trainable:
            if before_accumulate is not None:
                self._grad_sync_hooks.append(param.register_hook(before_accumulate(param)))
            self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(dp_hook))
        return len(trainable)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()
