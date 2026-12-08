"""Full-step static CUDA graph capture for small/medium-batch Gemma 4 training (``HALO_GEMMA4_FULL_STEP_GRAPH``, off
by default): captures FSDP2 all-gathers, all 30 layers (with sync-free EP2), chunked capture-safe LM-head CE,
backward, FSDP2 reduce-scatters, coalesced grad-norm, and GPU-step ``AdamWBF16`` into one graph at <=4096 tok/rank."""

from __future__ import annotations

import contextlib
import gc
import logging
import threading
import warnings
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag, env_positive_int
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

FULL_STEP_GRAPH_ENV = "HALO_GEMMA4_FULL_STEP_GRAPH"
FULL_STEP_GRAPH_MAX_TOKENS_ENV = "HALO_GEMMA4_FULL_STEP_GRAPH_MAX_TOKENS"
DEFAULT_FULL_STEP_GRAPH_MAX_TOKENS = 4096
# Eager warmup steps before capturing the whole training step so Triton/FA/NCCL/optimizer states stabilize.
FULL_STEP_WARMUP_STEPS = 2

_STATE_ATTR = "_halo_full_step_graph"
_ORIG_ZERO_GRAD_ATTR = "_halo_orig_zero_grad"
_logged_reasons: set[str] = set()
# True while a trainer has armed full-step capture for the active batch geometry; suppresses redundant per-layer
# dense-graph capture without affecting standalone dense-graph unit tests.
_full_step_graph_armed: bool = False


def full_step_graph_enabled() -> bool:
    """Whether ``HALO_GEMMA4_FULL_STEP_GRAPH`` enables full-step static CUDA graph capture on small batches."""
    return env_flag(FULL_STEP_GRAPH_ENV, False)


def full_step_graph_max_tokens() -> int:
    """Maximum per-rank token count eligible for full-step CUDA graph capture (default 4096)."""
    return env_positive_int(FULL_STEP_GRAPH_MAX_TOKENS_ENV, DEFAULT_FULL_STEP_GRAPH_MAX_TOKENS)


def set_full_step_graph_armed(armed: bool) -> None:
    """Mark whether a live trainer is warming up or replaying a full-step CUDA graph."""
    global _full_step_graph_armed
    _full_step_graph_armed = armed


def full_step_graph_active_for_tokens(num_tokens: int) -> bool:
    """True when an active trainer run owns ``num_tokens`` via full-step graph capture (so per-layer graphs yield)."""
    return _full_step_graph_armed and full_step_graph_enabled() and 0 < num_tokens <= full_step_graph_max_tokens()


def _log_once(key: str, msg: str) -> None:
    if key not in _logged_reasons:
        _logged_reasons.add(key)
        if is_global_main_process():
            logger.info(msg)


def log_full_step_graph_declined(reason: str) -> None:
    """Log once on rank 0 whenever opt-in ``HALO_GEMMA4_FULL_STEP_GRAPH=1`` declines a batch geometry."""
    _log_once(f"declined:{reason}", f"Gemma 4 full-step graph: declined ({reason}); running standard path")


def _is_tensor_dict_static_compatible(inputs: dict[str, Any]) -> bool:
    """True when ``inputs`` holds only tensors (and optional bool/int scalars) with a fixed token count <= cap."""
    input_ids = inputs.get("input_ids")
    labels = inputs.get("labels")
    if not (isinstance(input_ids, torch.Tensor) and isinstance(labels, torch.Tensor)):
        return False
    if not (input_ids.is_cuda and labels.is_cuda):
        return False
    if input_ids.numel() == 0 or input_ids.numel() > full_step_graph_max_tokens():
        return False
    for v in inputs.values():
        if v is not None and not isinstance(v, (torch.Tensor, int, float, bool, str)):
            return False
    return True


def _geometry_key(inputs: dict[str, Any], num_items_in_batch: Any = None) -> tuple:
    """Geometry key for static capture: ``num_items_in_batch`` keys only on presence (its value varies per batch)."""
    items: list[tuple] = []
    for k in sorted(inputs):
        v = inputs[k]
        if isinstance(v, torch.Tensor):
            items.append((k, "tensor", tuple(v.shape), v.dtype))
        else:
            items.append((k, "scalar", v))
    items.append(("__num_items__", "present" if num_items_in_batch is not None else "none"))
    return tuple(items)


class Gemma4FullStepGraph:
    """Manages one captured full-step CUDA graph (forward + backward + clip + AdamWBF16) for a static geometry."""

    def __init__(self) -> None:
        self.warmup_seen: dict[tuple, int] = {}
        self.key: tuple | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.stream: torch.cuda.Stream | None = None
        self.static_inputs: dict[str, Any] = {}
        self.static_num_items: torch.Tensor | None = None
        self._pinned_num_items: torch.Tensor | None = None
        self.static_loss: torch.Tensor | None = None
        self.static_grad_norm: torch.Tensor | None = None
        self.static_step: torch.Tensor | None = None
        self.static_lrs: list[torch.Tensor] = []
        self.param_ptrs: tuple[tuple[int, int], ...] = ()
        self.refused: str | None = None
        self.skip_next_zero_grad: bool = False
        self._wrapped_model: nn.Module | None = None

    @property
    def is_captured(self) -> bool:
        return self.graph is not None

    def _snapshot_param_ptrs(self, model: nn.Module) -> tuple[tuple[int, int], ...]:
        return tuple((id(p), p.data_ptr()) for p in model.parameters() if p.requires_grad)

    def _install_zero_grad_guard(self, model: nn.Module) -> None:
        """Keep persistent zeroed ``.grad`` buffers intact when Trainer calls ``model.zero_grad()`` post-replay."""
        if _ORIG_ZERO_GRAD_ATTR in model.__dict__:
            return
        orig_zero_grad = model.zero_grad
        state = self

        def guarded_zero_grad(set_to_none: bool = True) -> None:
            if state.skip_next_zero_grad:
                state.skip_next_zero_grad = False
                return
            orig_zero_grad(set_to_none=set_to_none)

        object.__setattr__(model, _ORIG_ZERO_GRAD_ATTR, orig_zero_grad)
        object.__setattr__(model, "zero_grad", guarded_zero_grad)
        self._wrapped_model = model

    def _restore_zero_grad(self) -> None:
        model = self._wrapped_model
        self._wrapped_model = None
        self.skip_next_zero_grad = False
        if model is not None and _ORIG_ZERO_GRAD_ATTR in model.__dict__:
            orig = model.__dict__.pop(_ORIG_ZERO_GRAD_ATTR)
            object.__setattr__(model, "zero_grad", orig)

    def can_use(self, inputs: dict[str, Any], *, gradient_accumulation_steps: int, is_training: bool) -> bool:
        if self.refused is not None or not full_step_graph_enabled():
            return False
        if not is_training or gradient_accumulation_steps != 1:
            return False
        return _is_tensor_dict_static_compatible(inputs)

    def try_step(
        self,
        *,
        model: nn.Module,
        inputs: dict[str, Any],
        optimizer: Any,
        forward_backward_fn: Callable[[dict[str, Any], Any], torch.Tensor],
        clip_fn: Callable[[], torch.Tensor],
        lr_values: list[float],
        current_step: int,
        num_items_in_batch: Any = None,
        agree_fn: Callable[[bool], bool] | None = None,
        prepare_fn: Callable[[], None] | None = None,
        active_grad_param_ids: frozenset[int] | None = None,
        divided_params: Iterable[torch.Tensor] = (),
        on_capture_failed: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Execute one full training step (forward + backward + clip + AdamWBF16) from a single CUDA graph.

        Returns ``(loss, grad_norm)`` when handled by the captured graph, or ``None`` during warmup / refusal so
        the caller runs the standard eager/per-layer path.
        """
        if self.refused is not None:
            set_full_step_graph_armed(False)
            return None

        key = _geometry_key(inputs, num_items_in_batch)
        if self.graph is not None:
            if key != self.key:
                _log_once(
                    f"shape_change:{key}",
                    "Gemma 4 full-step graph: batch geometry changed; running standard step for this batch",
                )
                return None
            if self._snapshot_param_ptrs(model) != self.param_ptrs:
                self.refused = "parameter addresses moved between steps"
                self.release()
                _log_once("moved", f"Gemma 4 full-step graph: {self.refused}; falling back to eager")
                return None
            self._copy_inputs(inputs, lr_values, num_items_in_batch)
            self.graph.replay()
            self.skip_next_zero_grad = True
            assert self.static_loss is not None and self.static_grad_norm is not None
            return self.static_loss.detach(), self.static_grad_norm.detach()

        seen = self.warmup_seen.get(key, 0) + 1
        self.warmup_seen[key] = seen
        if seen <= FULL_STEP_WARMUP_STEPS:
            set_full_step_graph_armed(True)
            return None

        if agree_fn is not None and not agree_fn(True):
            set_full_step_graph_armed(False)
            return None

        return self._capture_and_replay(
            model=model,
            inputs=inputs,
            key=key,
            optimizer=optimizer,
            forward_backward_fn=forward_backward_fn,
            clip_fn=clip_fn,
            lr_values=lr_values,
            current_step=current_step,
            num_items_in_batch=num_items_in_batch,
            prepare_fn=prepare_fn,
            active_grad_param_ids=active_grad_param_ids,
            divided_params=divided_params,
            on_capture_failed=on_capture_failed,
        )

    def _copy_inputs(self, inputs: dict[str, Any], lr_values: list[float], num_items_in_batch: Any) -> None:
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                self.static_inputs[k].copy_(v, non_blocking=True)
        if num_items_in_batch is not None and self.static_num_items is not None:
            if isinstance(num_items_in_batch, torch.Tensor) and num_items_in_batch.is_cuda:
                self.static_num_items.copy_(num_items_in_batch.to(dtype=torch.float32), non_blocking=True)
            elif self._pinned_num_items is not None:
                self._pinned_num_items.fill_(float(num_items_in_batch))
                self.static_num_items.copy_(self._pinned_num_items, non_blocking=True)
            else:
                self.static_num_items.fill_(float(num_items_in_batch))
        for buf, val in zip(self.static_lrs, lr_values, strict=True):
            buf.fill_(val)

    @staticmethod
    def _preallocate_active_grads(
        model: nn.Module, active_grad_param_ids: frozenset[int] | None
    ) -> list[nn.Parameter]:
        """Allocate persistent zero ``.grad`` buffers only on parameters that actually received grads during warmup.

        Leaves unused multimodal parameters (e.g., vision tower on text-only SFT) with ``grad=None`` so ``AdamWBF16``
        never applies spurious weight decay to untouched weights.
        """
        allocated: list[nn.Parameter] = []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            if active_grad_param_ids is not None and id(p) not in active_grad_param_ids:
                p.grad = None
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            else:
                p.grad.zero_()
            allocated.append(p)
        return allocated

    def _capture_and_replay(
        self,
        *,
        model: nn.Module,
        inputs: dict[str, Any],
        key: tuple,
        optimizer: Any,
        forward_backward_fn: Callable[[dict[str, Any], Any], torch.Tensor],
        clip_fn: Callable[[], torch.Tensor],
        lr_values: list[float],
        current_step: int,
        num_items_in_batch: Any,
        prepare_fn: Callable[[], None] | None,
        active_grad_param_ids: frozenset[int] | None,
        divided_params: Iterable[torch.Tensor],
        on_capture_failed: Callable[[], None] | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        device = next(v.device for v in inputs.values() if isinstance(v, torch.Tensor))
        static_inputs = {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        # Always host static_num_items on GPU (never an unpinned CPU tensor, which crashes CUDA stream capture).
        static_num_items: torch.Tensor | None = None
        pinned_num_items: torch.Tensor | None = None
        if num_items_in_batch is not None:
            static_num_items = torch.tensor(float(num_items_in_batch), dtype=torch.float32, device=device)
            if device.type == "cuda":
                pinned_num_items = torch.empty((), dtype=torch.float32, pin_memory=True)
        static_step = torch.tensor(current_step, dtype=torch.int64, device=device)
        static_lrs = [torch.tensor(lr, dtype=torch.float32, device=device) for lr in lr_values]

        # Preallocate persistent zero grads only on active parameters so AccumulateGrad writes to fixed addresses.
        trainable = self._preallocate_active_grads(model, active_grad_param_ids)

        # Pre-populate device index caches (grad_norm + AdamWBF16 for both undivided & divided expert sets) outside
        # stream capture so zero H2D copies happen inside torch.cuda.graph(...).
        if prepare_fn is not None:
            prepare_fn()
        optimizer.prepare_graph_step(divided_params=divided_params)

        # Drop any leftover autograd graph from warmup steps before capture (prevents AccumulateGrad stream mismatch).
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        capture_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        graph = torch.cuda.CUDAGraph() if device.type == "cuda" else None
        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                if device.type == "cuda":
                    assert capture_stream is not None and graph is not None
                    with torch.cuda.stream(capture_stream):
                        torch.cuda.synchronize(device)
                        with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
                            loss = forward_backward_fn(static_inputs, static_num_items)
                            grad_norm = clip_fn()
                            optimizer.graph_step(static_step, static_lrs, zero_grads=True)
                else:
                    raise RuntimeError("CUDA required for full-step graph capture")
        except Exception as exc:  # noqa: BLE001 - any capture error cleanly restores standard execution
            self.refused = f"capture failed: {type(exc).__name__}: {exc}"
            set_full_step_graph_armed(False)
            graph = None
            capture_stream = None
            static_inputs = {}
            static_num_items = None
            pinned_num_items = None
            static_step = None
            static_lrs = []
            for p in trainable:
                p.grad = None
            if on_capture_failed is not None:
                on_capture_failed()
            gc.collect()
            if device.type == "cuda":
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
            threads = sorted(t.name for t in threading.enumerate())
            logger.warning(
                "Gemma 4 full-step graph: %s; falling back to per-layer/eager execution (threads=%s)",
                self.refused,
                threads,
            )
            return None

        self.key = key
        self.graph = graph
        self.stream = capture_stream
        self.static_inputs = static_inputs
        self.static_num_items = static_num_items
        self._pinned_num_items = pinned_num_items
        self.static_loss = loss
        self.static_grad_norm = grad_norm
        self.static_step = static_step
        self.static_lrs = static_lrs
        self.param_ptrs = self._snapshot_param_ptrs(model)
        self._install_zero_grad_guard(model)
        set_full_step_graph_armed(True)
        _log_once(
            f"captured:{key}",
            f"Gemma 4 full-step graph: captured single whole-step CUDA graph at {tuple(inputs['input_ids'].shape)}",
        )
        # Replay executes the live step once on the current stream.
        graph.replay()
        self.skip_next_zero_grad = True
        return loss.detach(), grad_norm.detach()

    def release(self) -> int:
        had_graph = 1 if self.graph is not None else 0
        set_full_step_graph_armed(False)
        self._restore_zero_grad()
        self.graph = None
        self.stream = None
        self.static_inputs.clear()
        self.static_num_items = None
        self._pinned_num_items = None
        self.static_loss = None
        self.static_grad_norm = None
        self.static_step = None
        self.static_lrs.clear()
        if had_graph:
            self.refused = "released at end of training"
            gc.collect()
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
        return had_graph


def get_full_step_graph(model: nn.Module) -> Gemma4FullStepGraph:
    """Return or attach the :class:`Gemma4FullStepGraph` state on ``model``."""
    state = model.__dict__.get(_STATE_ATTR)
    if state is None:
        state = Gemma4FullStepGraph()
        object.__setattr__(model, _STATE_ATTR, state)
    return state


def release_full_step_graph(model: nn.Module) -> int:
    """Release any captured full-step CUDA graph on ``model`` before NCCL/DeepEP teardown."""
    state = model.__dict__.get(_STATE_ATTR)
    if state is None:
        return 0
    return state.release()
