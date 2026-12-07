"""CUDA graphs over Gemma 4's dense decoder segments, or whole layers over the sync-free EP2 exchange, on small
static batches (``HALO_GEMMA4_DENSE_GRAPHS``, off by default): each segment captured once per layer and geometry with
``torch.cuda.make_graphed_callables`` after a few eager calls and replayed, bit for bit the eager call; tensor keyword
arguments are graph inputs, scalar ones key the graph, and every reason a call runs eager is logged once. Why, and
when a layer stays eager: agent-docs/models/gemma4.md#dense-graphs."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn

from halo.env import env_flag

logger = logging.getLogger(__name__)

DENSE_GRAPHS_ENV = "HALO_GEMMA4_DENSE_GRAPHS"
# Tokens per rank above which a step is no longer launch-bound enough to repay a graph's memory.
MAX_TOKENS = 4096
# Eager calls of one geometry before it is captured: kernels compile and autotune there, so the graph holds the
# kernels and configs eager runs.
WARMUP_CALLS = 2
# make_graphed_callables' own warm-up passes, run on a side stream right before capture.
CAPTURE_WARMUP_ITERS = 2
# Parameters outside both segments: the experts' banks, which the eager MoE reads and steps.
_EXPERT_PREFIX = "experts."
# Tensor attributes a dispatch inside a segment reads (Gemma 4's pure-causal sliding-mask tag).
_TAG_PREFIX = "_halo"
_STATE_ATTR = "_halo_dense_graphs"
_SCALARS = (bool, int, float, str, type(None))
_logged: set[str] = set()


def dense_graphs_enabled() -> bool:
    return env_flag(DENSE_GRAPHS_ENV, False)


def _log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(message)


def log_eager(reason: str) -> None:
    """Say once why Gemma 4's layers run eager, so a run whose dense graphs capture nothing says why."""
    _log_once(f"eager:{reason}", f"Gemma 4 dense graphs: a layer runs eager for {reason}")


def flatten_kwargs(kwargs: dict) -> tuple[tuple, list[torch.Tensor]] | None:
    """``(spec, tensors)``: each keyword argument in name order as a scalar, a tensor or a tuple of tensors; ``None``
    for any other value, which a graph cannot take."""
    spec, tensors = [], []
    for name in sorted(kwargs):
        value = kwargs[name]
        if isinstance(value, torch.Tensor):
            spec.append((name, "tensor", None))
            tensors.append(value)
        elif isinstance(value, (tuple, list)) and value and all(isinstance(v, torch.Tensor) for v in value):
            spec.append((name, "tensors", len(value)))
            tensors.extend(value)
        elif isinstance(value, _SCALARS):
            spec.append((name, "scalar", value))
        else:
            return None
    return tuple(spec), tensors


def unflatten_kwargs(spec: tuple, tensors) -> dict:
    kwargs, it = {}, iter(tensors)
    for name, kind, value in spec:
        if kind == "tensor":
            kwargs[name] = next(it)
        elif kind == "tensors":
            kwargs[name] = tuple(next(it) for _ in range(value))
        else:
            kwargs[name] = value
    return kwargs


class _LayerGraphs:
    """One decoder layer's captured segments, keyed by segment and input geometry."""

    def __init__(self) -> None:
        self.calls: dict[tuple, int] = {}
        self.graphed: dict[tuple, tuple[nn.Module, tuple]] = {}
        self.refused: str | None = None


def _state(layer: nn.Module) -> _LayerGraphs:
    state = layer.__dict__.get(_STATE_ATTR)
    if state is None:
        state = _LayerGraphs()
        object.__setattr__(layer, _STATE_ATTR, state)
    return state


def segment_parameters(layer: nn.Module, *, with_experts: bool = False) -> tuple[nn.Parameter, ...]:
    """The layer's parameters a segment may read, as the layer holds them now (FSDP2's unsharded parameters inside a
    forward): every one outside the experts, or every one for the whole-layer segment."""
    return tuple(
        param for name, param in layer.named_parameters() if with_experts or not name.startswith(_EXPERT_PREFIX)
    )


def whole_layer_graphable(layer: nn.Module) -> bool:
    """Whether the layer's MoE can sit inside its graph: its experts exchange tokens with no host decision
    (``takes_sync_free_exchange``, ``HALO_EP2_SYNC_FREE``), carry no hook, and time their spans with the host-only
    ``record_function``."""
    experts = getattr(layer, "experts", None)
    takes = getattr(experts, "takes_sync_free_exchange", None)
    if takes is None or not takes():
        return False
    if getattr(experts, "_perf", torch.profiler.record_function) is not torch.profiler.record_function:
        return False
    return not any(_has_hooks(module) for module in experts.modules())


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _global_hooks() -> bool:
    hooks = torch.nn.modules.module
    return bool(
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


def _static_refusal(layer: nn.Module) -> str | None:
    """What about ``layer`` itself keeps it eager. Read once per layer: hooks and KV sharing are set up at load."""
    if getattr(layer, "gradient_checkpointing", False):
        return "gradient checkpointing"
    attn = getattr(layer, "self_attn", None)
    if attn is None or getattr(attn, "is_kv_shared_layer", False):
        return "KV sharing"
    # A layer storing its keys and values for later ones (26B-A4B's last two) writes a dict entry no layer reads when
    # none reuses them; a replay skips that write, which only a reusing layer would notice.
    if getattr(attn, "store_full_length_kv", False) and getattr(
        getattr(layer, "config", None), "num_kv_shared_layers", 1
    ):
        return "KV sharing"
    for name, module in layer.named_modules():
        if name and not name.startswith(_EXPERT_PREFIX.rstrip(".")) and _has_hooks(module):
            return f"a hook on {name}"
    return None


def layer_refusal(layer: nn.Module, hidden_states: torch.Tensor, cache, kwargs: dict) -> str | None:
    """Why this call of ``layer`` must run eager, else ``None``, logged once per reason. The layer's own hooks (FSDP2's,
    the unit hooks) run around the segments and do not count; a hook on a module inside them would be skipped by a
    replay."""
    if not dense_graphs_enabled():
        return "disabled"
    reason = _refusal(layer, hidden_states, cache, kwargs)
    if reason is not None:
        log_eager(reason)
    return reason


def _refusal(layer: nn.Module, hidden_states: torch.Tensor, cache, kwargs: dict) -> str | None:
    if not (hidden_states.is_cuda and layer.training and torch.is_grad_enabled()):
        return "not a CUDA training call"
    if hidden_states.shape[:-1].numel() > MAX_TOKENS:
        return f"more than {MAX_TOKENS} tokens"
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return "already capturing"
    if cache is not None:
        return "a cache"
    if flatten_kwargs(kwargs) is None:
        return f"keyword arguments a graph cannot take ({sorted(kwargs)})"
    if _global_hooks():
        return "a global module hook"
    state = _state(layer)
    if not hasattr(state, "static_refusal"):
        state.static_refusal = _static_refusal(layer)
    return state.static_refusal


class _Segment(nn.Module):
    """``fn(layer, *inputs)`` as the module ``make_graphed_callables`` takes: its parameters are the layer's segment
    parameters, held without registering the layer's modules as children (FSDP2 owns them)."""

    def __init__(self, fn: Callable, layer: nn.Module, params: tuple[nn.Parameter, ...], present: tuple[bool, ...]):
        super().__init__()
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_layer", layer)
        object.__setattr__(self, "_params", params)
        object.__setattr__(self, "_present", present)

    def parameters(self, recurse: bool = True):
        return iter(self._params)

    def buffers(self, recurse: bool = True):
        return iter(())

    def forward(self, *inputs: torch.Tensor):
        it = iter(inputs)
        return self._fn(self._layer, *(next(it) if present else None for present in self._present))


def _key(name: str, inputs: Sequence[torch.Tensor | None], extra: tuple = ()) -> tuple:
    return (name, extra) + tuple(
        None
        if t is None
        else (
            tuple(t.shape),
            t.dtype,
            t.requires_grad,
            tuple(sorted(k for k in t.__dict__ if k.startswith(_TAG_PREFIX))),
        )
        for t in inputs
    )


def _sample(t: torch.Tensor) -> torch.Tensor:
    sample = t.detach().clone().requires_grad_(t.requires_grad)
    for name, value in t.__dict__.items():
        if name.startswith(_TAG_PREFIX):
            setattr(sample, name, value)
    return sample


def _identity(params: tuple[nn.Parameter, ...]) -> tuple:
    return tuple((id(p), p.data_ptr()) for p in params)


def run_segment(
    layer: nn.Module,
    name: str,
    fn: Callable,
    inputs: Sequence[torch.Tensor | None],
    *,
    graphable: bool,
    with_experts: bool = False,
    key_extra: tuple = (),
):
    """``fn(layer, *inputs)``, replayed from a graph once this layer has run this segment and geometry
    ``WARMUP_CALLS`` times eagerly and ``graphable`` (``layer_refusal`` found nothing). Bit for bit the eager call.
    ``key_extra`` holds what else ``fn`` bakes in (the scalar keyword arguments), so another value captures anew."""
    if not graphable:
        return fn(layer, *inputs)
    if any(t is not None and not isinstance(t, torch.Tensor) for t in inputs):
        log_eager(f"a non-tensor input to segment {name}")
        return fn(layer, *inputs)
    state = _state(layer)
    if state.refused is not None:
        return fn(layer, *inputs)
    key = _key(name, inputs, key_extra)
    params = segment_parameters(layer, with_experts=with_experts)
    entry = state.graphed.get(key)
    if entry is not None:
        graphed, identity = entry
        if identity != _identity(params):
            # A parameter moved (no persistent storage under this wrap): the graph would read freed memory.
            state.refused = "parameters moved between steps"
            state.graphed.clear()
            _log_once(f"moved:{type(layer).__name__}", f"Gemma 4 dense graphs: {state.refused}; layers run eager")
            return fn(layer, *inputs)
        return graphed(*(t for t in inputs if t is not None))
    calls = state.calls.get(key, 0) + 1
    state.calls[key] = calls
    if calls <= WARMUP_CALLS:
        return fn(layer, *inputs)
    present = tuple(t is not None for t in inputs)
    segment = _Segment(fn, layer, params, present)
    samples = tuple(_sample(t) for t in inputs if t is not None)
    try:
        graphed = torch.cuda.make_graphed_callables(
            segment, samples, num_warmup_iters=CAPTURE_WARMUP_ITERS, allow_unused_input=True
        )
    except Exception as error:  # noqa: BLE001 - any capture failure keeps the layer eager
        state.refused = f"capture failed: {type(error).__name__}: {error}"
        _log_once(f"capture:{name}", f"Gemma 4 dense graphs: segment {name} {state.refused}; layers run eager")
        return fn(layer, *inputs)
    state.graphed[key] = (graphed, _identity(params))
    _log_once("captured", f"Gemma 4 dense graphs: capturing segments a and b per layer at {tuple(inputs[0].shape)}")
    return graphed(*(t for t in inputs if t is not None))


def captured_segments(model: nn.Module) -> int:
    """How many segment graphs the model's layers hold."""
    return sum(
        len(module.__dict__[_STATE_ATTR].graphed) for module in model.modules() if _STATE_ATTR in module.__dict__
    )
