"""CUDA graphs for Gemma 4's dense decoder segments on small static batches (``HALO_GEMMA4_DENSE_GRAPHS``, off by
default).

A host-bound small batch spends its step launching the dense half of every decoder layer: the attention block, the
post-attention norm chain, the dense MLP and the router (segment ``a``), and the post-FFN norm chain (segment
``b``). The MoE between them stays eager: DeepEP's dispatch reads per-expert counts on the host and sizes its buffers
from them. Each segment is captured once per layer and per input geometry with ``torch.cuda.make_graphed_callables``
after a few eager calls, then replayed forward and backward. A replay launches the kernels the eager call launched,
with the arguments it launched them with.

A graph bakes its tensors' addresses, so a layer's parameters must keep theirs: under FSDP2 the decoder groups keep
their unsharded storage across reshards (``keep_unsharded_storage``, ``halo/distributed/fsdp.py``). A call whose
parameters moved anyway drops its layer to eager for the rest of the run. A call that needs Python inside the
segment runs eager: a module hook, KV sharing, a cache, gradient checkpointing, the MLP-overlap streams, or extra
attention keyword arguments."""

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
_logged: set[str] = set()


def dense_graphs_enabled() -> bool:
    return env_flag(DENSE_GRAPHS_ENV, False)


def _log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(message)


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
    """Why this call of ``layer`` must run eager, else ``None``. The layer's own hooks (FSDP2's, the unit hooks)
    run around the segments and do not count; a hook on a module inside them would be skipped by a replay."""
    if not dense_graphs_enabled():
        return "disabled"
    if not (hidden_states.is_cuda and layer.training and torch.is_grad_enabled()):
        return "not a CUDA training call"
    if hidden_states.shape[:-1].numel() > MAX_TOKENS:
        return f"more than {MAX_TOKENS} tokens"
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return "already capturing"
    if cache is not None:
        return "a cache"
    if any(value is not None and value is not False for value in kwargs.values()):
        return f"attention keyword arguments {sorted(kwargs)}"
    if _global_hooks():
        return "a global module hook"
    state = _state(layer)
    if not hasattr(state, "static_refusal"):
        state.static_refusal = _static_refusal(layer)
        if state.static_refusal is not None:
            _log_once(f"static:{state.static_refusal}", f"Gemma 4 dense graphs: eager for {state.static_refusal}")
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


def _key(name: str, inputs: Sequence[torch.Tensor | None]) -> tuple:
    return (name,) + tuple(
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
):
    """``fn(layer, *inputs)``, replayed from a graph once this layer has run this segment and geometry
    ``WARMUP_CALLS`` times eagerly and ``graphable`` (``layer_refusal`` found nothing). Bit for bit the eager call."""
    if not graphable or any(t is not None and not isinstance(t, torch.Tensor) for t in inputs):
        return fn(layer, *inputs)
    state = _state(layer)
    if state.refused is not None:
        return fn(layer, *inputs)
    key = _key(name, inputs)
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
