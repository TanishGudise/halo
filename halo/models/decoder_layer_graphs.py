"""CUDA graphs over whole decoder layers on small one-GPU batches (``HALO_LAYER_GRAPHS``, on by default) for the dense
families in :data:`GRAPHED_LAYERS`: each layer captured once per input geometry with
``torch.cuda.make_graphed_callables`` after a few eager calls, then replayed forward and backward, bit for bit the
eager call. Why, and when a call stays eager: agent-docs/optimization/layer-graphs.md."""

from __future__ import annotations

import contextlib
import contextvars
import gc
import logging
import types
import warnings
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast

from halo.env import env_flag
from halo.kernels.fused_residual_rms_norm import (
    extract_rms_norm_params,
    fused_residual_rms_norm,
    fused_residual_rms_norm_enabled,
)
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

LAYER_GRAPHS_ENV = "HALO_LAYER_GRAPHS"
UNIFIED_DECODER_GRAPH_ENV = "HALO_UNIFIED_DECODER_GRAPH"
# model_type -> the decoder layer classes captured whole. Each takes ``(hidden_states, **kwargs)`` and returns a tensor.
GRAPHED_LAYERS: dict[str, tuple[str, ...]] = {"qwen3": ("Qwen3DecoderLayer",)}
# model_type -> the inner decoder backbone class whose layers + final norm can capture in one unified graph.
UNIFIED_BACKBONES: dict[str, str] = {"qwen3": "Qwen3Model"}
# Tokens per call above which a step is no longer launch-bound enough to repay a graph's memory.
MAX_TOKENS = 4096
# Multi-row packed batches on >= 120 GiB GPUs (H200/B200/B300) fit 36 layers in one shared pool up to 8,192 tokens.
HIGH_VRAM_MAX_TOKENS = 8192
HIGH_VRAM_BYTES = 120 * 2**30
# Eager calls of one geometry before it is captured: kernels compile and autotune there, so the graph holds the
# kernels and configs eager runs.
WARMUP_CALLS = 2
# make_graphed_callables' own warm-up passes, run on a side stream right before capture.
CAPTURE_WARMUP_ITERS = 2
# Geometries a layer may see before it runs eager for good: each captured one holds its own memory, and a geometry
# that changes every call (a scalar argument counting something) would warm up forever without capturing.
MAX_GEOMETRIES = 8
# Unified decoder graphs share one memory pool and one shared dW buffer across all buckets (~0 GiB per extra bucket).
UNIFIED_MAX_GEOMETRIES = 24
_STATE_ATTR = "_halo_layer_graphs"
_UNIFIED_ATTR = "_halo_unified_decoder_graph"
_SCALARS = (bool, int, float, str, type(None))
# Keyword arguments a replay would ignore: a cache the layer writes, or a request to build one.
_CACHE_KWARGS = ("cache", "past_key_values", "past_key_value")
# torch's warning that a gradient accumulated onto a stream outside the capture: a graph from an earlier step is alive.
_STALE_NODE = "AccumulateGrad node's stream"
_logged: set[str] = set()
# Inside graph_scope(): the call a scoped layer may capture and replay.
_IN_SCOPE: contextvars.ContextVar[bool] = contextvars.ContextVar("halo_layer_graph_scope", default=False)
# Off inside capture_without_collecting(), whose caller collected once before its captures.
_COLLECTS: contextvars.ContextVar[bool] = contextvars.ContextVar("halo_layer_graph_collects", default=True)
# Active weight-id -> shared dW buffer map while capturing/running graphed decoder modules.
_ACTIVE_SHARED_DW: contextvars.ContextVar[dict[int, torch.Tensor] | None] = contextvars.ContextVar(
    "halo_graph_shared_dw", default=None
)
_SHARED_DW_WRAPPED = "_halo_shared_dw_linear"


class _GraphOutLinear(torch.autograd.Function):
    """``F.linear`` whose backward writes ``dW`` into a pre-allocated buffer shared across captured buckets.

    ``make_graphed_callables`` pins every parameter's gradient tensor in ``static_grad_inputs`` per captured bucket.
    Writing ``dW`` into one shared buffer via ``torch.mm(..., out=shared_dw)`` removes ``(num_buckets - 1) * dW``
    VRAM across buckets at 0 ms extra compute/copy cost while keeping exact ``aten::mm`` backward math.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        shared_dw: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.shared_dw = shared_dw
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        x_2d = x.reshape(-1, x.shape[-1])
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
        grad_x = None
        if ctx.needs_input_grad[0]:
            w = weight if weight.dtype == dy_2d.dtype else weight.to(dy_2d.dtype)
            grad_x = torch.mm(dy_2d, w).view_as(x)
        grad_w = None
        if ctx.needs_input_grad[1]:
            dw = ctx.shared_dw
            dy_w = dy_2d if dy_2d.dtype == dw.dtype else dy_2d.to(dw.dtype)
            x_w = x_2d if x_2d.dtype == dw.dtype else x_2d.to(dw.dtype)
            torch.mm(dy_w.t(), x_w, out=dw)
            grad_w = dw
        grad_b = None
        if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
            grad_b = dy_2d.sum(dim=0)
            if grad_b.dtype != ctx.bias_dtype:
                grad_b = grad_b.to(ctx.bias_dtype)
        return grad_x, grad_w, grad_b, None


def _shared_dw_linear_forward(self: nn.Linear, input: torch.Tensor) -> torch.Tensor:
    shared = _ACTIVE_SHARED_DW.get()
    if shared is not None:
        dw = shared.get(id(self.weight))
        if dw is not None:
            return _GraphOutLinear.apply(input, self.weight, self.bias, dw)
    return F.linear(input, self.weight, self.bias)


def _init_shared_dw(
    modules: Sequence[nn.Module],
) -> tuple[dict[int, torch.Tensor], tuple[tuple[nn.Parameter, torch.Tensor], ...]]:
    """Wrap plain hook-free ``nn.Linear`` submodules and allocate one shared ``dW`` buffer per trainable weight."""
    shared: dict[int, torch.Tensor] = {}
    pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
    for root in modules:
        for module in root.modules():
            if type(module) is nn.Linear and not _has_hooks(module) and module.weight.requires_grad:
                w = module.weight
                wid = id(w)
                if wid in shared:
                    continue
                if _SHARED_DW_WRAPPED not in module.__dict__:
                    object.__setattr__(module, _SHARED_DW_WRAPPED, True)
                    module.forward = types.MethodType(_shared_dw_linear_forward, module)
                dw = torch.empty_like(w)
                shared[wid] = dw
                pairs.append((w, dw))
    return shared, tuple(pairs)


def _detach_aliased_grads(pairs: tuple[tuple[nn.Parameter, torch.Tensor], ...]) -> None:
    """Clone ``p.grad`` if a prior graphed backward left it aliasing our shared ``dW`` buffer (``grad_accum > 1``).

    Zero-cost when ``p.grad`` is ``None`` (the standard ``grad_accum == 1`` case after ``zero_grad(set_to_none=True)``).
    """
    for param, dw in pairs:
        grad = param.grad
        if grad is not None and grad.data_ptr() == dw.data_ptr():
            param.grad = grad.clone()


def layer_graphs_enabled() -> bool:
    return env_flag(LAYER_GRAPHS_ENV, True)


def unified_decoder_graph_enabled() -> bool:
    return layer_graphs_enabled() and env_flag(UNIFIED_DECODER_GRAPH_ENV, True)


def _max_unified_tokens(device: torch.device) -> int:
    if (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(device).total_memory >= HIGH_VRAM_BYTES
    ):
        return HIGH_VRAM_MAX_TOKENS
    return MAX_TOKENS


def _log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(message)


class _LayerGraphs:
    """One decoder layer's captured graphs, keyed by input geometry."""

    def __init__(self, layer: nn.Module) -> None:
        self.calls: dict[tuple, int] = {}
        self.graphed: dict[tuple, tuple[Callable, tuple]] = {}
        self.refused: str | None = None
        # Why the last call ran eager, when it was the call's own reason (a cache, the token cap) and not a standing one.
        self.last_refusal: str | None = None
        # Read once: modules and dropout are fixed at load; hooks are re-read every call.
        self.inner = tuple(module for name, module in layer.named_modules() if name)
        self.dropout = _dropout(layer)
        # A scoped layer captures and replays only inside graph_scope() (scope_layer_graphs), all its geometries in
        # one memory pool, made at its first capture, sharing one dW buffer per linear weight across buckets.
        self.scoped = False
        self.pool = None
        self.shared_dw: dict[int, torch.Tensor] | None = None
        self.shared_dw_pairs: tuple[tuple[nn.Parameter, torch.Tensor], ...] = ()


def _dropout(layer: nn.Module) -> str | None:
    for name, module in layer.named_modules():
        if isinstance(module, nn.Dropout) and module.p > 0:
            return f"dropout at {name}"
        if float(getattr(module, "attention_dropout", 0.0) or 0.0) > 0:
            return f"attention dropout at {name or 'the layer'}"
    return None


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


def install_layer_graphs(model: nn.Module, model_config) -> int:
    """Bind the graphed forward on every decoder layer of ``model`` whose family :data:`GRAPHED_LAYERS` lists; returns
    how many. The binding is an instance attribute over the class's forward, which every eager call still runs."""
    names = GRAPHED_LAYERS.get(getattr(model_config, "model_type", None))
    if not names or not layer_graphs_enabled():
        return 0
    bound = 0
    for module in model.modules():
        if type(module).__name__ in names and _STATE_ATTR not in module.__dict__:
            object.__setattr__(module, _STATE_ATTR, _LayerGraphs(module))
            module.forward = types.MethodType(graphed_layer_forward, module)
            bound += 1
    return bound


def _flatten(kwargs: dict) -> tuple[tuple, list[torch.Tensor]] | None:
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


def _unflatten(spec: tuple, tensors: Sequence[torch.Tensor]) -> dict:
    kwargs, it = {}, iter(tensors)
    for name, kind, value in spec:
        if kind == "tensor":
            kwargs[name] = next(it)
        elif kind == "tensors":
            kwargs[name] = tuple(next(it) for _ in range(value))
        else:
            kwargs[name] = value
    return kwargs


def _cuda_training_call(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    return hidden_states.is_cuda and layer.training and torch.is_grad_enabled()


def _one_process(layer: nn.Module) -> bool:
    """FSDP2 re-gathers a wrapped layer's parameters between its forward and its backward, at other addresses; an
    ``FSDPModule`` is told by its ``unshard``/``reshard`` pair, as this layer imports nothing distributed."""
    if callable(getattr(layer, "unshard", None)) and callable(getattr(layer, "reshard", None)):
        return False
    return get_global_world_size() == 1


def call_refusal(layer: nn.Module, hidden_states, args: tuple, kwargs: dict) -> str | None:
    """Why this call of ``layer`` must run eager, else ``None``. Hooks on the layer itself run around the graph and do
    not count; a hook on a module inside it would be skipped by a replay."""
    if not layer_graphs_enabled():
        return "disabled"
    if not isinstance(hidden_states, torch.Tensor) or args:
        return "positional arguments"
    if not _cuda_training_call(layer, hidden_states):
        return "not a CUDA training call"
    if hidden_states.shape[:-1].numel() > MAX_TOKENS:
        return f"more than {MAX_TOKENS} tokens"
    if not _one_process(layer):
        return "more than one process"
    if torch.compiler.is_compiling():
        return "torch.compile tracing"
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return "already capturing"
    if getattr(layer, "gradient_checkpointing", False):
        return "gradient checkpointing"
    if any(kwargs.get(name) is not None for name in _CACHE_KWARGS) or kwargs.get("use_cache"):
        return "a cache"
    state = layer.__dict__[_STATE_ATTR]
    if state.scoped and not _IN_SCOPE.get():
        return "outside its graph scope"
    if state.dropout is not None:
        return state.dropout
    if _global_hooks():
        return "a global module hook"
    if any(_has_hooks(module) for module in state.inner):
        return "a hook inside the layer"
    return None


class _Layer(nn.Module):
    """The layer's eager forward over flat tensors, as the module ``make_graphed_callables`` takes: its parameters are
    the layer's, held without registering the layer as a child (the model owns it), and it carries no hooks."""

    def __init__(self, layer: nn.Module, spec: tuple, shared_dw: dict[int, torch.Tensor] | None = None):
        super().__init__()
        object.__setattr__(self, "_layer", layer)
        object.__setattr__(self, "_spec", spec)
        object.__setattr__(self, "_shared_dw", shared_dw)

    def parameters(self, recurse: bool = True):
        return self._layer.parameters()

    def buffers(self, recurse: bool = True):
        return iter(())

    def forward(self, hidden_states: torch.Tensor, *tensors: torch.Tensor):
        if self._shared_dw is None:
            return type(self._layer).forward(self._layer, hidden_states, **_unflatten(self._spec, tensors))
        token = _ACTIVE_SHARED_DW.set(self._shared_dw)
        try:
            return type(self._layer).forward(self._layer, hidden_states, **_unflatten(self._spec, tensors))
        finally:
            _ACTIVE_SHARED_DW.reset(token)


def _key(spec: tuple, tensors: Sequence[torch.Tensor]) -> tuple:
    autocast = torch.is_autocast_enabled("cuda")
    return (
        spec,
        autocast and torch.get_autocast_dtype("cuda"),
        tuple((tuple(t.shape), t.stride(), t.dtype, t.device, t.requires_grad) for t in tensors),
    )


def _identity(layer: nn.Module) -> tuple:
    return tuple((id(p), p.data_ptr()) for p in layer.parameters())


def _sample(t: torch.Tensor) -> torch.Tensor:
    return t.detach().clone().requires_grad_(t.requires_grad)


def _autocast_cache_off():
    """make_graphed_callables refuses autocast's weight-cast cache. Without it each cast reruns, to the same bits."""
    if not (torch.is_autocast_enabled("cuda") and torch.is_autocast_cache_enabled()):
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.get_autocast_dtype("cuda"), cache_enabled=False)


def graphed_layer_forward(self: nn.Module, hidden_states, *args, **kwargs):
    """The decoder layer's forward, replayed from a graph once this layer has run this geometry ``WARMUP_CALLS`` times
    eagerly and :func:`call_refusal` finds nothing. Bit for bit the eager call."""
    eager = type(self).forward
    state = self.__dict__[_STATE_ATTR]
    if state.refused is not None:
        return eager(self, hidden_states, *args, **kwargs)
    reason = call_refusal(self, hidden_states, args, kwargs)
    flat = None if reason is not None else _flatten(kwargs)
    if flat is None:
        reason = reason or f"keyword arguments a graph cannot take ({sorted(kwargs)})"
        state.last_refusal = reason
        # Once per reason, so a run whose layers never capture says why.
        _log_once(f"refusal:{reason}", f"Layer graphs: {type(self).__name__} runs eager for {reason}")
        return eager(self, hidden_states, *args, **kwargs)
    state.last_refusal = None
    spec, tensors = flat
    inputs = (hidden_states, *tensors)
    key = _key(spec, inputs)
    entry = state.graphed.get(key)
    if entry is not None:
        graphed, identity = entry
        if identity != _identity(self):
            # A parameter moved: the graph would read memory the layer no longer owns.
            state.refused = "parameters moved between steps"
            state.graphed.clear()
            state.shared_dw = None
            state.shared_dw_pairs = ()
            _log_once(f"moved:{type(self).__name__}", f"Layer graphs: {state.refused}; layers run eager")
            return eager(self, hidden_states, **kwargs)
        if state.shared_dw_pairs:
            _detach_aliased_grads(state.shared_dw_pairs)
        return graphed(*inputs)
    if key not in state.calls and len(state.calls) >= MAX_GEOMETRIES:
        state.refused = f"more than {MAX_GEOMETRIES} input geometries"
        state.graphed.clear()
        state.shared_dw = None
        state.shared_dw_pairs = ()
        _log_once(f"geometries:{type(self).__name__}", f"Layer graphs: {state.refused}; layers run eager")
        return eager(self, hidden_states, **kwargs)
    calls = state.calls.get(key, 0) + 1
    state.calls[key] = calls
    if calls <= WARMUP_CALLS:
        out = eager(self, hidden_states, **kwargs)
        if not isinstance(out, torch.Tensor):
            state.refused = f"the layer returns {type(out).__name__}, not a tensor"
            _log_once(f"output:{type(self).__name__}", f"Layer graphs: {state.refused}; layers run eager")
        return out
    # A graph a reference cycle holds (an autograd Function keeping a tensor on its ctx) would keep its parameters'
    # AccumulateGrad nodes alive into the capture; a loss the caller keeps does too, and only the caller can drop it.
    if _COLLECTS.get():
        gc.collect()
    if state.scoped:
        if state.pool is None:
            state.pool = torch.cuda.graph_pool_handle()
        if state.shared_dw is None:
            state.shared_dw, state.shared_dw_pairs = _init_shared_dw((self,))
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _autocast_cache_off():
                graphed = torch.cuda.make_graphed_callables(
                    _Layer(self, spec, shared_dw=state.shared_dw),
                    tuple(_sample(t) for t in inputs),
                    num_warmup_iters=CAPTURE_WARMUP_ITERS,
                    allow_unused_input=True,
                    pool=state.pool,
                )
    except Exception as error:  # noqa: BLE001 - any capture failure keeps the layer eager
        state.refused = f"capture failed: {type(error).__name__}: {error}"
        state.shared_dw = None
        state.shared_dw_pairs = ()
        if any(_STALE_NODE in str(w.message) for w in caught):
            state.refused += (
                "; an AccumulateGrad node made before the capture was alive (a loss or autograd graph kept from an "
                "earlier step): drop it before the next forward"
            )
        _log_once(f"capture:{type(self).__name__}", f"Layer graphs: {state.refused}; layers run eager")
        return eager(self, hidden_states, **kwargs)
    for warning in caught:
        warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    state.graphed[key] = (graphed, _identity(self))
    _log_once(f"captured:{key}", f"Layer graphs: capturing each {type(self).__name__} at {tuple(hidden_states.shape)}")
    if state.shared_dw_pairs:
        _detach_aliased_grads(state.shared_dw_pairs)
    return graphed(*inputs)


def scope_layer_graphs(model: nn.Module) -> int:
    """Hold every bound layer of ``model`` to :func:`graph_scope`: outside it the layer runs eager and counts no
    geometry. A layer's geometries then share one memory pool, so the caller finishes each scoped forward's backward
    before the next scoped forward, as one training row a step does. Returns how many layers are bound."""
    states = [module.__dict__[_STATE_ATTR] for module in model.modules() if _STATE_ATTR in module.__dict__]
    for state in states:
        state.scoped = True
    return len(states)


@contextlib.contextmanager
def graph_scope():
    """The calls a scoped layer may capture and replay."""
    token = _IN_SCOPE.set(True)
    try:
        yield
    finally:
        _IN_SCOPE.reset(token)


@contextlib.contextmanager
def capture_without_collecting():
    """Captures with no ``gc.collect()`` before each: the caller collected once, with no autograd graph of its own
    alive, before capturing every layer at one geometry."""
    token = _COLLECTS.set(False)
    try:
        yield
    finally:
        _COLLECTS.reset(token)


def bound_layers(model: nn.Module) -> int:
    return sum(_STATE_ATTR in module.__dict__ for module in model.modules())


def captured_layers(model: nn.Module) -> int:
    """How many layer graphs the model holds (counting unified whole-decoder captures × layer count)."""
    per_layer = sum(
        len(module.__dict__[_STATE_ATTR].graphed) for module in model.modules() if _STATE_ATTR in module.__dict__
    )
    unified = sum(
        len(module.__dict__[_UNIFIED_ATTR].graphed) * len(module.__dict__[_UNIFIED_ATTR].layers)
        for module in model.modules()
        if _UNIFIED_ATTR in module.__dict__
    )
    return per_layer + unified


def call_refusals(model: nn.Module) -> list[str]:
    """Why each bound layer's last call ran eager, where that call had its own reason."""
    out = [
        module.__dict__[_STATE_ATTR].last_refusal
        for module in model.modules()
        if _STATE_ATTR in module.__dict__ and module.__dict__[_STATE_ATTR].last_refusal is not None
    ]
    out.extend(
        module.__dict__[_UNIFIED_ATTR].last_refusal
        for module in model.modules()
        if _UNIFIED_ATTR in module.__dict__ and module.__dict__[_UNIFIED_ATTR].last_refusal is not None
    )
    return out


def refusals(model: nn.Module) -> list[str]:
    """Each bound layer's standing refusal, for a test or a log."""
    out = [
        module.__dict__[_STATE_ATTR].refused
        for module in model.modules()
        if _STATE_ATTR in module.__dict__ and module.__dict__[_STATE_ATTR].refused is not None
    ]
    out.extend(
        module.__dict__[_UNIFIED_ATTR].refused
        for module in model.modules()
        if _UNIFIED_ATTR in module.__dict__ and module.__dict__[_UNIFIED_ATTR].refused is not None
    )
    return out


class _UnifiedDecoderState:
    """Whole-decoder-stack CUDA graph state shared across all layers + final norm of one backbone."""

    def __init__(self, backbone: nn.Module) -> None:
        self.layers = tuple(backbone.layers)
        self.norm = backbone.norm
        rotary = getattr(backbone, "rotary_emb", None)
        self.in_graph_rotary = rotary is not None and not any(True for _ in rotary.parameters())
        self.calls: dict[tuple, int] = {}
        self.graphed: dict[tuple, tuple[Callable, tuple]] = {}
        self.refused: str | None = None
        self.last_refusal: str | None = None
        inner = [m for layer in self.layers for name, m in layer.named_modules() if name]
        inner.append(self.norm)
        if self.in_graph_rotary and rotary is not None:
            inner.append(rotary)
        self.inner = tuple(inner)
        self.dropout = next((d for layer in self.layers if (d := _dropout(layer)) is not None), None)
        self.params = tuple(p for layer in self.layers for p in layer.parameters()) + tuple(self.norm.parameters())
        self.flash_no_mask = getattr(getattr(backbone, "config", None), "_attn_implementation", None) in (
            "flash_attention_2",
            "flash_attention_3",
            "flash_attention_4",
        )
        self.pool = None
        self.shared_dw: dict[int, torch.Tensor] | None = None
        self.shared_dw_pairs: tuple[tuple[nn.Parameter, torch.Tensor], ...] = ()


def _can_fuse_stack_residuals(layers: tuple[nn.Module, ...], norm: nn.Module) -> bool:
    if not layers or not fused_residual_rms_norm_enabled():
        return False
    if extract_rms_norm_params(norm) is None:
        return False
    for layer in layers:
        if type(layer).__name__ != "Qwen3DecoderLayer":
            return False
        if not (
            hasattr(layer, "input_layernorm")
            and hasattr(layer, "self_attn")
            and hasattr(layer, "post_attention_layernorm")
            and hasattr(layer, "mlp")
        ):
            return False
        if extract_rms_norm_params(layer.input_layernorm) is None:
            return False
        if extract_rms_norm_params(layer.post_attention_layernorm) is None:
            return False
    return True


def _use_fused_stack_residuals(hidden_states: torch.Tensor) -> bool:
    return hidden_states.is_cuda


class _UnifiedDecoderStack(nn.Module):
    """All decoder layers (invoking each layer class's eager forward directly) plus final norm over flat tensors."""

    def __init__(self, backbone: nn.Module, spec: tuple, shared_dw: dict[int, torch.Tensor] | None = None):
        super().__init__()
        object.__setattr__(self, "_backbone", backbone)
        object.__setattr__(self, "_layers", tuple(backbone.layers))
        object.__setattr__(self, "_norm", backbone.norm)
        object.__setattr__(self, "_rotary_emb", getattr(backbone, "rotary_emb", None))
        object.__setattr__(self, "_spec", spec)
        object.__setattr__(self, "_fuse_residuals", _can_fuse_stack_residuals(self._layers, self._norm))
        object.__setattr__(self, "_shared_dw", shared_dw)

    def parameters(self, recurse: bool = True):
        for layer in self._layers:
            yield from layer.parameters()
        yield from self._norm.parameters()

    def buffers(self, recurse: bool = True):
        return iter(())

    def _run_stack(self, hidden_states: torch.Tensor, kw: dict) -> torch.Tensor:
        if "position_embeddings" not in kw and self._rotary_emb is not None:
            kw = {**kw, "position_embeddings": self._rotary_emb(hidden_states, kw["position_ids"])}
        if self._fuse_residuals and _use_fused_stack_residuals(hidden_states):
            residual = hidden_states
            normed = self._layers[0].input_layernorm(hidden_states)
            for idx, layer in enumerate(self._layers):
                attn_out, _ = layer.self_attn(hidden_states=normed, **kw)
                w_post, eps_post, off_post = extract_rms_norm_params(layer.post_attention_layernorm)
                mlp_in, residual = fused_residual_rms_norm(residual, attn_out, w_post, eps_post, off_post)
                mlp_out = layer.mlp(mlp_in)
                if idx + 1 < len(self._layers):
                    w_in, eps_in, off_in = extract_rms_norm_params(self._layers[idx + 1].input_layernorm)
                    normed, residual = fused_residual_rms_norm(residual, mlp_out, w_in, eps_in, off_in)
                else:
                    w_fin, eps_fin, off_fin = extract_rms_norm_params(self._norm)
                    hidden_states, _ = fused_residual_rms_norm(residual, mlp_out, w_fin, eps_fin, off_fin)
            return hidden_states
        for layer in self._layers:
            hidden_states = type(layer).forward(layer, hidden_states, **kw)
        return self._norm(hidden_states)

    def forward(self, hidden_states: torch.Tensor, *tensors: torch.Tensor) -> torch.Tensor:
        kw = _unflatten(self._spec, tensors)
        if self._shared_dw is None:
            return self._run_stack(hidden_states, kw)
        token = _ACTIVE_SHARED_DW.set(self._shared_dw)
        try:
            return self._run_stack(hidden_states, kw)
        finally:
            _ACTIVE_SHARED_DW.reset(token)


def _unified_identity(state: _UnifiedDecoderState) -> tuple:
    return tuple(p.data_ptr() for p in state.params)


def _unified_refusal(backbone: nn.Module, hidden_states: torch.Tensor, attention_mask, cache, use_cache) -> str | None:
    if not unified_decoder_graph_enabled():
        return "disabled"
    if not _IN_SCOPE.get():
        return "outside its graph scope"
    if not _cuda_training_call(backbone, hidden_states):
        return "not a CUDA training call"
    max_toks = _max_unified_tokens(hidden_states.device)
    if hidden_states.shape[:-1].numel() > max_toks:
        return f"more than {max_toks} tokens"
    if not _one_process(backbone):
        return "more than one process"
    if torch.compiler.is_compiling():
        return "torch.compile tracing"
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return "already capturing"
    if attention_mask is not None or cache is not None or use_cache:
        return "mask or cache"
    if getattr(backbone, "has_sliding_layers", False):
        return "sliding attention layers"
    state = backbone.__dict__[_UNIFIED_ATTR]
    if any(getattr(layer, "gradient_checkpointing", False) for layer in state.layers):
        return "gradient checkpointing"
    if state.dropout is not None:
        return state.dropout
    if _global_hooks() or any(_has_hooks(m) for m in state.inner) or any(_has_hooks(layer) for layer in state.layers):
        return "a module hook inside the decoder stack"
    return None


def _unified_backbone_forward(
    self: nn.Module,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    use_cache=None,
    **kwargs,
):
    """Run ``embed_tokens`` eagerly, then replay ``rotary_emb`` + all decoder layers + ``norm`` in ONE graph."""
    eager = type(self).forward
    state: _UnifiedDecoderState = self.__dict__[_UNIFIED_ATTR]
    if (
        state.refused is not None
        or not _IN_SCOPE.get()
        or attention_mask is not None
        or cache is not None
        or use_cache
    ):
        return eager(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
    if (input_ids is None) ^ (inputs_embeds is not None):
        return eager(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
    hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    if position_ids is None:
        position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
    reason = _unified_refusal(self, hidden_states, attention_mask, cache, use_cache)
    causal_mask = (
        None
        if (state.flash_no_mask and attention_mask is None and cache is None)
        else create_causal_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        )
    )
    layer_kwargs = {
        "attention_mask": causal_mask,
        "position_ids": position_ids,
        "cache": None,
        "use_cache": False,
        **kwargs,
    }
    if not state.in_graph_rotary and "position_embeddings" not in layer_kwargs:
        layer_kwargs["position_embeddings"] = self.rotary_emb(hidden_states, position_ids)
    flat = None if reason is not None else _flatten(layer_kwargs)
    if flat is None:
        reason = reason or f"keyword arguments a graph cannot take ({sorted(layer_kwargs)})"
        state.last_refusal = reason
        _log_once(f"unified_refusal:{reason}", f"Unified decoder graph: runs eager for {reason}")
        return eager(
            self,
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=hidden_states,
            use_cache=use_cache,
            **kwargs,
        )
    state.last_refusal = None
    spec, kw_tensors = flat
    inputs = (hidden_states, *kw_tensors)
    key = _key(spec, inputs)

    if key in state.graphed:
        graphed, captured_id = state.graphed[key]
        if _unified_identity(state) != captured_id:
            state.refused = "parameters moved since capture"
            state.graphed.clear()
            state.shared_dw = None
            state.shared_dw_pairs = ()
            _log_once("unified_moved", f"Unified decoder graph: {state.refused}; running eager")
            return eager(
                self,
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=hidden_states,
                use_cache=use_cache,
                **kwargs,
            )
        if state.shared_dw_pairs:
            _detach_aliased_grads(state.shared_dw_pairs)
        return BaseModelOutputWithPast(last_hidden_state=graphed(*inputs), cache=None)

    if key not in state.calls and len(state.calls) >= UNIFIED_MAX_GEOMETRIES:
        state.refused = f"more than {UNIFIED_MAX_GEOMETRIES} input geometries"
        state.graphed.clear()
        state.shared_dw = None
        state.shared_dw_pairs = ()
        _log_once("unified_geom", f"Unified decoder graph: {state.refused}; running eager")
        return eager(
            self,
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=hidden_states,
            use_cache=use_cache,
            **kwargs,
        )

    calls = state.calls.get(key, 0) + 1
    state.calls[key] = calls
    if calls <= WARMUP_CALLS:
        warmup_stack = _UnifiedDecoderStack(self, spec)
        return BaseModelOutputWithPast(last_hidden_state=warmup_stack(*inputs), cache=None)

    if _COLLECTS.get():
        gc.collect()
    if state.pool is None:
        state.pool = torch.cuda.graph_pool_handle()
    if state.shared_dw is None:
        state.shared_dw, state.shared_dw_pairs = _init_shared_dw(state.layers)
    stack = _UnifiedDecoderStack(self, spec, shared_dw=state.shared_dw)
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _autocast_cache_off():
                graphed = torch.cuda.make_graphed_callables(
                    stack,
                    tuple(_sample(t) for t in inputs),
                    num_warmup_iters=CAPTURE_WARMUP_ITERS,
                    allow_unused_input=True,
                    pool=state.pool,
                )
    except Exception as error:  # noqa: BLE001 - any capture failure falls back cleanly
        state.refused = f"capture failed: {type(error).__name__}: {error}"
        state.shared_dw = None
        state.shared_dw_pairs = ()
        _log_once("unified_capture_err", f"Unified decoder graph: {state.refused}; falling back to per-layer/eager")
        return eager(
            self,
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=hidden_states,
            use_cache=use_cache,
            **kwargs,
        )
    for warning in caught:
        warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    state.graphed[key] = (graphed, _unified_identity(state))
    _log_once(
        f"unified_captured:{key}",
        f"Unified decoder graph: captured {len(state.layers)} layers + norm in 1 graph at {tuple(hidden_states.shape)}",
    )
    if state.shared_dw_pairs:
        _detach_aliased_grads(state.shared_dw_pairs)
    return BaseModelOutputWithPast(last_hidden_state=graphed(*inputs), cache=None)


def install_unified_decoder_graph(model: nn.Module, model_config) -> bool:
    """Bind whole-decoder-stack CUDA graph capture on ``model.model`` for supported dense families; returns True if bound."""
    backbone_name = UNIFIED_BACKBONES.get(getattr(model_config, "model_type", None))
    if not backbone_name or not unified_decoder_graph_enabled():
        return False
    for module in model.modules():
        if (
            type(module).__name__ == backbone_name
            and hasattr(module, "layers")
            and hasattr(module, "norm")
            and _UNIFIED_ATTR not in module.__dict__
        ):
            object.__setattr__(module, _UNIFIED_ATTR, _UnifiedDecoderState(module))
            module.forward = types.MethodType(_unified_backbone_forward, module)
            return True
    return False
