"""CUDA graphs over Gemma 4's dense decoder segments, or whole layers over the sync-free EP2 exchange, on small
static batches (``HALO_GEMMA4_DENSE_GRAPHS``, on by default): each segment captured once per layer and geometry with
``torch.cuda.make_graphed_callables`` after a few eager calls and replayed, bit for bit the eager call; tensor keyword
arguments are graph inputs, scalar ones key the graph, and every reason a call runs eager is logged once. Why, and
when a layer stays eager: agent-docs/models/gemma4.md#dense-graphs."""

from __future__ import annotations

import contextlib
import gc
import logging
import threading
import warnings
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn

from halo.env import env_flag, env_positive_int, env_str
from halo.models.families.gemma4_full_step_graph import full_step_graph_active_for_tokens, release_full_step_graph
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

DENSE_GRAPHS_ENV = "HALO_GEMMA4_DENSE_GRAPHS"
MAX_TOKENS_ENV = "HALO_GEMMA4_DENSE_GRAPHS_MAX_TOKENS"
UNIT_GRAPHS_ENV = "HALO_GEMMA4_UNIT_GRAPHS"
UNIFIED_GRAPH_ENV = "HALO_GEMMA4_UNIFIED_GRAPH"
UNIFIED_GRAPH_CHUNKS_ENV = "HALO_GEMMA4_UNIFIED_GRAPH_CHUNKS"
# Tokens per rank above which per-layer dense graphs stay eager: 4,096 keeps 30 private graph pools cleanly under
# 185 GiB reserved even without expandable_segments (8,192 would reserve ~277 GiB > 268.6 GiB B300 HBM). Under
# Replicated Non-Expert DDP (M1), the unified shared-pool decoder graph (M2) replaces 30 private pools with 1 shared
# graph_pool_handle(), safely unlocking 8,192 tokens (~189-196 GiB rsvd = +72 GiB free on B300; 16,384 stays eager
# because uncompacted MoE activations inside CUDA graphs would add +56.8 GiB -> ~268+ GiB OOM).
MAX_TOKENS = env_positive_int(MAX_TOKENS_ENV, 4096)
HIGH_VRAM_MIN_BYTES = 200 * (1 << 30)
HIGH_VRAM_LPU10_MAX_TOKENS = 8192
HIGH_VRAM_UNIFIED_GRAPH_MAX_TOKENS = 8192
HIGH_VRAM_SYNC_FREE_MAX_TOKENS = 16384
DEFAULT_UNIFIED_GRAPH_CHUNKS = 3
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
_UNIT_STATE_ATTR = "_halo_unit_graphs"
_UNIFIED_STATE_ATTR = "_halo_unified_graphs"
_SCALARS = (bool, int, float, str, type(None))
_logged: set[str] = set()
# The first failed capture, after which no layer captures: a cause outside one layer (a thread, a kernel every layer
# runs) would fail every later capture too, and each failure leaves a pool's worth of memory to release.
_capture_failed: str | None = None
# Separate failure latch for unit-level graphs: a unit capture failure cleanly falls back to per-layer graphs.
_unit_capture_failed: str | None = None
# Separate failure latch for unified shared-pool decoder graphs under Replicated Non-Expert DDP.
_unified_capture_failed: str | None = None


def dense_graphs_enabled() -> bool:
    return env_flag(DENSE_GRAPHS_ENV, True)


def is_high_vram_device(device: torch.device | int | None = None) -> bool:
    """True when ``device`` (or current CUDA device) has >= 200 GiB HBM (e.g. Blackwell B300 288 GiB)."""
    if not torch.cuda.is_available():
        return False
    try:
        idx = (
            device.index
            if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None
            else (device if isinstance(device, int) else torch.cuda.current_device())
        )
        if isinstance(device, torch.device) and device.type != "cuda":
            return False
        return int(torch.cuda.get_device_properties(idx).total_memory) >= HIGH_VRAM_MIN_BYTES
    except Exception:  # noqa: BLE001
        return False


def dense_graphs_max_tokens(device: torch.device | int | None = None) -> int:
    """Per-rank token cap for whole-layer / segment-a dense graphs: explicit env override or ``MAX_TOKENS`` (4,096).

    Decoupled from high-VRAM ``sync_free_ep2`` (16,384) and ``LPU=10`` (8,192) because 30 private per-layer graph pools
    without ``expandable_segments`` already reserve 183.9 GiB at 4,096 tokens and would exceed 268.6 GiB B300 HBM at
    8,192 tokens."""
    del device
    if env_str(MAX_TOKENS_ENV, "") != "":
        return env_positive_int(MAX_TOKENS_ENV, MAX_TOKENS)
    return MAX_TOKENS


def unit_graphs_enabled() -> bool:
    """Fuse each multi-layer FSDP2 unit (e.g. 3 x 10 layers at LPU=10) into one forward + one backward CUDA graph
    when ``HALO_GEMMA4_DENSE_GRAPHS=1`` and sync-free EP2 is active (opt-in via ``1``; default off since per-layer
    graphs beat unit graphs on 2x B300 Gate A11 at ``1024x1``)."""
    return env_flag(UNIT_GRAPHS_ENV, False)


def unit_capture_failed() -> bool:
    return _unit_capture_failed is not None


def unified_graph_enabled() -> bool:
    """Capture all 30 Gemma 4 decoder layers + final norm inside a single shared-pool ``make_graphed_callables``
    tuple when Replicated Non-Expert DDP (M1) is active (default on; zero FSDP2 forward prefetch to serialize)."""
    return env_flag(UNIFIED_GRAPH_ENV, True)


def unified_graph_chunks() -> int:
    """How many contiguous decoder chunks share the single unified ``graph_pool_handle()`` (default 3 = 3 x 10
    layers so backward DDP ``all_reduce`` and streaming expert ``grad_norm`` overlap 67% with backward compute; set
    ``1`` for a single 1 x 30 graph)."""
    return env_positive_int(UNIFIED_GRAPH_CHUNKS_ENV, DEFAULT_UNIFIED_GRAPH_CHUNKS)


def unified_graph_max_tokens(device: torch.device | int | None = None) -> int:
    """Per-rank token cap for the unified shared-pool decoder graph: 8,192 on >=200 GiB GPUs (1 shared pool fits
    8192x1 at ~189-196 GiB rsvd with +72 GiB free, whereas 16,384 uncompacted MoE activations would add +56.8 GiB
    and OOM against 268.6 GiB B300 HBM), else 4,096; explicit ``HALO_GEMMA4_DENSE_GRAPHS_MAX_TOKENS`` overrides."""
    if env_str(MAX_TOKENS_ENV, "") != "":
        return env_positive_int(MAX_TOKENS_ENV, MAX_TOKENS)
    if is_high_vram_device(device):
        return max(MAX_TOKENS, HIGH_VRAM_UNIFIED_GRAPH_MAX_TOKENS)
    return MAX_TOKENS


def unified_capture_failed() -> bool:
    return _unified_capture_failed is not None


def log_unified_declined(reason: str) -> None:
    """Log once on rank 0 why the unified shared-pool decoder graph declined."""
    _log_once_rank0(f"unified_declined:{reason}", f"Gemma 4 unified graph: declined ({reason})")


def log_unified_active(chunk_sizes: Sequence[int], *, max_tokens: int, with_norm: bool) -> None:
    """Log once on rank 0 when the unified shared-pool decoder graph engages."""
    sizes = tuple(int(s) for s in chunk_sizes if s > 0)
    if not sizes:
        return
    if len(set(sizes)) == 1:
        summary = f"{len(sizes)} chunks x {sizes[0]} layers"
    else:
        summary = f"{len(sizes)} chunks ({', '.join(str(s) for s in sizes)} layers)"
    norm_str = " + final norm" if with_norm else ""
    _log_once_rank0(
        f"unified_active:{sizes}:{max_tokens}:{with_norm}",
        f"Gemma 4 unified graph: active ({summary}{norm_str}, 1 shared pool, max_tokens={max_tokens})",
    )


def _log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(message)


def _log_once_rank0(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        if is_global_main_process():
            logger.info(message)


def log_eager(reason: str) -> None:
    """Say once why Gemma 4's layers run eager, so a run whose dense graphs capture nothing says why."""
    _log_once(f"eager:{reason}", f"Gemma 4 dense graphs: a layer runs eager for {reason}")


def log_unit_declined(reason: str) -> None:
    """Log once on rank 0 why multi-layer FSDP2 unit graphs declined (never silently fall back)."""
    _log_once_rank0(f"unit_declined:{reason}", f"Gemma 4 unit graphs: declined ({reason})")


def log_unit_active(unit_sizes: Sequence[int], *, max_tokens: int = MAX_TOKENS) -> None:
    """Log once on rank 0 when multi-layer FSDP2 unit graphs engage."""
    sizes = tuple(int(s) for s in unit_sizes if s >= 2)
    if not sizes:
        return
    if len(set(sizes)) == 1:
        summary = f"{len(sizes)} units x {sizes[0]} layers"
    else:
        summary = f"{len(sizes)} units ({', '.join(str(s) for s in sizes)} layers)"
    _log_once_rank0(
        f"unit_active:{sizes}:{max_tokens}",
        f"Gemma 4 unit graphs: active ({summary}, max_tokens={max_tokens})",
    )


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


def whole_layer_graphable(layer: nn.Module, num_tokens: int | None = None) -> bool:
    """Whether the layer's MoE can sit inside its graph: its experts exchange tokens with no host decision
    (``takes_sync_free_exchange``, ``HALO_EP2_SYNC_FREE``), carry no hook, and time their spans with the host-only
    ``record_function``."""
    experts = getattr(layer, "experts", None)
    takes = getattr(experts, "takes_sync_free_exchange", None)
    if takes is None or not takes(num_tokens):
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
    if _capture_failed is not None:
        return "an earlier capture that failed"
    if not (hidden_states.is_cuda and layer.training and torch.is_grad_enabled()):
        return "not a CUDA training call"
    max_tok = dense_graphs_max_tokens(hidden_states.device)
    if hidden_states.shape[:-1].numel() > max_tok:
        return f"more than {max_tok} tokens"
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return "already capturing"
    if full_step_graph_active_for_tokens(hidden_states.shape[:-1].numel()):
        return "full-step graph active"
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


class _CapturePhases:
    """Which of make_graphed_callables' captures is underway (``forward`` then ``backward``), for the failure log."""

    def __init__(self) -> None:
        self.started: list[str] = []


@contextlib.contextmanager
def _thread_local_capture(phases: _CapturePhases):
    """``torch.cuda.make_graphed_callables`` with its captures in ``thread_local`` mode, as Megatron captures its
    layers. In the default ``global`` mode a potentially unsafe CUDA call on any thread invalidates the capture, and
    ``torch.cuda.graph`` empties the pinned-host cache as it starts one, so the DataLoader's pin-memory thread could
    allocate pinned memory (``cudaHostAlloc``) inside it. Only one capture runs at a time, so the swap is scoped to
    this call."""
    original = torch.cuda.graph

    class _ThreadLocalGraph(original):
        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode="thread_local"):
            phases.started.append("forward" if not phases.started else "backward")
            super().__init__(cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode)

    torch.cuda.graph = _ThreadLocalGraph
    try:
        yield
    finally:
        torch.cuda.graph = original


def _side_stream_warmup(segment: nn.Module, samples: tuple[torch.Tensor, ...]) -> None:
    """``make_graphed_callables``' warm-up, run here so its autograd graph dies before the capture. Torch's own ends
    with ``for v in [outputs, ...]: del v``, which deletes only the loop variable: the last warm-up's outputs keep their
    graph alive through both captures, and with it the AccumulateGrad node of every parameter and sample input, which
    took the warm-up stream when it was made (torch 2.11). The backward capture then accumulates each gradient onto
    that stream, an event wait on a stream outside the capture, which invalidates it (Gate A2's
    ``cudaErrorStreamCaptureInvalidated``, after the AccumulateGrad stream-mismatch warning)."""
    on_cuda = any(t.is_cuda for t in samples)
    if on_cuda:
        torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()) if on_cuda else contextlib.nullcontext():
        for _ in range(CAPTURE_WARMUP_ITERS):
            outputs = [o for o in torch.utils._pytree.tree_leaves(segment(*samples)) if isinstance(o, torch.Tensor)]
            needs_grad = [o for o in outputs if o.requires_grad]
            if needs_grad:
                surface = [t for t in (*samples, *segment.parameters()) if t.requires_grad]
                grads = torch.autograd.grad(
                    needs_grad, surface, [torch.empty_like(o) for o in needs_grad], allow_unused=True
                )
                del grads
            del outputs, needs_grad
    # A graph a reference cycle holds (an autograd Function keeping a tensor on its ctx) survives the dels above.
    gc.collect()
    if on_cuda:
        torch.cuda.synchronize()


def _release_failed_capture() -> None:
    """Return a failed capture's pool to the device at once: its static tensors die with the exception, and the
    caching allocator would otherwise keep the pool's segments reserved (Gate A2: 219.5 GiB at 4096x1)."""
    gc.collect()
    with contextlib.suppress(Exception):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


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
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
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
    phases = _CapturePhases()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _side_stream_warmup(segment, samples)
            with _thread_local_capture(phases):
                graphed = torch.cuda.make_graphed_callables(
                    segment, samples, num_warmup_iters=0, allow_unused_input=True
                )
        for warning in caught:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    except Exception as error:  # noqa: BLE001 - any capture failure keeps every layer eager
        global _capture_failed
        phase = phases.started[-1] if phases.started else "warm-up"
        _capture_failed = f"segment {name} {phase} capture failed: {type(error).__name__}: {error}"
        stale = [str(w.message) for w in caught if "AccumulateGrad node's stream" in str(w.message)]
        if stale:
            # torch saw a gradient accumulate onto a stream outside the capture: a graph from before it (a loss the
            # caller kept, a stashed node) is alive and holds a parameter's AccumulateGrad node.
            _capture_failed += (
                "; an AccumulateGrad node made before the capture was alive (a loss or autograd graph kept from an "
                "earlier step): drop it before the next forward"
            )
        state.refused = _capture_failed
        del segment, samples
        _release_failed_capture()
        threads = sorted(thread.name for thread in threading.enumerate())
        logger.warning(f"Gemma 4 dense graphs: {_capture_failed}; every layer runs eager (threads: {threads})")
        return fn(layer, *inputs)
    state.graphed[key] = (graphed, _identity(params))
    _log_once(
        f"captured:{name}", f"Gemma 4 dense graphs: capturing segment {name} per layer at {tuple(inputs[0].shape)}"
    )
    return graphed(*(t for t in inputs if t is not None))


def release_dense_graphs(model: nn.Module) -> int:
    """Drop every captured graph of ``model``'s layers, units and unified decoder and return their pools to the
    device; returns how many. Called before the process group and the EP dispatchers are torn down: whole-layer,
    unit and unified graphs capture the sync-free exchange's NCCL collectives, and Gate A3's launches hung while
    those graphs outlived the group."""
    released = release_full_step_graph(model)
    for module in model.modules():
        for attr in (_STATE_ATTR, _UNIT_STATE_ATTR, _UNIFIED_STATE_ATTR):
            state = module.__dict__.get(attr)
            if state is not None and state.graphed:
                released += len(state.graphed)
                state.graphed.clear()
                state.refused = "released at the end of training"
    if released:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return released


def captured_segments(model: nn.Module) -> int:
    """How many per-layer, unit and unified segment graphs the model holds."""
    total = 0
    for module in model.modules():
        for attr in (_STATE_ATTR, _UNIT_STATE_ATTR, _UNIFIED_STATE_ATTR):
            state = module.__dict__.get(attr)
            if state is not None:
                total += len(state.graphed)
    return total


def captured_unified_graphs(model: nn.Module) -> int:
    """How many unified shared-pool decoder graph entries the model holds."""
    return sum(
        len(module.__dict__[_UNIFIED_STATE_ATTR].graphed)
        for module in model.modules()
        if _UNIFIED_STATE_ATTR in module.__dict__
    )


def captured_unit_graphs(model: nn.Module) -> int:
    """How many multi-layer FSDP2 unit graphs the model holds."""
    return sum(
        len(module.__dict__[_UNIT_STATE_ATTR].graphed)
        for module in model.modules()
        if _UNIT_STATE_ATTR in module.__dict__
    )


def _unit_state(first_layer: nn.Module) -> _LayerGraphs:
    state = first_layer.__dict__.get(_UNIT_STATE_ATTR)
    if state is None:
        state = _LayerGraphs()
        object.__setattr__(first_layer, _UNIT_STATE_ATTR, state)
    return state


def unit_fsdp_groups(layers: Sequence[nn.Module]) -> list[tuple[int, int]]:
    """Contiguous ``(start, end)`` spans of decoder layers sharing one FSDP2 shard group (``FSDPState``). Layers
    outside FSDP2 each form a 1-layer span."""
    groups: list[tuple[int, int]] = []
    n = len(layers)
    i = 0
    while i < n:
        get_state = getattr(layers[i], "_get_fsdp_state", None)
        state = get_state() if callable(get_state) else None
        if state is not None:
            j = i + 1
            while j < n:
                next_get = getattr(layers[j], "_get_fsdp_state", None)
                if not callable(next_get) or next_get() is not state:
                    break
                j += 1
            groups.append((i, j))
            i = j
        else:
            groups.append((i, i + 1))
            i += 1
    return groups


def _non_fsdp_hook_detail(layer: nn.Module) -> str | None:
    """Describe any forward/backward hook on ``layer`` outside Halo's ``_install_unit_hooks`` FSDP2 hooks."""
    bad: list[str] = []
    if layer._backward_hooks:
        bad.append(f"backward={len(layer._backward_hooks)}")
    if layer._backward_pre_hooks:
        bad.append(f"backward_pre={len(layer._backward_pre_hooks)}")
    for kind, hooks in (("forward_pre", layer._forward_pre_hooks), ("forward", layer._forward_hooks)):
        for hook in hooks.values():
            if not getattr(hook, "_halo_fsdp_unit_hook", False):
                bad.append(f"{kind}:{getattr(hook, '__qualname__', type(hook).__name__)}")
    return ", ".join(bad) if bad else None


def has_only_fsdp_unit_hooks(layer: nn.Module) -> bool:
    """True when ``layer`` carries no forward/backward hooks other than Halo's ``_install_unit_hooks`` FSDP2 hooks."""
    return _non_fsdp_hook_detail(layer) is None


def unit_parameters(layers: Sequence[nn.Module]) -> tuple[nn.Parameter, ...]:
    """Every parameter across all layers of an FSDP2 unit (dense + experts), deduplicated in deterministic order."""
    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for layer in layers:
        for param in segment_parameters(layer, with_experts=True):
            pid = id(param)
            if pid not in seen:
                seen.add(pid)
                params.append(param)
    return tuple(params)


def unit_refusal(layers: Sequence[nn.Module], hidden_states: torch.Tensor, cache, kwargs: dict) -> str | None:
    """Why a multi-layer FSDP2 unit cannot run as one unit graph (falling back to per-layer graphs), else ``None``."""
    if not (dense_graphs_enabled() and unit_graphs_enabled()):
        return "disabled"
    if _unit_capture_failed is not None:
        return "an earlier unit capture that failed"
    if len(layers) < 2:
        return "single-layer unit"
    n_tokens = hidden_states.shape[:-1].numel()
    for idx, layer in enumerate(layers):
        reason = _refusal(layer, hidden_states, cache, kwargs)
        if reason is not None:
            return reason
        hook_detail = _non_fsdp_hook_detail(layer)
        if hook_detail is not None:
            return f"a non-FSDP hook on unit layer {idx} ({hook_detail})"
        if not whole_layer_graphable(layer, n_tokens):
            return f"unit layer {idx} without sync-free EP2"
    return None


class _UnitSegment(nn.Module):
    """Multi-layer callable for ``make_graphed_callables``, owning every parameter of its unit's layers without
    registering those layers as children (FSDP2 owns them)."""

    def __init__(
        self,
        fn: Callable,
        layers: tuple[nn.Module, ...],
        params: tuple[nn.Parameter, ...],
        present: tuple[bool, ...],
    ):
        super().__init__()
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_layers", layers)
        object.__setattr__(self, "_params", params)
        object.__setattr__(self, "_present", present)

    def parameters(self, recurse: bool = True):
        return iter(self._params)

    def buffers(self, recurse: bool = True):
        return iter(())

    def forward(self, *inputs: torch.Tensor):
        it = iter(inputs)
        return self._fn(self._layers, *(next(it) if present else None for present in self._present))


def run_unit_segment(
    layers: Sequence[nn.Module],
    fn: Callable,
    inputs: Sequence[torch.Tensor | None],
    *,
    key_extra: tuple = (),
) -> tuple[torch.Tensor | None, bool]:
    """Run ``fn(layers, *inputs)`` as one unit-level CUDA graph covering all layers of an FSDP2 shard unit.

    Returns ``(output, fell_back)``. When ``fell_back`` is True (capture failed or parameters moved), no output was
    produced and the caller should seamlessly run each layer in ``layers`` through the normal per-layer path."""
    global _unit_capture_failed
    layers_t = tuple(layers)
    first = layers_t[0]
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        log_unit_declined("already capturing on current CUDA stream")
        return None, True
    if any(t is not None and not isinstance(t, torch.Tensor) for t in inputs):
        log_unit_declined("non-tensor input to unit segment")
        return None, True
    state = _unit_state(first)
    if state.refused is not None or _unit_capture_failed is not None:
        log_unit_declined(state.refused or _unit_capture_failed or "unit capture refused")
        return None, True
    key = _key(f"unit_{len(layers_t)}", inputs, key_extra)
    params = unit_parameters(layers_t)
    entry = state.graphed.get(key)
    if entry is not None:
        graphed, identity = entry
        if identity != _identity(params):
            state.refused = "parameters moved between steps"
            state.graphed.clear()
            _log_once_rank0("unit:moved", f"Gemma 4 unit graphs: {state.refused}; falling back to per-layer graphs")
            return None, True
        return graphed(*(t for t in inputs if t is not None)), False
    calls = state.calls.get(key, 0) + 1
    state.calls[key] = calls
    if calls <= WARMUP_CALLS:
        return fn(layers_t, *inputs), False
    present = tuple(t is not None for t in inputs)
    segment = _UnitSegment(fn, layers_t, params, present)
    samples = tuple(_sample(t) for t in inputs if t is not None)
    phases = _CapturePhases()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _side_stream_warmup(segment, samples)
            with _thread_local_capture(phases):
                graphed = torch.cuda.make_graphed_callables(
                    segment, samples, num_warmup_iters=0, allow_unused_input=True
                )
        for warning in caught:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    except Exception as error:  # noqa: BLE001 - any unit capture failure falls back cleanly to per-layer graphs
        phase = phases.started[-1] if phases.started else "warm-up"
        _unit_capture_failed = f"unit ({len(layers_t)} layers) {phase} capture failed: {type(error).__name__}: {error}"
        stale = [str(w.message) for w in caught if "AccumulateGrad node's stream" in str(w.message)]
        if stale:
            _unit_capture_failed += (
                "; an AccumulateGrad node made before the capture was alive (a loss or autograd graph kept from an "
                "earlier step): drop it before the next forward"
            )
        state.refused = _unit_capture_failed
        del segment, samples
        _release_failed_capture()
        threads = sorted(thread.name for thread in threading.enumerate())
        logger.warning(
            f"Gemma 4 unit graphs: {_unit_capture_failed}; falling back to per-layer graphs (threads: {threads})"
        )
        return None, True
    state.graphed[key] = (graphed, _identity(params))
    _log_once_rank0(
        f"captured:unit_{len(layers_t)}",
        f"Gemma 4 unit graphs: capturing {len(layers_t)}-layer FSDP2 unit graph at {tuple(inputs[0].shape)}",
    )
    return graphed(*(t for t in inputs if t is not None)), False


def _unified_state(text_model: nn.Module) -> _LayerGraphs:
    state = text_model.__dict__.get(_UNIFIED_STATE_ATTR)
    if state is None:
        state = _LayerGraphs()
        object.__setattr__(text_model, _UNIFIED_STATE_ATTR, state)
    return state


def unified_chunk_spans(num_layers: int, num_chunks: int | None = None) -> list[tuple[int, int]]:
    """Split ``num_layers`` into ``num_chunks`` balanced contiguous ``(start, end)`` spans (e.g. ``30`` layers with
    ``3`` chunks -> ``[(0, 10), (10, 20), (20, 30)]``)."""
    if num_layers <= 0:
        return []
    k = max(1, min(num_layers, unified_graph_chunks() if num_chunks is None else int(num_chunks)))
    base, rem = divmod(num_layers, k)
    spans: list[tuple[int, int]] = []
    start = 0
    for idx in range(k):
        size = base + (1 if idx < rem else 0)
        spans.append((start, start + size))
        start += size
    return spans


def unified_decoder_refusal(
    layers: Sequence[nn.Module],
    hidden_states: torch.Tensor,
    cache,
    kwargs: dict,
    *,
    final_norm: nn.Module | None = None,
) -> str | None:
    """Why the entire decoder stack cannot run as one shared-pool unified CUDA graph under Replicated Non-Expert
    DDP, else ``None``."""
    if not (dense_graphs_enabled() and unified_graph_enabled()):
        return "disabled"
    if _unified_capture_failed is not None:
        return "an earlier unified capture that failed"
    if not layers:
        return "no decoder layers"
    if not (hidden_states.is_cuda and layers[0].training and torch.is_grad_enabled()):
        return "not a CUDA training call"
    n_tokens = hidden_states.shape[:-1].numel()
    max_tok = unified_graph_max_tokens(hidden_states.device)
    if n_tokens <= 0 or n_tokens > max_tok:
        return f"tokens={n_tokens} > max_tokens={max_tok}"
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return "already capturing"
    if full_step_graph_active_for_tokens(n_tokens):
        return "full-step graph active"
    if cache is not None:
        return "a cache"
    if flatten_kwargs(kwargs) is None:
        return f"keyword arguments a graph cannot take ({sorted(kwargs)})"
    if _global_hooks():
        return "a global module hook"
    if final_norm is not None and _has_hooks(final_norm):
        return "hooks on final norm"
    for idx, layer in enumerate(layers):
        if _has_hooks(layer):
            return f"hooks on decoder layer {idx}"
        state = _state(layer)
        if not hasattr(state, "static_refusal"):
            state.static_refusal = _static_refusal(layer)
        if state.static_refusal is not None:
            return f"layer {idx}: {state.static_refusal}"
        if not whole_layer_graphable(layer, n_tokens):
            return f"layer {idx} without sync-free EP2"
    return None


def _side_stream_warmup_many(segments: Sequence[nn.Module], samples_tuple: Sequence[tuple[torch.Tensor, ...]]) -> None:
    """Run ``CAPTURE_WARMUP_ITERS`` side-stream fwd+bwd warmups across every chunk callable and drop all autograd
    graphs before ``make_graphed_callables`` capture starts (zero stale ``AccumulateGrad`` stream-mismatch)."""
    on_cuda = any(t.is_cuda for samples in samples_tuple for t in samples)
    if on_cuda:
        torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()) if on_cuda else contextlib.nullcontext():
        for _ in range(CAPTURE_WARMUP_ITERS):
            for segment, samples in zip(segments, samples_tuple, strict=True):
                outputs = [
                    o for o in torch.utils._pytree.tree_leaves(segment(*samples)) if isinstance(o, torch.Tensor)
                ]
                needs_grad = [o for o in outputs if o.requires_grad]
                if needs_grad:
                    surface = [t for t in (*samples, *segment.parameters()) if t.requires_grad]
                    grads = torch.autograd.grad(
                        needs_grad, surface, [torch.empty_like(o) for o in needs_grad], allow_unused=True
                    )
                    del grads
                del outputs, needs_grad
    gc.collect()
    if on_cuda:
        torch.cuda.synchronize()


def _chunk_parameters(layers: Sequence[nn.Module], final_norm: nn.Module | None) -> tuple[nn.Parameter, ...]:
    params: list[nn.Parameter] = list(unit_parameters(layers))
    if final_norm is not None:
        seen = {id(p) for p in params}
        for p in final_norm.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return tuple(params)


def run_unified_decoder_graph(
    text_model: nn.Module,
    layers: Sequence[nn.Module],
    chunk_fns: Sequence[Callable],
    chunk_spans: Sequence[tuple[int, int]],
    hidden_states: torch.Tensor,
    aux_inputs: Sequence[torch.Tensor | None],
    *,
    final_norm: nn.Module | None = None,
    key_extra: tuple = (),
) -> tuple[torch.Tensor | None, bool]:
    """Run all ``layers`` (+ optional ``final_norm``) through a single shared-pool ``make_graphed_callables``
    tuple under Replicated Non-Expert DDP.

    Capturing all chunks in one ``make_graphed_callables((c0, c1, ...), (s0, s1, ...))`` call shares a single
    ``graph_pool_handle()`` (saving ~25-50 GiB of reserved HBM vs 30 private pools and safely unlocking ``8192x1``)
    while keeping zero activation aliasing across chunks and allowing backward DDP ``all_reduce`` + streaming
    expert ``grad_norm`` to overlap between chunks. Returns ``(output, fell_back)``.
    """
    global _unified_capture_failed
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        log_unified_declined("already capturing on current CUDA stream")
        return None, True
    all_inputs = (hidden_states, *aux_inputs)
    if any(t is not None and not isinstance(t, torch.Tensor) for t in all_inputs):
        log_unified_declined("non-tensor input to unified decoder graph")
        return None, True
    state = _unified_state(text_model)
    if state.refused is not None or _unified_capture_failed is not None:
        log_unified_declined(state.refused or _unified_capture_failed or "unified capture refused")
        return None, True

    spans_t = tuple(chunk_spans)
    chunk_layers = tuple(tuple(layers[s:e]) for s, e in spans_t)
    last_idx = len(chunk_layers) - 1
    chunk_params = tuple(
        _chunk_parameters(cl, final_norm if idx == last_idx else None) for idx, cl in enumerate(chunk_layers)
    )
    flat_params = tuple(p for cp in chunk_params for p in cp)
    present = tuple(t is not None for t in all_inputs)
    aux_tensors = tuple(t for t in aux_inputs if t is not None)
    key = _key(f"unified_{len(spans_t)}x{len(layers)}", all_inputs, (spans_t, final_norm is not None, key_extra))

    entry = state.graphed.get(key)
    if entry is not None:
        graphed_chunks, identity = entry
        if identity != _identity(flat_params):
            state.refused = "parameters moved between steps"
            state.graphed.clear()
            _log_once_rank0(
                "unified:moved", f"Gemma 4 unified graph: {state.refused}; falling back to eager/per-layer"
            )
            return None, True
        h = hidden_states
        for graphed_chunk in graphed_chunks:
            h = graphed_chunk(h, *aux_tensors)
        return h, False

    calls = state.calls.get(key, 0) + 1
    state.calls[key] = calls
    if calls <= WARMUP_CALLS:
        h = hidden_states
        for fn, cl in zip(chunk_fns, chunk_layers, strict=True):
            h = fn(cl, h, *aux_inputs)
        return h, False

    segments = tuple(
        _UnitSegment(fn, cl, cp, present) for fn, cl, cp in zip(chunk_fns, chunk_layers, chunk_params, strict=True)
    )
    samples_list: list[tuple[torch.Tensor, ...]] = []
    for idx in range(len(segments)):
        h_sample = _sample(hidden_states)
        if idx > 0 and not h_sample.requires_grad and any(p.requires_grad for p in flat_params):
            h_sample.requires_grad_(True)
        aux_samples = tuple(_sample(t) for t in aux_tensors)
        samples_list.append((h_sample, *aux_samples))
    samples_tuple = tuple(samples_list)

    phases = _CapturePhases()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _side_stream_warmup_many(segments, samples_tuple)
            with _thread_local_capture(phases):
                graphed_chunks = torch.cuda.make_graphed_callables(
                    segments, samples_tuple, num_warmup_iters=0, allow_unused_input=True
                )
        for warning in caught:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    except Exception as error:  # noqa: BLE001 - clean fallback to per-layer/eager on any capture failure
        phase = phases.started[-1] if phases.started else "warm-up"
        _unified_capture_failed = (
            f"unified ({len(segments)} chunks / {len(layers)} layers) {phase} capture failed: "
            f"{type(error).__name__}: {error}"
        )
        stale = [str(w.message) for w in caught if "AccumulateGrad node's stream" in str(w.message)]
        if stale:
            _unified_capture_failed += (
                "; an AccumulateGrad node made before the capture was alive (a loss or autograd graph kept from an "
                "earlier step): drop it before the next forward"
            )
        state.refused = _unified_capture_failed
        del segments, samples_tuple, samples_list
        _release_failed_capture()
        threads = sorted(thread.name for thread in threading.enumerate())
        logger.warning(
            f"Gemma 4 unified graph: {_unified_capture_failed}; falling back to per-layer/eager (threads: {threads})"
        )
        return None, True

    state.graphed[key] = (tuple(graphed_chunks), _identity(flat_params))
    log_unified_active(
        [e - s for s, e in spans_t],
        max_tokens=unified_graph_max_tokens(hidden_states.device),
        with_norm=final_norm is not None,
    )
    h = hidden_states
    for graphed_chunk in graphed_chunks:
        h = graphed_chunk(h, *aux_tensors)
    return h, False
