"""The causal attention forward of a wide-head global layer (Gemma 4: head_dim 512, grouped KV heads, no mask) on
cuDNN's fused SDPA through the cuDNN frontend graph API, where it runs; torch's SDPA dispatch takes no cuDNN kernel
past head_dim 256. cuDNN 9.19 runs this forward but declines its backward, so a caller keeps its own backward and
takes the per-row logsumexp this returns.

Returns None, and the caller keeps its own forward, without the ``cudnn`` frontend package, off CUDA, at a dtype other
than bf16/fp16, with ``HALO_CUDNN_WIDE_FORWARD=0``, or for a shape cuDNN declines (decided once per shape)."""

from __future__ import annotations

import logging

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

try:
    import cudnn
except ImportError:  # the frontend package is optional
    cudnn = None

_DTYPES = {torch.bfloat16: "BFLOAT16", torch.float16: "HALF"}
_graphs: dict[tuple, tuple | None] = {}
_handles: dict[int, object] = {}


def cudnn_forward_enabled() -> bool:
    return cudnn is not None and env_flag("HALO_CUDNN_WIDE_FORWARD", True)


def _handle(device: torch.device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _handles:
        with torch.cuda.device(index):
            _handles[index] = cudnn.create_handle()
    return _handles[index]


def _build(query, key, value, scale: float, handle):
    io = getattr(cudnn.data_type, _DTYPES[query.dtype])
    graph = cudnn.pygraph(
        io_data_type=io,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=handle,
    )
    tq, tk, tv = graph.tensor_like(query), graph.tensor_like(key), graph.tensor_like(value)
    out, stats = graph.sdpa(
        name="wide_head_forward",
        q=tq,
        k=tk,
        v=tv,
        generate_stats=True,
        attn_scale=scale,
        use_causal_mask=True,
    )
    batch, heads, seq, dim = query.shape
    # Written as [B, S, H, D], the layout attention returns.
    out.set_output(True).set_dim([batch, heads, seq, dim]).set_stride([seq * heads * dim, dim, heads * dim, 1])
    stats.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([batch, heads, seq, 1])
    stats.set_stride([heads * seq, seq, 1, 1])
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    graph.check_support()
    graph.build_plans()
    return graph, tq, tk, tv, out, stats


def cudnn_causal_forward(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``query [B, H, S, D]`` over ``key``/``value [B, KV, S, D]``, causal: ``(out [B, S, H, D], logsumexp [B, H, S]
    at fp32, natural log)``, or None where cuDNN does not serve (see the module docstring)."""
    if not (cudnn_forward_enabled() and query.is_cuda and query.dtype in _DTYPES):
        return None
    if not (query.dtype == key.dtype == value.dtype) or any(t.stride(-1) != 1 for t in (query, key, value)):
        return None
    query, key, value = query.detach(), key.detach(), value.detach()
    shape_key = (
        query.device,
        query.dtype,
        query.shape,
        key.shape,
        query.stride(),
        key.stride(),
        value.stride(),
        scale,
    )
    if shape_key not in _graphs:
        try:
            _graphs[shape_key] = _build(query, key, value, scale, _handle(query.device))
        except Exception as error:  # noqa: BLE001 - any refusal means this shape keeps the caller's forward
            logger.info("cuDNN declines the wide-head forward for %s: %s", tuple(query.shape), error)
            _graphs[shape_key] = None
    built = _graphs[shape_key]
    if built is None:
        return None
    graph, tq, tk, tv, t_out, t_stats = built
    batch, heads, seq, dim = query.shape
    out = query.new_empty(batch, seq, heads, dim)
    stats = query.new_empty(batch, heads, seq, 1, dtype=torch.float32)
    workspace = torch.empty(graph.get_workspace_size(), device=query.device, dtype=torch.uint8)
    handle = _handle(query.device)
    cudnn.set_stream(handle=handle, stream=torch.cuda.current_stream(query.device).cuda_stream)
    graph.execute(
        {tq: query, tk: key, tv: value, t_out: out.transpose(1, 2), t_stats: stats}, workspace, handle=handle
    )
    return out, stats.view(batch, heads, seq)
