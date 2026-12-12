"""Replicated non-expert DDP for high-VRAM Nemotron-H EP runs (``HALO_NEMOTRON_REPLICATED_DDP``, default ON on
``>= 120 GiB`` GPUs such as H200/B200/B300): keeps the 1.735B non-expert parameters replicated instead of FSDP2
``SHARD_GRAD_OP`` (+8.5 GiB HBM on Nemotron-3.5-Lightning EP=8), eliminating all 15 forward ``AllGather`` collectives,
FSDP2 DTensor unit hooks, and reshard stalls while overlapping coalesced reverse-layer backward ``all_reduce(AVG)``
(with untied ``lm_head`` in Bucket #0 so its 1.3 GiB FP32 reduction launches at ``t = 0 ms`` of backward)."""

from __future__ import annotations

import logging
import weakref
from collections import defaultdict
from collections.abc import Iterable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.fsdp import FSDP2_LAYERS_PER_UNIT_ENV, IdentityParamSet
from halo.distributed.grad_reduce import agree_grad_presence, reduce_grads_bucketed
from halo.env import env_flag, env_int, env_str
from halo.models.introspection.config_access import model_type_matches
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.runtime.collectives import nccl_safe_broadcast
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

NEMOTRON_REPLICATED_DDP_ENV = "HALO_NEMOTRON_REPLICATED_DDP"
NEMOTRON_DDP_LAYERS_PER_BUCKET_ENV = "HALO_NEMOTRON_DDP_LAYERS_PER_BUCKET"
DEFAULT_LAYERS_PER_BUCKET = 6
REPLICATED_DDP_MODEL_ATTR = "_halo_replicated_non_expert_ddp"
# 120 GiB floor admits H200 (141 GiB), B200 (180 GiB), B300 (268 GiB) while keeping 80 GiB H100/A100 on FSDP2.
_NEMOTRON_REPLICATED_DDP_MIN_VRAM_GIB = 120.0
# Conservative extra static HBM for replicated non-expert AdamWBF16 moments + grads (exact: 8.48 GiB on Lightning EP8).
NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB = 9.5


def nemotron_replicated_ddp_enabled() -> bool:
    """Whether Nemotron-H high-VRAM replicated non-expert DDP is enabled (default on)."""
    return env_flag(NEMOTRON_REPLICATED_DDP_ENV, True)


def nemotron_ddp_layers_per_bucket() -> int:
    """Consecutive decoder layers grouped per overlapped backward ``all_reduce(AVG)`` bucket (default 6)."""
    val = int(env_int(NEMOTRON_DDP_LAYERS_PER_BUCKET_ENV, DEFAULT_LAYERS_PER_BUCKET))
    if val < 1:
        raise ValueError(f"{NEMOTRON_DDP_LAYERS_PER_BUCKET_ENV} must be >= 1, got {val}")
    return val


def is_nemotron_replicated_vram_device(device: torch.device | int | None) -> bool:
    """True when ``device`` is a CUDA GPU with ``>= 120 GiB`` HBM (H200/B200/B300)."""
    if device is None:
        return False
    dev = torch.device(device) if isinstance(device, int) else device
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    total_gib = torch.cuda.get_device_properties(dev).total_memory / (1024.0**3)
    return total_gib >= _NEMOTRON_REPLICATED_DDP_MIN_VRAM_GIB


def should_use_replicated_non_expert_ddp(
    model: nn.Module,
    *,
    dp_size: int,
    dp_replicate_size: int,
    ep_size: int,
    reshard_after_forward: bool,
    fp32_non_ep_params: bool,
    experts_fsdp_managed: bool,
    is_deferred_dp: bool,
    is_tp_mode: bool,
    is_cp_mode: bool,
    is_pp_mode: bool,
    has_quantized_params: bool,
    has_peft: bool,
    device: torch.device | int | None = None,
) -> bool:
    """Rank-uniform eligibility gate for replacing FSDP2 ``SHARD_GRAD_OP`` with Replicated Non-Expert DDP.

    Active automatically with zero custom env vars on ``>= 120 GiB`` GPUs (H200/B200/B300) for Nemotron-H EP
    BF16 ZeRO-2 runs where ``dp_size == ep_size >= 2``. Respects explicit ``HALO_NEMOTRON_REPLICATED_DDP=0`` opt-out
    and explicit ``HALO_FSDP2_LAYERS_PER_UNIT`` overrides.
    """
    if not nemotron_replicated_ddp_enabled():
        return False
    if env_str(FSDP2_LAYERS_PER_UNIT_ENV, "") != "":
        return False
    if not model_type_matches(getattr(model, "config", None), "nemotron_h"):
        return False
    if (
        dp_size < 2
        or dp_size != ep_size
        or dp_replicate_size != 1
        or reshard_after_forward
        or fp32_non_ep_params
        or experts_fsdp_managed
        or is_deferred_dp
        or is_tp_mode
        or is_cp_mode
        or is_pp_mode
        or has_quantized_params
        or has_peft
    ):
        return False
    if env_str(NEMOTRON_REPLICATED_DDP_ENV, "") != "":
        return True
    if device is None:
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else None
    return is_nemotron_replicated_vram_device(device)


def model_uses_replicated_non_expert_ddp(module: nn.Module) -> bool:
    """True when ``module`` belongs to a model synced via :class:`ReplicatedNonExpertDDP` instead of FSDP2."""
    return getattr(module, REPLICATED_DDP_MODEL_ATTR, None) is not None


def _all_reduce_avg(buf: torch.Tensor, group: dist.ProcessGroup | None) -> None:
    """Exact ``all_reduce(AVG)`` matching FSDP2's ``reduce_scatter(AVG)``; handles Gloo (which lacks ``AVG``)."""
    if dist.get_backend(group) == dist.Backend.GLOO:
        dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
        buf.div_(dist.get_world_size(group))
    else:
        dist.all_reduce(buf, op=dist.ReduceOp.AVG, group=group)


class _GradBucket:
    """One uniform-dtype group of parameters whose gradients coalesce into one overlapped ``all_reduce(AVG)``."""

    __slots__ = ("done_event", "dtype", "launched", "offsets", "params", "ready_event", "seen_ids", "total_numel")

    def __init__(self, params: list[nn.Parameter]) -> None:
        self.params = params
        self.dtype = params[0].dtype
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for p in params:
            n = p.numel()
            offsets.append((cursor, n))
            cursor += n
        self.offsets = offsets
        self.total_numel = cursor
        self.seen_ids: set[int] = set()
        self.launched = False
        is_cuda = params[0].is_cuda
        self.ready_event: torch.cuda.Event | None = torch.cuda.Event() if is_cuda else None
        self.done_event: torch.cuda.Event | None = torch.cuda.Event() if is_cuda else None

    def reset(self) -> None:
        self.seen_ids.clear()
        self.launched = False


def _split_buckets_by_dtype(params: Sequence[nn.Parameter]) -> list[_GradBucket]:
    by_dtype: dict[torch.dtype, list[nn.Parameter]] = defaultdict(list)
    for p in params:
        by_dtype[p.dtype].append(p)
    return [_GradBucket(by_dtype[dtype]) for dtype in sorted(by_dtype, key=str)]


def _text_backbone_root(model: nn.Module) -> nn.Module:
    """Return the text decoder backbone (walking ``language_model`` / ``backbone`` / ``model`` / ``transformer``)."""
    found = backbone_with_layers(model)
    if found is not None:
        return found
    candidate: nn.Module | None = model
    seen: set[int] = set()
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        if decoder_layers(candidate) is not None:
            return candidate
        candidate = (
            getattr(candidate, "language_model", None)
            or getattr(candidate, "backbone", None)
            or getattr(candidate, "model", None)
            or getattr(candidate, "transformer", None)
        )
    return model


class ReplicatedNonExpertDDP:
    """Overlapped reverse-layer bucketed ``all_reduce(AVG)`` for replicated non-expert parameters alongside EP."""

    def __init__(
        self,
        model: nn.Module,
        *,
        ignored_params: Iterable[nn.Parameter] = (),
        dp_group: dist.ProcessGroup | None = None,
        fp32_reduce: bool = False,
        layers_per_bucket: int | None = None,
    ) -> None:
        self.model = model
        self.dp_group = dp_group
        self.fp32_reduce = bool(fp32_reduce)
        self.layers_per_bucket = (
            nemotron_ddp_layers_per_bucket() if layers_per_bucket is None else max(1, int(layers_per_bucket))
        )
        self._sync_enabled = True
        self._handles: list = []
        self._comm_streams: dict[int, torch.cuda.Stream] = {}
        # Persistent flat scratch buffer per (device, reduce_dtype) reused strictly in FIFO order on comm_stream,
        # eliminating ~4.4 GB/step of cross-stream torch.empty allocator churn.
        self._comm_bufs: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

        ignored = IdentityParamSet(ignored_params)
        self.buckets, self.optional_params, self.all_managed_params = self._build_buckets(model, ignored)
        self._install_hooks()
        setattr(model, REPLICATED_DDP_MODEL_ATTR, self)
        backbone = _text_backbone_root(model)
        if backbone is not model:
            setattr(backbone, REPLICATED_DDP_MODEL_ATTR, self)
        for mod in model.modules():
            if hasattr(mod, "_dispatch_compute_combine_sync_free"):
                setattr(mod, REPLICATED_DDP_MODEL_ATTR, self)

    def _build_buckets(
        self, model: nn.Module, ignored: IdentityParamSet
    ) -> tuple[list[_GradBucket], list[nn.Parameter], list[nn.Parameter]]:
        """Group active non-expert parameters in exact backward completion order:
        1. Untied ``lm_head`` (plus final backbone norm) in Bucket #0 so its reduction starts at ``t = 0 ms``
           of backward and overlaps behind all 52 decoder layers;
        2. Decoder layers ``L-1..0`` in reverse chunks of ``layers_per_bucket``;
        3. ``embed_tokens`` and remaining active text-backbone params in the final tail bucket;
        4. Conditional multimodal tower params (if any) in ``optional_params`` with zero forward collectives.
        """
        all_managed: list[nn.Parameter] = []
        seen_all: set[int] = set()
        for param in model.parameters():
            pid = id(param)
            if param.requires_grad and param not in ignored and pid not in seen_all:
                seen_all.add(pid)
                all_managed.append(param)

        backbone = _text_backbone_root(model)
        layers = decoder_layers(backbone)
        buckets: list[_GradBucket] = []
        assigned: set[int] = set()

        # Identify embedding parameter ids so a tied lm_head stays with embed_tokens at the end of backward.
        embed_ids: set[int] = set()
        for attr in ("embed_tokens", "embeddings"):
            emb = getattr(backbone, attr, None)
            if isinstance(emb, nn.Module):
                embed_ids.update(id(p) for p in emb.parameters())

        # 1. Untied lm_head (+ final backbone norm) fires FIRST in backward -> own Bucket #0!
        head_params: list[nn.Parameter] = []
        lm_head = getattr(model, "lm_head", None)
        if isinstance(lm_head, nn.Module):
            for p in lm_head.parameters():
                pid = id(p)
                if p.requires_grad and p not in ignored and pid not in assigned and pid not in embed_ids:
                    assigned.add(pid)
                    head_params.append(p)
        for norm_attr in ("norm_f", "norm", "final_layernorm"):
            norm_mod = getattr(backbone, norm_attr, None)
            if isinstance(norm_mod, nn.Module):
                for p in norm_mod.parameters():
                    pid = id(p)
                    if p.requires_grad and p not in ignored and pid not in assigned:
                        assigned.add(pid)
                        head_params.append(p)
        if head_params:
            buckets.extend(_split_buckets_by_dtype(head_params))

        # 2. Reverse-layer buckets (L-1 .. 0)
        if layers is not None and len(layers) > 0:
            step = self.layers_per_bucket
            for end in range(len(layers), 0, -step):
                start = max(0, end - step)
                group_params: list[nn.Parameter] = []
                for idx in range(end - 1, start - 1, -1):
                    for p in layers[idx].parameters():
                        pid = id(p)
                        if p.requires_grad and p not in ignored and pid not in assigned:
                            assigned.add(pid)
                            group_params.append(p)
                if group_params:
                    buckets.extend(_split_buckets_by_dtype(group_params))

        # 3. Remaining text-backbone params (embed_tokens, tied lm_head if tied)
        tail_params: list[nn.Parameter] = []
        tail_roots: list[nn.Module] = [backbone]
        if isinstance(lm_head, nn.Module):
            tail_roots.append(lm_head)
        for root in tail_roots:
            for p in root.parameters():
                pid = id(p)
                if p.requires_grad and p not in ignored and pid not in assigned:
                    assigned.add(pid)
                    tail_params.append(p)
        if tail_params:
            buckets.extend(_split_buckets_by_dtype(tail_params))

        # 4. Conditional multimodal towers outside text backbone
        optional_params = [p for p in all_managed if id(p) not in assigned]
        return buckets, optional_params, all_managed

    def broadcast_initial_weights(self) -> int:
        """COLLECTIVE. Broadcast every non-expert floating-point parameter from rank 0 of ``dp_group`` so replicas
        start bit-identical (matching FSDP2's ``_start_replicas_identical``)."""
        if not (dist.is_available() and dist.is_initialized()):
            return 0
        src = dist.get_global_rank(self.dp_group, 0) if self.dp_group is not None else 0
        broadcast = 0
        with torch.no_grad():
            for param in self.all_managed_params:
                if param.is_floating_point() and param.numel() > 0:
                    wire = param.data if param.data.is_contiguous() else param.data.contiguous()
                    nccl_safe_broadcast(wire, src=src, group=self.dp_group)
                    if wire is not param.data:
                        param.data.copy_(wire)
                    broadcast += 1
        return broadcast

    def _get_comm_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        stream = self._comm_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=idx)
            self._comm_streams[idx] = stream
        return stream

    def _get_comm_buf(self, device: torch.device, dtype: torch.dtype, numel: int) -> torch.Tensor:
        """Return a contiguous flat scratch buffer of length ``numel`` backed by a persistent per-(device, dtype)
        slab sized to the largest multi-param bucket. Safe because every bucket runs strictly FIFO on ``comm_stream``."""
        key = (device, dtype)
        slab = self._comm_bufs.get(key)
        if slab is None or slab.numel() < numel:
            max_numel = max(
                (
                    b.total_numel
                    for b in self.buckets
                    if len(b.params) > 1
                    and (torch.float32 if (self.fp32_reduce and b.dtype != torch.float32) else b.dtype) == dtype
                ),
                default=numel,
            )
            slab = torch.empty(max(numel, max_numel), dtype=dtype, device=device)
            self._comm_bufs[key] = slab
        return slab.narrow(0, 0, numel)

    def _launch_bucket(self, bucket: _GradBucket) -> None:
        grads = [p.grad for p in bucket.params]
        if any(g is None for g in grads):
            return
        bucket.launched = True
        first = grads[0]
        assert first is not None
        device = first.device
        reduce_dtype = torch.float32 if (self.fp32_reduce and bucket.dtype != torch.float32) else bucket.dtype

        def _reduce_body() -> None:
            if len(grads) == 1 and grads[0].is_contiguous():
                g0 = grads[0]
                buf = g0.float() if reduce_dtype != g0.dtype else g0
                _all_reduce_avg(buf, self.dp_group)
                if buf is not g0:
                    g0.copy_(buf)
                return
            buf = self._get_comm_buf(device, reduce_dtype, bucket.total_numel)
            slices = [buf[off : off + n].view_as(g) for g, (off, n) in zip(grads, bucket.offsets, strict=True)]
            torch._foreach_copy_(slices, grads)
            _all_reduce_avg(buf, self.dp_group)
            torch._foreach_copy_(grads, slices)

        if device.type == "cuda":
            compute_stream = torch.cuda.current_stream(device)
            comm_stream = self._get_comm_stream(device)
            if bucket.ready_event is None:
                bucket.ready_event = torch.cuda.Event()
            if bucket.done_event is None:
                bucket.done_event = torch.cuda.Event()
            bucket.ready_event.record(compute_stream)
            comm_stream.wait_event(bucket.ready_event)
            for g in grads:
                assert g is not None
                g.record_stream(comm_stream)
            with torch.cuda.stream(comm_stream):
                _reduce_body()
                bucket.done_event.record(comm_stream)
        else:
            _reduce_body()

    def _install_hooks(self) -> None:
        self_ref = weakref.ref(self)
        for bucket in self.buckets:
            for param in bucket.params:

                def _hook(p: nn.Parameter, _bucket: _GradBucket = bucket) -> None:
                    owner = self_ref()
                    if owner is None or not owner._sync_enabled:
                        return
                    if p.is_cuda and torch.cuda.is_current_stream_capturing():
                        return
                    if _bucket.launched:
                        return
                    _bucket.seen_ids.add(id(p))
                    if len(_bucket.seen_ids) == len(_bucket.params):
                        owner._launch_bucket(_bucket)

                self._handles.append(param.register_post_accumulate_grad_hook(_hook))

    def set_sync_enabled(self, enabled: bool) -> None:
        self._sync_enabled = bool(enabled)

    def finish_backward(self) -> int:
        """COLLECTIVE where un-launched or optional grads exist. Wait on every overlapped bucket's ``all_reduce``,
        catch any un-launched bucket parameters, and check optional multimodal tower grads.
        Returns the number of buckets awaited/reduced."""
        if not self._sync_enabled:
            return 0
        reduced = 0
        fallback_params: list[nn.Parameter] = []
        for bucket in self.buckets:
            if bucket.launched:
                if bucket.done_event is not None and bucket.params[0].is_cuda:
                    torch.cuda.current_stream(bucket.params[0].device).wait_event(bucket.done_event)
                reduced += 1
            else:
                fallback_params.extend(bucket.params)
            bucket.reset()

        if fallback_params and dist.is_available() and dist.is_initialized():
            entering = agree_grad_presence(fallback_params, self.dp_group)
            if entering:
                grads = [p.grad for p in entering if p.grad is not None]
                self._reduce_fallback_grads(grads)
                reduced += 1

        if self.optional_params and dist.is_available() and dist.is_initialized():
            local_has_any = any(p.grad is not None for p in self.optional_params)
            dev = self.optional_params[0].device
            flag = torch.tensor([1 if local_has_any else 0], dtype=torch.uint8, device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.dp_group)
            if bool(flag.item()):
                entering = agree_grad_presence(self.optional_params, self.dp_group)
                if entering:
                    grads = [p.grad for p in entering if p.grad is not None]
                    self._reduce_fallback_grads(grads)
                    reduced += 1
        return reduced

    def _reduce_fallback_grads(self, grads: list[torch.Tensor]) -> None:
        if not grads:
            return
        if dist.get_backend(self.dp_group) == dist.Backend.GLOO:
            reduce_grads_bucketed(
                grads,
                op=dist.ReduceOp.SUM,
                divisor=float(dist.get_world_size(self.dp_group)),
                group=self.dp_group,
                fp32=self.fp32_reduce,
            )
        else:
            reduce_grads_bucketed(
                grads,
                op=dist.ReduceOp.AVG,
                group=self.dp_group,
                fp32=self.fp32_reduce,
            )

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def install_replicated_non_expert_ddp(
    model: nn.Module,
    *,
    ignored_params: Iterable[nn.Parameter] = (),
    dp_group: dist.ProcessGroup | None = None,
    fp32_reduce: bool = False,
    layers_per_bucket: int | None = None,
) -> ReplicatedNonExpertDDP:
    """Install :class:`ReplicatedNonExpertDDP` on ``model`` and broadcast rank-0 initial weights."""
    ddp = ReplicatedNonExpertDDP(
        model,
        ignored_params=ignored_params,
        dp_group=dp_group,
        fp32_reduce=fp32_reduce,
        layers_per_bucket=layers_per_bucket,
    )
    broadcast = ddp.broadcast_initial_weights()
    if is_global_main_process():
        logger.info(
            f"  ✓ Replicated Non-Expert DDP applied (replacing FSDP2 SHARD_GRAD_OP: "
            f"{len(ddp.buckets)} overlapped reverse-layer buckets, {len(ddp.optional_params)} optional "
            f"multimodal params excluded from forward, fp32_reduce={ddp.fp32_reduce}, "
            f"{broadcast} params broadcast from rank 0)"
        )
    return ddp
