"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.env import env_flag
from halo.hardware import current_device
from halo.kernels.grad_norm import fused_grad_norm_enabled, sum_of_squares
from halo.trainers.parallelism.ep_layers import require_ep_config
from halo.trainers.parallelism.param_slots import live_named_parameters

# Marks a ``clip_grad_norm_`` whose norm takes a single-group expert divide the sweep deferred to the optimizer.
SCALES_DEFERRED_EXPERT_DIVIDE = "_halo_scales_deferred_expert_divide"
ASYNC_GRAD_NORM_OVERLAP_ENV = "HALO_ASYNC_GRAD_NORM_OVERLAP"

_grad_norm_overlap_streams: dict[int, torch.cuda.Stream] = {}


def async_grad_norm_overlap_enabled() -> bool:
    """Whether ``HALO_ASYNC_GRAD_NORM_OVERLAP`` launches single-EP-group expert grad-norm on a side stream
    as soon as the last expert parameter finishes backward, overlapping it with final FSDP2 reduce-scatters."""
    return env_flag(ASYNC_GRAD_NORM_OVERLAP_ENV, True)


def _get_grad_norm_overlap_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _grad_norm_overlap_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _grad_norm_overlap_streams[idx] = stream
    return stream


def _same_process_group_ranks(group_a, group_b) -> bool:
    """True when ``group_a`` and ``group_b`` span the exact same set of global ranks."""
    if group_a is group_b:
        return True
    try:
        ranks_a = dist.get_process_group_ranks(group_a) if group_a is not None else list(range(dist.get_world_size()))
        ranks_b = dist.get_process_group_ranks(group_b) if group_b is not None else list(range(dist.get_world_size()))
        return ranks_a == ranks_b
    except Exception:
        return False


def _grad_shards_signature(shards: list[torch.Tensor]) -> tuple[tuple[int, int, int], ...]:
    """Identity + address + version snapshot proving no shard was modified between hook launch and clip read."""
    return tuple((id(shard), shard.data_ptr(), shard._version) for shard in shards)


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    return bool(max_norm) and 0 < max_norm < math.inf


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    if fused_grad_norm_enabled() and shards[0].is_cuda:
        # A few launches over every shard instead of about one per shard; the sum's order differs in the last bits.
        fused = sum_of_squares(shards)
        if fused is not None:
            return fused.to(device)
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    return torch.nan_to_num(max_norm / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if shards:
        torch._foreach_mul_(shards, clip_coefficient(max_norm, total_norm))


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


class GradientClippingMixin:
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> None:
            # Complete any overlapped Replicated Non-Expert DDP reductions before the norm runs.
            finish_ddp = getattr(self, "_finish_replicated_ddp_backward", None)
            if finish_ddp is not None:
                finish_ddp()
            # Before the norm, so the clip runs on fully-synced grads and matches on every rank.
            self._run_deferred_grad_sweep()
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))

        self.accelerator.clip_grad_norm_ = self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)
        self._install_async_expert_grad_norm_hooks()

    def _install_async_expert_grad_norm_hooks(self) -> None:
        """Stream single-EP-group expert grad-norm reductions in coarse chunks across backward on a side CUDA stream.

        When there is only one EP replica (``not sweep_reduces_across_replicas``), each expert parameter's gradient is
        final as soon as its ``AccumulateGrad`` runs on the final microbatch. Flushing every ``chunk_size`` expert
        params (~10 decoder layers = 20 params on Gemma 4, aligned with M2's 3x10 chunks) with pre-allocated reusable
        CUDA events overlaps ~67% of the 22.8 GB expert ``sum_of_squares`` HBM read with backward compute while
        eliminating 60 per-step ``torch.cuda.Event()`` allocations.
        """
        if not async_grad_norm_overlap_enabled():
            return
        ep_cfg = self._ep_config
        if ep_cfg is None or getattr(ep_cfg, "sweep_reduces_across_replicas", True):
            return
        if getattr(self, "_async_expert_norm_handles", None):
            return
        expert_ids = self._get_sharded_expert_param_ids()
        if not expert_ids:
            return
        expert_params = [p for _, p in live_named_parameters(self) if id(p) in expert_ids and p.requires_grad]
        if not expert_params:
            return

        total_experts = len(expert_params)
        num_chunks = 3 if total_experts >= 6 else 1
        chunk_size = (total_experts + num_chunks - 1) // num_chunks
        self._async_expert_norm_total = total_experts
        self._async_expert_norm_chunk_size = chunk_size
        self._async_expert_norm_seen: set[int] = set()
        self._async_expert_norm_ready_batch: list[nn.Parameter] = []
        self._async_expert_norm_chunks: list[tuple[frozenset[tuple[int, int, int]], torch.Tensor, torch.cuda.Event]]
        self._async_expert_norm_chunks = []
        self._async_expert_norm_event_pool: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._async_expert_norm_chunk_idx = 0
        trainer_ref = weakref.ref(self)

        def _get_event_pair(trainer) -> tuple[torch.cuda.Event, torch.cuda.Event]:
            idx = trainer._async_expert_norm_chunk_idx
            pool = trainer._async_expert_norm_event_pool
            while len(pool) <= idx:
                pool.append((torch.cuda.Event(), torch.cuda.Event()))
            trainer._async_expert_norm_chunk_idx = idx + 1
            return pool[idx]

        def _flush_batch(trainer, batch: list[nn.Parameter]) -> None:
            shards = [g._local_tensor if isinstance(g, DTensor) else g for p in batch if (g := p.grad) is not None]
            if not shards or not shards[0].is_cuda:
                return
            device = shards[0].device
            ready_event, done_event = _get_event_pair(trainer)
            ready_event.record(torch.cuda.current_stream(device))
            overlap_stream = _get_grad_norm_overlap_stream(device)
            overlap_stream.wait_event(ready_event)
            for shard in shards:
                shard.record_stream(overlap_stream)
            with torch.cuda.stream(overlap_stream):
                chunk_norm_sq = local_grad_norm_sq(shards, device=device)
                done_event.record(overlap_stream)
            trainer._async_expert_norm_chunks.append(
                (frozenset(_grad_shards_signature(shards)), chunk_norm_sq, done_event)
            )

        def _on_expert_grad(param: nn.Parameter) -> None:
            trainer = trainer_ref()
            if trainer is None:
                return
            if not getattr(trainer.accelerator, "sync_gradients", True):
                return
            if not param.is_cuda or torch.cuda.is_current_stream_capturing():
                return
            pid = id(param)
            if pid in trainer._async_expert_norm_seen:
                return
            trainer._async_expert_norm_seen.add(pid)
            trainer._async_expert_norm_ready_batch.append(param)
            if (
                len(trainer._async_expert_norm_ready_batch) >= trainer._async_expert_norm_chunk_size
                or len(trainer._async_expert_norm_seen) == trainer._async_expert_norm_total
            ):
                batch = trainer._async_expert_norm_ready_batch
                trainer._async_expert_norm_ready_batch = []
                _flush_batch(trainer, batch)

        self._async_expert_norm_handles = [
            p.register_post_accumulate_grad_hook(_on_expert_grad) for p in expert_params
        ]

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=False
        )

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        base_clip = self.accelerator.clip_grad_norm_

        def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
            self._sync_qlora_grads()
            return base_clip(parameters, max_norm, norm_type)

        self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_

    def _global_norm_clip(self, path: str, sync: Callable[[list], None], *, defer_to_optimizer: bool):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            params = trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                return torch.tensor(0.0, device=current_device())
            sync(params)
            global_norm = self._compute_global_grad_norm(params)
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), global_norm))
            else:
                scale_shards_to_max_norm_(local_grad_shards(params), float(max_norm), global_norm)
            return global_norm

        setattr(clip_grad_norm_, SCALES_DEFERRED_EXPERT_DIVIDE, True)
        return clip_grad_norm_

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
            return None
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
        return optimizer if clipped == stepped else None

    def _grad_divide_deferring_optimizer(self, params: list):
        """An optimizer exposing ``defer_grad_divide`` (AdamWBF16) that steps every one of ``params``, else ``None``:
        one it does not step would keep its gradient undivided."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_divide"):
            return None
        stepped = {id(p) for group in optimizer.param_groups for p in group["params"]}
        return optimizer if all(id(p) in stepped for p in params) else None

    def _deferred_expert_divisor(self) -> int | None:
        """The divide the sweep handed this optimizer step's optimizer, which the expert norm bucket must take too."""
        marker = getattr(self, "_deferred_expert_divide", None)
        if marker is None or marker[0] is not self.state or marker[1] != self.state.global_step:
            return None
        return marker[2]

    def _consume_async_expert_norm(self, shards: list[torch.Tensor], device) -> torch.Tensor | None:
        """Validate and fold streaming async expert norm chunks if they cover ``shards`` exactly with zero mutation."""
        chunks = getattr(self, "_async_expert_norm_chunks", None)
        if not chunks:
            return None
        self._async_expert_norm_chunks = []
        live_sigs = _grad_shards_signature(shards)
        seen_sigs: set[tuple[int, int, int]] = set()
        total_count = 0
        for chunk_sigs, _, _ in chunks:
            total_count += len(chunk_sigs)
            seen_sigs.update(chunk_sigs)
        if total_count != len(live_sigs) or seen_sigs != frozenset(live_sigs):
            return None
        is_cuda_dev = isinstance(device, torch.device) and device.type == "cuda"
        total = torch.zeros((), dtype=torch.float32, device=device)
        for _, partial, done_event in chunks:
            if done_event is not None and is_cuda_dev:
                torch.cuda.current_stream(device).wait_event(done_event)
            total = total + partial.to(device)
        return total

    def _compute_global_grad_norm(self, params: list[nn.Parameter]) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages."""
        device = current_device()
        seen = getattr(self, "_async_expert_norm_seen", None)
        if seen is not None:
            seen.clear()
        ready_batch = getattr(self, "_async_expert_norm_ready_batch", None)
        if ready_batch is not None:
            ready_batch.clear()
        self._async_expert_norm_chunk_idx = 0

        buckets = self._bucket_grad_shards(params)
        norm_sq: dict[str, torch.Tensor] = {}
        for name, shards in buckets.items():
            if name == "expert":
                precomputed = self._consume_async_expert_norm(shards, device)
                if precomputed is not None:
                    norm_sq[name] = precomputed
                    continue
            norm_sq[name] = local_grad_norm_sq(shards, device=device)

        total_norm_sq = norm_sq["other"]
        ep_cfg = self._ep_config
        expert_reduced = False
        if self._device_mesh is not None:
            total_norm_sq = total_norm_sq + self._reduce_shard_norm_buckets(
                norm_sq["tp1d"], norm_sq["tp2d"], norm_sq["dp"]
            )
        elif self._fsdp_wrapped:
            # Off the first non-expert DTensor *parameter*, which exists in identical order on every rank
            # (unlike the first non-None grad); without one, the stage group, never a cross-stage reduce.
            expert_ids = self._get_sharded_expert_param_ids()
            sharded = next(
                (p for _, p in live_named_parameters(self) if id(p) not in expert_ids and isinstance(p, DTensor)),
                None,
            )
            group = self._pp_stage_group if sharded is None else self._fsdp_shard_group(sharded.device_mesh)
            if (
                ep_cfg is not None
                and ep_cfg.expert_tp_size == 1
                and ep_cfg.dispatch_ep_group is not None
                and _same_process_group_ranks(group, ep_cfg.dispatch_ep_group)
            ):
                # Same rank set for FSDP2 and EP (e.g., 2x B300 EP2): coalesce both scalar sums into one AllReduce.
                expert_norm_sq = norm_sq["expert"]
                divisor = self._deferred_expert_divisor()
                if divisor is not None:
                    expert_norm_sq = expert_norm_sq * (1.0 / divisor**2)
                combined = norm_sq["fsdp_full"] + expert_norm_sq
                dist.all_reduce(combined, op=dist.ReduceOp.SUM, group=group)
                total_norm_sq = total_norm_sq + combined
                expert_reduced = True
            else:
                dist.all_reduce(norm_sq["fsdp_full"], op=dist.ReduceOp.SUM, group=group)
                total_norm_sq = total_norm_sq + norm_sq["fsdp_full"]

        # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
        if ep_cfg is not None and not expert_reduced:
            expert_norm_sq = norm_sq["expert"]
            divisor = self._deferred_expert_divisor()
            if divisor is not None:
                # Bit for bit the norm of the divided gradients: each square, sum and root moves by a power of two.
                expert_norm_sq = expert_norm_sq * (1.0 / divisor**2)
            if ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)
            if ep_cfg.dispatch_ep_group is not None:
                dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
            total_norm_sq = total_norm_sq + expert_norm_sq

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Every bucket is declared so an empty one still joins its reduce: ``expert`` (EP/ETP-distributed shards),
        ``fsdp_full`` (EP-only / EP+CP FSDP2, no device mesh), the TP buckets, ``other`` (replicated)."""
        expert_ids = self._get_sharded_expert_param_ids()
        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        shards: dict[str, list[torch.Tensor]] = {
            name: [] for name in ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other")
        }
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            is_dtensor = isinstance(grad, DTensor)
            tp_disjoint = id(param) in tp_sharded_plain_ids
            if id(param) in expert_ids:
                bucket = "expert"
            elif is_dtensor and self._device_mesh is None:
                bucket = "fsdp_full"
            elif is_dtensor or tp_disjoint:
                bucket = self._sharded_grad_bucket(grad, tp_disjoint)
            else:
                bucket = "other"
            shards[bucket].append(grad._local_tensor if is_dtensor else grad)
        return shards

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False
