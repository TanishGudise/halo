"""Double-buffered 1-layer side-stream ``fp32 -> bf16`` expert weight prefetcher for FP32-expert MoE models.

On ``mistral-small-4-offline-grpo-ep8`` (36 layers, ``fp32_experts=true``, 16 local experts/rank on 8× B300):
- Each layer's local FP32 experts are ``1.50 GiB`` FP32 / ``0.75 GiB`` BF16 (``gate_up_proj`` 0.50 GiB +
  ``down_proj`` 0.25 GiB).
- Naive ``getattr(self, weight_attr).to(bf16)`` inside ``_expert_base_proj`` both stalls the compute stream for
  ``~27–32 ms/step`` across 36 layers AND causes ``_GroupedMMFunction``'s ``save_for_backward`` to pin ``0.75 GiB``
  per uncheckpointed MoE layer (``~16.5 GiB`` across 22 Tier-2 SAC layers!).

:class:`FP32ExpertPrefetcher` eliminates BOTH bottlenecks with exact bit-for-bit BF16/FP32 math:
1. Allocates **2 reusable BF16 double-buffer slots** (``2 × 0.75 GiB = 1.50 GiB`` total across all 36 layers),
   saving only the existing FP32 ``nn.Parameter`` in autograd (``0 B`` extra saved weights, **-15.0 GiB net HBM**!).
2. Casts layer ``L+1`` (forward) / layer ``L-1`` (backward) on a dedicated side CUDA stream via a 128-bit
   ``v4.b32`` streaming Triton kernel (``eviction_policy="evict_first"`` so streaming 1.5 GiB FP32 weights never
   pollutes L2 cache during layer ``L``'s ``grouped_mm``), strictly ordered with ``cast_done`` / ``compute_done``
   / ``weight_ready`` CUDA events.
3. Keys every slot on ``(layer_idx, param._version)`` so optimizer steps invalidate cached slots automatically
   (0% stale-weight risk), while full-GC recompute → immediate backward AND Layers 35/34 forward → backward hit
   the already-hot slot with zero redundant cast.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

MISTRAL4_EXPERT_PREFETCH_ENV = "HALO_MISTRAL4_EXPERT_PREFETCH"
_STREAM_CAST_BLOCK_SIZE = 1024
_STREAM_CAST_NUM_WARPS = 4
_STREAM_CAST_NUM_STAGES = 2


def _in_backward_pass() -> bool:
    """True during autograd backward, including gradient-checkpoint recompute forwards."""
    return torch._C._current_graph_task_id() != -1


def mistral4_expert_prefetch_enabled() -> bool:
    """Whether Mistral-4 uses double-buffered side-stream ``fp32 -> bf16`` expert weight prefetching (default on)."""
    return env_flag(MISTRAL4_EXPERT_PREFETCH_ENV, True)


@triton.jit
def _cast_fp32_to_bf16_stream_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """128-bit vectorized streaming ``fp32 -> bf16`` (IEEE RNE, ``evict_first`` load to avoid L2 thrash)."""
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    if base + BLOCK_SIZE <= n_elements:
        x = tl.load(src_ptr + offs, eviction_policy="evict_first")
        tl.store(dst_ptr + offs, x.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    else:
        mask = offs < n_elements
        x = tl.load(src_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(dst_ptr + offs, x.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)


@triton.jit
def _cast_bf16_to_fp32_stream_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """128-bit vectorized streaming ``bf16 -> fp32`` (exact, ``evict_first`` load/store to avoid L2 thrash)."""
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    if base + BLOCK_SIZE <= n_elements:
        x = tl.load(src_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        tl.store(dst_ptr + offs, x, eviction_policy="evict_first")
    else:
        mask = offs < n_elements
        x = tl.load(src_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(dst_ptr + offs, x, mask=mask, eviction_policy="evict_first")


def cast_fp32_to_bf16_into(src_fp32: torch.Tensor, dst_bf16: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``fp32 -> bf16`` into pre-allocated contiguous ``dst_bf16`` (streaming Triton kernel on CUDA)."""
    n_elements = src_fp32.numel()
    if n_elements == 0:
        return dst_bf16
    if src_fp32.is_cuda and src_fp32.is_contiguous() and dst_bf16.is_contiguous():
        grid = (triton.cdiv(n_elements, _STREAM_CAST_BLOCK_SIZE),)
        _cast_fp32_to_bf16_stream_kernel[grid](
            src_fp32,
            dst_bf16,
            n_elements,
            BLOCK_SIZE=_STREAM_CAST_BLOCK_SIZE,
            num_warps=_STREAM_CAST_NUM_WARPS,
            num_stages=_STREAM_CAST_NUM_STAGES,
        )
        return dst_bf16
    dst_bf16.copy_(src_fp32)
    return dst_bf16


def cast_bf16_to_fp32_stream(src_bf16: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``bf16 -> fp32`` cast (streaming 128-bit Triton kernel with ``evict_first`` on CUDA)."""
    n_elements = src_bf16.numel()
    if n_elements == 0:
        return torch.empty_like(src_bf16, dtype=torch.float32)
    if src_bf16.is_cuda and src_bf16.is_contiguous():
        dst = torch.empty_like(src_bf16, dtype=torch.float32)
        grid = (triton.cdiv(n_elements, _STREAM_CAST_BLOCK_SIZE),)
        _cast_bf16_to_fp32_stream_kernel[grid](
            src_bf16,
            dst,
            n_elements,
            BLOCK_SIZE=_STREAM_CAST_BLOCK_SIZE,
            num_warps=_STREAM_CAST_NUM_WARPS,
            num_stages=_STREAM_CAST_NUM_STAGES,
        )
        return dst
    return src_bf16.to(torch.float32)


class _PrefetchSlot:
    """One BF16 slot in the 2-slot ring buffer, tracking ownership, param versions, and stream events."""

    __slots__ = ("buffers", "cast_done", "compute_done", "has_compute_done", "layer_idx", "versions", "weight_ready")

    def __init__(self, buffers: dict[str, torch.Tensor], *, is_cuda: bool) -> None:
        self.buffers = buffers
        self.layer_idx: int | None = None
        self.versions: dict[str, int] = {}
        self.cast_done: torch.cuda.Event | None = torch.cuda.Event() if is_cuda else None
        self.compute_done: torch.cuda.Event | None = torch.cuda.Event() if is_cuda else None
        self.weight_ready: torch.cuda.Event | None = torch.cuda.Event() if is_cuda else None
        self.has_compute_done = False


class FP32ExpertPrefetcher:
    """2-slot double-buffered streaming ``fp32 -> bf16`` expert weight prefetcher across a model's EP layers."""

    def __init__(
        self,
        ep_layers: Sequence[nn.Module],
        weight_attrs: tuple[str, ...] = ("gate_up_proj", "down_proj"),
    ) -> None:
        if not ep_layers:
            raise ValueError("FP32ExpertPrefetcher requires at least one EP layer")
        self.layers = list(ep_layers)
        self.weight_attrs = weight_attrs
        self.first_fwd_attr = weight_attrs[0]
        self.first_bwd_attr = weight_attrs[-1]
        self._slots: list[_PrefetchSlot] | None = None
        self._stream: torch.cuda.Stream | None = None
        self._shapes: dict[str, torch.Size] = {attr: getattr(self.layers[0], attr).shape for attr in weight_attrs}
        self._cast_count = 0
        self._hit_count = 0

    def expected_shape(self, weight_attr: str) -> torch.Size | None:
        return self._shapes.get(weight_attr)

    def buffer_bytes(self) -> int:
        """Total bytes held by the 2 reusable BF16 double-buffer slots (``2 × 0.75 GiB = 1.50 GiB`` on Mistral 4)."""
        per_slot = sum(shape.numel() * 2 for shape in self._shapes.values())
        return 2 * per_slot

    def _ensure_slots(self, device: torch.device) -> list[_PrefetchSlot]:
        if self._slots is not None:
            return self._slots
        is_cuda = device.type == "cuda"
        if is_cuda and self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        self._slots = [
            _PrefetchSlot(
                {
                    attr: torch.empty(shape, dtype=torch.bfloat16, device=device)
                    for attr, shape in self._shapes.items()
                },
                is_cuda=is_cuda,
            )
            for _ in range(2)
        ]
        return self._slots

    def _is_slot_fresh(self, slot: _PrefetchSlot, layer_idx: int) -> bool:
        if slot.layer_idx != layer_idx:
            return False
        layer = self.layers[layer_idx]
        return all(slot.versions.get(attr) == getattr(layer, attr)._version for attr in self.weight_attrs)

    def prefetch_layer(self, layer_idx: int) -> None:
        """Asynchronously cast all expert weights of ``layer_idx`` into slot ``layer_idx % 2`` on the side stream."""
        if not (0 <= layer_idx < len(self.layers)):
            return
        layer = self.layers[layer_idx]
        first_w = getattr(layer, self.weight_attrs[0])
        if first_w.dtype != torch.float32:
            return
        slots = self._ensure_slots(first_w.device)
        slot = slots[layer_idx % 2]
        if self._is_slot_fresh(slot, layer_idx):
            return

        if first_w.is_cuda:
            assert self._stream is not None
            assert slot.weight_ready is not None and slot.cast_done is not None and slot.compute_done is not None
            compute_stream = torch.cuda.current_stream(first_w.device)
            # 1. Wait for any in-flight optimizer step on compute_stream before reading FP32 weights.
            slot.weight_ready.record(compute_stream)
            self._stream.wait_event(slot.weight_ready)
            # 2. Wait for the previous layer's GEMMs using this slot to finish before overwriting the BF16 buffer.
            if slot.has_compute_done:
                self._stream.wait_event(slot.compute_done)
            with torch.cuda.stream(self._stream):
                for attr in self.weight_attrs:
                    w_fp32 = getattr(layer, attr).detach()
                    w_fp32.record_stream(self._stream)
                    cast_fp32_to_bf16_into(w_fp32, slot.buffers[attr])
                slot.cast_done.record(self._stream)
        else:
            for attr in self.weight_attrs:
                cast_fp32_to_bf16_into(getattr(layer, attr).detach(), slot.buffers[attr])

        slot.layer_idx = layer_idx
        slot.versions = {attr: getattr(layer, attr)._version for attr in self.weight_attrs}
        self._cast_count += 1

    def begin_forward(self) -> None:
        """Kick off Layer 0's ``fp32 -> bf16`` cast at model forward entry (hides behind embed + Layer 0 MLA)."""
        self.prefetch_layer(0)

    def acquire(
        self,
        layer_idx: int,
        weight_attr: str,
        w_fp32: torch.Tensor,
        *,
        is_backward: bool,
    ) -> torch.Tensor:
        """Wait for ``layer_idx``'s BF16 buffer, trigger lookahead prefetch for the next layer, and return the slab."""
        slots = self._ensure_slots(w_fp32.device)
        slot = slots[layer_idx % 2]
        if slot.layer_idx == layer_idx and slot.versions.get(weight_attr) == w_fp32._version:
            self._hit_count += 1
        else:
            self.prefetch_layer(layer_idx)
        if w_fp32.is_cuda and slot.cast_done is not None:
            torch.cuda.current_stream(w_fp32.device).wait_event(slot.cast_done)

        # Trigger lookahead for the adjacent layer into the OTHER double-buffer slot.
        # During full-GC recompute forward, _in_backward_pass() is True, so lookahead goes backward (L - 1)
        # instead of wasting a cast on the already-finished L + 1.
        going_backward = is_backward or _in_backward_pass()
        if not going_backward and weight_attr == self.first_fwd_attr:
            self.prefetch_layer(layer_idx + 1)
        elif going_backward and weight_attr in (self.first_bwd_attr, self.first_fwd_attr):
            self.prefetch_layer(layer_idx - 1)
        return slot.buffers[weight_attr]

    def release(self, layer_idx: int, device: torch.device) -> None:
        """Record ``compute_done`` on ``compute_stream`` so the side stream never overwrites an in-flight GEMM."""
        if self._slots is None or device.type != "cuda":
            return
        slot = self._slots[layer_idx % 2]
        if slot.compute_done is not None:
            slot.compute_done.record(torch.cuda.current_stream(device))
            slot.has_compute_done = True


def _grouped_mm_op(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    return F.grouped_mm(mat_a, mat_b, offs=offs)


class _PrefetchedFP32GroupedMM(torch.autograd.Function):
    """``grouped_mm`` over FP32 expert weights using :class:`FP32ExpertPrefetcher`'s 2-slot BF16 double buffer.

    Saves ONLY ``(mat_a, w_fp32, offs)`` (zero saved BF16 weight copies!) and returns exact FP32 ``grad_b`` via
    :func:`cast_bf16_to_fp32_stream`.
    """

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        w_fp32: torch.Tensor,
        offs: torch.Tensor | None,
        prefetcher: FP32ExpertPrefetcher,
        layer_idx: int,
        weight_attr: str,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32) if offs is not None else None
        ctx.save_for_backward(mat_a, w_fp32, offs_i32)
        ctx.prefetcher = prefetcher
        ctx.layer_idx = layer_idx
        ctx.weight_attr = weight_attr

        w_bf16 = prefetcher.acquire(layer_idx, weight_attr, w_fp32, is_backward=False)
        out = _grouped_mm_op(mat_a, w_bf16, offs_i32)
        prefetcher.release(layer_idx, mat_a.device)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_a, w_fp32, offs = ctx.saved_tensors
        prefetcher: FP32ExpertPrefetcher = ctx.prefetcher
        layer_idx: int = ctx.layer_idx
        weight_attr: str = ctx.weight_attr

        if any(s == 0 for s in grad_output.stride()):
            if grad_output.numel() == 0:
                grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
            else:
                grad_output = grad_output.contiguous()

        grad_a = None
        if ctx.needs_input_grad[0]:
            w_bf16 = prefetcher.acquire(layer_idx, weight_attr, w_fp32, is_backward=True)
            grad_a = _grouped_mm_op(grad_output, w_bf16.transpose(-2, -1), offs)
            prefetcher.release(layer_idx, grad_output.device)

        grad_b = None
        if ctx.needs_input_grad[1]:
            grad_b_bf16 = _grouped_mm_op(mat_a.transpose(-2, -1), grad_output, offs)
            grad_b = cast_bf16_to_fp32_stream(grad_b_bf16)

        return grad_a, grad_b, None, None, None, None


def prefetched_fp32_grouped_mm(
    mat_a: torch.Tensor,
    w_fp32: torch.Tensor,
    offs: torch.Tensor | None,
    *,
    prefetcher: FP32ExpertPrefetcher,
    layer_idx: int,
    weight_attr: str,
) -> torch.Tensor:
    """Run ``mat_a @ w_fp32.to(bf16)`` through ``prefetcher``'s 2-slot double buffer with zero saved BF16 copies."""
    return _PrefetchedFP32GroupedMM.apply(mat_a, w_fp32, offs, prefetcher, layer_idx, weight_attr)
