"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step bumps ``_version`` itself, as its Triton stores are
invisible to ATen and the low-precision weight cache keys on the counter."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor

from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    SR_DIM0_SHARDS_ATTR,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    sr_shard_views,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_HPARAM_ROWS = _ROW_ONE_MINUS_BETA2.value + 1
_PINNED_RING_SLOTS = 16
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# H200 (SM90) and B200/B300 (SM100/SM103): multi-tensor launch collapses hundreds of per-param launches into ~2-3,
# bit-identical to lone-tensor launches via the per-group divisibility flags.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Hopper 128-bit streaming variant (num_warps=4, maxnreg=64): 8 CTAs/SM = 1,024 threads/SM with 4x ld.global.v4.b32 +
# 3x st.global.v4.b32 (L1::evict_first) and 0 B spills even with HAS_GRAD_SCALE=True (vs 32 B spills at maxnreg=32).
_ADAM_V4_NUM_WARPS = 4
_ADAM_V4_MAX_REGISTERS = 64
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_v4_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Bit-identical 128-bit streaming Hopper variant of :func:`_adam_bf16_sr_kernel`.

    Uses a flat 1D ``tl.arange(0, BLOCK_SIZE)`` access pattern with ``eviction_policy='evict_first'`` at
    ``num_warps=4, maxnreg=64`` so Hopper compiles 4x ``ld.global.v4.b32`` + 3x ``st.global.v4.b32`` with 0 B spills
    even when ``HAS_GRAD_SCALE=True``, matching every Philox noise word and FMA bit-for-bit.
    """
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)
    if HAS_GRAD_SCALE:
        scale = tl.load(grad_scale_ptr).to(grad_base.dtype.element_ty).to(tl.float32)

    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask, eviction_policy="evict_first")
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask, eviction_policy="evict_first").to(tl.float32)

        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + tl.arange(0, QUARTER))
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BLOCK_SIZE,)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        tl.store(
            easq_base + easq_off + offsets,
            sr_round_to_bf16(easq, easq_noise),
            mask=mask,
            eviction_policy="evict_first",
        )

        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask, eviction_policy="evict_first")


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _local_tensors(p: Tensor, state: dict) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"])


def _fused_update(
    p: Tensor,
    name: str,
    state: dict,
    group: dict,
    tensors: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    hparams: tuple[float, ...] | None = None,
) -> _FusedUpdate:
    if tensors is None:
        tensors = _local_tensors(p, state)
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    if hparams is None:
        hparams = _fused_hparams(group, step)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _use_hopper_v4_kernel(p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, spec: dict[str, bool]) -> bool:
    if not isinstance(_adam_bf16_sr_kernel, triton.runtime.JITFunction):
        return False
    if p.device.type != "cuda" or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(p.device) != (9, 0):
        return False
    if not (p.dtype == grad.dtype == exp_avg.dtype == exp_avg_sq.dtype == torch.bfloat16):
        return False
    return all(spec.values())


def _launch_fused_tensors(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    num_tensors: int,
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
    spec: dict[str, bool],
) -> None:
    if _use_hopper_v4_kernel(p, grad, exp_avg, exp_avg_sq, spec):
        _adam_bf16_sr_v4_kernel[(num_programs,)](
            p,
            grad,
            exp_avg,
            exp_avg_sq,
            index,
            hparams,
            num_tensors,
            grad_scale if grad_scale is not None else grad,
            skip if skip is not None else grad,
            HAS_GRAD_SCALE=grad_scale is not None,
            HAS_SKIP=skip is not None,
            TABLE_SIZE=table_size,
            BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
            BLOCK_SIZE=SR_BLOCK_SIZE,
            num_warps=_ADAM_V4_NUM_WARPS,
            maxnreg=_ADAM_V4_MAX_REGISTERS,
            **spec,
        )
        return
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        num_tensors,
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **spec,
    )


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    spec = _specialization(update.divisible for update in updates)
    _launch_fused_tensors(
        p, grad, exp_avg, exp_avg_sq, len(updates), index, hparams, num_programs, grad_scale, skip, table_size, spec
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


class _PinnedTableRing:
    """Per-device ring of pre-allocated pinned host buffers for ``AdamWBF16`` launch tables.

    Eliminates per-step ``cudaHostAlloc`` / ``cudaFreeHost`` driver locks on ``index.pin_memory()`` and
    ``hparams.pin_memory()`` while keeping H2D transfers 100% race-free via per-slot CUDA events and
    contiguous 1D-sliced views for arbitrary launch sizes ``n <= _MAX_TENSORS_PER_LAUNCH``.
    """

    def __init__(self, device: torch.device, slots: int = _PINNED_RING_SLOTS) -> None:
        self._device = device
        self._slots = slots
        self._cursor = 0
        self._index_bufs = [
            torch.empty(_INDEX_ROWS * _MAX_TENSORS_PER_LAUNCH, dtype=torch.int64, pin_memory=True)
            for _ in range(slots)
        ]
        self._hparam_bufs = [
            torch.empty(_HPARAM_ROWS * _MAX_TENSORS_PER_LAUNCH, dtype=torch.float32, pin_memory=True)
            for _ in range(slots)
        ]
        self._events: list[torch.cuda.Event | None] = [None] * slots

    def stage_to_device(self, index: Tensor, hparams: Tensor) -> tuple[Tensor, Tensor]:
        n = index.shape[1]
        if n > _MAX_TENSORS_PER_LAUNCH or index.shape[0] != _INDEX_ROWS or hparams.shape != (_HPARAM_ROWS, n):
            return (
                index.pin_memory().to(self._device, non_blocking=True),
                hparams.pin_memory().to(self._device, non_blocking=True),
            )
        slot = self._cursor
        self._cursor = (slot + 1) % self._slots
        ev = self._events[slot]
        if ev is not None and not ev.query():
            ev.synchronize()
        idx_view = self._index_bufs[slot][: _INDEX_ROWS * n].view(_INDEX_ROWS, n)
        hp_view = self._hparam_bufs[slot][: _HPARAM_ROWS * n].view(_HPARAM_ROWS, n)
        idx_view.copy_(index)
        hp_view.copy_(hparams)
        idx_dev = idx_view.to(self._device, non_blocking=True)
        hp_dev = hp_view.to(self._device, non_blocking=True)
        if ev is None:
            ev = torch.cuda.Event()
            self._events[slot] = ev
        ev.record(torch.cuda.current_stream(self._device))
        return idx_dev, hp_dev


_PINNED_TABLE_RINGS: dict[int, _PinnedTableRing] = {}


def _stage_launch_tables(index: Tensor, hparams: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    """Copy ``(index, hparams)`` to ``device`` asynchronously without per-step ``cudaHostAlloc``."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        ring = _PINNED_TABLE_RINGS.get(idx)
        if ring is None:
            ring = _PinnedTableRing(device)
            _PINNED_TABLE_RINGS[idx] = ring
        return ring.stage_to_device(index, hparams)
    return index.pin_memory().to(device, non_blocking=True), hparams.pin_memory().to(device, non_blocking=True)


def _fused_adam_bf16_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    # A pageable copy would synchronize the stream at the step's head; the ring reuses pinned slots across steps.
    index, hparams = _stage_launch_tables(index, hparams, device)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


def _fused_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float, float, float]:
    beta1, beta2 = group["betas"]
    return (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)


class _FastLaunchChunk(NamedTuple):
    active_idxs: tuple[int, ...]
    states: tuple[dict, ...]
    param_indices: tuple[int, ...]
    view_byte_offs: tuple[int, ...]
    first_elem_off: int
    first_numel: int
    p_base: Tensor
    ea_base: Tensor
    easq_base: Tensor
    static_index: Tensor
    hparams_buf: Tensor
    group_runs: tuple[tuple[int, int, int], ...]
    num_programs: int
    table_size: int
    spec: dict[str, bool]
    grad_aligned: bool
    is_divided: bool
    device: torch.device


class _FastStepPlan(NamedTuple):
    group_signature: tuple[tuple[int, int], ...]
    divided_ids: frozenset[int]
    has_divided: bool
    device: torch.device
    no_grad_params: tuple[Tensor, ...]
    active_params: list[Tensor]
    active_checks: tuple[tuple[Tensor, dict, int, int, int, torch.Size, int], ...]
    all_states: tuple[dict, ...]
    chunks: tuple[_FastLaunchChunk, ...]


def _build_fast_step_plan(optimizer: "AdamWBF16", divided: frozenset[int]) -> _FastStepPlan | None:
    """Build a cached multi-tensor launch plan when every active parameter is a contiguous CUDA bf16 tensor or
    FSDP2 ``DTensor`` local shard with initialized state and bf16 gradient (including ``SR_DIM0_SHARDS_ATTR`` shard
    views, empty rank shards such as FSDP2-sharded 1-element scalars, deferred ``divided`` parameters, and unused
    ``p.grad is None`` parameters). Eliminates ~3 ms/step of Python table building on steady steps."""
    if not optimizer._use_triton:
        return None
    group_sig: list[tuple[int, int]] = []
    no_grad_params: list[Tensor] = []
    active_params: list[Tensor] = []
    active_checks: list[tuple[Tensor, dict, int, int, int, torch.Size, int]] = []
    all_states: list[dict] = []
    grouped: dict[tuple, list[tuple[int, int, dict, int, Tensor, Tensor, Tensor, Tensor, int]]] = defaultdict(list)
    device: torch.device | None = None

    for g_idx, group in enumerate(optimizer.param_groups):
        params = group["params"]
        names = group["param_names"]
        group_sig.append((id(group), len(params)))
        for p, name in zip(params, names, strict=True):
            state = optimizer.state.get(p)
            if not state:
                return None
            all_states.append(state)
            g = p.grad
            if g is None:
                no_grad_params.append(p)
                continue
            if type(p) not in (torch.nn.Parameter, Tensor) and not isinstance(p, DTensor):
                return None
            if type(g) is not Tensor and not isinstance(g, DTensor):
                return None
            p_local = to_local(p)
            g_local = to_local(g)
            ea_local = to_local(state["exp_avg"])
            easq_local = to_local(state["exp_avg_sq"])
            if (
                p_local.dtype != torch.bfloat16
                or not p_local.is_cuda
                or type(p_local) not in (torch.nn.Parameter, Tensor)
                or type(g_local) is not Tensor
                or type(ea_local) is not Tensor
                or type(easq_local) is not Tensor
                or g_local.dtype != torch.bfloat16
                or not (
                    p_local.is_contiguous()
                    and g_local.is_contiguous()
                    and ea_local.is_contiguous()
                    and easq_local.is_contiguous()
                )
                or g_local.shape != p_local.shape
                or ea_local.shape != p_local.shape
                or easq_local.shape != p_local.shape
            ):
                return None
            if device is None:
                device = p_local.device
            elif p_local.device != device:
                return None
            shard_count = int(getattr(p, SR_DIM0_SHARDS_ATTR, 1))
            active_idx = len(active_params)
            active_params.append(p)
            active_checks.append(
                (p, state, p_local.data_ptr(), ea_local.data_ptr(), easq_local.data_ptr(), p_local.shape, shard_count)
            )
            if p_local.numel() == 0:
                continue
            is_divided = id(p) in divided
            pidx = sr_param_index(name)
            base_p_ptr = p_local.data_ptr()
            base_g_ptr = g_local.data_ptr()
            for vp, vg, vea, veasq in sr_shard_views(p, (p_local, g_local, ea_local, easq_local)):
                if not vp.numel():
                    continue
                view_byte_off = vp.data_ptr() - base_p_ptr
                if vg.data_ptr() - base_g_ptr != view_byte_off or view_byte_off % 2:
                    return None
                div = _divisibility((vp, vg, vea, veasq))
                key = (vp.device, vp.dtype, vg.dtype, div, is_divided)
                grouped[key].append((g_idx, active_idx, state, pidx, vp, vg, vea, veasq, view_byte_off))

    if not grouped or device is None:
        return None
    cap = _tensors_per_launch(device)
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    chunks: list[_FastLaunchChunk] = []
    has_divided = False
    for (_, _, _, div, is_divided), items in grouped.items():
        if is_divided:
            has_divided = True
        spec = dict(zip(_DIVISIBILITY_FLAGS, div, strict=True))
        for start in range(0, len(items), cap):
            sub = items[start : start + cap]
            p_base, ea_base, easq_base = sub[0][4], sub[0][6], sub[0][7]
            p_base_ptr, ea_base_ptr, easq_base_ptr = p_base.data_ptr(), ea_base.data_ptr(), easq_base.data_ptr()
            first_progs, numels, p_offs, ea_offs, easq_offs = [], [], [], [], []
            view_byte_offs: list[int] = []
            num_programs = 0
            group_runs: list[tuple[int, int, int]] = []
            for col, (g_idx, _aidx, _st, _pidx, vp, _vg, vea, veasq, vbo) in enumerate(sub):
                n = vp.numel()
                pp, eap, easqp = vp.data_ptr(), vea.data_ptr(), veasq.data_ptr()
                if (pp - p_base_ptr) % 2 or (eap - ea_base_ptr) % 2 or (easqp - easq_base_ptr) % 2:
                    return None
                first_progs.append(num_programs)
                numels.append(n)
                p_offs.append((pp - p_base_ptr) // 2)
                ea_offs.append((eap - ea_base_ptr) // 2)
                easq_offs.append((easqp - easq_base_ptr) // 2)
                view_byte_offs.append(vbo)
                num_programs += (n + per_program - 1) // per_program
                if group_runs and group_runs[-1][0] == g_idx and group_runs[-1][2] == col:
                    group_runs[-1] = (g_idx, group_runs[-1][1], col + 1)
                else:
                    group_runs.append((g_idx, col, col + 1))
            cols = len(sub)
            static_index = torch.zeros((_INDEX_ROWS, cols), dtype=torch.int64)
            static_index[_ROW_FIRST_PROGRAM.value] = torch.tensor(first_progs, dtype=torch.int64)
            static_index[_ROW_NUMEL.value] = torch.tensor(numels, dtype=torch.int64)
            static_index[_ROW_P.value] = torch.tensor(p_offs, dtype=torch.int64)
            static_index[_ROW_EA.value] = torch.tensor(ea_offs, dtype=torch.int64)
            static_index[_ROW_EASQ.value] = torch.tensor(easq_offs, dtype=torch.int64)
            chunks.append(
                _FastLaunchChunk(
                    active_idxs=tuple(x[1] for x in sub),
                    states=tuple(x[2] for x in sub),
                    param_indices=tuple(x[3] for x in sub),
                    view_byte_offs=tuple(view_byte_offs),
                    first_elem_off=view_byte_offs[0] // 2,
                    first_numel=numels[0],
                    p_base=p_base,
                    ea_base=ea_base,
                    easq_base=easq_base,
                    static_index=static_index,
                    hparams_buf=torch.empty((_HPARAM_ROWS, cols), dtype=torch.float32),
                    group_runs=tuple(group_runs),
                    num_programs=num_programs,
                    table_size=cap,
                    spec=spec,
                    grad_aligned=div[2],
                    is_divided=is_divided,
                    device=device,
                )
            )
    return _FastStepPlan(
        group_signature=tuple(group_sig),
        divided_ids=divided,
        has_divided=has_divided,
        device=device,
        no_grad_params=tuple(no_grad_params),
        active_params=active_params,
        active_checks=tuple(active_checks),
        all_states=tuple(all_states),
        chunks=tuple(chunks),
    )


def _try_fast_step(
    optimizer: "AdamWBF16",
    plan: _FastStepPlan,
    grad_scale: Tensor | None,
    divided: frozenset[int],
    divisor: int,
    skip: Tensor | None,
) -> bool:
    """Validate and execute a cached :class:`_FastStepPlan`; returns ``False`` to fall back if anything changed."""
    if divided != plan.divided_ids:
        return False
    groups = optimizer.param_groups
    if len(groups) != len(plan.group_signature):
        return False
    for g, (gid, glen) in zip(groups, plan.group_signature, strict=True):
        if id(g) != gid or len(g["params"]) != glen:
            return False

    # Validate every parameter and chunk before mutating any state["step"] so a fallback leaves state untouched.
    for p in plan.no_grad_params:
        if p.grad is not None:
            return False
    local_grads: list[Tensor] = []
    for p, st, pp, eap, easqp, shape, shards in plan.active_checks:
        g = p.grad
        if g is None or (type(g) is not Tensor and not isinstance(g, DTensor)):
            return False
        p_local = to_local(p)
        g_local = to_local(g)
        ea_local = to_local(st["exp_avg"])
        easq_local = to_local(st["exp_avg_sq"])
        if (
            type(g_local) is not Tensor
            or g_local.dtype != torch.bfloat16
            or not g_local.is_contiguous()
            or g_local.shape != shape
            or p_local.data_ptr() != pp
            or ea_local.data_ptr() != eap
            or easq_local.data_ptr() != easqp
            or int(getattr(p, SR_DIM0_SHARDS_ATTR, 1)) != shards
        ):
            return False
        local_grads.append(g_local)

    chunk_grad_offs: list[list[int]] = []
    for chunk in plan.chunks:
        g_base_ptr = 0
        g_offs: list[int] = []
        want_aligned = chunk.grad_aligned
        for idx, (a_idx, vbo) in enumerate(zip(chunk.active_idxs, chunk.view_byte_offs, strict=True)):
            gp = local_grads[a_idx].data_ptr() + vbo
            if ((gp & 15) == 0) != want_aligned:
                return False
            if idx == 0:
                g_base_ptr = gp
                g_offs.append(0)
            else:
                diff = gp - g_base_ptr
                if diff & 1:
                    return False
                g_offs.append(diff >> 1)
        chunk_grad_offs.append(g_offs)

    # All validated: advance step counters once per parameter, fill seeds/grad_offs/hparams, stage & launch.
    for st in plan.all_states:
        st["step"] += 1

    divided_scale: Tensor | None = None
    if plan.has_divided:
        unscaled = torch.ones((), dtype=torch.float32, device=plan.device)
        divided_scale = (grad_scale if grad_scale is not None else unscaled) * (1.0 / divisor)

    hparams_cache: dict[tuple[int, int], Tensor] = {}
    for chunk, g_offs in zip(plan.chunks, chunk_grad_offs, strict=True):
        steps = [st["step"] for st in chunk.states]
        seeds = [sr_seed_pair(_SR_KEY, s, pidx)[0] for s, pidx in zip(steps, chunk.param_indices, strict=True)]
        chunk.static_index[_ROW_SEED.value] = torch.tensor(seeds, dtype=torch.int64)
        chunk.static_index[_ROW_GRAD.value] = torch.tensor(g_offs, dtype=torch.int64)
        hbuf = chunk.hparams_buf
        for g_idx, c0, c1 in chunk.group_runs:
            s0 = steps[c0]
            if all(steps[c] == s0 for c in range(c0 + 1, c1)):
                hkey = (g_idx, s0)
                col_vec = hparams_cache.get(hkey)
                if col_vec is None:
                    col_vec = torch.tensor(_fused_hparams(groups[g_idx], s0), dtype=torch.float32).unsqueeze(1)
                    hparams_cache[hkey] = col_vec
                hbuf[:, c0:c1] = col_vec
            else:
                for c in range(c0, c1):
                    hbuf[:, c] = torch.tensor(_fused_hparams(groups[g_idx], steps[c]), dtype=torch.float32)
        dev_index, dev_hparams = _stage_launch_tables(chunk.static_index, hbuf, chunk.device)
        g0 = local_grads[chunk.active_idxs[0]]
        g_base = g0 if chunk.first_elem_off == 0 else g0.view(-1).narrow(0, chunk.first_elem_off, chunk.first_numel)
        param_scale = divided_scale if chunk.is_divided else grad_scale
        _launch_fused_tensors(
            chunk.p_base,
            g_base,
            chunk.ea_base,
            chunk.easq_base,
            len(g_offs),
            dev_index,
            dev_hparams,
            chunk.num_programs,
            param_scale,
            skip,
            chunk.table_size,
            chunk.spec,
        )
    torch.autograd.graph.increment_version(plan.active_params)
    return True


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        # (ids of the parameters, divisor) of a divide deferred into the next step.
        self._grad_divide: tuple[frozenset[int], int] | None = None
        self._fast_plan: _FastStepPlan | None = None

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_grad_divide(self, params: Iterable[Tensor], divisor: int) -> None:
        """Divide the gradients of ``params`` by ``divisor`` inside the next :meth:`step`, on top of any deferred scale,
        instead of a ``grad.div_`` pass over them first. ``divisor`` is a power of two, so their scale becomes
        ``scale / divisor`` and every rounding lands where the in-place divide puts it: the step matches
        divide-then-step bit for bit, short of a gradient the divide would round into the dtype's subnormals."""
        if divisor < 1 or divisor & (divisor - 1):
            raise ValueError(f"a deferred gradient divide takes a power of two, got {divisor}")
        self._grad_divide = (frozenset(id(p) for p in params), divisor)

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale or divide deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._grad_divide = None
        super().zero_grad(set_to_none=set_to_none)

    def _fuses(self, p: Tensor) -> bool:
        return p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        (divided, divisor), self._grad_divide = self._grad_divide or (frozenset(), 1), None
        divided_scale: Tensor | None = None
        skip = self._take_step_skip(self.param_groups)
        if self._fast_plan is not None:
            if _try_fast_step(self, self._fast_plan, grad_scale, divided, divisor, skip):
                return loss
            self._fast_plan = None
        elif self._use_triton and torch.cuda.is_available():
            plan = _build_fast_step_plan(self, divided)
            if plan is not None:
                self._fast_plan = plan
                if _try_fast_step(self, plan, grad_scale, divided, divisor, skip):
                    return loss
                self._fast_plan = None
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest. Divided gradients
        # launch apart, as a launch takes one scale.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        launch_scales: dict[tuple, Tensor | None] = {}
        fused_params = []
        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            hparams_by_step: dict[int, tuple[float, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                if p.grad is None:
                    continue
                is_divided = id(p) in divided
                param_scale = grad_scale
                if is_divided:
                    if divided_scale is None:
                        unscaled = torch.ones((), dtype=torch.float32, device=p.grad.device)
                        divided_scale = (grad_scale if grad_scale is not None else unscaled) * (1.0 / divisor)
                    param_scale = divided_scale

                if self._fuses(p):
                    fused_params.append(p)
                    hparams = hparams_by_step.get(state["step"])
                    if hparams is None:
                        hparams = hparams_by_step[state["step"]] = _fused_hparams(group, state["step"])
                    for tensors in sr_shard_views(p, _local_tensors(p, state)):
                        update = _fused_update(p, name, state, group, tensors, hparams)
                        if not update.tensors[0].numel():
                            continue
                        key = (update.group_key, is_divided)
                        launch_scales[key] = param_scale
                        launch = pending[key]
                        launch.append(update)
                        if len(launch) == _tensors_per_launch(update.tensors[0].device):
                            _fused_adam_bf16_step(launch, param_scale, skip)
                            launch.clear()
                    continue
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    seeds = sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name))
                    views = sr_shard_views(p, (p, p.grad, state["exp_avg"], state["exp_avg_sq"]))
                    for p_view, grad_view, exp_avg_view, exp_avg_sq_view in views:
                        _eager_adam_bf16_step(
                            p_view,
                            grad_view,
                            exp_avg_view,
                            exp_avg_sq_view,
                            step_size,
                            bc2_sqrt,
                            eps,
                            wd_factor,
                            beta1,
                            beta2,
                            seeds,
                            param_scale,
                            skip,
                        )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), param_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for key, launch in pending.items():
            if launch:
                _fused_adam_bf16_step(launch, launch_scales[key], skip)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
