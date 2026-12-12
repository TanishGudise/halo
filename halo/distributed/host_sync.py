"""Cross-rank agreement on flags the host already holds, over a gloo group mirroring a device group's ranks, so it waits
on the peers alone and never on the GPU. A device all-reduce of host flags pays a host-to-device copy and a read back
that drains the stream: mid-backward, everything queued ahead of it finishes before the host launches anything more."""

from __future__ import annotations

import torch
import torch.distributed as dist

from halo.env import env_flag

# ``HALO_CACHED_TAIL_SYNC=0`` agrees host flags on the device again and walks the model afresh in the step's tail.
CACHED_TAIL_SYNC = env_flag("HALO_CACHED_TAIL_SYNC", True)
# ``HALO_DEFER_EXPERT_DIVIDE=0`` keeps the single-EP-group expert divide as its own pass over the expert gradients.
DEFER_EXPERT_DIVIDE_ENV = "HALO_DEFER_EXPERT_DIVIDE"
DEFER_EXPERT_DIVIDE = env_flag(DEFER_EXPERT_DIVIDE_ENV, True)
ASYNC_GRAD_NORM_OVERLAP_ENV = "HALO_ASYNC_GRAD_NORM_OVERLAP"


def async_grad_norm_overlap_enabled() -> bool:
    """Whether ``HALO_ASYNC_GRAD_NORM_OVERLAP`` launches single-EP-group expert grad-norm on a side stream
    as soon as expert parameters finish backward, overlapping it with final FSDP2 reduce-scatters."""
    return env_flag(ASYNC_GRAD_NORM_OVERLAP_ENV, True)


# Each device group's gloo mirror, made the first time its ranks agree on something.
_MIRRORS: dict[dist.ProcessGroup, dist.ProcessGroup] = {}


def host_group(group: dist.ProcessGroup | None) -> dist.ProcessGroup:
    """``group`` itself on gloo, else a gloo group over the same ranks. Made under local synchronization, so only
    ``group``'s ranks take part: every caller is a collective over ``group``, which its ranks reach in one order."""
    resolved = dist.group.WORLD if group is None else group
    if dist.get_backend(resolved) == dist.Backend.GLOO:
        return resolved
    mirror = _MIRRORS.get(resolved)
    if mirror is None:
        ranks = dist.get_process_group_ranks(resolved)
        mirror = dist.new_group(ranks=ranks, backend=dist.Backend.GLOO, use_local_synchronization=True)
        _MIRRORS[resolved] = mirror
    return mirror


def host_flags_max(flags: list[bool], groups: list[dist.ProcessGroup]) -> list[bool]:
    """COLLECTIVE over each of ``groups`` in turn: each flag ORed over their ranks, as a uint8 MAX all-reduce on the
    device would give it."""
    present = torch.tensor(flags, dtype=torch.uint8)
    for group in groups:
        dist.all_reduce(present, op=dist.ReduceOp.MAX, group=host_group(group))
    return [bool(flag) for flag in present.tolist()]
