"""The trainer's parameter walk for the per-step tail (grad sweep, clip), without the unwrap and module-tree walk it
costs each time."""

import torch.nn as nn

from halo.distributed.host_sync import CACHED_TAIL_SYNC


def live_named_parameters(trainer) -> list[tuple[str, nn.Parameter]]:
    """``trainer._top_level_model().named_parameters()``, read off the ``(module, key)`` slots that walk visits, kept
    per model object: each step reads whatever parameter each slot holds then (FSDP2 swaps them), dropping a ``None``
    and a repeat as the walk does, without unwrapping the model and walking its tree again. The tree is fixed once
    steps run, as the trainer's id caches already take it; a new model object rebuilds the slots."""
    model = getattr(trainer, "model", None)
    cached = getattr(trainer, "_tail_param_slots", None)
    if not CACHED_TAIL_SYNC:
        return list(trainer._top_level_model().named_parameters())
    if cached is None or cached[0] is not model:
        top = trainer._top_level_model()
        if not isinstance(top, nn.Module):
            # No module tree to keep slots of: whatever it is answers ``named_parameters()`` itself.
            return list(top.named_parameters())
        slots = [
            (f"{prefix}.{key}" if prefix else key, module, key)
            for prefix, module in top.named_modules()
            for key in module._parameters
        ]
        cached = (model, slots)
        trainer._tail_param_slots = cached
    seen: set[int] = set()
    named = []
    for name, module, key in cached[1]:
        param = module._parameters.get(key)
        if param is None or id(param) in seen:
            continue
        seen.add(id(param))
        named.append((name, param))
    return named
