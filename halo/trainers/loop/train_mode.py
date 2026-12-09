"""Skip the trainer's per-step ``model.train()`` when it would change nothing: transformers calls it at every step's
start, and on Inkling-2-Mini with its LoRA it walks 2,700 modules (about 2.3-3 ms) while the GPU waits on the step
before. A read-only walk (about 0.3 ms) proves the call a no-op."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch.nn as nn
from transformers import PreTrainedModel

# train() overrides whose only effect beyond torch's is on a change of mode.
_ON_CHANGE_ONLY_TRAIN = frozenset({nn.Module.train, PreTrainedModel.train})


def train_call_is_noop(model: nn.Module, mode: bool = True) -> bool:
    """Whether ``model.train(mode)`` would leave every module as it is and run no side effect."""
    stack: list[nn.Module] = [model]
    while stack:
        module = stack.pop()
        if module.training is not mode or type(module).train not in _ON_CHANGE_ONLY_TRAIN:
            return False
        stack.extend(child for child in module._modules.values() if child is not None)
    return True


@contextlib.contextmanager
def skipping_noop_train(model: nn.Module) -> Iterator[None]:
    """Inside, ``model.train()`` returns the model at once when :func:`train_call_is_noop` held on entry; any other
    call (``train(False)``, ``eval()``) runs as usual. Outside, nothing changes."""
    if not isinstance(model, nn.Module) or "train" in vars(model) or not train_call_is_noop(model, True):
        yield
        return

    def train(mode: bool = True) -> nn.Module:
        return model if mode else type(model).train(model, mode)

    model.train = train
    try:
        yield
    finally:
        del model.train
