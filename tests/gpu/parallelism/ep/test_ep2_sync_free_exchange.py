#!/usr/bin/env python
"""The sync-free two-rank expert exchange (``HALO_EP2_SYNC_FREE``) against DeepEP on a tiny Gemma 4 under EP=2: one
training step from the same weights and batch, loss and every gradient compared (how many tensors match bit for bit,
the worst relative difference and cosine), and one EP layer captured whole with ``make_graphed_callables`` on the
static exchange, its replay compared with the eager call bit for bit. The capture is what makes the exchange worth
having: a CUDA graph over a layer whose all-gather and reduce-scatter are NCCL collectives."""

import copy
import os

import torch
import torch.nn as nn

from halo.distributed.expert_parallel import sync_free_ep2
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.model_preparation import apply_family_patches
from tests.common.ep_reference import random_token_batch, sweep_ep_grads
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim
from tests.common.rank_log import log_all
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH, SEQ = 1, 256
# Grads through two exchanges that add the same bf16 partials in the same order agree closely; a cosine floor
# catches a wrong reduction or an unmasked grouped-GEMM tail (Gate A2: -0.73), not a rounding.
GRAD_COS_MIN = 0.9999


class _Layer(nn.Module):
    """An EP layer as make_graphed_callables takes it: no hooks of its own, the layer's parameters."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        object.__setattr__(self, "_layer", layer)

    def parameters(self, recurse: bool = True):
        return self._layer.parameters()

    def buffers(self, recurse: bool = True):
        return iter(())

    def forward(self, hidden, top_k_index, top_k_weights):
        return self._layer(hidden, top_k_index, top_k_weights)


def _step(model: nn.Module, input_ids, labels) -> float:
    model.train()
    out = model(input_ids=input_ids, labels=labels)
    out.loss.backward()
    sweep_ep_grads(model)
    return out.loss.item()


@gpu_test_main(exact_world_size=2, prefix="ep2_sync_free")
def run(ctx) -> dict:
    pc = ParallelismConfig(ep_size=2)
    torch.manual_seed(SEED)
    base = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).to(ctx.device, torch.bfloat16)
    apply_family_patches(base.config, None)
    deepep = apply_ep_layers(copy.deepcopy(base), pc.ep_config())
    static = apply_ep_layers(copy.deepcopy(base), pc.ep_config())
    vocab = base.get_input_embeddings().num_embeddings
    input_ids, labels = random_token_batch(vocab, BATCH, SEQ, ctx.device, seed=SEED)

    os.environ[sync_free_ep2.EP2_SYNC_FREE_ENV] = "0"
    deepep_loss = _step(deepep, input_ids, labels)
    os.environ[sync_free_ep2.EP2_SYNC_FREE_ENV] = "1"
    static_layers = [layer for _, layer in named_ep_layers(static)]
    takes = all(layer.takes_sync_free_exchange() for layer in static_layers)
    captured_inputs = []
    handle = static_layers[0].register_forward_pre_hook(
        lambda module, args: captured_inputs.append(tuple(a.detach().clone() for a in args))
    )
    static_loss = _step(static, input_ids, labels)
    handle.remove()

    exact = coses = 0
    worst_cos, worst_rel = 1.0, 0.0
    differing = []
    for (name, a), (_, b) in zip(deepep.named_parameters(), static.named_parameters(), strict=True):
        if a.grad is None or b.grad is None:
            continue
        coses += 1
        if torch.equal(a.grad, b.grad):
            exact += 1
            continue
        # An expert no token reached has a zero gradient under both exchanges; zero under only one points nowhere.
        cos = 1.0
        if a.grad.any() and b.grad.any():
            cos = cos_sim(a.grad.float(), b.grad.float(), label=name)
        elif a.grad.any() or b.grad.any():
            cos = 0.0
        scale = float(a.grad.float().abs().max()) or 1.0
        rel = float((a.grad.float() - b.grad.float()).abs().max()) / scale
        worst_cos, worst_rel = min(worst_cos, cos), max(worst_rel, rel)
        differing.append((name, cos, rel))
    # Every gradient that is not bit-exact, by name, so a failing run says where the exchanges part.
    for name, cos, rel in sorted(differing, key=lambda item: item[1]):
        log_all(f"grad differs from DeepEP: {name} cos={cos:.6f} rel={rel:.3e}")

    # One EP layer captured whole on the static exchange, then replayed on the inputs it saw in the step.
    layer = static_layers[0]
    hidden, top_k_index, top_k_weights = captured_inputs[0]
    eager = layer(hidden, top_k_index, top_k_weights).detach().clone()
    graphed = torch.cuda.make_graphed_callables(
        _Layer(layer), (hidden.clone().requires_grad_(), top_k_index.clone(), top_k_weights.clone().requires_grad_())
    )
    replay = graphed(hidden.clone().requires_grad_(), top_k_index.clone(), top_k_weights.clone().requires_grad_())

    checks: dict[str, bool] = {}

    def every_layer_takes_the_static_exchange() -> None:
        assert takes, "an EP layer under HALO_EP2_SYNC_FREE=1 still dispatched through DeepEP"

    def the_loss_matches_deepep() -> None:
        assert abs(static_loss - deepep_loss) <= 1e-3 * max(1.0, abs(deepep_loss)), (static_loss, deepep_loss)

    def every_gradient_points_the_same_way() -> None:
        assert worst_cos >= GRAD_COS_MIN, worst_cos

    def the_captured_layer_replays_the_eager_call() -> None:
        assert torch.equal(replay.detach(), eager), float((replay.detach() - eager).abs().max())

    record_check(checks, "every_layer_takes_the_static_exchange", every_layer_takes_the_static_exchange)
    record_check(checks, "the_loss_matches_deepep", the_loss_matches_deepep)
    record_check(checks, "every_gradient_points_the_same_way", every_gradient_points_the_same_way)
    record_check(checks, "the_captured_layer_replays_the_eager_call", the_captured_layer_replays_the_eager_call)
    metrics = {
        "deepep_loss": deepep_loss,
        "static_loss": static_loss,
        "loss_bit_exact": static_loss == deepep_loss,
        "grads_bit_exact": f"{exact}/{coses}",
        "grads_differing": [f"{name} cos={cos:.6f} rel={rel:.3e}" for name, cos, rel in differing],
        "worst_grad_cos": worst_cos,
        "worst_grad_rel": worst_rel,
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
