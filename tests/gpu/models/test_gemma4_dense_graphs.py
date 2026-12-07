#!/usr/bin/env python
"""Gemma 4's dense decoder segments under CUDA graphs (``HALO_GEMMA4_DENSE_GRAPHS``) train as eager does: a tiny
two-layer Gemma 4 (a sliding layer at head width 256 and a ``k_eq_v`` global layer at 512, the 26B-A4B widths) with
the row's patches (fused layer and attention forwards, fused rotary, Triton RMSNorm, ``sdpa_flex_sliding``), six SGD
steps on 512 tokens. Each layer captures segment ``a`` after its warm-up calls (segment ``b`` runs eager). Losses and final weights
must equal an eager run's bit for bit when eager replays itself bit for bit; otherwise they must sit within eager's
own run-to-run difference. Step times are reported, not asserted."""

import os
import time

import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

from halo.kernels.rotate_half_rotary import install_gemma4_fused_rotary
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention
from halo.models.families import gemma4_dense_graphs as graphs
from halo.models.families.gemma4 import apply_gemma4_model_policies, apply_gemma4_patches
from tests.common.harness import gpu_test_main, record_check

_STEPS = 6
_SEQ = 512


def _config() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        vocab_size=512,
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=128,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        max_position_embeddings=4096,
    )


def _train(graphed: bool) -> tuple[list[float], list[torch.Tensor], list[float], int]:
    os.environ[graphs.DENSE_GRAPHS_ENV] = "1" if graphed else "0"
    cfg = _config()
    cfg._attn_implementation = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(cfg).to("cuda", torch.bfloat16).train()
    apply_gemma4_model_policies(model, cfg)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    losses, times = [], []
    for step in range(_STEPS):
        ids = torch.randint(0, cfg.vocab_size, (1, _SEQ), generator=torch.Generator().manual_seed(step)).cuda()
        torch.cuda.synchronize()
        start = time.perf_counter()
        # As the trainer runs it: TRL passes use_cache=False, else Gemma 4 builds a DynamicCache every layer refuses.
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
        losses.append(loss.item())
        # As HF's Trainer does (it returns loss.detach()): a loss kept into the next step keeps its graph, and every
        # parameter's AccumulateGrad node made on the default stream, alive through that step's capture.
        del loss
    weights = [p.detach().float().clone() for p in model.parameters()]
    return losses, weights, times, graphs.captured_segments(model)


def _max_diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    return max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))


@gpu_test_main(exact_world_size=1, prefix="gemma4_dense_graphs", partial_state=False, process_group=False)
def run(ctx) -> dict:
    os.environ.setdefault("FLASH_ATTENTION_DETERMINISTIC", "1")
    apply_gemma4_patches()
    install_gemma4_fused_rotary()
    eager_a = _train(graphed=False)
    eager_b = _train(graphed=False)
    graphed = _train(graphed=True)
    eager_exact = eager_a[0] == eager_b[0] and _max_diff(eager_a[1], eager_b[1]) == 0.0
    checks: dict[str, bool] = {}

    def every_segment_was_captured() -> None:
        assert graphed[3] == 2, f"{graphed[3]} segment graphs, expected segment a of each of 2 layers"
        assert eager_a[3] == 0

    def graphed_training_matches_eager() -> None:
        if eager_exact:
            assert graphed[0] == eager_a[0], (graphed[0], eager_a[0])
            assert _max_diff(graphed[1], eager_a[1]) == 0.0
        else:
            noise = _max_diff(eager_a[1], eager_b[1])
            assert _max_diff(graphed[1], eager_a[1]) <= 4 * noise, (noise, _max_diff(graphed[1], eager_a[1]))

    record_check(checks, "every_segment_was_captured", every_segment_was_captured)
    record_check(checks, "graphed_training_matches_eager", graphed_training_matches_eager)
    replay = slice(graphs.WARMUP_CALLS + 1, None)
    metrics = {
        "eager_replays_itself_bit_for_bit": eager_exact,
        "eager_step_ms": sum(eager_a[2][replay]) / len(eager_a[2][replay]),
        "graphed_step_ms": sum(graphed[2][replay]) / len(graphed[2][replay]),
        "losses_eager": eager_a[0],
        "losses_graphed": graphed[0],
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
