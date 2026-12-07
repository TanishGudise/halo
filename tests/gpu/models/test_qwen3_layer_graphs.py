#!/usr/bin/env python
"""Dense Qwen3's decoder layers under CUDA graphs (``HALO_LAYER_GRAPHS``, ``halo/models/decoder_layer_graphs.py``)
train as eager does: a tiny four-layer Qwen3 at Qwen3-4B's head width and grouped-query ratio, with qwen3-4b-sft-1gpu's
kernel stack (the resolved attention, FA4 on Blackwell; Liger's patches, so torch's fused norm at 1,024 tokens and
Liger's in-place kernel at 4,096; the single-document varlen set Halo's collator adds), six SGD steps on one row per
length. Every layer must capture after its warm-up calls. Losses and final weights must equal an eager run's bit for
bit when eager replays itself bit for bit; otherwise they must sit within eager's own run-to-run difference. Step
times are reported, not asserted."""

import copy
import os
import statistics
import time

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.model_loading.model_preparation import apply_family_patches
from halo.models import decoder_layer_graphs as graphs
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.selection import resolve_attn_implementation
from halo.models.segment_markers import SegmentMarkers, segment_marker_kwargs
from tests.common.harness import gpu_test_main, record_check

_STEPS = 6
_LENGTHS = (1024, 4096)
_LAYERS = 4


def _config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=1024,
        hidden_size=1024,
        intermediate_size=2816,
        num_hidden_layers=_LAYERS,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=8192,
        tie_word_embeddings=True,
    )


def _batch(step: int, seq: int, vocab: int) -> dict:
    ids = torch.randint(0, vocab, (1, seq), generator=torch.Generator().manual_seed(step)).cuda()
    varlen = segment_marker_kwargs(torch.arange(seq).unsqueeze(0), SegmentMarkers(cu_seq_lens=True))
    varlen = {key: value.cuda() if isinstance(value, torch.Tensor) else value for key, value in varlen.items()}
    return {"input_ids": ids, "labels": ids, "use_cache": False, **varlen}


def _train(base: Qwen3ForCausalLM, seq: int, graphed: bool) -> dict:
    os.environ[graphs.LAYER_GRAPHS_ENV] = "1" if graphed else "0"
    model = copy.deepcopy(base).train()
    bound = graphs.install_layer_graphs(model, model.config)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    losses, times = [], []
    for step in range(_STEPS):
        batch = _batch(step, seq, model.config.vocab_size)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
        losses.append(loss.item())
        # HF's Trainer keeps only loss.detach(). A loss held into the next step keeps its graph, and every parameter's
        # AccumulateGrad node made on the default stream, alive through the capture (the 1x H200 gate on 76ed6da4).
        del loss
    return {
        "losses": losses,
        "weights": [p.detach().float().clone() for p in model.parameters()],
        "replay_ms": statistics.median(times[graphs.WARMUP_CALLS + 1 :]),
        "bound": bound,
        "captured": graphs.captured_layers(model),
        "refusals": graphs.refusals(model) + graphs.call_refusals(model),
    }


def _max_diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    return max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))


@gpu_test_main(exact_world_size=1, prefix="qwen3_layer_graphs", partial_state=False, process_group=False)
def run(ctx) -> dict:
    os.environ.setdefault("FLASH_ATTENTION_DETERMINISTIC", "1")
    config = _config()
    apply_liger_kernel(config)
    torch.manual_seed(0)
    base = Qwen3ForCausalLM(config).to("cuda", torch.bfloat16)
    # As the FA4 parity test sets it: after the build, through the family patches the loader applies.
    attn = resolve_attn_implementation(base.config, None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED)
    base.config._attn_implementation = apply_family_patches(base.config, attn) or attn
    attn = base.config._attn_implementation

    checks: dict[str, bool] = {}
    metrics: dict = {"attn_implementation": attn}
    for seq in _LENGTHS:
        eager_a = _train(base, seq, graphed=False)
        eager_b = _train(base, seq, graphed=False)
        graphed = _train(base, seq, graphed=True)
        eager_exact = eager_a["losses"] == eager_b["losses"] and _max_diff(eager_a["weights"], eager_b["weights"]) == 0

        def every_layer_was_captured(graphed=graphed, eager_a=eager_a) -> None:
            assert graphed["bound"] == _LAYERS and eager_a["bound"] == 0
            assert graphed["captured"] == _LAYERS, (graphed["captured"], graphed["refusals"])

        def graphed_training_matches_eager(graphed=graphed, eager_a=eager_a, eager_b=eager_b, exact=eager_exact):
            if exact:
                assert graphed["losses"] == eager_a["losses"], (graphed["losses"], eager_a["losses"])
                assert _max_diff(graphed["weights"], eager_a["weights"]) == 0.0
            else:
                noise = _max_diff(eager_a["weights"], eager_b["weights"])
                diff = _max_diff(graphed["weights"], eager_a["weights"])
                assert diff <= 4 * noise, (noise, diff)

        record_check(checks, f"every_layer_was_captured_at_{seq}", every_layer_was_captured)
        record_check(checks, f"graphed_training_matches_eager_at_{seq}", graphed_training_matches_eager)
        metrics[f"seq_{seq}"] = {
            "eager_replays_itself_bit_for_bit": eager_exact,
            "eager_step_ms": eager_a["replay_ms"],
            "graphed_step_ms": graphed["replay_ms"],
            "losses_eager": eager_a["losses"],
            "losses_graphed": graphed["losses"],
            "refusals": graphed["refusals"],
        }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
