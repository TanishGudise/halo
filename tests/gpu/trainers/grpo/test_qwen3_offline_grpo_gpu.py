#!/usr/bin/env python
"""Offline GRPO on Qwen3-4B, one GPU, as qwen3-4b-offline-grpo-1gpu runs it (Liger's patches, the resolved attention,
non-reentrant checkpointing, DAPO over the prob-weighted objective): packed scoring (``completion_packing``) and the
checkpointing budget (``budgeted_checkpointing``) against the padded, fully checkpointed scorer they replace.

Checks: an uncheckpointed layer costs no more per token than the budget prices it; the budget's step lands on full
checkpointing's bits when the padded scorer replays itself bit for bit (otherwise within its run-to-run difference);
over ten AdamW steps at the row's learning rate, packed scoring's step-1 loss sits within 1% of the padded scorer's and
its mean loss from step 2 within the larger of 0.5% and four times the padded scorer's own run-to-run difference, the
kit's two loss checks. Step times at batch 8 and batch 1 are reported, not asserted."""

import statistics
import time
import types

import torch
from transformers import AutoConfig, Qwen3ForCausalLM

from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.model_loading.model_preparation import apply_family_patches
from halo.models import decoder_layer_graphs as graphs
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.selection import resolve_attn_implementation
from halo.models.budgeted_checkpointing import layer_saved_bytes_per_token
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.completion_packing import ONE_ROW_BUCKETS, pack_completion_rows
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.harness import gpu_test_main, record_check

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MAX_COMPLETION_LENGTH = 6144
LEARNING_RATE = 5e-6
STEPS = 10
GROUP = 4
GIB = 2**30


def _batch(step: int, rows: int, vocab: int) -> dict:
    """Collator-shaped: prompts of 40 to 512 tokens left-padded, completions of 30 to 1,083 right-padded (the row's
    caps and its data's longest completion), group-normalized advantages."""
    g = torch.Generator().manual_seed(1000 + step)
    prompts = torch.randint(40, 513, (rows,), generator=g).tolist()
    completions = torch.randint(30, 1084, (rows,), generator=g).tolist()
    width = max(completions)
    ids = torch.zeros(rows, max(prompts) + width, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, (p, c) in enumerate(zip(prompts, completions, strict=True)):
        start = ids.size(1) - width - p
        ids[i, start : start + p + c] = torch.randint(0, vocab, (p + c,), generator=g)
        mask[i, start : start + p + c] = 1
    rewards = torch.randn(rows, generator=g)
    if rows >= GROUP:
        grouped = rewards.view(-1, GROUP)
        rewards = ((grouped - grouped.mean(1, keepdim=True)) / grouped.std(1, keepdim=True)).flatten()
    return {"ids": ids.cuda(), "mask": mask.cuda(), "width": width, "advantages": rewards.cuda()}


def _scorer(*, packs: bool, budget: bool, pads: bool = False):
    me = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    me._use_chunked_grpo_logprobs = False
    me._pp_runner = None
    me._packs_completion_rows = packs
    me._pads_one_row = pads
    me._one_row_buckets_captured = False
    me._checkpoint_budget = False if budget else None
    me.accelerator = types.SimpleNamespace(unwrap_model=lambda model: model)
    me.args = types.SimpleNamespace(
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        gradient_checkpointing_plan="off",
        torch_compile=False,
    )
    return me


def _loss(scorer, model, batch):
    logps = OfflineGRPOTrainer._get_per_token_logps(scorer, model, batch["ids"], batch["mask"], batch["width"])
    per_token, _ = offline_token_objective(
        logps, logps, batch["advantages"], policy_gradient_formulation="prob_weighted"
    )
    rows = batch["ids"].size(0)
    group = torch.full((rows,), min(GROUP, rows), device="cuda")
    completion_mask = batch["mask"][:, -batch["width"] :]
    return offline_loss(
        per_token, completion_mask, group, loss_type="dapo", max_completion_length=MAX_COMPLETION_LENGTH
    )


def _train(model, initial, *, packs: bool, budget: bool, rows: int, steps: int = STEPS, pads: bool = False) -> dict:
    model.load_state_dict(initial)
    scorer = _scorer(packs=packs, budget=budget, pads=pads)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0, foreach=True)
    torch.cuda.reset_peak_memory_stats()
    losses, times = [], []
    for step in range(steps):
        batch = _batch(step, rows, model.config.vocab_size)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = _loss(scorer, model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
        losses.append(loss.item())
        del loss
    del optimizer
    return {
        "losses": losses,
        "step_ms": statistics.median(times[2:]),
        "first_step_ms": times[0],
        "peak_gib": torch.cuda.max_memory_allocated() / GIB,
        "budget": scorer._checkpoint_budget,
    }


def _one_step_grads(model, initial, *, budget: bool) -> tuple[float, list[torch.Tensor]]:
    model.load_state_dict(initial)
    loss = _loss(_scorer(packs=False, budget=budget), model, _batch(0, 8, model.config.vocab_size))
    loss.backward()
    grads = [p.grad.detach().clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    return loss.item(), grads


def _measured_layer_bytes(model) -> float:
    """Per token and layer: allocated after a packed batch-8 forward with every layer uncheckpointed, less with every
    layer checkpointed (whose input stays saved), over the tokens and layers."""
    batch = _batch(0, 8, model.config.vocab_size)
    packed = pack_completion_rows(batch["ids"], batch["mask"], batch["width"])
    layers = model.model.layers
    after = {}
    for checkpointed in (True, False):
        for layer in layers:
            layer.gradient_checkpointing = checkpointed
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        hidden = model.model(
            input_ids=packed.input_ids, position_ids=packed.position_ids, use_cache=False, **packed.varlen
        ).last_hidden_state
        after[checkpointed] = torch.cuda.memory_allocated() - before
        del hidden
    for layer in layers:
        layer.gradient_checkpointing = True
    return (after[False] - after[True]) / (packed.tokens * len(layers))


@gpu_test_main(exact_world_size=1, prefix="qwen3_offline_grpo", partial_state=False, process_group=False)
def run(ctx) -> dict:
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    apply_liger_kernel(config)
    model = Qwen3ForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda()
    attn = resolve_attn_implementation(model.config, None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED)
    model.config._attn_implementation = apply_family_patches(model.config, attn) or attn
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    initial = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

    checks: dict[str, bool] = {}
    metrics: dict = {"attn_implementation": model.config._attn_implementation}

    priced = layer_saved_bytes_per_token(model.config)
    measured = _measured_layer_bytes(model)
    metrics["layer_bytes_per_token"] = {"priced": priced, "measured": measured}

    def the_price_covers_the_measured_layer() -> None:
        assert measured <= priced, (measured, priced)

    record_check(checks, "the_price_covers_the_measured_layer", the_price_covers_the_measured_layer)

    full_a, full_b = (_one_step_grads(model, initial, budget=False) for _ in range(2))
    budgeted = _one_step_grads(model, initial, budget=True)
    noise = max(float((a - b).abs().max()) for a, b in zip(full_a[1], full_b[1], strict=True))
    diff = max(float((a - b).abs().max()) for a, b in zip(budgeted[1], full_a[1], strict=True))
    full_exact = full_a[0] == full_b[0] and noise == 0.0
    losses = (budgeted[0], full_a[0])
    del full_a, full_b, budgeted

    def the_budgets_step_matches_full_checkpointing() -> None:
        if full_exact:
            assert losses[0] == losses[1] and diff == 0.0, (losses, diff)
        else:
            assert diff <= 4 * noise, (diff, noise)

    record_check(checks, "the_budgets_step_matches_full_checkpointing", the_budgets_step_matches_full_checkpointing)
    metrics["one_step"] = {
        "full_replays_itself_bit_for_bit": full_exact,
        "grad_noise": noise,
        "budget_grad_diff": diff,
    }

    padded_a = _train(model, initial, packs=False, budget=False, rows=8)
    padded_b = _train(model, initial, packs=False, budget=False, rows=8)
    budget_only = _train(model, initial, packs=False, budget=True, rows=8)
    packed = _train(model, initial, packs=True, budget=True, rows=8)
    budget = packed["budget"]

    def packed_losses_stay_inside_the_kit_tolerances() -> None:
        base, head, other = padded_a["losses"], packed["losses"], padded_b["losses"]
        assert abs(head[0] - base[0]) <= 0.01 * abs(base[0]), (head[0], base[0])
        base_mean, head_mean = statistics.fmean(base[1:]), statistics.fmean(head[1:])
        noise = abs(statistics.fmean(other[1:]) - base_mean)
        allowed = max(0.005 * abs(base_mean), 4 * noise)
        assert abs(head_mean - base_mean) <= allowed, (head_mean, base_mean, allowed)

    def the_budgets_peak_stays_inside_it() -> None:
        assert budget is not None
        assert packed["peak_gib"] * GIB <= budget.budget_bytes, (packed["peak_gib"], budget.budget_bytes / GIB)

    record_check(checks, "packed_losses_stay_inside_the_kit_tolerances", packed_losses_stay_inside_the_kit_tolerances)
    record_check(checks, "the_budgets_peak_stays_inside_it", the_budgets_peak_stays_inside_it)

    padded_b1 = _train(model, initial, packs=False, budget=False, rows=1)
    budget_b1 = _train(model, initial, packs=False, budget=True, rows=1)
    packed_b1 = _train(model, initial, packs=True, budget=True, rows=1)
    one_row = _batch(0, 1, model.config.vocab_size)
    model.load_state_dict(initial)
    with torch.no_grad():
        scores = [
            OfflineGRPOTrainer._get_per_token_logps(
                _scorer(packs=packs, budget=False), model, one_row["ids"], one_row["mask"], one_row["width"]
            )
            for packs in (False, True)
        ]
    metrics["batch_1_packed_scores_bit_for_bit"] = torch.equal(scores[0], scores[1])
    metrics["batch_1_packed_max_score_diff"] = float((scores[0] - scores[1]).abs().max())
    del scores

    def one_row_packed_losses_stay_inside_the_kit_tolerances() -> None:
        """The packed call reads the row's lengths instead of testing it for packing in every layer: flash's varlen
        kernel in place of its dense one, over the same tokens and positions."""
        base, head, other = padded_b1["losses"], packed_b1["losses"], budget_b1["losses"]
        assert abs(head[0] - base[0]) <= 0.01 * abs(base[0]), (head[0], base[0])
        base_mean, head_mean = statistics.fmean(base[1:]), statistics.fmean(head[1:])
        noise = abs(statistics.fmean(other[1:]) - base_mean)
        allowed = max(0.005 * abs(base_mean), 4 * noise)
        assert abs(head_mean - base_mean) <= allowed, (head_mean, base_mean, allowed)

    record_check(
        checks,
        "one_row_packed_losses_stay_inside_the_kit_tolerances",
        one_row_packed_losses_stay_inside_the_kit_tolerances,
    )
    # Last: the bound layers keep their graphs. A row of one pads to its bucket and replays them, every bucket
    # captured in the first step's scorer call.
    assert graphs.install_layer_graphs(model, model.config) == model.config.num_hidden_layers
    graphs.scope_layer_graphs(model)
    graphed_b1 = _train(model, initial, packs=True, budget=True, rows=1, pads=True)
    captured = graphs.captured_layers(model)

    def one_row_graphs_stay_inside_the_kit_tolerances() -> None:
        base, head, other = padded_b1["losses"], graphed_b1["losses"], budget_b1["losses"]
        assert abs(head[0] - base[0]) <= 0.01 * abs(base[0]), (head[0], base[0])
        base_mean, head_mean = statistics.fmean(base[1:]), statistics.fmean(head[1:])
        noise = abs(statistics.fmean(other[1:]) - base_mean)
        allowed = max(0.005 * abs(base_mean), 4 * noise)
        assert abs(head_mean - base_mean) <= allowed, (head_mean, base_mean, allowed)

    def one_row_graphs_capture_every_bucket_inside_65_gib() -> None:
        expected = model.config.num_hidden_layers * len(ONE_ROW_BUCKETS)
        assert captured == expected, (captured, expected, graphs.refusals(model))
        assert graphed_b1["peak_gib"] <= 65.0, graphed_b1["peak_gib"]

    record_check(
        checks, "one_row_graphs_stay_inside_the_kit_tolerances", one_row_graphs_stay_inside_the_kit_tolerances
    )
    record_check(
        checks, "one_row_graphs_capture_every_bucket_inside_65_gib", one_row_graphs_capture_every_bucket_inside_65_gib
    )
    metrics["batch_1_graphs"] = {"captured_layers": captured, "refusals": graphs.refusals(model)}
    metrics["batch_8"] = {
        name: {key: value for key, value in run.items() if key != "budget"}
        for name, run in (
            ("padded_full_checkpointing", padded_a),
            ("padded_full_checkpointing_again", padded_b),
            ("padded_budgeted", budget_only),
            ("packed_budgeted", packed),
        )
    }
    metrics["batch_1"] = {
        name: {key: value for key, value in run.items() if key != "budget"}
        for name, run in (
            ("padded_full_checkpointing", padded_b1),
            ("padded_budgeted", budget_b1),
            ("packed_budgeted", packed_b1),
            ("packed_bucketed_graphs", graphed_b1),
        )
    }
    metrics["speedup"] = {
        "batch_8": padded_a["step_ms"] / packed["step_ms"],
        "batch_1": padded_b1["step_ms"] / packed_b1["step_ms"],
        "batch_1_graphs": padded_b1["step_ms"] / graphed_b1["step_ms"],
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
