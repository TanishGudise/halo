#!/usr/bin/env python
"""Offline GRPO's packed scorer against the padded one it replaces, on a tiny Qwen3 under sdpa (whose packed mask
transformers builds from the position jumps between rows, as FlashAttention reads the explicit lengths on GPU): the
same per-token log-probs and gradients in fp32, and in bf16 over ten optimizer steps a loss that stays inside the
kit's tolerances. The batch digests read the collated batch, which packing leaves as it is."""

import copy
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.completion_packing import (
    extract_host_pack_meta,
    pack_completion_rows,
    scatter_completion_window,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

VOCAB = 96
ROWS = 8
GROUP = 4


def _model(dtype):
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )
    return Qwen3ForCausalLM(config).to(dtype).train()


def _batch(seed=1):
    """Collator-shaped rows: prompts left-padded to the longest, completions right-padded to the longest."""
    g = torch.Generator().manual_seed(seed)
    prompt_lengths = torch.randint(3, 40, (ROWS,), generator=g).tolist()
    completion_lengths = torch.randint(2, 60, (ROWS,), generator=g).tolist()
    prompt_width, completion_width = max(prompt_lengths), max(completion_lengths)
    ids = torch.zeros(ROWS, prompt_width + completion_width, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, (p, c) in enumerate(zip(prompt_lengths, completion_lengths, strict=True)):
        ids[i, prompt_width - p : prompt_width] = torch.randint(1, VOCAB, (p,), generator=g)
        ids[i, prompt_width : prompt_width + c] = torch.randint(1, VOCAB, (c,), generator=g)
        mask[i, prompt_width - p : prompt_width + c] = 1
    rewards = torch.randn(ROWS, generator=g).view(-1, GROUP)
    advantages = ((rewards - rewards.mean(1, keepdim=True)) / rewards.std(1, keepdim=True)).flatten()
    return ids, mask, completion_width, advantages


def _scorer(*, packs: bool):
    me = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    me._use_chunked_grpo_logprobs = False
    me._pp_runner = None
    me._packs_completion_rows = packs
    me._pads_one_row = False
    me._checkpoint_budget = None
    me.accelerator = types.SimpleNamespace(unwrap_model=lambda model: model)
    return me


def _logps(model, ids, mask, width, *, packs):
    return OfflineGRPOTrainer._get_per_token_logps(_scorer(packs=packs), model, ids, mask, width)


def _loss(logps, mask, width, advantages):
    per_token, _ = offline_token_objective(logps, logps, advantages, policy_gradient_formulation="prob_weighted")
    group = torch.full((ROWS,), GROUP)
    return offline_loss(per_token, mask[:, -width:], group, loss_type="dapo", max_completion_length=width)


def test_layout_matches_the_padded_columns():
    ids, mask, width, _ = _batch()
    packed = pack_completion_rows(ids, mask, width)
    assert packed.tokens == int(mask.sum()) and packed.scored == int(mask[:, -width:].sum())
    assert torch.equal(packed.input_ids[0], ids[mask.bool()])
    assert torch.equal(packed.position_ids[0], mask.nonzero()[:, 1])
    lengths = mask.sum(1)
    assert packed.varlen["cu_seq_lens_q"].tolist() == [0, *lengths.cumsum(0).tolist()]
    assert packed.varlen["max_length_q"] == int(lengths.max())
    # Each scored position is the attended token just before a completion token, in the same row.
    rows, columns = mask.nonzero().unbind(1)
    window = mask[:, -width:].nonzero()
    target_columns = window[:, 1] + ids.size(1) - width
    assert torch.equal(rows[packed.scored_index], window[:, 0])
    assert torch.equal(columns[packed.scored_index], target_columns - 1)
    assert torch.equal(packed.targets[0], ids[window[:, 0], target_columns])

    # Precomputed CPU host_meta matches the device-read path bit-for-bit on every field.
    prompt_width = mask.size(1) - width
    meta = extract_host_pack_meta(mask[:, :prompt_width], mask[:, prompt_width:])
    assert meta is not None
    packed_zero_sync = pack_completion_rows(ids, mask, width, host_meta=meta)
    assert packed_zero_sync is not None
    assert packed_zero_sync.tokens == packed.tokens and packed_zero_sync.scored == packed.scored
    assert torch.equal(packed_zero_sync.input_ids, packed.input_ids)
    assert torch.equal(packed_zero_sync.position_ids, packed.position_ids)
    assert torch.equal(packed_zero_sync.varlen["cu_seq_lens_q"], packed.varlen["cu_seq_lens_q"])
    assert packed_zero_sync.varlen["max_length_q"] == packed.varlen["max_length_q"]
    assert torch.equal(packed_zero_sync.scored_index, packed.scored_index)
    assert torch.equal(packed_zero_sync.targets, packed.targets)
    assert torch.equal(packed_zero_sync.window_index, packed.window_index)


def test_scatter_fills_the_window_and_zeroes_padding():
    ids, mask, width, _ = _batch()
    packed = pack_completion_rows(ids, mask, width)
    values = torch.arange(1, packed.scored + 1, dtype=torch.float32)
    window = scatter_completion_window(values, packed, ROWS, width)
    assert torch.equal(window[mask[:, -width:].bool()], values)
    assert not window[~mask[:, -width:].bool()].any()


@pytest.mark.parametrize("row", ["no prompt", "all padding"])
def test_a_row_without_a_prompt_takes_the_padded_forward(row):
    """Packing would score such a row's first completion token from the previous row's last token, so the scorer
    forwards the padded batch: the same log-probs as packing off, bit for bit."""
    ids, mask, width, _ = _batch()
    mask[2, : ids.size(1) - width] = 0
    if row == "all padding":
        mask[2] = 0
    assert pack_completion_rows(ids, mask, width) is None
    model = _model(torch.float32)
    with torch.no_grad():
        assert torch.equal(_logps(model, ids, mask, width, packs=True), _logps(model, ids, mask, width, packs=False))


def test_fp32_packed_scores_match_the_padded_forward():
    """In fp32 the two paths differ only by summation order, so log-probs and gradients agree to rounding."""
    ids, mask, width, advantages = _batch()
    models = {packs: _model(torch.float32) for packs in (False, True)}
    out = {}
    for packs, model in models.items():
        logps = _logps(model, ids, mask, width, packs=packs)
        _loss(logps, mask, width, advantages).backward()
        out[packs] = logps.detach()
    window = mask[:, -width:].bool()
    torch.testing.assert_close(out[True][window], out[False][window], rtol=0, atol=2e-5)
    for packed, padded in zip(models[True].parameters(), models[False].parameters(), strict=True):
        torch.testing.assert_close(packed.grad, padded.grad, rtol=1e-4, atol=1e-6)


def test_bf16_ten_steps_stay_inside_the_kit_tolerances():
    """The kit allows 1% on step 1's loss and 0.5% on the mean of steps 2 on. Rows differ every step, as the
    group sampler's are, and each path trains its own copy of the model. At this learning rate the drift is the size
    one more left-pad column gives the padded path, a change of no value at all; far above it a tiny model's
    trajectory turns chaotic and any rounding grows past the tolerance."""
    base = _model(torch.bfloat16)
    histories = {}
    for packs in (False, True):
        model = copy.deepcopy(base)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        losses = []
        for step in range(10):
            ids, mask, width, advantages = _batch(seed=10 + step)
            loss = _loss(_logps(model, ids, mask, width, packs=packs), mask, width, advantages)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
        histories[packs] = torch.tensor(losses, dtype=torch.float64)
    padded, packed = histories[False], histories[True]
    scale = padded.abs().mean()
    assert abs(packed[0] - padded[0]) <= 0.01 * abs(padded[0])
    assert abs(packed[1:].mean() - padded[1:].mean()) <= 0.005 * scale


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
