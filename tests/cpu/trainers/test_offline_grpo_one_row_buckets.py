"""Offline GRPO pads a training row of one to a fixed length (``ONE_ROW_BUCKETS``) so its decoder layers replay from
CUDA graphs, captured for every bucket at the first such forward. On CPU, with SDPA and the capture faked by the
module it would capture: the padding is a segment of its own that the row's log-probs never see, the batch the digests
read is left as it is, ten bf16 steps stay inside the kit's loss tolerances, a row past the last bucket or without a
prompt takes the unbucketed call, and each layer captures once per bucket with one ``gc.collect()`` per bucket."""

import gc
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models import decoder_layer_graphs as graphs
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.completion_packing import ONE_ROW_BUCKETS, one_row_bucket, pack_completion_rows
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

VOCAB = 96
LAYERS = 3


def _model(dtype=torch.bfloat16):
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )
    return Qwen3ForCausalLM(config).to(dtype).train()


def _scorer(*, pads: bool):
    me = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    me._use_chunked_grpo_logprobs = False
    me._pp_runner = None
    me._packs_completion_rows = True
    me._pads_one_row = pads
    me._one_row_buckets_captured = False
    me._checkpoint_budget = None
    me.accelerator = types.SimpleNamespace(unwrap_model=lambda model: model)
    return me


def _row(prompt, completion, seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, VOCAB, (1, prompt + completion), generator=g)
    return ids, torch.ones_like(ids), completion, torch.randn(1, generator=g)


def _loss(logps, advantages):
    per_token, _ = offline_token_objective(logps, logps, advantages, policy_gradient_formulation="prob_weighted")
    mask = torch.ones_like(logps, dtype=torch.long)
    return offline_loss(per_token, mask, torch.ones(1, dtype=torch.long), loss_type="dapo", max_completion_length=2048)


def _score(scorer, model, ids, mask, width):
    return OfflineGRPOTrainer._get_per_token_logps(scorer, model, ids, mask, width)


# One row per bucket, each one token short of it: the shortest padding, and the row nearest the next bucket's.
ROWS = [(min(512, bucket // 3), bucket - 1 - min(512, bucket // 3)) for bucket in ONE_ROW_BUCKETS]


def test_every_row_the_reference_caps_allow_has_a_bucket():
    assert one_row_bucket(512 + 1083) == 1600
    assert [one_row_bucket(p + c) for p, c in ROWS] == list(ONE_ROW_BUCKETS)
    assert one_row_bucket(1600) is None


@pytest.mark.parametrize(("prompt", "completion"), ROWS, ids=[str(b) for b in ONE_ROW_BUCKETS])
def test_bf16_scores_are_the_unpadded_rows_bit_for_bit(prompt, completion):
    model = _model()
    ids, mask, width, _ = _row(prompt, completion)
    scores = [_score(_scorer(pads=pads), model, ids, mask, width).detach() for pads in (False, True)]
    assert torch.equal(scores[1], scores[0])


def test_the_collated_batch_is_left_as_it_is():
    """The batch digests read the collated batch."""
    ids, mask, width, _ = _row(*ROWS[1])
    before = ids.clone(), mask.clone()
    _score(_scorer(pads=True), _model(), ids, mask, width)
    assert torch.equal(ids, before[0]) and torch.equal(mask, before[1])


def test_bf16_ten_steps_stay_inside_the_kit_tolerances():
    """Step one's loss is the unpadded one's bit for bit; the GEMMs run over more rows, so later steps move in their
    last bits, well inside the kit's 0.5% of the mean."""
    g = torch.Generator().manual_seed(7)
    rows = []
    for _ in range(10):
        prompt = int(torch.randint(20, 400, (1,), generator=g))
        completion = int(torch.randint(10, 800, (1,), generator=g))
        rows.append(_row(prompt, completion, seed=int(torch.randint(0, 10**6, (1,), generator=g))))
    losses = {}
    for pads in (False, True):
        model, scorer = _model(), _scorer(pads=pads)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        losses[pads] = []
        for ids, mask, width, advantages in rows:
            loss = _loss(_score(scorer, model, ids, mask, width), advantages)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses[pads].append(loss.item())
    assert losses[True][0] == losses[False][0]
    base, head = sum(losses[False]) / 10, sum(losses[True]) / 10
    assert abs(head - base) <= 1e-3 * abs(base), (head, base)


def test_a_row_past_the_last_bucket_or_without_a_prompt_is_not_bucketed():
    model = _model()
    long_row = _row(512, 1600 - 512)
    scorer = _scorer(pads=True)
    assert torch.equal(
        _score(scorer, model, *long_row[:3]).detach(), _score(_scorer(pads=False), model, *long_row[:3]).detach()
    )
    ids, mask, width, _ = _row(40, 60)
    mask[:, : ids.size(1) - width] = 0
    assert pack_completion_rows(ids, mask, width) is None
    assert torch.equal(
        _score(scorer, model, ids, mask, width).detach(), _score(_scorer(pads=False), model, ids, mask, width).detach()
    )
    assert scorer._one_row_buckets_captured is False


@pytest.fixture
def fake_capture(monkeypatch):
    calls = []

    def capture(module, samples, **kwargs):
        calls.append((samples[0].shape, kwargs.get("pool")))
        return module

    collects = []
    real_collect = gc.collect
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(
        graphs, "_cuda_training_call", lambda layer, hidden: layer.training and torch.is_grad_enabled()
    )
    monkeypatch.setattr(gc, "collect", lambda *a: collects.append(1) or real_collect(*a))
    return calls, collects


def test_each_layer_captures_once_per_bucket_before_the_first_score(fake_capture):
    calls, collects = fake_capture
    model = _model()
    assert graphs.install_layer_graphs(model, model.config) == LAYERS
    assert graphs.scope_layer_graphs(model) == LAYERS
    scorer = _scorer(pads=True)
    eager = _model()
    ids, mask, width, _ = _row(*ROWS[2])

    scores = _score(scorer, model, ids, mask, width).detach()
    assert len(calls) == LAYERS * len(ONE_ROW_BUCKETS)
    # Largest bucket first, each layer's five in one pool of its own: a step replays one bucket, so they never overlap.
    assert [shape[1] for shape, _ in calls[::LAYERS]] == sorted(ONE_ROW_BUCKETS, reverse=True)
    pools = [pool for _, pool in calls]
    assert None not in pools and len(set(map(id, pools))) == LAYERS
    assert all(pools[i] is pools[i % LAYERS] for i in range(len(pools)))
    assert len(collects) == len(ONE_ROW_BUCKETS)
    # The fake replay runs the eager layer: the bucketed call scores as an unbound model does.
    assert torch.equal(scores, _score(_scorer(pads=True), eager, ids, mask, width).detach())

    # Another row in a captured bucket replays; a batch of eight, outside the scope, never captures.
    _score(scorer, model, *_row(*ROWS[4], seed=3)[:3])
    rows8 = torch.randint(1, VOCAB, (8, 64)), torch.ones(8, 64, dtype=torch.long)
    _score(scorer, model, rows8[0], rows8[1], 32)
    assert len(calls) == LAYERS * len(ONE_ROW_BUCKETS)
    assert "outside its graph scope" in graphs.call_refusals(model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
