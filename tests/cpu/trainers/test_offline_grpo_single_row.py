"""Offline GRPO scores a batch of one row packed: transformers' flash path takes its varlen branch from the row's
``cu_seq_lens`` instead of testing ``position_ids`` for packing in every attention layer, a device sync each.

The flash path runs here on CPU through transformers' own ``_flash_attention_forward`` with SDPA standing in for the
flash kernels (``_cpu_flash``); the log-prob and gradient checks run on SDPA, the attention the CPU suite has."""

import types

import pytest
import torch
import torch.nn.functional as F
import transformers.modeling_flash_attention_utils as flash_utils
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

VOCAB = 96
LAYERS = 3


def _model(dtype, attn="sdpa"):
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
    model = Qwen3ForCausalLM(config).to(dtype).train()
    model.config._attn_implementation = attn
    return model


def _row(prompt=37, completion=53, seed=1):
    """A batch of one: no padding, the completion window as wide as the row's completion."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, VOCAB, (1, prompt + completion), generator=g)
    return ids, torch.ones_like(ids), completion, torch.randn(1, generator=g)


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


def _loss(logps, advantages):
    per_token, _ = offline_token_objective(logps, logps, advantages, policy_gradient_formulation="prob_weighted")
    mask = torch.ones_like(logps, dtype=torch.long)
    return offline_loss(per_token, mask, torch.ones(1, dtype=torch.long), loss_type="dapo", max_completion_length=4096)


def _attend(q, k, v, scale, causal):
    """``[S, H, D]`` queries over ``[S, H_kv, D]`` keys, grouped heads repeated."""
    k = k.repeat_interleave(q.size(1) // k.size(1), dim=1)
    v = v.repeat_interleave(q.size(1) // v.size(1), dim=1)
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=causal, scale=scale
    )
    return out.transpose(0, 1)


class _CpuFlash:
    """SDPA behind the flash entry points ``_flash_attention_forward`` calls, counting which it took."""

    def __init__(self):
        self.dense = self.varlen = 0
        self.inside = False

    def flash_fn(self, q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
        self.dense += 1
        return torch.stack([_attend(q[b], k[b], v[b], softmax_scale, causal) for b in range(q.size(0))])

    def flash_varlen_fn(
        self, q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None,
        causal=False, **kwargs,
    ):  # fmt: skip
        self.varlen += 1
        self.inside = True  # a real kernel reads the lengths on the device; this stand-in reads them on the host
        bounds = cu_seqlens_q.tolist()
        self.inside = False
        return torch.cat(
            [_attend(q[a:b], k[a:b], v[a:b], softmax_scale, causal) for a, b in zip(bounds, bounds[1:], strict=False)]
        )


@pytest.fixture
def cpu_flash(monkeypatch):
    flash = _CpuFlash()

    def lazy_imports(implementation, *args, **kwargs):
        return flash.flash_fn, flash.flash_varlen_fn, None, None, None

    monkeypatch.setattr(flash_utils, "_lazy_imports", lazy_imports)
    monkeypatch.setattr(flash_utils, "_loaded_implementation", None)
    return flash


@pytest.fixture
def host_reads(monkeypatch, cpu_flash):
    """Every device value the forward reads back: ``bool`` of a tensor (an ``if``), ``item`` and ``tolist``."""
    reads = {"bool": 0, "item": 0, "tolist": 0, "packing tests": 0}

    def counting(name, original):
        def read(self, *args, **kwargs):
            if not cpu_flash.inside:
                reads[name] += 1
            return original(self, *args, **kwargs)

        return read

    for name in ("bool", "item", "tolist"):
        attr = f"__{name}__" if name == "bool" else name
        monkeypatch.setattr(torch.Tensor, attr, counting(name, getattr(torch.Tensor, attr)))
    packing_test = flash_utils._is_packed_sequence

    def counted_packing_test(position_ids, batch_size):
        reads["packing tests"] += 1
        return packing_test(position_ids, batch_size)

    monkeypatch.setattr(flash_utils, "_is_packed_sequence", counted_packing_test)
    return reads


def test_one_row_reaches_varlen_flash_without_a_packing_test_per_layer(cpu_flash, host_reads):
    model = _model(torch.float32, attn="flash_attention_2")
    ids, mask, width, _ = _row()
    with torch.no_grad():
        _logps(model, ids, mask, width, packs=False)
    padded = dict(host_reads), cpu_flash.dense
    assert padded[0]["packing tests"] == LAYERS and padded[1] == LAYERS
    assert padded[0]["bool"] >= LAYERS + 1  # the mask's all-ones test, then one packing test per layer

    for key in host_reads:
        host_reads[key] = 0
    with torch.no_grad():
        _logps(model, ids, mask, width, packs=True)
    assert host_reads["packing tests"] == 0
    assert cpu_flash.varlen == LAYERS
    # One read of the row's lengths (pack_completion_rows) and transformers' one test of the row for packing, in the
    # mask it builds once per forward.
    assert host_reads["bool"] + host_reads["item"] + host_reads["tolist"] <= 2, host_reads


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_one_row_scores_and_gradients_match_the_padded_call_bit_for_bit(dtype):
    """Same tokens, the same positions and the same causal attention over one sequence; the head projects the
    completion-predicting positions alone instead of those and the last."""
    ids, mask, width, advantages = _row()
    out = {}
    for packs in (False, True):
        model = _model(dtype)
        logps = _logps(model, ids, mask, width, packs=packs)
        _loss(logps, advantages).backward()
        out[packs] = logps.detach(), [p.grad for p in model.parameters()]
    assert torch.equal(out[True][0], out[False][0])
    for packed, padded in zip(out[True][1], out[False][1], strict=True):
        assert torch.equal(packed, padded)


def test_one_row_leaves_the_collated_batch_as_it_is():
    """The batch digests read the collated batch."""
    ids, mask, width, _ = _row()
    before = ids.clone(), mask.clone()
    with torch.no_grad():
        _logps(_model(torch.bfloat16), ids, mask, width, packs=True)
    assert torch.equal(ids, before[0]) and torch.equal(mask, before[1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
