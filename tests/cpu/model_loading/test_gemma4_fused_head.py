#!/usr/bin/env python
"""Gemma 4's wrapper trains its softcapped head through the toolkit's fused loss. The kernel is Triton-only, so torch
computes Liger's chunked contraction here, in float64, against the wrapper's own forward, whose loss upcasts its float64
logits to fp32: the two agree to fp32 rounding."""

import dataclasses
import types

import pytest
import torch
import torch.nn.functional as F
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

from halo.model_loading.liger import cross_entropy, dispatch
from halo.model_loading.liger.cross_entropy import fused_loss_chunk_mem_const
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS, LigerFamilySpec
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from tests.common.models import TINY_GEMMA4_MOE_CONFIG

SOFTCAP = 30.0
(GEMMA4_SPEC,) = [spec for spec in LIGER_FAMILY_SPECS if spec.model_types == ("gemma4",)]


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _liger_chunk_rows(rows: int, vocab: int, hidden: int, mem_const: int) -> int:
    """The chunk size liger-kernel 0.8.4's ``fused_linear_cross_entropy_forward`` picks."""
    inc_factor = _cdiv(vocab, mem_const * hidden)
    return min(1 << (_cdiv(rows, inc_factor) - 1).bit_length(), rows)


def _chunked_reference(calls: list):
    """``LigerForCausalLMLoss`` in torch: the shift, the chunks its ``chunk_mem_const`` gives, the softcap on each
    chunk's logits, and the mean over the kept rows (or ``num_items_in_batch``)."""

    def loss(
        hidden_states,
        lm_head_weight,
        labels,
        hidden_size,
        shift_labels=None,
        final_logit_softcapping=None,
        chunk_mem_const=1,
        num_items_in_batch=None,
        ignore_index=-100,
        **kwargs,
    ):
        if shift_labels is None:
            shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
        hidden, target = hidden_states.reshape(-1, hidden_size), shift_labels.reshape(-1)
        size = _liger_chunk_rows(hidden.shape[0], lm_head_weight.shape[0], hidden_size, chunk_mem_const)
        calls.append({"softcap": final_logit_softcapping, "chunks": _cdiv(hidden.shape[0], size)})
        total = hidden.new_zeros(())
        for start in range(0, hidden.shape[0], size):
            logits = hidden[start : start + size] @ lm_head_weight.T
            if final_logit_softcapping is not None:
                logits = torch.tanh(logits / final_logit_softcapping) * final_logit_softcapping
            total = total + F.cross_entropy(
                logits, target[start : start + size], ignore_index=ignore_index, reduction="sum"
            )
        return total / (num_items_in_batch if num_items_in_batch is not None else (target != ignore_index).sum())

    return loss


def _tiny_wrapper() -> Gemma4ForConditionalGeneration:
    torch.manual_seed(0)
    config = Gemma4Config(
        text_config={**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": SOFTCAP},
        vision_config=None,
        audio_config=None,
    )
    model = Gemma4ForConditionalGeneration(config).double().train()
    for module in model.modules():  # grouped_mm takes no float64, so the experts run their eager loop
        if hasattr(getattr(module, "config", None), "_experts_implementation"):
            module.config._experts_implementation = "eager"
    with torch.no_grad():  # logits past the cap's linear range, so a dropped softcap moves the loss
        model.lm_head.weight.mul_(40.0)
    return model


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.get_text_config().vocab_size, (2, 24), generator=generator)
    labels = input_ids.clone()
    labels[:, :5] = -100
    return input_ids, labels


def _loss_and_grads(model, forward, input_ids, labels):
    model.zero_grad(set_to_none=True)
    output = forward(input_ids=input_ids, labels=labels, use_cache=False)
    output.loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return output, grads


@pytest.mark.parametrize(("chunk_rows", "chunks"), [(4096, 1), (16, 3)], ids=["one_chunk", "three_chunks"])
def test_the_wrappers_fused_loss_is_its_heads_loss(monkeypatch, chunk_rows, chunks):
    """Every parameter's gradient too, as the fused path skips the head's projection, softcap and loss."""
    model = _tiny_wrapper()
    input_ids, labels = _batch(model)
    stock, stock_grads = _loss_and_grads(model, lambda **kw: type(model).forward(model, **kw), input_ids, labels)

    calls = []
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _chunked_reference(calls))
    spec = dataclasses.replace(GEMMA4_SPEC, fused_loss_chunk_rows=chunk_rows)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    fused, fused_grads = _loss_and_grads(model, model, input_ids, labels)

    assert fused.logits is None, "the forward did not take the fused path"
    assert calls == [{"softcap": SOFTCAP, "chunks": chunks}]
    torch.testing.assert_close(fused.loss.to(stock.loss.dtype), stock.loss, rtol=1e-6, atol=0)
    assert fused_grads.keys() == stock_grads.keys()
    for name, grad in stock_grads.items():
        torch.testing.assert_close(fused_grads[name], grad, rtol=1e-5, atol=1e-6 * grad.abs().max().item(), msg=name)


def test_the_unfused_path_returns_the_heads_logits_bit_for_bit():
    model = _tiny_wrapper()
    input_ids, labels = _batch(model)
    with torch.no_grad():
        stock = type(model).forward(model, input_ids=input_ids, labels=labels, use_cache=False)
        apply_fused_modules_to_model(model, GEMMA4_SPEC, {"fused_linear_cross_entropy": True})
        unfused = model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False)
        hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    assert torch.equal(unfused.logits, stock.logits) and torch.equal(unfused.loss, stock.loss)
    # Anti-vacuity: at these logits the cap bends the loss, so the checks above see a dropped softcap.
    uncapped = F.cross_entropy((hidden @ model.lm_head.weight.T)[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
    assert not torch.allclose(uncapped.to(stock.loss.dtype), stock.loss)


@pytest.mark.parametrize(("vocab", "hidden"), [(262144, 2816), (151936, 2560), (128, 32)])
def test_the_chunk_constant_is_the_largest_within_the_row_bound(vocab, hidden):
    for rows in (1, 7, 1024, 2048, 4095, 4096, 4097, 12288, 16384, 24576, 32768, 98304):
        for bound in (16, 1024, 4096):
            mem_const = fused_loss_chunk_mem_const(rows, vocab, hidden, bound)
            size = _liger_chunk_rows(rows, vocab, hidden, mem_const)
            single = size == rows
            assert size <= bound or (mem_const == 1 and _liger_chunk_rows(rows, vocab, hidden, 1) > bound), (
                rows,
                bound,
            )
            assert single or _liger_chunk_rows(rows, vocab, hidden, mem_const + 1) > bound, (rows, bound)


def test_gemma4s_row_shapes_take_a_few_chunks_where_liger_would_take_dozens():
    vocab, hidden = 262144, 2816
    for rows, chunks in ((1024, 1), (4096, 1), (16384, 4), (24576, 6)):
        size = _liger_chunk_rows(rows, vocab, hidden, fused_loss_chunk_mem_const(rows, vocab, hidden, 4096))
        assert (size, _cdiv(rows, size)) == (rows // chunks, chunks)
    assert _cdiv(16384, _liger_chunk_rows(16384, vocab, hidden, 1)) == 64


def test_the_wrapper_resolves_to_its_own_spec_with_the_fused_head_on():
    """Its own spec, not the tower's: the tower's delegates to upstream, whose wrapper applier would bind its fused
    forward. The GLU flag keeps the family's name, so ``geglu: false`` still reaches it."""
    applier = dispatch._TOOLKIT_LIGER_APPLIERS["gemma4"]
    assert applier.spec is GEMMA4_SPEC and GEMMA4_SPEC.fused_loss_chunk_rows == 4096
    assert applier.upstream is None and "gemma4" in dispatch._TOOLKIT_GLU_SURVIVES_EP
    assert (GEMMA4_SPEC.rms_norm, GEMMA4_SPEC.glu_mlp) == (("Gemma4RMSNorm",), ("Gemma4TextMLP",))
    text = types.SimpleNamespace(model_type="gemma4_text")
    wrapper = types.SimpleNamespace(model_type="gemma4", text_config=text, get_text_config=lambda: text)
    assert dispatch._resolve_applier(*dispatch._liger_model_types(wrapper)) == ("gemma4", applier)
    flags = dispatch._build_liger_config(applier, "gemma4", {}, frozenset(), wrapper_head=False)
    assert flags["fused_linear_cross_entropy"] is True and flags["cross_entropy"] is False
    assert flags["geglu"] is True and flags["rms_norm"] is True and flags["rope"] is False and "swiglu" not in flags
    off = dispatch._build_liger_config(applier, "gemma4", {"geglu": False}, frozenset(), wrapper_head=False)
    assert off["geglu"] is False


@pytest.mark.parametrize("rows", [3, 4095, -4096])
def test_a_chunk_bound_is_a_power_of_two(rows):
    with pytest.raises(ValueError, match="fused_loss_chunk_rows"):
        LigerFamilySpec(
            model_types=("x",), modeling_module="m", causal_lm=("XForCausalLM",), fused_loss_chunk_rows=rows
        )


def test_a_glu_flag_is_one_liger_names():
    with pytest.raises(ValueError, match="glu_flag"):
        LigerFamilySpec(model_types=("x",), modeling_module="m", glu_mlp=("XMLP",), glu_flag="gelu")


def test_a_chunk_bound_needs_a_head():
    with pytest.raises(ValueError, match="fused_loss_chunk_rows"):
        LigerFamilySpec(model_types=("x",), modeling_module="m", rms_norm=("XRMSNorm",), fused_loss_chunk_rows=4096)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
