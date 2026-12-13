#!/usr/bin/env python
"""Kept attention on Inkling 2 / Inkling-2-Mini checkpointed layer calls (``AttentionKeep`` in
``halo/models/attention/inkling2_relative_flex.py``): the recompute reads back the kernel's output instead of running
FlexAttention again, the relative logits are kept as their factors, and loss and gradients equal those of no
checkpointing bit for bit. FlexAttention runs on Dynamo's eager backend, which a CPU runs."""

from __future__ import annotations

import contextlib
import gc
import json
import weakref
from unittest import mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex, relative_logits
from halo.models.families import inkling2 as inkling2_family
from halo.models.families import inkling2_sac as sac
from halo.models.families import inkling2_wave1 as wave1
from halo.models.families import inkling2_wave2
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_GIB = 1 << 30
_H200_TOTAL = int(139.8 * _GIB)
_H200_PLAN_ALLOC = int(49.3 * _GIB)
# Past FlexAttention's 129-token minimum row, so no row is padded and the relative logits are rebuilt from factors.
_LENGTH = 160


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


def test_relative_logits_are_the_transposed_product_laid_out_heads_first():
    gen = torch.Generator().manual_seed(0)
    states = torch.randn(2, 40, 3, 16, generator=gen, dtype=torch.bfloat16)
    proj = torch.randn(16, 24, generator=gen, dtype=torch.bfloat16)
    logits = relative_logits(states, proj)
    assert logits.is_contiguous() and logits.shape == (2, 3, 40, 24)
    assert torch.equal(logits, (states @ proj).transpose(1, 2))


@contextlib.contextmanager
def _flex_on_cpu(calls: list, *, compiled: bool = True):
    """FlexAttention on CPU, compiled on Dynamo's eager backend or, with ``compiled=False``, uncompiled: the compiled
    one on CPU drops the gradient of a tensor its score_mod captures (the relative logits)."""
    kernel_fn = torch.compile(flex_attention, dynamic=True, backend="aot_eager") if compiled else flex_attention

    def traced(query, key, value, **kwargs):
        calls.append(query.shape[2])
        return kernel_fn(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
        mock.patch.object(kernel, "_compiled_block_mask", create_block_mask),
    ):
        yield


def _make_lora_model(dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(dtype=dtype)
    base.config._attn_implementation = register_inkling2_relative_flex()
    excite_messages(base)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    model = get_peft_model(base, lora_cfg).to(dtype=dtype)
    gen = torch.Generator().manual_seed(19)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.05)
    return model.train()


@contextlib.contextmanager
def _plan(model: torch.nn.Module, *, selective: bool, keep_attention: bool, keep_calls=None):
    """Publish a step plan for one forward, as ``_build_step_plan`` does on CUDA; it builds none on CPU."""
    text_model = model.base_model.model.model
    total = len(wave1._build_call_schedule(text_model))
    plan = wave1._StepPlan(
        model_id=id(text_model),
        total_calls=total,
        skip_gc_calls=frozenset(),
        graph_eligible=False,
        static_position_ids=None,
        graph_state=None,
        seq_len=0,
        sac_calls=frozenset(range(total)) if selective else frozenset(),
        keep_calls=(frozenset(range(total)) if keep_attention else frozenset()) if keep_calls is None else keep_calls,
    )
    stack = wave1._plan_state.__dict__.setdefault("stack", [])
    stack.append(plan)
    try:
        yield
    finally:
        stack.pop()


def _run(model, input_ids, *, mode: str, compiled: bool = True):
    """``(loss, grads, kernel calls in the forward, kernel calls in the backward)``."""
    model.zero_grad(set_to_none=True)
    calls: list = []
    with _flex_on_cpu(calls, compiled=compiled):
        if mode == "none":
            model.gradient_checkpointing_disable()
            loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
            with _plan(model, selective=mode.startswith("sac"), keep_attention=mode.endswith("keep")):
                loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        forward_calls = len(calls)
        loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, forward_calls, len(calls) - forward_calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kept_attention_equals_no_checkpointing_and_skips_the_recompute_kernel(monkeypatch, dtype):
    rebuilt = []
    rebuild = kernel._RebuiltLogits.rebuild

    def counting_rebuild(self):
        rebuilt.append(self.size)
        return rebuild(self)

    monkeypatch.setattr(kernel._RebuiltLogits, "rebuild", counting_rebuild)
    noted = []
    monkeypatch.setattr(sac, "_note_kept_attention", lambda keep, held=None, **_: noted.append(keep))
    model = _make_lora_model(dtype)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocab, (2, _LENGTH), generator=torch.Generator().manual_seed(23))
    total = len(wave1._build_call_schedule(model.base_model.model.model))

    loss_none, grads_none, fwd_none, bwd_none = _run(model, input_ids, mode="none")
    assert (fwd_none, bwd_none) == (total, 0)
    # The checkpoint without kept attention runs the kernel again in each call's recompute.
    _, _, fwd_full, bwd_full = _run(model, input_ids, mode="full")
    assert (fwd_full, bwd_full) == (total, total)

    for mode in ("full_keep", "sac_keep"):
        rebuilt.clear()
        loss, grads, fwd, bwd = _run(model, input_ids, mode=mode)
        assert (fwd, bwd) == (total, 0), mode
        # Every call's kernel kept its relative logits as their factors and rebuilt them for its backward.
        assert len(rebuilt) >= total, (mode, len(rebuilt))
        assert torch.equal(loss, loss_none), mode
        # What each call kept, as the plan will price it: query, key, value, output and normalizer, the relative
        # states the logits are rebuilt from, and the block mask's small index tensors (a few bytes a token), not the
        # relative logits.
        heads, kv_heads = (
            TINY_INKLING2_LOOP_TEXT["num_attention_heads"],
            TINY_INKLING2_LOOP_TEXT["num_key_value_heads"],
        )
        head_dim = TINY_INKLING2_LOOP_TEXT["head_dim"]
        size = torch.empty((), dtype=dtype).element_size()
        expected = (
            (2 * heads + 2 * kv_heads) * head_dim * size + 4 * heads + heads * TINY_INKLING2_LOOP_TEXT["d_rel"] * size
        )
        assert len(noted) == total and all(k.rebuilt >= 1 for k in noted)
        assert all(expected <= k.kept_bytes / k.tokens <= expected * 1.05 for k in noted), [
            k.kept_bytes / k.tokens for k in noted
        ]
        noted.clear()
        assert grads.keys() == grads_none.keys() and grads
        for name, grad in grads_none.items():
            assert torch.equal(grads[name], grad), (mode, name)


def test_a_saved_copy_of_the_logits_is_rebuilt_not_kept(monkeypatch):
    monkeypatch.setattr(kernel, "_logit_copies", {})
    logits = torch.randn(2, 3, 40, 24)
    assert kernel._is_logits_copy(logits.clone(), logits, head_dim=16)
    # Checked once per shape, then trusted: a shape whose first sight was no copy is never taken for one.
    monkeypatch.setattr(kernel, "_logit_copies", {})
    assert not kernel._is_logits_copy(logits + 1, logits, head_dim=16)
    assert not kernel._is_logits_copy(logits.clone(), logits, head_dim=16)
    # A width equal to the head's: a query or an output could be mistaken for the logits, so none is taken.
    assert not kernel._is_logits_copy(logits.clone(), logits, head_dim=24)


def test_a_recompute_with_more_attention_calls_than_its_forward_fails_loudly():
    keep = kernel.AttentionKeep()
    keep.record(torch.zeros(1, requires_grad=True), torch.zeros(1))
    keep.recorded = True
    out, lse = keep.replay()
    assert out.requires_grad and not lse.requires_grad
    with pytest.raises(RuntimeError, match="recompute ran 2 attention calls"):
        keep.replay()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sink_scaled_transposed_output_is_the_four_ops_bit_for_bit(dtype):
    gen = torch.Generator().manual_seed(3)
    out0 = torch.randn(2, 3, 40, 16, generator=gen).to(dtype)
    share0 = torch.rand(2, 3, 40, generator=gen)
    grad = torch.randn(2, 40, 3, 16, generator=gen).to(dtype)

    def run(fused: bool):
        out, share = out0.clone().requires_grad_(), share0.clone().requires_grad_()
        if fused:
            result = kernel._SinkScaledTransposed.apply(out, share)
        else:
            result = (out.float() * share.unsqueeze(-1)).to(dtype).transpose(1, 2).contiguous()
        result.backward(grad)
        return result.detach(), out.grad, share.grad

    (result, d_out, d_share), (want_result, want_out, want_share) = run(True), run(False)
    for got, want in ((result, want_result), (d_out, want_out)):
        assert got.dtype == want.dtype and torch.equal(got, want)
    assert result.is_contiguous()
    assert d_share.dtype == want_share.dtype
    if dtype == torch.bfloat16:  # the fused backward (sink_scaled_backward): the same fp32 sum in another order
        torch.testing.assert_close(d_share, want_share, rtol=1e-5, atol=1e-6)
    else:
        assert torch.equal(d_share, want_share)


def test_flex_kernel_options_take_overrides_from_the_environment(monkeypatch):
    assert kernel.kernel_options(torch.float32) is None
    monkeypatch.delenv(kernel.KERNEL_OPTIONS_ENV, raising=False)
    assert kernel.kernel_options(torch.bfloat16) == kernel._KERNEL_OPTIONS
    assert kernel.kernel_options(torch.bfloat16, torch.device("cpu")) == kernel._KERNEL_OPTIONS
    monkeypatch.setenv(kernel.KERNEL_OPTIONS_ENV, "BLOCK_M1=64, num_warps=8")
    assert kernel.kernel_options(torch.bfloat16) == {**kernel._KERNEL_OPTIONS, "BLOCK_M1": 64, "num_warps": 8}
    monkeypatch.setenv(kernel.KERNEL_OPTIONS_ENV, "BLOCK_M1")
    with pytest.raises(ValueError, match="NAME=int"):
        kernel.kernel_options(torch.bfloat16)


@pytest.mark.parametrize(("capability", "shipped"), [((9, 0), "_HOPPER_KERNEL_OPTIONS"), ((10, 0), "_KERNEL_OPTIONS")])
def test_hopper_takes_the_wider_tiles_by_default(monkeypatch, capability, shipped):
    """On SM 9.0 the backward's dK/dV key tile and dQ query tile are 128 and each kernel's reduction tile stays 32, so
    the gradients sum in the shipped order (bit-exact on the H200, HF job 6b1770ce), and the forward runs 128 x 128
    tiles in two stages through TMA (HF job 6b18a2de); other GPUs keep the shipped tiles, which fit SM100's shared
    memory. The environment still overrides either."""
    monkeypatch.setattr(kernel, "_device_capability", lambda index: capability)
    monkeypatch.delenv(kernel.KERNEL_OPTIONS_ENV, raising=False)
    cuda = torch.device("cuda", 0)
    expected = getattr(kernel, shipped)
    assert kernel.kernel_options(torch.bfloat16, cuda) == expected
    assert kernel.kernel_options(torch.float32, cuda) is None
    hopper = kernel._HOPPER_KERNEL_OPTIONS
    assert (hopper["BLOCK_M"], hopper["BLOCK_N"], hopper["fwd_num_stages"], hopper["fwd_USE_TMA"]) == (128, 128, 2, 1)
    assert (hopper["BLOCK_M1"], hopper["BLOCK_N2"]) == (
        kernel._KERNEL_OPTIONS["BLOCK_M1"],
        kernel._KERNEL_OPTIONS["BLOCK_N2"],
    )
    monkeypatch.setenv(kernel.KERNEL_OPTIONS_ENV, "BLOCK_N1=64")
    assert kernel.kernel_options(torch.bfloat16, cuda) == {**expected, "BLOCK_N1": 64}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flex_reads_the_layers_layout_in_place_and_matches_contiguous_inputs(dtype):
    """Query, key and value as the layers hand them over, ``[batch, seq, heads, dim]`` storage transposed, reach the
    kernel without a copy; inputs laid out otherwise are copied into that layout. Output and input gradients equal
    those of contiguous inputs bit for bit."""
    gen = torch.Generator().manual_seed(5)
    batch, length, heads, kv_heads, head_dim, extent = 2, 160, 4, 2, 16, 24

    def randn(*shape):
        return torch.randn(*shape, generator=gen).to(dtype)

    base = [randn(batch, length, n, head_dim) for n in (heads, kv_heads, kv_heads)]
    bias, sinks = randn(batch, heads, length, extent), randn(batch, heads, length, 1)
    grad = randn(batch, length, heads, head_dim)
    view = base[0].transpose(1, 2)
    assert kernel._heads_by_seq(view) is view
    copied = kernel._heads_by_seq(view.contiguous())
    assert torch.equal(copied, view) and copied.transpose(1, 2).is_contiguous()
    received: list = []

    def run(layout):
        leaves = [t.clone().requires_grad_() for t in base]
        qkv = [layout(t.transpose(1, 2)) for t in leaves]
        calls: list = []
        with _flex_on_cpu(calls), mock.patch.object(kernel, "_compiled_flex", wraps=kernel._compiled_flex) as flex:
            out, _ = kernel.inkling2_relative_flex_attention(
                None, *qkv, None, head_dim**-0.5, sliding_window=64, position_bias=bias, sinks=sinks
            )
            received.append(
                flex.call_args.args[0].untyped_storage().data_ptr() == leaves[0].untyped_storage().data_ptr()
            )
        out.backward(grad)
        return [out.detach(), *(leaf.grad for leaf in leaves)]

    strided = run(lambda t: t)
    contiguous = run(lambda t: t.contiguous())
    assert received == [True, False]
    for got, want in zip(strided, contiguous, strict=True):
        assert torch.equal(got, want)


def _backward_nodes(tensor: torch.Tensor) -> list[str]:
    seen, stack, names = set(), [tensor.grad_fn], []
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.append(type(node).__name__)
        stack.extend(next_node for next_node, _ in node.next_functions)
    return names


@pytest.mark.parametrize(("batch", "padded_rows"), [(2, False), (1, False), (3, True)])
def test_no_full_size_slice_backward_around_the_kernel(batch, padded_rows):
    """One call takes the inputs whole and several take rows through split: no index whose backward zeroes a tensor
    of the input's size and copies the gradient in (1 GiB of relative-logits gradient a call at 4096x5, HF job
    6b17185c), and no full-length slice of the output."""
    gen = torch.Generator().manual_seed(3)
    length = 160
    q, k, v = (torch.randn(batch, length, n, 16, generator=gen).transpose(1, 2).requires_grad_() for n in (4, 2, 2))
    states = torch.randn(batch, length, 4, 4, generator=gen).requires_grad_()
    sinks = torch.randn(batch, 4, length, 1, generator=gen).requires_grad_()
    mask = None
    if padded_rows:
        mask = torch.ones(batch, length, dtype=torch.long)
        mask[1, :7] = 0
    calls: list = []
    with _flex_on_cpu(calls, compiled=False):
        bias = kernel.relative_logits(states, torch.randn(4, 24, generator=gen))
        out, _ = kernel.inkling2_relative_flex_attention(
            None, q, k, v, mask, 0.25, sliding_window=40, position_bias=bias, sinks=sinks
        )
    nodes = _backward_nodes(out)
    assert "SliceBackward0" not in nodes, nodes
    assert ("SplitBackward0" in nodes) == padded_rows
    assert len(calls) == (batch if padded_rows else 1)


def _live_bytes_after(fn, trace_path) -> int:
    """Bytes the CPU allocator holds after ``fn`` beyond what it held before: everything still alive, whoever holds
    it (an autograd node's saved tensor, a hook's closure, a Python reference)."""
    from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = fn()
        gc.collect()
    prof.export_chrome_trace(str(trace_path))
    events = json.loads(trace_path.read_text())["traceEvents"]
    memory = [e["args"] for e in events if e.get("name") == "[memory]"]
    return result, memory[-1]["Total Allocated"] - (memory[0]["Total Allocated"] - memory[0]["Bytes"])


def test_kept_attention_holds_what_it_counts_and_no_relative_logits(monkeypatch, tmp_path):
    """The forward's whole footprint, by the allocator: a kept call holds what its hooks count, within 2%, beyond what
    the same step holds under full checkpointing, and no call's relative logits outlive the forward. At a605ee19 the
    pack hook's closure held the logits (autograd keeps a saved tensor's pack hook alive with it), 48 KiB a token a call
    at Mini's dims the count missed: on the H200 (HF job 6b1770ce) 4096x5, 1024x16 and 8192x2 ran out of memory in the
    forward of the first step that kept all 48 calls."""
    logits: list = []
    build = kernel.relative_logits

    def tracked(states, proj):
        out = build(states, proj)
        logits.append(weakref.ref(out))
        return out

    for module in (kernel, inkling2_family, inkling2_wave2):
        if hasattr(module, "relative_logits"):
            monkeypatch.setattr(module, "relative_logits", tracked)
    counted: list = []
    monkeypatch.setattr(sac, "_note_kept_attention", lambda keep, held=None, **_: counted.append(keep.kept_bytes))
    model = _make_lora_model(torch.float32)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(0, vocab, (2, _LENGTH), generator=torch.Generator().manual_seed(1))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

    def step(keep_attention: bool):
        calls: list = []
        with _flex_on_cpu(calls):
            for _ in range(2):  # the first step warms every cache the second would otherwise count
                model.zero_grad(set_to_none=True)
                gc.collect()
                logits.clear()
                counted.clear()
                with _plan(model, selective=False, keep_attention=keep_attention):
                    loss, held = _live_bytes_after(
                        lambda: model(input_ids=input_ids, labels=input_ids, use_cache=False).loss,
                        tmp_path / "trace.json",
                    )
                    alive = sum(ref() is not None for ref in logits)
                    loss.backward()
        assert logits
        return held, alive, sum(counted), len(counted)

    held_full, alive_full, _, _ = step(keep_attention=False)
    held_keep, alive_keep, count, kept_calls = step(keep_attention=True)
    assert kept_calls and alive_full == alive_keep == 0
    extra = held_keep - held_full
    assert count * 0.9 <= extra <= count * 1.02, (extra, count)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def _mini_48_call_schedule() -> tuple[bool, ...]:
    per_layer_full = [((i + 1) % 6 == 0) for i in range(24)]
    schedule = list(per_layer_full[:6])
    for _ in range(3):
        schedule.extend(per_layer_full[6:18])
    schedule.extend(per_layer_full[18:])
    return tuple(schedule)


# (uncheckpointed, selective, attention kept) per token count of the row's nine points on the measured H200: at the
# price kept attention has before any call measures it, and at two it could measure (logits pinned whole, 65 KiB a
# token a call, as a605ee19 held; logits rebuilt from factors, 17.2 KiB, as on CPU and the H200's 16.2 plus the
# states), each plus 15%.
_FIRST = wave1._KEEP_ATTENTION_GIB_PER_1K_TOK_PER_CALL
_WHOLE = 65 * 1024 * 1024 / _GIB * 1.15
_REBUILT = 17.2 * 1024 * 1024 / _GIB * 1.15
_H200_PLANS = {
    _FIRST: {1024: (48, 0, 0), 2048: (48, 0, 0), 4096: (48, 0, 0), 8192: (48, 0, 0), 16384: (0, 0, 40), 20480: (0, 0, 31)},
    _WHOLE: {1024: (48, 0, 0), 2048: (48, 0, 0), 4096: (48, 0, 0), 8192: (48, 0, 0), 16384: (0, 23, 48), 20480: (0, 4, 48)},
    _REBUILT: {
        1024: (48, 0, 0), 2048: (48, 0, 0), 4096: (48, 0, 0), 8192: (48, 0, 0), 16384: (21, 27, 27), 20480: (2, 46, 46)
    },
}  # fmt: skip
# bd493915's failures (HF job 6b175f36, pre-Wave-9 checkpointed baseline 1.75 GiB/1k): (selective, kept) and the GiB
# the card held when it ran out, at least what the step needed.
_BD493915_OOMS = {20480: (10, 48, 139.6), 16384: (27, 48, 139.7)}
_PRE_WAVE9_CHECKPOINTED_GIB_PER_1K = 1.75


def _predicted_peak_gib(n_tokens: int, skipped: int, selective: int, kept: int, keep_price: float) -> float:
    k = n_tokens / 1024
    return wave1._checkpointed_step_gib(n_tokens, _H200_PLAN_ALLOC) + k * (
        skipped * wave1._ACTIVATION_GIB_PER_1K_TOK_PER_CALL
        + selective * wave1._SAC_GIB_PER_1K_TOK_PER_CALL
        + kept * keep_price
    )


@pytest.mark.parametrize("keep_price", sorted(_H200_PLANS))
@pytest.mark.parametrize("n_tokens", [1024, 2048, 4096, 8192, 16384, 20480])
def test_gc_plan_h200_points_stay_under_130_gib(n_tokens, keep_price):
    """Every point plans inside the H200 card less safety_gib, keeps every checkpointed call's attention or as many as
    fit, full-attention calls first, and runs through 8192x1 with every call uncheckpointed."""
    schedule = _mini_48_call_schedule()
    safety = wave1._DEFAULT_GC_SAFETY_GIB
    skip, selective, kept = wave1._select_gc_plan(
        schedule, n_tokens, _H200_TOTAL, _H200_PLAN_ALLOC, safety_gib=safety, keep_gib_per_1k_tok_per_call=keep_price
    )
    assert (len(skip), len(selective), len(kept)) == _H200_PLANS[keep_price][n_tokens]
    assert not skip & selective and not skip & kept
    peak = _predicted_peak_gib(n_tokens, len(skip), len(selective), len(kept), keep_price)
    assert peak <= _H200_TOTAL / _GIB - safety < 136.5, peak
    full = {i for i, is_full in enumerate(schedule) if is_full}
    if 0 < len(kept) < 48 - len(skip):
        assert full <= kept or kept <= full
    if n_tokens <= 8192:
        assert len(skip) == 48


def test_the_first_price_covers_bd493915s_failures():
    """The price kept attention takes before any call measures it is at least what bd493915's failures imply, the
    logits kept whole and then some, so the first step that keeps attention plans inside the card."""
    for n_tokens, (selective, kept, held) in _BD493915_OOMS.items():
        k = n_tokens / 1024
        pre_w9_ckpt = _H200_PLAN_ALLOC / _GIB + wave1._STEP_FIXED_GIB + _PRE_WAVE9_CHECKPOINTED_GIB_PER_1K * k
        rest = pre_w9_ckpt + k * selective * 0.06
        implied = (held - rest) / (kept * k)
        assert 2 * implied <= _FIRST, (n_tokens, implied)
        assert implied <= _WHOLE, (n_tokens, implied)


def test_kept_attention_is_priced_by_what_a_call_measured(monkeypatch):
    monkeypatch.setattr(sac, "_kept_bytes_per_token", {})
    assert sac.kept_attention_gib_per_1k_tok() == sac.KEEP_FIRST_GIB_PER_1K_TOK
    keep = kernel.AttentionKeep()
    keep.kept_bytes, keep.tokens = 17_612 * 100, 100
    sac._note_kept_attention(keep)
    assert sac.kept_attention_gib_per_1k_tok(False) == pytest.approx(17_612 * 1024 / _GIB * 1.15)
    keep.kept_bytes = 10 * 100  # a smaller measurement leaves the price at the largest
    sac._note_kept_attention(keep)
    assert sac.kept_attention_gib_per_1k_tok(False) == pytest.approx(17_612 * 1024 / _GIB * 1.15)


def test_full_and_sliding_calls_are_priced_apart(monkeypatch):
    """A full-attention call split onto FlashAttention-3 keeps its merged output too (HF job 6b18a2de: the plan
    priced every call at the dearest one's measurement and kept 4 selective calls at 4096x5 for 21 before). Each kind
    is priced by its own measurements, the first price until it has one; with no kind named, the dearer."""
    monkeypatch.setattr(sac, "_kept_bytes_per_token", {})
    keep = kernel.AttentionKeep()
    keep.kept_bytes, keep.tokens = 23_000 * 100, 100
    sac._note_kept_attention(keep, full=True)
    assert sac.kept_attention_gib_per_1k_tok(True) == pytest.approx(23_000 * 1024 / _GIB * 1.15)
    assert sac.kept_attention_gib_per_1k_tok(False) == sac.KEEP_FIRST_GIB_PER_1K_TOK
    keep.kept_bytes = 17_300 * 100
    sac._note_kept_attention(keep, full=False)
    assert sac.kept_attention_gib_per_1k_tok(False) == pytest.approx(17_300 * 1024 / _GIB * 1.15)
    assert sac.kept_attention_gib_per_1k_tok() == pytest.approx(23_000 * 1024 / _GIB * 1.15)


def test_the_plan_charges_each_kind_its_own_price():
    """At 4096x5 the 8 full-attention calls at 23 KiB a token and the 40 sliding ones at 17.3 buy back the selective
    calls a single 23 KiB price for all 48 gives away, and partial keep takes the full-attention calls first."""
    schedule = _mini_48_call_schedule()
    full, sliding = (kib * 1024 * 1024 / _GIB * 1.15 for kib in (23.0, 17.3))
    split = wave1._select_gc_plan(
        schedule, 20480, _H200_TOTAL, _H200_PLAN_ALLOC, keep_gib_per_1k_tok_per_call=(full, sliding)
    )
    single = wave1._select_gc_plan(schedule, 20480, _H200_TOTAL, _H200_PLAN_ALLOC, keep_gib_per_1k_tok_per_call=full)
    assert len(split[0]) + len(split[2]) == len(single[0]) + len(single[2]) == 48
    assert (len(split[0]), len(split[1])) > (len(single[0]), len(single[1]))
    peak = wave1._checkpointed_step_gib(20480, _H200_PLAN_ALLOC) + 20 * (
        len(split[0]) * wave1._ACTIVATION_GIB_PER_1K_TOK_PER_CALL
        + len(split[1]) * wave1._SAC_GIB_PER_1K_TOK_PER_CALL
        + (8 - sum(schedule[i] for i in split[0])) * full
        + (40 - sum(not schedule[i] for i in split[0])) * sliding
    )
    assert peak <= _H200_TOTAL / _GIB - wave1._DEFAULT_GC_SAFETY_GIB
    # A tight budget keeps the full-attention calls before any sliding one.
    _, _, kept = wave1._select_gc_plan(
        schedule, 20480, _H200_TOTAL, _H200_PLAN_ALLOC, keep_gib_per_1k_tok_per_call=(0.2, 0.2)
    )
    flags = [i for i, is_full in enumerate(schedule) if is_full]
    assert 0 < len(kept) < 48 and set(flags) <= kept


# a605ee19's failures (HF job 6b1770ce): (selective, kept) of the step that ran out of memory in its forward, from 49.3
# GiB allocated, at the 16.2 KiB a token a call its hooks counted.
_A605EE19_OOMS = {20480: (16, 48), 16384: (33, 48)}


def test_the_pinned_logits_account_for_a605ee19s_failures():
    """Priced at what its hooks counted, each failed step fit the card; with the 48 KiB of logits each kept call
    pinned on top, it needed more than the card's 139.8 GiB. Without the pin, the step it now plans keeps the safety."""
    counted = 16.2 * 1024 * 1024 / _GIB
    pinned = counted + 48 * 1024 * 1024 / _GIB
    for n_tokens, (selective, kept) in _A605EE19_OOMS.items():
        k = n_tokens / 1024
        pre_w9_ckpt = _H200_PLAN_ALLOC / _GIB + wave1._STEP_FIXED_GIB + _PRE_WAVE9_CHECKPOINTED_GIB_PER_1K * k
        assert pre_w9_ckpt + k * (selective * 0.06 + kept * counted * 1.15) <= 124.0
        assert pre_w9_ckpt + k * (selective * 0.06 + kept * pinned) > 139.8
        skip, now_selective, now_kept = wave1._select_gc_plan(
            _mini_48_call_schedule(),
            n_tokens,
            _H200_TOTAL,
            _H200_PLAN_ALLOC,
            keep_gib_per_1k_tok_per_call=counted * 1.15,
        )
        assert len(skip) + len(now_kept) == 48
        peak = _predicted_peak_gib(n_tokens, len(skip), len(now_selective), len(now_kept), counted * 1.15)
        assert peak <= _H200_TOTAL / _GIB - wave1._DEFAULT_GC_SAFETY_GIB


def test_kept_attention_is_priced_by_what_the_allocator_still_holds_when_more(monkeypatch):
    monkeypatch.setattr(sac, "_kept_bytes_per_token", {})
    keep = kernel.AttentionKeep()
    keep.kept_bytes, keep.tokens = 16_000 * 100, 100
    sac._note_kept_attention(keep, held_bytes=64_000 * 100)
    assert sac.kept_attention_gib_per_1k_tok(False) == pytest.approx(64_000 * 1024 / _GIB * 1.15)
    # An allocator count below the hooks' (the call freed something older) leaves the hooks' count in charge.
    monkeypatch.setattr(sac, "_kept_bytes_per_token", {})
    sac._note_kept_attention(keep, held_bytes=-5)
    assert sac.kept_attention_gib_per_1k_tok(False) == pytest.approx(16_000 * 1024 / _GIB * 1.15)


def test_new_storage_bytes_skips_the_inputs_storage():
    hidden = torch.zeros(4, 8)
    out = torch.zeros(4, 8)
    assert sac._new_storage_bytes((out, hidden[1:]), (hidden,)) == out.untyped_storage().nbytes()
    assert sac._new_storage_bytes(out.view(-1), (hidden,)) == out.untyped_storage().nbytes()


@pytest.mark.parametrize("prices", [_FIRST, (23.1 * 1024 * 1024 / _GIB * 1.15, 16.9 * 1024 * 1024 / _GIB * 1.15)])
def test_32768x1_plans_inside_the_card(prices):
    """At 32,768 tokens on one row the plan keeps attention full-first (and upgrades to selective once rebuilt prices
    land), predicting its peak inside the card less safety_gib."""
    schedule = _mini_48_call_schedule()
    skip, selective, kept = wave1._select_gc_plan(
        schedule, 32768, _H200_TOTAL, _H200_PLAN_ALLOC, keep_gib_per_1k_tok_per_call=prices
    )
    assert not skip and len(kept) > 0
    full = {i for i, is_full in enumerate(schedule) if is_full}
    assert full <= kept or kept <= full
    full_price, sliding_price = prices if isinstance(prices, tuple) else (prices, prices)
    peak = wave1._checkpointed_step_gib(32768, _H200_PLAN_ALLOC) + 32 * (
        len(selective) * wave1._SAC_GIB_PER_1K_TOK_PER_CALL
        + len(kept & full) * full_price
        + len(kept - full) * sliding_price
    )
    assert peak <= _H200_TOTAL / _GIB - wave1._DEFAULT_GC_SAFETY_GIB


def test_a_card_without_room_for_kept_attention_keeps_none():
    skip, selective, kept = wave1._select_gc_plan(_mini_48_call_schedule(), 32768, 80 * _GIB, 58 * _GIB)
    assert skip == selective == kept == frozenset()


def test_first_training_forward_holds_selective_and_kept_off():
    model = torch.nn.Linear(2, 2)
    assert wave1._is_first_training_forward(model)
    assert not wave1._is_first_training_forward(model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
