#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager; and
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's; and
a batch whose rows share one mask, which runs as one call, stays as close to float64 as one call per row."""

import itertools
import time
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks, window: int | None = None) -> torch.Tensor:
    """The eager path of one attention call over one document: the dense relative bias gathered per distance, under a
    causal mask and, with ``window``, the sliding window. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(*query.shape[:2], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    hidden = (distance < 0) if window is None else (distance < 0) | (distance >= window)
    causal = torch.zeros((length, length), device=query.device, dtype=query.dtype)
    causal = causal.masked_fill(hidden, float("-inf"))[None, None]
    layer = _Layer()
    layer.num_key_value_groups = query.shape[1] // key.shape[1]
    out, _ = inkling2_modeling.eager_attention_forward(
        layer, query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"flex {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes ``_KERNEL_OPTIONS``, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


def _batched_alone_and_exact(shape, window, dtype, batch, generator):
    """``(together, alone, exact)``: the output and the five input gradients of one call over the batch, of one call per
    row, and of the float64 eager attention on the same inputs; and the calls each kernel path made."""
    heads, kv_heads, head_dim, extent, length = shape
    sizes = (
        (batch, heads, length, head_dim),
        (batch, kv_heads, length, head_dim),
        (batch, kv_heads, length, head_dim),
        (batch, length, heads, extent),
        (batch, heads, length, 1),
    )
    exact_inputs = [torch.randn(*size, device=DEV, generator=generator, dtype=torch.float64) for size in sizes]
    exact_grad_out = torch.randn(batch, length, heads, head_dim, device=DEV, generator=generator, dtype=torch.float64)
    inputs = [t.to(dtype).requires_grad_() for t in exact_inputs]
    grad_out = exact_grad_out.to(dtype)
    position_ids = torch.arange(length, device=DEV).unsqueeze(0)
    calls = []
    compiled = kernel._compiled_flex

    def counted(query, key, value, **kwargs):
        calls.append(query.shape[0])
        return compiled(query, key, value, **kwargs)

    def attend(query, key, value, relative, sinks):
        out, _ = inkling2_relative_flex_attention(
            _Layer(),
            query,
            key,
            value,
            None,
            head_dim**-0.5,
            sliding_window=window,
            position_bias=relative.transpose(1, 2),
            sinks=sinks,
            position_ids=position_ids,
        )
        return out

    results = []
    with mock.patch.object(kernel, "_compiled_flex", counted):
        for rows in ([slice(None)], [slice(row, row + 1) for row in range(batch)]):
            calls.clear()
            out = torch.cat([attend(*(t[row] for t in inputs)) for row in rows])
            out.backward(grad_out)
            results.append(([out.detach(), *(t.grad for t in inputs)], list(calls)))
            for tensor in inputs:
                tensor.grad = None
    exact_leaves = [t.clone().requires_grad_() for t in exact_inputs]
    query, key, value, relative, sinks = exact_leaves
    exact_out = _eager_attention(query, key, value, relative.transpose(1, 2), sinks, window=window)
    exact_out.backward(exact_grad_out)
    results.append(([exact_out.detach(), *(t.grad for t in exact_leaves)], []))
    return results


def check_batched_call_matches_each_row() -> None:
    """One call over rows that share a mask against one call per row, both against the float64 eager attention: the
    batched call compiles its own graph (a dynamic batch, where one row's graph specializes it to 1), whose generated
    reductions can sum in another order than one row's, so the two agree to rounding, not always to the bit: in one H200
    run an fp32 query gradient differed by 3.0e-7. Two orders of one fp32 or bf16 computation are each off from the exact result by
    at most the same worst-case rounding envelope, so the batched call's error from float64 is held to twice one row's,
    plus one unit in the last place of the tensor's peak for a tensor that one row's call gets exactly."""
    generator = torch.Generator(device=DEV).manual_seed(5)
    tiny = (4, 2, 16, 16)  # heads, KV heads, head width, relative extent
    cases = [
        ((*tiny, length), window, dtype, batch)
        for length, window, dtype, batch in itertools.product(
            (LENGTH, 129, SEVERAL_TILES), (None, 16), (torch.float32, torch.bfloat16), (2, 3)
        )
    ]
    # Inkling-2-Mini's attention: 24 query and 8 KV heads of 128, relative extent 1024, on the bf16 kernel options.
    cases += [((24, 8, 128, 1024, 1024), window, torch.bfloat16, 2) for window in (None, 1024)]
    names = ("output", "query", "key", "value", "relative", "sinks")
    worst = {}
    for shape, window, dtype, batch in cases:
        (together, together_calls), (alone, alone_calls), (exact, _) = _batched_alone_and_exact(
            shape, window, dtype, batch, generator
        )
        assert together_calls == [batch] and alone_calls == [1] * batch, (together_calls, alone_calls)
        for name, got, per_row, reference in zip(names, together, alone, exact, strict=True):
            assert got is not None and per_row is not None, f"{name} has no gradient"
            ulp = torch.finfo(dtype).eps * reference.abs().max().item()
            alone_error = (per_row.double() - reference).abs().max().item()
            together_error = (got.double() - reference).abs().max().item()
            bound = 2 * alone_error + ulp
            assert together_error <= bound, (
                f"{name} at {shape}, window {window}, {dtype}, batch {batch}: the batched call is {together_error:.3e} "
                f"from float64 against one row's {alone_error:.3e} (bound {bound:.3e})"
            )
            gap = (got.float() - per_row.float()).abs().max().item()
            worst[(name, dtype)] = max(worst.get((name, dtype), 0.0), gap)
    gaps = ", ".join(f"{name} {str(dtype).removeprefix('torch.')} {gap:.1e}" for (name, dtype), gap in worst.items())
    log(f"  batched call within twice one row's float64 error in {len(cases)} cases; largest gaps to one row: {gaps}")


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "batched_call_matches_each_row", check_batched_call_matches_each_row)
    return {"checks": checks}


if __name__ == "__main__":
    run()
