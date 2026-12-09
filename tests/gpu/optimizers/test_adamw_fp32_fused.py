#!/usr/bin/env python
"""The fused fp32 AdamWBF16 step writes the eager fp32 step's bits on CUDA, at the launch cap and beside bf16 params,
and how much GPU time it saves at a Mistral Small 4 EP8 rank's expert shapes."""

import statistics

import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16, _tensors_per_launch
from tests.common.adamw_bf16_reference import PerParameterAdamWBF16
from tests.common.adamw_fp32_reference import fp32_step_mismatches
from tests.common.device_step_skip import adamw_bf16_builder, device_skip_mismatches
from tests.common.harness import gpu_test_main, record_check

# Past _MAX_TENSORS_PER_LAUNCH, so a full launch goes out mid-step; odd sizes take the unaligned specializations.
_MANY_SIZES = tuple(64 + (i % 7) * 33 for i in range(300))
# One EP8 rank's local experts of one Mistral Small 4 layer (16 of 128, hidden 4096, expert intermediate 2048):
# gate_up and down, fp32 masters under fp32_experts.
_MISTRAL_LAYER_EXPERTS = ((16, 2 * 2048, 4096), (16, 4096, 2048))
_TIMED_LAYERS = 4
# fp32 elements a Mistral Small 4 EP8 rank steps: 14.50B local expert params plus an eighth of 3.01B non-expert ones.
_MISTRAL_RANK_PARAMS = 14.87e9
_WARMUP, _TIMED = 2, 5


def _bit_mismatches(params_a, params_b, a: torch.optim.Optimizer, b: torch.optim.Optimizer, label: str) -> list[str]:
    found = []
    for i, (pa, pb) in enumerate(zip(params_a, params_b, strict=True)):
        pairs = [("param", pa.detach(), pb.detach())]
        pairs += [(key, a.state[pa][key], b.state[pb][key]) for key in ("exp_avg", "exp_avg_sq") if key in a.state[pa]]
        for name, x, y in pairs:
            # Bits, so a -0.0 against a +0.0 counts.
            bits = (x.view(torch.int32), y.view(torch.int32)) if x.dtype == torch.float32 else (x, y)
            if not torch.equal(*bits):
                found.append(f"{label} {name}[{i}]")
    return found


def test_fp32_step_matches_eager_bit_for_bit():
    """Two decay groups on their own betas and lr, odd offsets, an intermittent grad, clip-scaled steps, a skipped step
    that must write nothing, and an armed step that must write as unflagged."""
    mismatches = fp32_step_mismatches("cuda", exact=False)
    assert not mismatches, mismatches[:20]


def test_fp32_step_matches_eager_on_exact_products():
    mismatches = fp32_step_mismatches("cuda", exact=True)
    assert not mismatches, mismatches[:20]


def test_many_tensors_cross_the_launch_cap():
    generator = torch.Generator(device="cuda").manual_seed(3)
    values = [torch.randn(n, generator=generator, device="cuda") for n in _MANY_SIZES]
    fused_params = [nn.Parameter(v.clone()) for v in values]
    eager_params = [nn.Parameter(v.clone()) for v in values]
    fused = AdamWBF16([(f"w{i}", p) for i, p in enumerate(fused_params)], lr=1e-3, weight_decay=0.1)
    eager = AdamWBF16([(f"w{i}", p) for i, p in enumerate(eager_params)], lr=1e-3, weight_decay=0.1, use_triton=False)
    found = []
    for step in range(1, 4):
        grads = [torch.randn(n, generator=generator, device="cuda") for n in _MANY_SIZES]
        for params in (fused_params, eager_params):
            for p, grad in zip(params, grads, strict=True):
                p.grad = grad.clone()
        if step == 2:
            for optimizer in (fused, eager):
                optimizer.defer_grad_scale(torch.tensor(0.7, device="cuda"))
        fused.step()
        eager.step()
        found += _bit_mismatches(fused_params, eager_params, fused, eager, f"step {step}")
    assert not found, found[:20]


def test_mixed_dtypes_match_the_per_parameter_oracle():
    """bf16 params beside fp32 ones: the bf16 kernel and its launches are unchanged by the fp32 ones."""
    shapes = (((4099,), torch.bfloat16), ((33, 65), torch.float32), ((1024,), torch.bfloat16), ((17,), torch.float32))

    def build(cls):
        generator = torch.Generator().manual_seed(5)
        params = [nn.Parameter(torch.randn(s, generator=generator).to("cuda", d)) for s, d in shapes]
        return params, cls([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2, weight_decay=0.1)

    (fused_params, fused), (oracle_params, oracle) = build(AdamWBF16), build(PerParameterAdamWBF16)
    found = []
    for step in range(1, 5):
        generator = torch.Generator(device="cuda").manual_seed(50 + step)
        grads = [torch.randn(p.shape, generator=generator, device="cuda").to(p.dtype) for p in fused_params]
        for params in (fused_params, oracle_params):
            for p, grad in zip(params, grads, strict=True):
                p.grad = grad.clone()
        if step % 2:
            for optimizer in (fused, oracle):
                optimizer.defer_grad_scale(torch.tensor(0.3, device="cuda"))
        fused.step()
        oracle.step()
        found += _bit_mismatches(fused_params, oracle_params, fused, oracle, f"step {step}")
    assert not found, found


def test_aten_divides_by_a_host_scalar_as_one_product():
    """The premise the kernel's bc2_sqrt row rests on (_write_aten_reciprocals): a division by a host scalar is the
    product with the quotient 1 / scalar that ATen itself returns, at bias corrections from the first step to a
    converged one."""
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.rand(1 << 20, generator=generator, device="cuda") * 4.0
    one = torch.ones(1, device="cuda")
    for step in (1, 2, 3, 10, 100, 1000, 10_000):
        divisor = (1.0 - 0.999**step) ** 0.5
        assert torch.equal((x / divisor).view(torch.int32), (x * (one / divisor)).view(torch.int32)), step


def _rounding_forms(metrics: dict) -> None:
    """Which candidate rounding of ``addcmul_`` and of a host-scalar division ATen's CUDA ops match on this build, as
    metrics (no check), so a parity failure names the op that rounds otherwise. FMAs are emulated in float64, whose
    one extra rounding can miss a true FMA only on a double-rounding tie."""
    generator = torch.Generator(device="cuda").manual_seed(11)
    a = torch.randn(1 << 20, generator=generator, device="cuda")
    g = torch.randn(1 << 20, generator=generator, device="cuda")
    alpha = torch.tensor(1.0 - 0.999, device="cuda")
    eager = a.clone().addcmul_(g, g, value=1.0 - 0.999)

    def fma(x, y, z):
        return (x.double() * y.double() + z.double()).float()

    forms = {
        "value_times_product_fma": fma(alpha, g * g, a),
        "scaled_grad_times_grad_fma": fma(alpha * g, g, a),
        "value_times_product_unfused": a + alpha * (g * g),
        "scaled_grad_times_grad_unfused": a + (alpha * g) * g,
    }
    for name, value in forms.items():
        metrics[f"addcmul_matches_{name}"] = torch.equal(eager.view(torch.int32), value.view(torch.int32))
    x = torch.rand(1 << 20, generator=generator, device="cuda") * 4.0
    divisor = (1.0 - 0.999) ** 0.5
    quotient = x / divisor
    inverses = {
        "aten_quotient": torch.ones(1, device="cuda") / divisor,
        "fp32_reciprocal_of_fp32_divisor": torch.ones(1, device="cuda") / torch.tensor(divisor, device="cuda"),
        "fp32_rounded_float64_reciprocal": torch.tensor(1.0 / divisor, dtype=torch.float32, device="cuda"),
    }
    for name, inverse in inverses.items():
        metrics[f"division_matches_{name}"] = torch.equal(quotient.view(torch.int32), (x * inverse).view(torch.int32))
    metrics["division_matches_fp32_true_division"] = torch.equal(
        quotient.view(torch.int32), (x / torch.tensor(divisor, device="cuda")).view(torch.int32)
    )


def test_the_bit_comparison_sees_one_ulp():
    """A true division in place of the reciprocal moves some quotients by one ulp, which the bit comparison flags."""
    generator = torch.Generator(device="cuda").manual_seed(8)
    x = torch.rand(1 << 20, generator=generator, device="cuda")
    divisor = (1.0 - 0.999**3) ** 0.5
    divided = x / torch.tensor(divisor, device="cuda")
    assert not torch.equal((x / divisor).view(torch.int32), divided.view(torch.int32))


def test_device_skip_is_exact():
    build = adamw_bf16_builder("cuda")
    mismatches = device_skip_mismatches(build, build)
    assert not mismatches, mismatches


def _gpu_ms(optimizer: torch.optim.Optimizer) -> float:
    for _ in range(_WARMUP):
        optimizer.step()
    times = []
    for _ in range(_TIMED):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        optimizer.step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _check_mistral_expert_step_time(metrics: dict) -> None:
    """Eager and fused over :data:`_TIMED_LAYERS` layers of one rank's fp32 expert shards, matched bit for bit after
    their first step; the saving is scaled to a full rank's fp32 params."""
    shapes = [shape for _ in range(_TIMED_LAYERS) for shape in _MISTRAL_LAYER_EXPERTS]
    params = {}
    for name, use_triton in (("fused", True), ("eager", False)):
        generator = torch.Generator(device="cuda").manual_seed(9)
        group = [nn.Parameter(torch.randn(s, generator=generator, device="cuda") * 0.02) for s in shapes]
        for p in group:
            p.grad = torch.randn(p.shape, generator=generator, device="cuda") * 1e-3
        optimizer = AdamWBF16([(f"e{i}", p) for i, p in enumerate(group)], lr=1e-5, use_triton=use_triton)
        optimizer.step()
        params[name] = (group, optimizer)
    found = _bit_mismatches(
        *(params[name][0] for name in ("fused", "eager")), params["fused"][1], params["eager"][1], ""
    )
    assert not found, found
    count = sum(p.numel() for p in params["fused"][0])
    for name, (_, optimizer) in params.items():
        metrics[f"gpu_ms_per_step_fp32_{name}"] = _gpu_ms(optimizer)
    fused_ms, eager_ms = metrics["gpu_ms_per_step_fp32_fused"], metrics["gpu_ms_per_step_fp32_eager"]
    metrics["fp32_params_timed"] = count
    metrics["fused_tb_per_s"] = 28.0 * count / (fused_ms * 1e-3) / 1e12
    metrics["eager_over_fused"] = eager_ms / fused_ms
    metrics["mistral_rank_ms_saved_per_step"] = (eager_ms - fused_ms) * _MISTRAL_RANK_PARAMS / count
    metrics["launch_width"] = _tensors_per_launch(torch.device("cuda", torch.cuda.current_device()))
    assert fused_ms < eager_ms, metrics


@gpu_test_main(exact_world_size=1, prefix="adamw_fp32_fused", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "fp32_step_matches_eager_bit_for_bit", test_fp32_step_matches_eager_bit_for_bit)
    record_check(checks, "fp32_step_matches_eager_on_exact_products", test_fp32_step_matches_eager_on_exact_products)
    record_check(checks, "many_tensors_cross_the_launch_cap", test_many_tensors_cross_the_launch_cap)
    record_check(
        checks, "mixed_dtypes_match_the_per_parameter_oracle", test_mixed_dtypes_match_the_per_parameter_oracle
    )
    record_check(
        checks,
        "aten_divides_by_a_host_scalar_as_one_product",
        test_aten_divides_by_a_host_scalar_as_one_product,
    )
    record_check(checks, "the_bit_comparison_sees_one_ulp", test_the_bit_comparison_sees_one_ulp)
    record_check(checks, "device_skip_is_exact", test_device_skip_is_exact)
    metrics: dict = {}
    _rounding_forms(metrics)
    record_check(checks, "mistral_expert_step_time", lambda: _check_mistral_expert_step_time(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
