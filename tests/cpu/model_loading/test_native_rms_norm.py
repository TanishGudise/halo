"""Torch's fused RMSNorm computes each family's eager norm under that family's casting mode, agreeing to bf16 rounding.
A patched module must survive ``torch.save``/``torch.load``; a fused-loss head must refuse to load."""

import functools
import importlib
import io
from types import SimpleNamespace

import pytest
import torch
from liger_kernel.transformers import LigerRMSNorm
from transformers import LagunaConfig, LagunaForCausalLM, Qwen3_5MoeTextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteRMSNorm
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextRMSNormGated
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRMSNorm
from transformers.models.laguna.modeling_laguna import LagunaRMSNorm
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRMSNorm

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS, LigerFamilySpec
from halo.model_loading.liger.fused_modules import (
    _fused_glu_forward,
    _native_rms_norm_class,
    apply_fused_modules,
    apply_fused_modules_to_model,
    fused_gated_rms_norm_forward,
    native_rms_norm_forward,
)
from tests.common.models import TINY_LAGUNA_CONFIG, TINY_QWEN35_MOE_CONFIG
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

NativeNorm = _native_rms_norm_class(Gemma4RMSNorm, casting_mode="gemma")


@pytest.mark.parametrize("with_scale", [True, False])
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32), (torch.bfloat16, torch.float32)],
)
def test_native_norm_matches_eager(with_scale, act_dtype, weight_dtype):
    torch.manual_seed(0)
    eager = Gemma4RMSNorm(96, eps=1e-6, with_scale=with_scale).to(weight_dtype)
    native = NativeNorm(96, eps=1e-6, with_scale=with_scale).to(weight_dtype)
    if with_scale:
        with torch.no_grad():
            eager.weight.normal_(1.0, 0.1)
            native.weight.copy_(eager.weight)
    x = (torch.randn(5, 7, 96) * 3).to(act_dtype)
    x_eager, x_native = x.clone().requires_grad_(), x.clone().requires_grad_()
    grad = torch.randn(5, 7, 96).to(act_dtype)
    out_eager, out_native = eager(x_eager), native(x_native)
    out_eager.backward(grad)
    out_native.backward(grad)
    assert out_native.dtype == out_eager.dtype == act_dtype
    tol = {"rtol": 1e-5, "atol": 1e-5} if act_dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(out_native, out_eager, **tol)
    torch.testing.assert_close(x_native.grad, x_eager.grad, **tol)
    if with_scale:
        torch.testing.assert_close(native.weight.grad, eager.weight.grad, **tol)


def _compare(eager, native, act_dtype):
    with torch.no_grad():
        eager.weight.normal_(1.0, 0.1)
        native.weight.copy_(eager.weight)
    x = (torch.randn(5, 7, 96) * 3).to(act_dtype)
    x_eager, x_native = x.clone().requires_grad_(), x.clone().requires_grad_()
    grad = torch.randn(5, 7, 96).to(act_dtype)
    out_eager, out_native = eager(x_eager), native(x_native)
    out_eager.backward(grad.to(out_eager.dtype))
    out_native.backward(grad.to(out_native.dtype))
    assert out_native.dtype == out_eager.dtype
    tol = {"rtol": 1e-5, "atol": 1e-5} if out_eager.dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(out_native, out_eager, **tol)
    torch.testing.assert_close(x_native.grad, x_eager.grad, **tol)
    torch.testing.assert_close(native.weight.grad, eager.weight.grad, **tol)
    return out_eager, out_native


@pytest.mark.parametrize("norm_cls", [Qwen3MoeRMSNorm, Glm4MoeLiteRMSNorm])
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32), (torch.bfloat16, torch.float32)],
)
def test_llama_mode_matches_the_llama_family_norms(norm_cls, act_dtype, weight_dtype):
    """An fp32 weight times bf16-cast activations returns fp32, and the native norm must too."""
    torch.manual_seed(0)
    eager = norm_cls(96, eps=1e-6).to(weight_dtype)
    native = _native_rms_norm_class(norm_cls, casting_mode="llama")(96, eps=1e-6).to(weight_dtype)
    _compare(eager, native, act_dtype)


def test_gemma_mode_matches_gptoss_norm():
    torch.manual_seed(0)
    eager = GptOssRMSNorm(96, eps=1e-5).to(torch.bfloat16)
    native = _native_rms_norm_class(GptOssRMSNorm, casting_mode="gemma")(96, eps=1e-5).to(torch.bfloat16)
    _compare(eager, native, torch.bfloat16)


def test_the_casting_mode_is_observable_in_bf16():
    """The modes differ by one bf16 rounding before the multiply, visible with a weight far from 1."""
    torch.manual_seed(0)
    eager = Qwen3MoeRMSNorm(96, eps=1e-6).to(torch.bfloat16)
    llama = _native_rms_norm_class(Qwen3MoeRMSNorm, casting_mode="llama")(96, eps=1e-6).to(torch.bfloat16)
    gemma = _native_rms_norm_class(Qwen3MoeRMSNorm, casting_mode="gemma")(96, eps=1e-6).to(torch.bfloat16)
    with torch.no_grad():
        eager.weight.uniform_(0.3, 3.0)
        llama.weight.copy_(eager.weight)
        gemma.weight.copy_(eager.weight)
    x = (torch.randn(64, 96) * 3).to(torch.bfloat16)
    reference = eager(x)
    llama_mismatch = (llama(x) != reference).float().mean().item()
    gemma_mismatch = (gemma(x) != reference).float().mean().item()
    assert llama_mismatch < gemma_mismatch, (llama_mismatch, gemma_mismatch)


@pytest.mark.parametrize(
    "spec", [s for s in LIGER_FAMILY_SPECS if s.rms_norm_kernel == "native"], ids=lambda s: s.model_types[0]
)
def test_the_applier_installs_each_familys_casting_mode(spec):
    """Runs on a stand-in for the modeling module, leaving transformers' classes untouched."""
    module = importlib.import_module(spec.modeling_module)
    names = spec.rms_norm + spec.weightless_rms_norm
    staged = SimpleNamespace(__name__=module.__name__, **{name: getattr(module, name) for name in names})
    apply_fused_modules(staged, spec, {"rms_norm": True})
    other_mode = "llama" if spec.rms_norm_casting_mode == "gemma" else "gemma"
    torch.manual_seed(0)
    x = (torch.randn(64, 96) * 3).to(torch.bfloat16)
    for name in spec.rms_norm:
        eager_cls = getattr(module, name)
        eager = eager_cls(96, 1e-6).to(torch.bfloat16)
        installed = getattr(staged, name)(96, 1e-6).to(torch.bfloat16)
        other = _native_rms_norm_class(eager_cls, casting_mode=other_mode)(96, 1e-6).to(torch.bfloat16)
        assert type(installed) is not eager_cls, f"{name}: the applier installed no native norm"
        with torch.no_grad():
            eager.weight.uniform_(0.3, 3.0)
            installed.weight.copy_(eager.weight)
            other.weight.copy_(eager.weight)
        reference = eager(x)
        installed_mismatch = (installed(x) != reference).float().mean().item()
        other_mismatch = (other(x) != reference).float().mean().item()
        assert installed_mismatch < other_mismatch, (
            f"{name}: the installed {spec.rms_norm_casting_mode!r} mode mismatches the eager norm on "
            f"{installed_mismatch:.1%} of outputs, the {other_mode!r} mode on {other_mismatch:.1%}"
        )


WEIGHTLESS_SPECS = [s for s in LIGER_FAMILY_SPECS if s.weightless_rms_norm]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("spec", WEIGHTLESS_SPECS, ids=lambda s: s.model_types[0])
def test_the_applier_installs_the_native_kernel_on_each_weightless_norm(spec, dtype):
    """On CPU torch's ``rms_norm`` decomposes into the eager ops, so the swap is exact here; CUDA's fused kernel is held
    to the eager norm in tests/gpu/kernels/test_liger_family_kernels.py."""
    module = importlib.import_module(spec.modeling_module)
    names = spec.rms_norm + spec.weightless_rms_norm
    staged = SimpleNamespace(__name__=module.__name__, **{name: getattr(module, name) for name in names})
    apply_fused_modules(staged, spec, {"rms_norm": True})
    torch.manual_seed(0)
    x = (torch.randn(3, 5, 4, 96) * 3).to(dtype)
    grad = torch.randn(3, 5, 4, 96).to(dtype)
    for name in spec.weightless_rms_norm:
        eager_cls = getattr(module, name)
        installed = getattr(staged, name)(1e-6)
        assert type(installed) is not eager_cls, f"{name}: the applier installed no native norm"
        assert type(installed).forward is native_rms_norm_forward and not installed.with_scale
        x_eager, x_native = x.clone().requires_grad_(), x.clone().requires_grad_()
        out_eager, out_native = eager_cls(1e-6)(x_eager), installed(x_native)
        out_eager.backward(grad)
        out_native.backward(grad)
        assert out_native.dtype == out_eager.dtype == dtype
        assert torch.equal(out_native, out_eager), f"{name}: the native norm's output differs"
        assert torch.equal(x_native.grad, x_eager.grad), f"{name}: the native norm's input gradient differs"


class _NormThatGrewAWeight(torch.nn.Module):
    """A listed weightless class after an upstream change gave it a weight."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.full((96,), 2.0))

    def forward(self, hidden_states):
        return hidden_states * self.weight


def test_a_listed_weightless_norm_holding_a_weight_is_refused():
    """Both appliers raise, naming the class, rather than drop the weight."""
    spec = LigerFamilySpec(
        model_types=("x",),
        modeling_module="m",
        rms_norm_kernel="native",
        weightless_rms_norm=("_NormThatGrewAWeight",),
    )
    staged = SimpleNamespace(__name__="m", _NormThatGrewAWeight=_NormThatGrewAWeight)
    apply_fused_modules(staged, spec, {"rms_norm": True})
    with pytest.raises(TypeError, match="_NormThatGrewAWeight is listed as a weightless RMSNorm but holds parameters"):
        staged._NormThatGrewAWeight(1e-6)
    with pytest.raises(TypeError, match="_NormThatGrewAWeight is listed as a weightless RMSNorm but holds parameters"):
        apply_fused_modules_to_model(_NormThatGrewAWeight(1e-6), spec, {"rms_norm": True})


def test_a_weightless_norm_needs_the_native_kernel():
    with pytest.raises(ValueError, match="only the native kernel serves a norm with no weight"):
        LigerFamilySpec(model_types=("x",), modeling_module="m", weightless_rms_norm=("XUnweightedRMSNorm",))


def test_instance_patched_weightless_norms_leave_inkling2_mini_unchanged():
    """Every weightless norm of a built Inkling-2-Mini (block and message residuals, message gates, value norms) is
    bound, and the model's logits and every gradient stay bit-identical on CPU."""
    spec = _spec("inkling2_loop_text")

    def run(patch: bool):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith("query") or "_message_gate." in name:
                    param.normal_(std=0.2)
        bound = 0
        if patch:
            apply_fused_modules_to_model(model, spec, {"rms_norm": True})
            bound = sum(
                1
                for module in model.modules()
                if type(module).__name__ in spec.weightless_rms_norm
                and getattr(module.forward, "func", None) is native_rms_norm_forward
            )
        input_ids = torch.randint(3, 400, (2, 24), generator=torch.Generator().manual_seed(1))
        logits = model(input_ids=input_ids, use_cache=False).logits
        logits.float().square().mean().backward()
        grads = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
        return bound, logits.detach(), grads

    _, eager_logits, eager_grads = run(patch=False)
    bound, native_logits, native_grads = run(patch=True)
    weightless = sum(
        1
        for module in tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).modules()
        if type(module).__name__ in spec.weightless_rms_norm
    )
    assert bound == weightless > 0, f"bound {bound} of {weightless} weightless norms"
    assert torch.equal(native_logits, eager_logits)
    assert native_grads.keys() == eager_grads.keys()
    assert any("_message_gate." in name for name in native_grads), "premise: the looped passes take a gradient"
    assert all(torch.equal(native_grads[name], eager_grads[name]) for name in eager_grads)


def _spec(model_type: str):
    return next(spec for spec in LIGER_FAMILY_SPECS if model_type in spec.model_types)


def _plain_state(module: torch.nn.Module) -> dict:
    return {name: value for name, value in vars(module).items() if name != "forward" and not name.startswith("_")}


@pytest.mark.parametrize(
    ("model_type", "flags", "build", "forward", "hidden"),
    [
        ("qwen3_moe", {"rms_norm": True}, lambda: Qwen3MoeRMSNorm(96, eps=1e-6), native_rms_norm_forward, 96),
        ("laguna", {"rms_norm": True}, lambda: LagunaRMSNorm(96, eps=1e-6), LigerRMSNorm.forward, None),
        (
            "glm5_next",
            {"rms_norm": True},
            lambda: Glm5NextTextRMSNormGated(96, eps=1e-6),
            fused_gated_rms_norm_forward,
            None,
        ),
        (
            "qwen3_5_moe_text",
            {"swiglu": True},
            lambda: Qwen3_5MoeMLP(Qwen3_5MoeTextConfig(**TINY_QWEN35_MOE_CONFIG), intermediate_size=64),
            _fused_glu_forward,
            TINY_QWEN35_MOE_CONFIG["hidden_size"],
        ),
    ],
    ids=("native_norm", "liger_norm", "gated_norm", "fused_glu_mlp"),
)
def test_an_instance_patched_module_survives_torch_save_and_load(model_type, flags, build, forward, hidden):
    """A bound method pickles as a name lookup, so ``torch.load`` fails or silently binds the class's forward. Liger
    and fla kernels are Triton, so those are checked for the binding."""
    torch.manual_seed(0)
    module = build()
    apply_fused_modules_to_model(module, _spec(model_type), flags)
    assert isinstance(module.forward, functools.partial) and module.forward.func is forward, (
        "the instance patch bound no toolkit forward"
    )
    buffer = io.BytesIO()
    torch.save(module, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    assert isinstance(loaded.forward, functools.partial)
    assert loaded.forward.func is forward and loaded.forward.args == (loaded,)
    assert _plain_state(loaded) == _plain_state(module)
    if hidden is not None:
        x = torch.randn(3, 5, hidden)
        assert torch.equal(loaded(x), module(x))


@pytest.mark.parametrize(
    "spec",
    [s for s in LIGER_FAMILY_SPECS if s.modeling_module and s.rms_norm and s.rms_norm_kernel == "liger"],
    ids=lambda s: s.model_types[0],
)
def test_an_instance_patched_liger_norm_runs_the_specs_variant_at_its_own_epsilon(spec):
    """The spec's offset and casting mode select the kernel's variant."""
    module = importlib.import_module(spec.modeling_module)
    for name in spec.rms_norm:
        norm = getattr(module, name)(16, 3e-6)
        apply_fused_modules_to_model(norm, spec, {"rms_norm": True})
        assert norm.forward.func is LigerRMSNorm.forward
        configured = {attr: getattr(norm, attr) for attr in ("variance_epsilon", "offset", "casting_mode")}
        assert configured == {
            "variance_epsilon": 3e-6,
            "offset": spec.rms_norm_offset,
            "casting_mode": spec.rms_norm_casting_mode,
        }, f"{name}: {configured}"


def test_an_instance_patched_fused_loss_head_refuses_torch_load():
    """Its forward is a per-family closure no pickle can reference, and it must not come back running the unfused
    head."""
    model = LagunaForCausalLM(LagunaConfig(**TINY_LAGUNA_CONFIG))
    apply_fused_modules_to_model(model, _spec("laguna"), {"fused_linear_cross_entropy": True})
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    with pytest.raises(AttributeError, match="lce_forward"):
        torch.load(buffer, weights_only=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
