#!/usr/bin/env python
"""Gemma 4's fused attention forward (``halo/models/families/gemma4.py``) composed with the fused rotary
(``halo/kernels/rotate_half_rotary.py``), its own sliding-window fast path (``gemma4_sliding_attention``) and the
``sdpa_flex_sliding`` backend (``halo/models/attention/sdpa_flex_sliding.py``), at the 26B-A4B head widths (256 on
sliding layers, 512 on global ones): Q and K reach the installed rotary drop-in in a layout the kernel takes on every
path; a D=256 sliding layer takes the fast path, or the backend when the fast path has no FlashAttention; a D=512
global layer resolves the registered backend with the arguments its matmul and chunked paths gate on. Each matches
upstream's forward on the same backend. Every kernel gates on CUDA, so this checks the dispatch, not the kernels."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers.modeling_utils import AttentionInterface
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels import gemma4_fused_ops, rotate_half_rotary
from halo.models.attention import sdpa_flex_sliding
from halo.models.families import gemma4 as gemma4_family

_SPY = "halo_test_gemma4_stack_spy"
_SLIDING, _GLOBAL = 0, 1
_SLIDING_WINDOW = 4
_HIDDEN, _BATCH, _SEQ = 64, 2, 12


def _config() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        hidden_size=_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=256,
        global_head_dim=512,
        attention_k_eq_v=True,
        sliding_window=_SLIDING_WINDOW,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=0,
        _attn_implementation=_SPY,
    )


def _sliding_mask(seq: int, window: int) -> torch.Tensor:
    """Boolean ``[1, 1, S, S]``, True where a query attends: causal, within ``window`` positions."""
    query = torch.arange(seq).unsqueeze(1)
    key = torch.arange(seq).unsqueeze(0)
    return ((key <= query) & (query - key < window)).view(1, 1, seq, seq)


def _reference_sliding_attention(q, k, v, *, window, scale, deterministic=False):
    """What the FA4/FA2 call computes, on ``[B, S, H, D]`` tensors: SDPA under the window's mask."""
    k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2)
    v = v.repeat_interleave(q.shape[2] // v.shape[2], dim=2)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=_sliding_mask(q.shape[1], window),
        scale=scale,
    )
    return out.transpose(1, 2)


class _ReportsCuda(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


@pytest.fixture
def stack(monkeypatch):
    """The rotary drop-in installed, ``sdpa_flex_sliding`` registered behind a recording spy, and the rotary's eager
    expression recorded; all restored at teardown."""
    monkeypatch.setattr(gemma4_modeling, "apply_rotary_pos_emb", gemma4_modeling.apply_rotary_pos_emb)
    assert rotate_half_rotary.install_gemma4_fused_rotary()
    assert gemma4_modeling.apply_rotary_pos_emb is rotate_half_rotary.gemma4_apply_rotary_pos_emb

    backend = sdpa_flex_sliding.register_flex_sliding_attention()
    assert gemma4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(backend, None) is (
        sdpa_flex_sliding.flex_sliding_attention
    )
    calls = {"backend": [], "rotary": []}

    def spy_backend(module, query, key, value, attention_mask, **kwargs):
        calls["backend"].append((module, query, key, value, kwargs))
        return sdpa_flex_sliding.flex_sliding_attention(module, query, key, value, attention_mask, **kwargs)

    monkeypatch.setitem(AttentionInterface._global_mapping, _SPY, spy_backend)
    eager = rotate_half_rotary.rotate_half_rotary_eager

    def spy_eager(x, cos, sin, unsqueeze_dim=1):
        calls["rotary"].append((x, cos, sin, unsqueeze_dim))
        return eager(x, cos, sin, unsqueeze_dim)

    # Off CUDA the drop-in takes the eager expression; reaching it proves the call went through the drop-in.
    monkeypatch.setattr(rotate_half_rotary, "rotate_half_rotary_eager", spy_eager)
    return calls


def _run(stack, layer_idx: int, *, fast_sliding: bool, sliding_attention=None):
    torch.manual_seed(7 + layer_idx)
    attn_ref = gemma4_modeling.Gemma4TextAttention(_config(), layer_idx=layer_idx)
    attn_got = copy.deepcopy(attn_ref)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN)
    pos_emb = (torch.randn(_BATCH, _SEQ, attn_ref.head_dim), torch.randn(_BATCH, _SEQ, attn_ref.head_dim))
    mask = _sliding_mask(_SEQ, _SLIDING_WINDOW) if layer_idx == _SLIDING else None

    out_ref, _ = gemma4_family.UPSTREAM_ATTENTION_FORWARD(
        attn_ref, x, position_embeddings=pos_emb, attention_mask=mask, shared_kv_states={}
    )
    stack["backend"].clear()
    stack["rotary"].clear()
    patched = gemma4_family._attention_forward(gemma4_family.UPSTREAM_ATTENTION_FORWARD)
    with (
        patch.object(gemma4_family, "_can_use_fused_qkv", return_value=True),
        patch.object(gemma4_family, "_can_use_fast_sliding_attn", return_value=fast_sliding),
        patch.object(gemma4_family, "gemma4_sliding_attention", sliding_attention or _reference_sliding_attention),
    ):
        out_got, _ = patched(attn_got, x, position_embeddings=pos_emb, attention_mask=mask, shared_kv_states={})

    # Q and K, each in a layout the CUDA kernel takes rather than refusing back to eager.
    assert len(stack["rotary"]) == 2
    for tensor, cos, sin, unsqueeze_dim in stack["rotary"]:
        assert rotate_half_rotary.fusable(tensor, cos, sin, unsqueeze_dim)
    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-5)
    return attn_got


def _only_backend_call(stack, attn):
    assert len(stack["backend"]) == 1
    module, query, key, value, kwargs = stack["backend"][0]
    assert module is attn and module.is_causal
    assert kwargs.get("dropout", 0.0) == 0.0
    assert all(kwargs.get(name) is None for name in sdpa_flex_sliding._SDPA_ONLY_KWARGS)
    return query, value, kwargs


def test_a_global_layer_reaches_the_flex_sliding_backend_at_d512(stack):
    attn = _run(stack, _GLOBAL, fast_sliding=False)
    query, value, kwargs = _only_backend_call(stack, attn)
    # The wide global layer: what the matmul and chunked paths take.
    assert kwargs["sliding_window"] is None
    assert query.shape[-1] == value.shape[-1] == 512


def test_a_sliding_layer_takes_the_fast_path_at_d256(stack):
    seen = []

    def recording(q, k, v, *, window, scale, deterministic=False):
        seen.append((q, window, scale))
        return _reference_sliding_attention(q, k, v, window=window, scale=scale)

    attn = _run(stack, _SLIDING, fast_sliding=True, sliding_attention=recording)
    assert stack["backend"] == []
    [(query, window, scale)] = seen
    assert query.shape[-1] == 256 and window == _SLIDING_WINDOW and scale == attn.scaling


def test_a_sliding_layer_without_flash_attention_falls_back_to_the_backend(stack):
    attn = _run(stack, _SLIDING, fast_sliding=True, sliding_attention=lambda *args, **kwargs: None)
    _, value, kwargs = _only_backend_call(stack, attn)
    assert kwargs["sliding_window"] == _SLIDING_WINDOW and value.shape[-1] == 256


def test_a_sliding_layer_off_the_fast_path_reaches_the_backend(stack):
    attn = _run(stack, _SLIDING, fast_sliding=False)
    _, _, kwargs = _only_backend_call(stack, attn)
    assert kwargs["sliding_window"] == _SLIDING_WINDOW


@pytest.mark.parametrize("backend", gemma4_fused_ops.GEMMA4_SLIDING_BACKENDS)
def test_only_the_d256_sliding_layer_is_eligible_for_the_fast_path(monkeypatch, backend):
    monkeypatch.setenv(gemma4_fused_ops.GEMMA4_SLIDING_BACKEND_ENV, backend)
    hidden = torch.zeros(_BATCH, _SEQ, _HIDDEN, dtype=torch.bfloat16).as_subclass(_ReportsCuda)
    eligible = {
        layer_idx: gemma4_family._can_use_fast_sliding_attn(
            gemma4_modeling.Gemma4TextAttention(_config(), layer_idx=layer_idx), hidden, None, None, {}
        )
        for layer_idx in (_SLIDING, _GLOBAL)
    }
    assert eligible == {_SLIDING: backend != "stock", _GLOBAL: False}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
