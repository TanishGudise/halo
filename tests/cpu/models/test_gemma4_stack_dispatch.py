#!/usr/bin/env python
"""Gemma 4's fused attention forward (``halo/models/families/gemma4.py``) composed with the fused rotary
(``halo/kernels/rotate_half_rotary.py``) and the ``sdpa_flex_sliding`` backend (``halo/models/attention/
sdpa_flex_sliding.py``): the forward reaches the installed rotary drop-in with Q and K the kernel takes, and resolves
the registered backend through Gemma 4's registry with the arguments its global-layer paths gate on, matching
upstream's forward on the same backend. Every kernel gates on CUDA, so this checks the dispatch, not the kernels."""

import copy
from unittest.mock import patch

import pytest
import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers.modeling_utils import AttentionInterface
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels import rotate_half_rotary
from halo.models.attention import sdpa_flex_sliding
from halo.models.families import gemma4 as gemma4_family

_SPY = "halo_test_gemma4_stack_spy"
_SLIDING_WINDOW = 8


def _config() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        attention_k_eq_v=True,
        sliding_window=_SLIDING_WINDOW,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=0,
        _attn_implementation=_SPY,
    )


@pytest.mark.parametrize("layer_idx", [0, 1], ids=["sliding", "global"])
def test_the_fused_forward_reaches_the_rotary_drop_in_and_the_flex_sliding_backend(monkeypatch, layer_idx):
    # Restored at teardown, so the drop-in installed below stays local to this test.
    monkeypatch.setattr(gemma4_modeling, "apply_rotary_pos_emb", gemma4_modeling.apply_rotary_pos_emb)
    assert rotate_half_rotary.install_gemma4_fused_rotary()
    assert gemma4_modeling.apply_rotary_pos_emb is rotate_half_rotary.gemma4_apply_rotary_pos_emb

    backend = sdpa_flex_sliding.register_flex_sliding_attention()
    assert gemma4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(backend, None) is (
        sdpa_flex_sliding.flex_sliding_attention
    )

    backend_calls = []

    def spy_backend(module, query, key, value, attention_mask, **kwargs):
        backend_calls.append((module, query, key, value, kwargs))
        return sdpa_flex_sliding.flex_sliding_attention(module, query, key, value, attention_mask, **kwargs)

    monkeypatch.setitem(AttentionInterface._global_mapping, _SPY, spy_backend)

    rotary_calls = []
    eager = rotate_half_rotary.rotate_half_rotary_eager

    def spy_eager(x, cos, sin, unsqueeze_dim=1):
        rotary_calls.append((x, cos, sin, unsqueeze_dim))
        return eager(x, cos, sin, unsqueeze_dim)

    torch.manual_seed(7 + layer_idx)
    attn_ref = gemma4_modeling.Gemma4TextAttention(_config(), layer_idx=layer_idx)
    attn_got = copy.deepcopy(attn_ref)
    b, s = 2, 12
    x = torch.randn(b, s, 64)
    pos_emb = (torch.randn(b, s, attn_ref.head_dim), torch.randn(b, s, attn_ref.head_dim))

    out_ref, _ = gemma4_family.UPSTREAM_ATTENTION_FORWARD(
        attn_ref, x, position_embeddings=pos_emb, attention_mask=None, shared_kv_states={}
    )
    backend_calls.clear()
    patched = gemma4_family._attention_forward(gemma4_family.UPSTREAM_ATTENTION_FORWARD)
    with (
        patch.object(gemma4_family, "_can_use_fused_qkv", return_value=True),
        # Off CUDA the drop-in takes the eager expression; reaching it proves the call went through the drop-in.
        patch.object(rotate_half_rotary, "rotate_half_rotary_eager", spy_eager),
    ):
        out_got, _ = patched(attn_got, x, position_embeddings=pos_emb, attention_mask=None, shared_kv_states={})

    # Q and K, each in a layout the CUDA kernel takes rather than refusing back to eager.
    assert len(rotary_calls) == 2
    for tensor, cos, sin, unsqueeze_dim in rotary_calls:
        assert rotate_half_rotary.fusable(tensor, cos, sin, unsqueeze_dim)

    assert len(backend_calls) == 1
    module, query, key, value, kwargs = backend_calls[0]
    assert module is attn_got and module.is_causal
    assert kwargs.get("dropout", 0.0) == 0.0
    assert all(kwargs.get(name) is None for name in sdpa_flex_sliding._SDPA_ONLY_KWARGS)
    if layer_idx == 0:
        assert kwargs["sliding_window"] == _SLIDING_WINDOW
    else:
        # The wide global layer: what the matmul and chunked paths take.
        assert kwargs["sliding_window"] is None
        assert query.shape[-1] == value.shape[-1] == 32
    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
