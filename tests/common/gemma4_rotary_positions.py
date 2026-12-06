"""The fused rotary (``halo/kernels/rotate_half_rotary.py``) against transformers' own Gemma 4 ``apply_rotary_pos_emb``,
bit for bit forward and backward, at the 26B-A4B attention shapes (sliding D=256 with 16 query and 8 KV heads, global
proportional D=512 with 16 query and 2 KV heads), its ``cos``/``sin`` from transformers' ``Gemma4TextRotaryEmbedding``
over the position patterns a packed batch hands it: monotonic, packed documents resetting to 0 (some one token long),
a permutation, and offsets near the context length. On CUDA directly; on CPU under ``TRITON_INTERPRET=1`` with
``tests.common.rotary_reference`` imported first for the GPU's bf16 rounding."""

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels.rotate_half_rotary import fusable, rotate_half_rotary

# The 26B-A4B text config's attention and rotary fields; its rotary tables equal the full config's.
_CONFIG = {
    "hidden_size": 2816,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_global_key_value_heads": 2,
    "head_dim": 256,
    "global_head_dim": 512,
    "max_position_embeddings": 262144,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
    },
}
# Layer type -> (query heads, KV heads, head dim, head dims the proportional table leaves unrotated).
SHAPES = {"sliding_attention": (16, 8, 256, 0), "full_attention": (16, 2, 512, 384)}


def position_patterns(seq: int, context: int, seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    lengths = []
    while sum(lengths) < seq:
        lengths.append(int(torch.randint(1, max(2, seq // 10), (1,), generator=gen)))
    lengths[-1] -= sum(lengths) - seq
    lengths[0] = 1  # a one-token document
    lengths[-1] += seq - sum(lengths)
    thirds = [seq // 7, seq // 2, seq - seq // 7 - seq // 2]
    return {
        "monotonic": torch.arange(seq),
        "packed_3_docs": torch.cat([torch.arange(n) for n in thirds]),
        f"packed_{len(lengths)}_docs": torch.cat([torch.arange(n) for n in lengths]),
        "permutation": torch.randperm(seq, generator=gen),
        "offset_near_context": torch.arange(seq) + context - seq,
    }


def _run(fn, x, cos, sin, grad):
    x = x.detach().clone().requires_grad_(True)
    out = fn(x, cos, sin, unsqueeze_dim=2)
    out.backward(grad)
    return out.detach(), x.grad


def gemma4_position_findings(device: str = "cpu", seq: int = 256) -> list[str]:
    """Every (layer type, Q or K, position pattern) case at batch 1 and ``seq`` positions; empty when each is
    bit-identical forward and backward."""
    upstream = gemma4_modeling.apply_rotary_pos_emb
    if getattr(upstream, "_halo_fused_rotary", False):
        return ["transformers' apply_rotary_pos_emb is already the drop-in; the comparison needs the original"]
    config = Gemma4TextConfig(**_CONFIG)
    rotary = gemma4_modeling.Gemma4TextRotaryEmbedding(config).to(device)
    gen = torch.Generator().manual_seed(1)
    findings = []
    for layer_type, (heads_q, heads_kv, dim, unrotated) in SHAPES.items():
        for name, positions in position_patterns(seq, config.max_position_embeddings).items():
            hidden = torch.zeros(1, seq, config.hidden_size, dtype=torch.bfloat16, device=device)
            cos, sin = rotary(hidden, positions[None].to(device), layer_type)
            got_unrotated = int(((cos == 1) & (sin == 0)).all(dim=1).sum())
            if got_unrotated != unrotated:
                findings.append(f"{layer_type}/{name}: {got_unrotated} unrotated dims, expected {unrotated}")
            for role, heads in (("q", heads_q), ("k", heads_kv)):
                case = f"{layer_type}/D={dim}/{role}/{name}"
                x = torch.randn(1, seq, heads, dim, generator=gen).to(torch.bfloat16).to(device)
                grad = torch.randn(1, seq, heads, dim, generator=gen).to(torch.bfloat16).to(device)
                if not fusable(x, cos, sin, 2):
                    findings.append(f"{case}: not fusable")
                    continue
                ref_out, ref_dx = _run(upstream, x, cos, sin, grad)
                out, dx = _run(rotate_half_rotary, x, cos, sin, grad)
                for what, got, want in (("forward", out, ref_out), ("backward", dx, ref_dx)):
                    differ = int((got.view(torch.int16) != want.view(torch.int16)).sum())
                    if differ:
                        findings.append(f"{case}: {what} differs at {differ} elements")
    return findings
