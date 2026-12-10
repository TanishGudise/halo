"""The fused MLA q/k/v outputs live in ``[B, S, H, D]`` storage so the flash wrapper's ``transpose(1, 2).contiguous()``
copies nothing, and their grads and ``k_rot`` are read in place. Under TRITON_INTERPRET=1 the outputs and grads match the
contiguous layout's to the bit, and every launch passes Triton the same specialization (each int argument's ``== 1`` and
``% 16`` and each pointer's 16-byte alignment), so the GPU runs the cubins it ran before."""

from __future__ import annotations

import os

import pytest
import torch

from halo.kernels import mistral4_fused_ops as mfops

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="needs TRITON_INTERPRET=1")

_KERNELS = (
    "_mistral4_mla_q_rope_scale_fwd_kernel",
    "_mistral4_mla_q_rope_scale_bwd_kernel",
    "_mistral4_mla_k_rope_expand_fwd_kernel",
    "_mistral4_mla_kv_b_bwd_kernel",
    "_mistral4_mla_k_rot_bwd_kernel",
)


def _old_heads_view(batch, seq_len, n_heads, head_dim, like):
    return torch.empty((batch, n_heads, seq_len, head_dim), device=like.device, dtype=like.dtype)


class _Recorder:
    def __init__(self, name, kernel, log):
        self.name, self.kernel, self.log = name, kernel, log

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            self.log.append((self.name, _signature(args), tuple(sorted(kwargs.items()))))
            return launch(*args, **kwargs)

        return run


def _signature(args) -> tuple:
    out = []
    for a in args:
        if isinstance(a, torch.Tensor):
            out.append(("ptr", a.dtype, a.data_ptr() % 16 == 0))
        elif isinstance(a, bool):
            out.append(("bool", a))
        elif isinstance(a, int):
            out.append(("int", a == 1, a % 16 == 0, -(2**31) <= a < 2**31))
        else:
            out.append((type(a).__name__,))
    return tuple(out)


def _run(monkeypatch, *, old: bool, rope_interleave: bool, beta, k_rot_from_split: bool):
    log: list = []
    for name in _KERNELS:
        monkeypatch.setattr(mfops, name, _Recorder(name, getattr(mfops, name), log))
    if old:
        monkeypatch.setattr(mfops, "_heads_view", _old_heads_view)
        monkeypatch.setattr(mfops, "_strided_as_contiguous", lambda t, _n: t.contiguous())
    B, S, H = 2, 9, 4
    D_nope, D_rope, D_v, kv_lora = 32, 16, 32, 48
    gen = torch.Generator().manual_seed(7 + int(rope_interleave))
    q_in = torch.randn(B, S, H, D_nope + D_rope, generator=gen).requires_grad_(True)
    kv_in = torch.randn(B, S, H, D_nope + D_v, generator=gen).requires_grad_(True)
    compressed = torch.randn(B, S, kv_lora + D_rope, generator=gen).requires_grad_(True)
    k_rot = compressed[..., kv_lora:] if k_rot_from_split else compressed[..., kv_lora:].contiguous()
    angles = torch.randn(B, S, D_rope // 2, generator=gen)
    cos = torch.cat([torch.cos(angles)] * 2, dim=-1)
    sin = torch.cat([torch.sin(angles)] * 2, dim=-1)
    pos = torch.arange(S).repeat(B, 1)
    q = mfops.fused_mistral4_mla_q_rope_scale(
        q_in,
        cos,
        sin,
        pos,
        qk_nope_head_dim=D_nope,
        qk_rope_head_dim=D_rope,
        rope_interleave=rope_interleave,
        llama4_beta=beta,
        orig_max_pos=4,
    )
    k, v = mfops.fused_mistral4_mla_k_rope_expand(
        kv_in,
        k_rot,
        cos,
        sin,
        qk_nope_head_dim=D_nope,
        qk_rope_head_dim=D_rope,
        v_head_dim=D_v,
        rope_interleave=rope_interleave,
    )
    # What the flash wrapper does: [B, H, S, D] -> [B, S, H, D], then .contiguous().
    flash_in = [t.transpose(1, 2) for t in (q, k, v)]
    copies = [not t.is_contiguous() for t in flash_in]
    flash_in = [t.contiguous() for t in flash_in]
    g = torch.Generator().manual_seed(11)
    loss = sum((t * torch.randn(t.shape, generator=g)).sum() for t in flash_in)
    loss.backward()
    values = [t.detach().clone() for t in (q, k, v)] + [q_in.grad, kv_in.grad, compressed.grad]
    return values, copies, log


@pytest.mark.parametrize("rope_interleave", [False, True])
@pytest.mark.parametrize("beta", [0.1, None])
@pytest.mark.parametrize("k_rot_from_split", [True, False])
def test_layout_changes_no_bit_and_no_specialization(monkeypatch, rope_interleave, beta, k_rot_from_split):
    with monkeypatch.context() as m:
        old_values, old_copies, old_log = _run(
            m, old=True, rope_interleave=rope_interleave, beta=beta, k_rot_from_split=k_rot_from_split
        )
    with monkeypatch.context() as m:
        new_values, new_copies, new_log = _run(
            m, old=False, rope_interleave=rope_interleave, beta=beta, k_rot_from_split=k_rot_from_split
        )
    for old, new in zip(old_values, new_values, strict=True):
        assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    assert old_copies == [True, True, True]
    assert new_copies == [False, False, False]
    assert [entry[0] for entry in new_log] == [entry[0] for entry in old_log]
    assert new_log == old_log


def test_a_head_dim_off_16_keeps_the_contiguous_layout():
    like = torch.empty(0)
    assert mfops._heads_view(2, 3, 4, 24, like).is_contiguous()
    assert mfops._heads_view(2, 3, 4, 32, like).transpose(1, 2).is_contiguous()
    odd = torch.randn(2, 3, 4, 40)[..., :24]
    assert mfops._strided_as_contiguous(odd, 3) is not odd
