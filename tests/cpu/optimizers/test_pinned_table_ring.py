#!/usr/bin/env python
"""Unit tests for the reusable 1D-flat pinned host/device table staging rings in AdamWBF16 and grad_norm."""

from __future__ import annotations

import torch

from halo.kernels import grad_norm
from halo.optimizers import adamw_bf16


def _fake_empty_factory(alloc_count: list[int]):
    real_empty = torch.empty

    def fake_empty(*args, **kwargs):
        alloc_count[0] += 1
        kwargs.pop("pin_memory", None)
        kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    return fake_empty


def test_pinned_table_ring_is_contiguous_and_reuses_slots(monkeypatch):
    allocs = [0]
    monkeypatch.setattr(torch, "empty", _fake_empty_factory(allocs))
    ring = adamw_bf16._PinnedTableRing(rows=7, dtype=torch.int64)
    fake_dev = torch.device("cuda", 0)

    seen_ptrs = []
    for step in range(adamw_bf16._TABLE_RING_SLOTS * 2):
        # cols=35 < cap=64 must still return a strictly C-contiguous (7, 35) view!
        table = torch.arange(7 * 35, dtype=torch.int64).reshape(7, 35) + step * 1000
        out = ring.stage(table, fake_dev)
        assert out.shape == (7, 35)
        assert out.is_contiguous()
        assert out.stride() == (35, 1)
        assert torch.equal(out, table)
        seen_ptrs.append(out.data_ptr())

    # Allocated once (16 host + 16 dev = 32), never re-allocated on subsequent steps.
    assert allocs[0] == adamw_bf16._TABLE_RING_SLOTS * 2
    assert len(set(seen_ptrs[: adamw_bf16._TABLE_RING_SLOTS])) == adamw_bf16._TABLE_RING_SLOTS
    assert seen_ptrs[0] == seen_ptrs[adamw_bf16._TABLE_RING_SLOTS]


def test_grad_norm_stage_index_is_contiguous_and_reuses_slots(monkeypatch):
    allocs = [0]
    monkeypatch.setattr(torch, "empty", _fake_empty_factory(allocs))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(grad_norm, "_INDEX_RING", {})
    fake_dev = torch.device("cuda", 0)

    seen_ptrs = []
    for step in range(grad_norm._RING_SLOTS * 2):
        table = torch.arange(3 * 130, dtype=torch.int64).reshape(3, 130) + step * 1000
        out = grad_norm._stage_index(table, fake_dev)
        assert out.shape == (3, 130)
        assert out.is_contiguous()
        assert out.stride() == (130, 1)
        assert torch.equal(out, table)
        seen_ptrs.append(out.data_ptr())

    assert allocs[0] == grad_norm._RING_SLOTS * 2
    assert len(set(seen_ptrs[: grad_norm._RING_SLOTS])) == grad_norm._RING_SLOTS
    assert seen_ptrs[0] == seen_ptrs[grad_norm._RING_SLOTS]
