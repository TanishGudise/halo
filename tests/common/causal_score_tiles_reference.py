"""The fused score-tile passes (``halo/kernels/causal_score_tiles.py``) under Triton's interpreter against the torch
ops they fuse, in fp64; imported by a fresh process that set ``TRITON_INTERPRET=1`` before importing Triton."""

from __future__ import annotations

import torch

from halo.kernels import causal_score_tiles as tiles

_TOLERANCE = 1e-12
# group, rows (positions), keys, first row's position, scale: tiles past and under a program's rows and columns,
# a tile wholly before the diagonal's start, a fractional scale.
_CASES = ((8, 16, 700, 40, 1.0), (4, 9, 33, 24, 0.3), (1, 5, 517, 512, 0.0625), (8, 3, 24, 21, 1.0))


def _torch(fn, *args):
    saved, tiles.triton = tiles.triton, None
    try:
        return fn(*args)
    finally:
        tiles.triton = saved


def _gap(got, want) -> float:
    return ((got - want).abs().max() / want.abs().max().clamp_min(1e-300)).item()


def interpreted_tile_findings() -> list[str]:
    findings = []
    generator = torch.Generator().manual_seed(0)
    for group, positions, keys, first, scale in _CASES:
        rows, row0, n = positions * group, first * group, 3
        total = row0 + rows
        scores = torch.randn(n, rows, keys, generator=generator, dtype=torch.float64) * 8
        grad = torch.randn(n, rows, keys, generator=generator, dtype=torch.float64)
        label = f"group {group} rows {rows} keys {keys} row0 {row0} scale {scale}"
        lse, lse_ref = (torch.zeros(n, total, dtype=torch.float64) for _ in range(2))
        p = tiles.block_softmax(scores, lse, row0, group, scale, torch.float64)
        p_ref = _torch(tiles.block_softmax, scores, lse_ref, row0, group, scale, torch.float64)
        dot, dot_ref = (torch.zeros(n, total, dtype=torch.float64) for _ in range(2))
        ds = tiles.query_grad_scores(scores, grad, lse_ref, dot, row0, group, scale, torch.float64)
        ds_ref = _torch(tiles.query_grad_scores, scores, grad, lse_ref, dot_ref, row0, group, scale, torch.float64)
        # The key pass reads a transposed tile: keys first..first+keys' against every row from row0.
        key_count = min(keys, 64)
        scores_t = torch.randn(n, key_count, rows, generator=generator, dtype=torch.float64) * 8
        grad_t = torch.randn(n, key_count, rows, generator=generator, dtype=torch.float64)
        got_t = tiles.key_grad_tiles(scores_t, grad_t, lse_ref, dot_ref, first, row0, group, scale, torch.float64)
        want_t = _torch(
            tiles.key_grad_tiles, scores_t, grad_t, lse_ref, dot_ref, first, row0, group, scale, torch.float64
        )
        pairs = {
            "softmax p": (p, p_ref),
            "logsumexp": (lse[:, row0:], lse_ref[:, row0:]),
            "query dS": (ds, ds_ref),
            "row term": (dot[:, row0:], dot_ref[:, row0:]),
            "key p^T": (got_t[0], want_t[0]),
            "key dS^T": (got_t[1], want_t[1]),
        }
        findings += [f"{label} {name}: {_gap(g, w):.1e}" for name, (g, w) in pairs.items() if _gap(g, w) > _TOLERANCE]
    return findings
