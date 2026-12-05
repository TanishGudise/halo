#!/usr/bin/env python
"""The fused score-tile passes of chunked causal attention (``halo/kernels/causal_score_tiles.py``) against the torch
ops they replace, in fp64 under Triton's interpreter in a fresh process."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "CAUSAL_SCORE_TILE_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.causal_score_tiles_reference import interpreted_tile_findings
print({_MARKER!r} + "|".join(interpreted_tile_findings()))
"""


def test_each_pass_matches_the_torch_ops_it_fuses():
    """Softmax with its logsumexp, the query pass's logit gradients and exact row term, the key pass's transposed
    probabilities and logit gradients: tiles past and under a program's tile, before and across the diagonal."""
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
