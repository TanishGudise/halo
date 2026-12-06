#!/usr/bin/env python
"""The fused rotary on CUDA against transformers' own Gemma 4 ``apply_rotary_pos_emb``, bit for bit forward and
backward, at the 26B-A4B attention shapes and batch 1 x 2048 positions, over monotonic, packed-document,
permuted and near-context position ids (``tests/common/gemma4_rotary_positions.py``). The CPU tier runs the same
check at 256 positions under Triton's interpreter; this one runs the real kernel at the row's length."""

from tests.common.gemma4_rotary_positions import SHAPES, gemma4_position_findings, position_patterns
from tests.common.harness import gpu_test_main, record_check

_SEQ = 2048


def test_bit_exact_at_the_row_shapes():
    findings = gemma4_position_findings("cuda", seq=_SEQ)
    assert not findings, findings


@gpu_test_main(exact_world_size=1, prefix="rotary_gemma4_positions", partial_state=False, process_group=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bit_exact_at_the_row_shapes", test_bit_exact_at_the_row_shapes)
    cases = len(SHAPES) * 2 * len(position_patterns(_SEQ, 262144))
    return {"checks": checks, "metrics": {"seq": _SEQ, "cases": cases}}


if __name__ == "__main__":
    run()
