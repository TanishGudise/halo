#!/usr/bin/env python
"""Online GRPO pre-opens the engine's next weight update only after a training round whose push will follow, and only
on the forwarding process."""

from types import SimpleNamespace

import pytest

from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer


@pytest.mark.parametrize(
    ("training", "main", "global_step", "expected"),
    [
        (True, True, 3, 1),
        (True, True, 19, 0),  # the last step's round: no push follows it
        (False, True, 3, 0),  # an evaluation round
        (True, False, 3, 0),  # not the forwarding process
    ],
)
def test_trainer_pre_opens_only_ahead_of_a_push(training, main, global_step, expected):
    calls = []
    trainer = SimpleNamespace(
        model=SimpleNamespace(training=training),
        accelerator=SimpleNamespace(is_main_process=main),
        state=SimpleNamespace(global_step=global_step, max_steps=20),
        vllm_generation=SimpleNamespace(vllm_client=SimpleNamespace(pre_open_update=lambda: calls.append(True))),
    )
    DistributedOnlineGRPOTrainer._pre_open_next_push(trainer)
    assert len(calls) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
