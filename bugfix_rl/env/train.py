"""Environmental GRPO on the ``bugfix`` environment: the stock training script with the environment registered first,
so the trainer and its Ray actors resolve ``environment_type: bugfix``.

    torchrun --nproc_per_node=<N> bugfix_rl/env/train.py examples/grpo/environmental/bugfix/<recipe>.yaml
"""

import bugfix_rl.env  # noqa: F401 — registers environment_type: bugfix
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
