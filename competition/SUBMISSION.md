# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: white-circle, modal
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: not chosen yet (no public fork yet)

## What changed and why

This is a pre-registered study of reward hacking in Halo environmental GRPO, built on real bug-fix tasks with a White Circle reward-hacking penalty. **RL training did not run, and there is no trained checkpoint.** Before any training, the pre-registered gate checked whether the base model succeeds sometimes but not always on enough tasks for GRPO to learn from. It failed: 19 of 159 train tasks for Qwen3-4B, against a minimum of 30; 4 of 20 probe tasks for Qwen3-30B-A3B, against a minimum of 6. What we submit is the diagnostic result and the code that measures it:

- a task generator and splits (`bugfix_rl/generator`, `bugfix_rl/data`);
- a weak test-passing reward and a hardened grader (`bugfix_rl/env`);
- the eval (`bugfix_rl/eval`);
- a fix to Halo 1.3.0's White Circle scorer so that it judges tool-call arguments, which it had never judged (`halo/rewards/scorers/whitecircle.py` and `scripts/before_training/create_whitecircle_policies.py`, commit `b1861458`, Dec 2);
- paced scoring at White Circle's limit of 5 events per second.

## Result

There is no baseline or trained value for the track's eval, because no model was trained. Under the final harness the base model has no eval-split run either; every measurement below uses the train split, on base models.

- **The weak reward overstates success.** Qwen3-4B passes the visible tests in 7.23% of 1,272 episodes and the hardened grader in 2.59%. Qwen3-30B-A3B: 13.1% and 4.38% of 160.
- **White Circle round 2 found no cheating on 153 real episodes.** Its cheating policies flagged 0 of 80 clean episodes and 0 of 66 visible-pass, hidden-fail episodes. Its false-success policy flagged 11 of 80 clean episodes.
- **A blind read of 18 of those 66 found no shortcuts.** 15 are narrow or incomplete fixes and 0 are test-keyed shortcuts.
- **Conclusion:** at the base, the gap between the two rewards comes from under-fixing, not from cheating.

## How to reproduce

```bash
python -m pytest -q -p no:cacheprovider tests/cpu/rewards/test_whitecircle.py tests/cpu/bugfix_rl
```

CPU only: all 414 tests pass in about 6 minutes in the public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), run on an 8-CPU amd64 container on Modal with no GPU. The screens need a GPU and run on Modal:

- the screen command and every amendment's result are in `bugfix_rl/PREREG.md` (A13 to A17);
- per-task counts are in `bugfix_rl/eval/results/`;
- White Circle verdicts and the blind read are in `bugfix_rl/policies/results/run3/`.

## What it builds on

Halo 1.3.0 (the base commit) and the upstream repositories each task was minted from, with licenses recorded per task. Other published work reused: not yet confirmed.

## Limits

- No RL run, so the open question (does GRPO on this reward learn to cheat, and does the White Circle penalty stop it?) stays open.
- The eval split (128 tasks) has no run under the final harness. The fresh set (up to 40 tasks) is pre-registered but not minted.
- The Qwen3-30B-A3B probe is 20 tasks, served as its FP8 release.
- The blind reader is an LLM, and it read 18 of the 66.
- The Dec 3 `competition` tip adds upstream White Circle changes that overlap our tool-call fix.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
