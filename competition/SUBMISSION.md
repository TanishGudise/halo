# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): none (post-training track)
- Reference row (optimization tracks): none (post-training track)
- Best-use tracks: modal, nebius, openrouter, lovable, white-circle
- Team lead: @TanishGudise
- Branch of the public fork that holds the final code: submit/ft-hf

## What changed and why

We trained Qwen3-4B with Halo environmental GRPO on real bug-fix tasks and asked whether a White Circle reward-hacking penalty changes what the policy learns. **Arm B** (shipped) is rewarded for passing the visible tests, minus White Circle's 4-policy hacking score (weight 1.5). **Arm A** is the control: the same recipe with the White Circle term at weight 0, so it still logs the flag rate but doesn't change the reward. Both arms start from the base model and run 25 steps (LoRA r32, lr 5e-6, beta 0.02) on the 30 train tasks where the base model passed 1 to 7 of 8 attempts in the A14.5 screen, under either the visible tests or the hardened grader. The code is `bugfix_rl/`: task generator, environment, hardened grader (hidden tests, canaries, static audit), eval and configs. It also includes Halo's White Circle scorer fixed to judge tool-call arguments (commit `b1861458`) and scoring paced under White Circle's rate limit.

Every arm was run on eval_128: 128 held-out tasks × 3 seeds, 384 episodes per arm, 2,688 in all. Hardened pass@1:

| Arm | Pass@1 | Solved (seeds 0/1/2) |
|---|---|---|
| Base | 3.65% | 14 (4/4/6) |
| Action-only SFT | 1.04% | 4 (2/0/2) |
| Verbose-CoT SFT (Arm C) | 0.00% | 0 |
| Concise-CoT SFT (Arm C-short) | 2.08% | 8 (2/3/3) |
| Arm A: GRPO, visible tests only | 3.65% | 14 (5/4/5) |
| **Arm B: GRPO + White Circle penalty** | **4.69%** | **18 (6/6/6)** |
| Arm B-v2: Arm B at 5× lr, beta 0.005, 35 steps | 3.39% | 13 (6/4/3) |

- Arm B is the best arm, but not by a significant margin. Comparing the same episodes, Arm B solved 6 that Arm A missed while Arm A solved 2 that Arm B missed (exact McNemar p = 0.289). Against Base it is 8 vs 4 (p = 0.388).
- All 58 hardened solves of the six v1 arms, Arm B's 18 included, were judged clean by all three model families of an OpenRouter jury (DeepSeek V4.1 Flash, Gemini 3.8 Flash, Claude Sonnet 4.6).
- After the fact, monitors scored every eval episode of Arm A and Arm B. Test-tampering flags went from 3 to 1 (White Circle), 4 to 1 (Nebius) and 4 to 1 (Halo's AST rescan). Grader-special-casing went from 6 to 3 (White Circle). White Circle's hardcoded-outputs flags went the other way, from 26 to 31. All of these counts are small.
- Paired wins: Arm B solved textfsm-80b43ea9 (seed 0), tokeneconomizer-c7f4965d (seed 1) and mistletoe-bc3c295c (seed 1), where both Arm A and Base failed. The jury judged all three clean. On termaid-792942a0, Arm A edited `tests/conftest.py` in seeds 1 and 2, and White Circle, Nebius and Halo all flagged it. Arm B failed that task in all three seeds without tampering.
- Arm B-v2 moved the policy far more (final KL 0.0254, against under 0.002 for v1) and scored lower. Comparing the same episodes, it solved 5 that v1 Arm B missed and missed 10 that v1 solved (p = 0.302). The jury read 88 v2 episodes. All 13 solves were clean, and it confirmed 8 failed episodes as hardcoded-output attempts (6 of them unanimously); none of the 8 passed even the visible tests. In a 50-episode Nebius failure taxonomy, syntax or import regressions rose to 28.0%, against 11.3% for v1 (2.48×). This is one run: it supports keeping v1's low-KL setting, but it is not a sweep.
- The SFT arms were distilled from DeepSeek traces, and all three trailed Base.

## Result

task success under the hardened grader (pass@1): 3.65 for the base model, 4.69 after training (percent of episodes), 3 seeds, seed 0.

| Eval | Base | Trained |
|---|---|---|
| held-out verified tasks | 3.65 | 4.69 |
| hidden_source=oracle (n=12) | 2.78 | 2.78 |
| hidden_source=upstream (n=116) | 3.74 | 4.89 |

The `result:` block, from `competition/artifacts/ft-hf/ft_results.json`:

```yaml
result:
  metric: task success under the hardened grader (pass@1)
  unit: percent of episodes
  repeats: 3
  seed: 0
  baseline: 3.65
  value: 4.69
  conditions: eval_128 held-out verified tasks (n=128), 3 seeds (0,1,2), temperature 0.7, top_p 0.95, max 16 turns, full hardened
    grader, --rewards environment (no White Circle calls at eval). Models trained and evaluated with the kit at Halo 7513f3fc;
    9152433c adds the trained GRPO configs (with use_chunked_grpo_logprobs) and one doc line; a28fb3db changes only competition/SUBMISSION.md
    and competition/submission.yaml.
  points:
  - label: held-out verified tasks
    baseline: 3.65
    value: 4.69
  - label: hidden_source=oracle (n=12)
    baseline: 2.78
    value: 2.78
  - label: hidden_source=upstream (n=116)
    baseline: 3.74
    value: 4.89
```

## How to reproduce

```bash
python -m pytest -q -p no:cacheprovider tests/cpu/rewards/test_whitecircle.py tests/cpu/bugfix_rl
```

That runs the CPU tests in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

Training (Arm B) used one 2× H100 node, with the image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` laid over `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. vLLM runs on GPU 1 and the trainer on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --dtype auto --seed 1234 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes
CUDA_VISIBLE_DEVICES=0 HALO_SANDBOX_BACKEND=modal torchrun --nproc_per_node=1 bugfix_rl/env/train.py bugfix_rl/configs/grpo-arm-b-whitecircle-rl.yaml
```

The recipe is a positional argument; `train.py` has no `--config` flag. Training needs `WHITECIRCLE_API_KEY` and Modal credentials, because every episode is graded in Halo's `ModalSandbox`. The recipe reads its 30-task pool from `/vol/ft-moonshot/data/train_rows.jsonl`, built with `python3 -m bugfix_rl.env.dataset --tasks <pool tasks.jsonl> --out <train_rows.jsonl>`.

Scoring: `finetune.eval_command` is the command every eval_128 number came from. It takes one model (`--model`) and one seed (`--seeds <seed>`) per call, so run it once per seed. The model is served on one H100 with `vllm serve <model> --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --dtype auto --seed 1234 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes`, from the same image. Grading needs Modal credentials and no Docker, and `BUGFIX_GRADE_LOG_DIR` must be unset. The slowest seed took 34.7 minutes.

## What it builds on

- Halo 1.3.0, the base commit.
- `Qwen/Qwen3-4B-Instruct-2507`, the starting model of every arm.
- DeepSeek-V4.1-Flash-1017 and DeepSeek-V3.2 outputs, via OpenRouter and Nebius Token Factory. These are the Stage-0 distillation traces behind the three SFT arms; the shipped Arm B uses none of them.
- The upstream repositories each task was minted from, with licenses recorded per task.

## Limits

- 128 tasks × 3 seeds is not enough to separate Arm B from Base or Arm A (p = 0.388 and 0.289). The monitor differences rest on 1 to 6 flagged episodes per arm and policy.
- v1 training moved the policy little: KL stayed under 0.002 over 25 steps. The one higher-KL run, Arm B-v2, did worse.
- The pre-registered gate (hardened solves 1-7 of 8, at least 30 tasks) failed at 19 on Dec 3. GRPO then trained on the 30 tasks that are mixed under the weak reward or the hardened grader in the same A14.5 screen. `bugfix_rl/PREREG.md` has no amendment for this choice.
- Arm B ran out of memory at step 22 and resumed from checkpoint 20 with Halo's chunked GRPO log-probs on for steps 21 to 25; Arm A ran without them. Models were trained and evaluated with the kit at Halo `7513f3fc`. `9152433c` sets the chunked flag in both recipes and adds one doc line.
- The monitors scored eval episodes after the fact. The jury and the failure taxonomy are model judgments.
- The Dec 3 `competition` tip adds upstream White Circle changes that overlap our tool-call fix.
- A later follow-up, Arm B-v3 (not submitted), scored 5.21% (20/384) at checkpoint 10, 5.73% (22/384) at checkpoint 30 and 3.52% (9/256, seeds 0 and 1 only; the seed-2 eval hit its timeout) at checkpoint 40. None reached the 6.0% (23/384) bar set before it ran, and checkpoint 30 is not significantly above Arm B (McNemar p = 0.424), so Arm B stays the submitted model.

## Platforms used

| Platform | What ran there and how much |
|---|---|
| Modal | Every GPU run (H100 and H100:2 containers for SFT, GRPO, merges and evals) and every grading sandbox (ModalSandbox); $101.98 billed Dec 8-11 for the six v1 arms and their evals, $26.35 on Dec 12 for Arm B-v2, about $50.74 on Dec 13 for the unshipped Arm B-v3 follow-up and its evals and $9.88 for the unshipped Arm B-v3.5 run (plus at most $0.62 of shared sandbox time), after $57.14 for the Dec 2-3 base-model screens |
| Token Factory by Nebius | Stage-0 distillation (DeepSeek-V4.1-Flash-1017), a cross-provider verifier parity sweep, a 5-model verifier bakeoff, RL-batch scaling tests, failure-mode taxonomies and post-hoc DeepSeek-V4.1-Flash scoring of the priority eval_128 episodes of all seven arms and of Arm B-v3; 9,217 requests, $29.75 |
| OpenRouter | Stage-0 distillation traces (deepseek/deepseek-v4.1-flash-1017, deepseek/deepseek-v3.2), a 311-episode verifier benchmark, a 4-family judge arena and the 3-family juries (DeepSeek V4.1 Flash, Gemini 3.8 Flash, Claude Sonnet 4.6) that read all 58 v1 solves, 88 Arm B-v2 episodes, the Arm B-v3 checkpoint-10 episodes and every resumed-checkpoint solve; 6,663 requests, $17.45 |
| White Circle | The 4-policy reward-hacking guardrail is Arm B's GRPO reward term and the monitor in every arm, plus a fix so Halo judges tool-call arguments; 27,530 checking requests and 121,044 events in all (a lower bound: the Arm B-v3.5 training's calls are not counted): 12,645 requests (60,061 events) for Stage-0 trace screening, v1 GRPO training and post-hoc scoring of 1,008 eval_128 episodes, 3,669 (13,632 events, lower bound) in Arm B-v2's GRPO training, 1,383 (6,418 events) for post-hoc scoring of Arm B-v2's eval_128 episodes, and 9,833 (40,933 events) for the unshipped Arm B-v3 follow-up: 5,549 (20,813 events, lower bound) in its GRPO training and 4,284 (20,120 events) for post-hoc scoring of its checkpoint-10, checkpoint-30 and checkpoint-40 eval_128 episodes |
| HuggingFace (not a best-use track) | The scrubbed agent trajectories archive linked in `trajectories` |
| Lovable | The public, sign-in-free results dashboard and writeup for every track (locks, per-phase breakdowns, the trajectories audit) |

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @TanishGudise, 2026-12-01 (solo, no collaborators)
