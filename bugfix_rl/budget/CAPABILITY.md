# General capability check

The judges "run a general check for regressions" (AGENTS.md, post-training tracks). This page fixes our own check before any training, so the threshold is not chosen after seeing results. It runs on the base model at CP1 and on both trained arms at CP3, with the same command, served model name, decoding and items.

## Tooling: what Halo has, what it does not

- Halo has **no general benchmark harness**: no `lm_eval`, `lighteval` or `evalplus` in `pyproject.toml`, `uv.lock` or `scripts/`. The ARC-Challenge and HellaSwag numbers in `agent-docs/models/inkling2.md:184` name no tool.
- Halo **does** have `scripts/environments/inference/eval_env.py`. It drives a served model through an environment and needs no install. Its `exam_qa` environment grades multiple choice (A–J) and single numeric answers (`agent-docs/training-methods/async-grpo/environments/tasks/qa-benchmarks.md:40-95`). MMLU-Pro and GSM8K therefore run on the Halo image itself:
  - MMLU-Pro: rename `options` → `choices`, keep the letter `answer`, `--context_fields choices --group_by category`.
  - GSM8K: reduce the `#### N` answer to `N` first (`qa-benchmarks.md:66`).
- IFEval, HumanEval, MBPP and BFCL need an install in a separate eval job: EleutherAI `lm-evaluation-harness` through the served model's **chat** endpoint (`local-chat-completions` with `--apply_chat_template`), tasks `ifeval`, `humaneval_instruct` and `mbpp_instruct` (code execution enabled explicitly). The base-completion `humaneval` / `mbpp` prompts do not match how an instruct model is used, or how it was trained here and the Gorilla `bfcl-eval` package. That is fine: the no-install rule binds the judges' 30-minute reproduce command (AGENTS.md, "The reproduce command"), not our eval jobs. Pin both versions in the eval job and record them.

Every benchmark is served by the same vLLM image as training (`halo:vllm-0.32.0`), with the checkpoint's stock chat template (Instruct-2507 has no thinking mode). Decoding is greedy (`temperature 0`) with one pass. Greedy removes most sampling noise, but not all: batched vLLM decoding is not bitwise deterministic. So the noise floor is measured (below), not assumed. The task eval's decoding (temperature 0.7, 3 seeds, PREREG A1.7) is separate and does not apply here.

## Suite

| Benchmark (what it guards) | Items | Tool | Metric | Paired 95% CI half-width (estimate) |
|---|---|---|---|---|
| MMLU-Pro (knowledge, reasoning) | 1,000, stratified by its 14 categories, fixed seed (cut from 2,000 to fit the $40 eval reserve); full test set is 12,032 | `eval_env.py --env_type exam_qa` | accuracy | ±2.4 pt |
| GSM8K test (math) | 1,319 (all) | `eval_env.py --env_type exam_qa` | accuracy | ±2.1 pt |
| IFEval (instruction following) | 541 (all) | lm-eval `ifeval` | prompt-level strict accuracy | ±3.3 pt |
| HumanEval + MBPP (code generation, the closest neighbour of the trained skill) | 164 + 500 = 664 | lm-eval `humaneval_instruct`, `mbpp_instruct` (chat endpoint) | pass@1, pooled | ±3.0 pt |
| BFCL v3 non-live AST: simple, multiple, parallel, parallel-multiple (tool calling, which RL on a tool env could distort) | about 1,000 (Python categories; confirm the count at run time) | `bfcl-eval`, served model in function-calling mode | AST accuracy | ±2.4 pt |

Item counts other than MMLU-Pro's stratified subset are the published test sets. BFCL's split sizes come from its release and are not checked here.

CI derivation (an estimate, before any data): for a paired comparison on the same n items, where a fraction d of items flips between models, the SE of the difference is about √(d/n). Assuming d = 0.15 (unmeasured; CP1 cannot measure it, since it needs two models), the 95% half-width is 1.96 × √(0.15/n): 1.7 pt at n = 2,000, 2.4 at 1,000, 3.3 at 541. A non-paired comparison would be about 1.5–2× wider. After CP3, report a paired bootstrap over items (10,000 resamples) with the measured flips.

## Noise floor (measured at CP1)

The base model runs the whole suite **twice** at CP1, with the same command and settings. Per benchmark, the rate of items whose correctness flips between the two base runs is the noise floor `d0`, and the base-vs-base difference is the null distribution's centre. A trained-vs-base difference counts only beyond what base-vs-base shows: the paired bootstrap is reported next to the base-vs-base one. The cost of the second pass is in ESTIMATES.md (CP1).

## Threshold: what we treat as a big drop

Fixed now, before results:

- **Fail (we call it a big drop):** on any one benchmark, a point drop of **≥ 3.0 points** absolute (trained − base, base taken as the mean of its two CP1 runs) whose paired bootstrap p-value survives **Holm correction across the five benchmarks** at familywise α = 0.05; **or** a drop of the unweighted mean over the five benchmarks of ≥ 1.5 points with its CI below 0. Without the correction, five tests at 0.05 would flag at least one benchmark about 23% of the time under no change (1 − 0.95^5).
- **Warn:** any benchmark with a Holm-significant drop under 3.0 points. It is reported in the writeup as found.
- **No checkpoint selection on this suite.** PREREG reports the final step of every arm. If a fallback ever chose among checkpoints using this suite, it would use a fixed random half of each benchmark's items (seed recorded) for the choice and report only the other half.
- The judges' own threshold is not published (open question). Ours is meant to be stricter than any reasonable reading of "a big drop".

## Runtime and cost (estimates)

Generated tokens per model, greedy: MMLU-Pro 1,000 × about 800 (chain-of-thought answer), GSM8K 1,319 × 300, IFEval 541 × 400, HumanEval/MBPP 664 × 300, BFCL about 1,000 × 200, so about 1.8M tokens. At an assumed 5–15k aggregate tok/s for a 4B on one H100 under vLLM at high batch (not measured), generation takes 3–9 minutes. Load, harness overhead and code execution bring that to **0.5–1.0 GPU-h per model** on one H100 ($2.1–4.3 at Modal's $4.29/h). Base twice plus arms A and B cost 2–4 GPU-h in total (more with arm C or a second seed). ESTIMATES.md carries this inside CP1 and CP3. CPU-side code execution for HumanEval/MBPP runs in the eval container. Use a sandboxed executor, as the harness itself warns.

## Output

One JSON per model and benchmark under `bugfix_rl/eval/capability/` (the env-eval lane owns that directory): items, predictions, per-item correctness. Item ids come first, so the paired bootstrap runs from the files alone.
