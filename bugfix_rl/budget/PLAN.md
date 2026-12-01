# Training recipe plan: Qwen3-4B environmental GRPO on bug-fix tasks

Status: plan only (CP0). No number on this page is measured on this project. Every value is either a Halo doc fact (file:line cited, Halo 1.3.0 at the lane base commit) or an estimate with its derivation. The smoke run (ESTIMATES.md, item 3) replaces the estimates with measurements before CP2 is launched.

## 1. Model decision, checked against Halo 1.3.0

### Inkling-2-Mini: no supported path to environmental or online GRPO

- `agent-docs/parallelism/expert-parallelism.md:80`: "Inkling-2-Mini | RL weight sync and adapter sync — no engine run has served it, and its spec lists no adapter-sync backend".
- `human-docs/supported-matrix.md:123` (rollout engines table): "Inkling-2-Mini | No: its spec lists no adapter-sync backend, as no engine run has served it | No | No".
- `human-docs/supported-matrix.md:233`: "... and no rollout engine serves it".
- `agent-docs/infrastructure/rollout-servers.md:255-256`: "Inkling-2-Mini (`inkling2_loop`) lists no backend, so no engine serves it." and `:289`: "Inkling-2-Mini lists no backend and is refused on every one."
- `agent-docs/models/inkling2.md:170`: "Routing replay and adapter sync are refused too: ... no engine run has served Mini's adapters."
- Code: `halo/models/moe/family_specs.py:276-284`, `INKLING2_LOOP = replace(INKLING2, ..., adapter_sync_backends=(), ...)`, inheriting Inkling 2's `weight_sync_refusal` (`:270-272`).

Environmental GRPO and online GRPO both need a rollout engine that serves the current policy (weight push or adapter). Mini has neither, on either engine. The only RL path left is offline GRPO, which needs no server (`human-docs/supported-matrix.md:127-128`), but its rollouts would have to come from some other model, so it is not environmental GRPO. Verdict: **confirmed, Mini is out.**

### Inkling-2-Small: supported, but the contract's stated reason needs a correction

- It is supported through adapter sync on the Inkling 2 vLLM tag: `human-docs/supported-matrix.md:122`: "On 1.3.0rc2, Inkling-2-Small on 4× B300, two GPUs training at `ep2` and two serving at TP=2: async GRPO through `rollout_adapter_sync`, attention LoRA and LoRA on `o_proj` with the routed experts, 16 steps each".
- So the smallest measured layout is **4× B300**, not 8. The 8× B300 run is a different one: `agent-docs/models/inkling2.md:182`, DAPO-Math, "8× B300 (two vLLM TP2 engines, EP4 trainer) ... a step takes 322 s on-policy (rollout 125 s, adapter sync 15 s, forward and backward about 200 s)". The contract's sentence "8x B300 in the measured run" should say 4× B300 for the small exam-QA run.
- What is not shown for this task:
  - Both shipped Inkling 2 environmental recipes are closed-book `exam_qa` with `max_turns: 2` and `rollout_max_tokens: 2048` (`examples/grpo/environmental/inkling2/vllm/inkling2-small-exam-qa-attention-lora-ep2.yaml:30-31,42`), so no tool-calling episode has run on it.
  - The server is started with `--tool-call-parser inkling` (`Makefile:378`), but nothing records a parsed call.
  - The server is started with `--max-model-len 16384` (`Makefile:379`), below this task's episodes of up to about 67k tokens. A longer window on two TP2 B300s is unmeasured.
- Memory at EP2: 181.8 GiB of a B300's 267.7 GiB is allocated before the first step (`agent-docs/models/inkling2.md:128`), and the largest packed micro-batch measured, 8,172 tokens, peaked at 226.9 GiB (`:186`).
  - Estimate: at about 3.5 GiB per 1,000 tokens beyond the fixed costs ((226.9 − 181.8 − 8.9 − 7.6) / 8.17, from `:128-132,186`), a B300 at EP2 holds a micro-batch of roughly 19k tokens. That is an extrapolation, not a measurement.
  - This task's late-turn rows (13k–30k tokens, section 4) sit at or past that point. Only B300 has the memory.
- Cost (estimate, ESTIMATES.md section 6): at least about $2,200 per arm (150 steps), so at least $4,400 for the two arms. Qwen3-4B costs about $375 per arm on Modal B200 (expected, sandboxes and grading included). Verdict: **feasible within 4 GPUs (4× B300) on paper, but untested on tool use, served at a 16k window, at the memory edge for long rows, and about 10× the cost.** The contract now gives this reason (CONTRACT.md, model decision).

### Small Halo-supported dense candidates

| | Qwen3-4B (`Qwen/Qwen3-4B`) | Qwen3-4B-Instruct-2507 | Qwen3-8B | Qwen3.5-4B / 9B (dense) |
|---|---|---|---|---|
| Env GRPO weight sync | Dense families sync on both engines (`human-docs/supported-matrix.md:109`; `rollout-servers.md:701`); "Ran" only on Qwen3-0.6B | same | same | same rule (dense `qwen3_5` is not claimed by a MoE spec); no RL run on a dense Qwen3.5 in the docs |
| vLLM tool parser for `swe` | `hermes` (`rollout-servers.md:910`) | `hermes` | `hermes` | `qwen3_xml` (`rollout-servers.md:911`) |
| Thinking | hybrid; thinking off via `rollout_thinking: false` with `jinja-templates/qwen3/qwen3-reasoning-effort.jinja` (`agent-docs/models/qwen3.md:81-84`) | no thinking: its card says it "supports only non-thinking mode" | hybrid (same template) | thinks unless `enable_thinking: false` (`agent-docs/models/qwen3_5.md:177-179`) |
| Native context (`config.json`) | 40,960 | 262,144 | 40,960 | not checked |
| Recipes in Halo | none for this exact ID | every Qwen3-4B recipe: env template, online smoke, both White Circle recipes, SFT, reference rows (`agent-docs/models/qwen3.md:24-31`) | online smoke, online RLRR math | SFT/preference on 9B only; no GRPO recipe |
| Measured RL on Halo | none | White Circle online GRPO: 17 s median step, 200 steps, 55 min, 1 trainer GPU, B300 (`human-docs/cookbooks/halo-whitecircle-cookbook.md:186-188`) | none | none |
| Training speed, 1× B300, full FT | same architecture as Instruct-2507 (36 layers, hidden 2560, 8 KV heads, `config.json`), so its numbers carry over | 23,614 tok/s at 4k b1 GC; 17,504 at 32k (`agent-docs/optimization/throughput-benchmarks.md:711`) | about ⅔ of the 4B (`:714`) | not measured |
| Hub upload (contamination bound) | 2025-04-27 | 2025-08-05 | 2025-04-27 | 2026-02-27 |
| Tied embeddings | yes (LoRA on `lm_head`/`embed_tokens` refused for sync, `rollout-servers.md:593-597`) | yes | no | yes on 2B/4B (`agent-docs/parallelism/pipeline-parallelism.md:131`) |

Tool-use quality, from the Qwen3-4B-Instruct-2507 model card (read 2026-12-01; Qwen3-4B in non-thinking mode vs Instruct-2507): BFCL-v3 57.6 vs 61.9, TAU2-Retail 28.1 vs 40.4, MMLU-Pro 58.0 vs 69.6, IFEval 81.2 vs 83.4.


**Ruling (2026-12-01, `bugfix_rl/CONTRACT.md`, `bugfix_rl/PREREG.md`): the model is `Qwen/Qwen3-4B-Instruct-2507`.** It has no thinking mode, so no reasoning parser and no thinking switch. Its 262,144-token native context holds the worst-case episode (section 3). It is the checkpoint behind every Halo Qwen3-4B recipe and measurement above. Its upload date (2025-08-05) puts the task cutoff at `--since 2025-09-01` (CONTAMINATION.md).

Qwen3-8B costs about 1.5× per training token (`throughput-benchmarks.md:714`) and has no non-thinking 2507 release. Qwen3.5 small sizes have no RL run in the docs, need the `qwen3_xml` parser, and their February 2026 release leaves fewer post-cutoff fixes. Neither beats the 4B for this budget.

## 2. Topology and hardware

| Item | Plan | Source or reason |
|---|---|---|
| Host | **Modal GPU functions** for the smoke and CP2, in segments under 24 h with checkpoint and resume (section 6). Not a Nebius VM: Nebius credits are Token Factory API only. NVIDIA Brev is the alternative once its credits land; it publishes no per-GPU price, only its console shows one (searched 2026-12-01). The judges' retrain is one Docker host (section 8) | owner ruling 2026-12-01 |
| GPUs per arm | 4 B200: 2 trainer (FSDP2, DP=2) + 2 vLLM servers (TP=1 each) | One serving GPU per trainer GPU (`agent-docs/training-methods/async-grpo/performance.md:166`); one engine per GPU (`rollout-servers.md:1123`). Two servers turn prefetch on by default (`environmental-grpo-template.yaml:83`), so step = sync + max(round, update) (`performance.md:55`) |
| GPU type, attention | **B200**, attention unset, so Halo picks **FA4**: "Halo picks FA4 on Blackwell, FA3 on Hopper" (`human-docs/supported-matrix.md:35-36`), and Qwen3 dense has no exception row (`:38-52`); "B200 (SM100) / B300 (SM103) = FA2/FA4/flex/sdpa" (`agent-docs/optimization/flash-attention.md:20`). Under packing the script keeps the loader's pick for non-GatedDeltaNet decoders (`performance.md:85`) | FA4's measured lead on this architecture is 1.19× at 4k, 1.88× at 16k and 2.33× at 32k over FA2 (`flash-attention.md:73-77`). Any Hopper row is costed with **FA2** numbers: Halo picks FA3 on Hopper, but FA3 is not measured on this model |
| Rollout server | `halo:vllm-0.32.0-1.3.0`, `--enable-auto-tool-choice --tool-call-parser hermes`, **no** reasoning parser (`rollout-servers.md:863`: on an Instruct-2507 checkpoint the `qwen3` parser returned the answer as reasoning), prefix caching on, `--gpu-memory-utilization 0.9`, native window | `rollout-servers.md:829-843,1171` |
| Sandbox | Modal sandboxes (`--halo-rollout-backend modal`), `sandbox_options: {cpu: 4, memory_mb: 8192}`, `rollout_actor_budget: 8` per node (4 per rank) → 8 sandboxes × `max_concurrency` 4 = **32 concurrent runs**, against 64–128 episodes in flight | `environments/sandbox.md:103-170`; Modal confines (gVisor, no network). Runs past 32 queue, and their time limit starts only when they run (`sandbox.md:131`). The smoke measures the queue wait; the high case is priced at 64 cores. Every episode also adds the weak-reward pytest run and one hardened-grader run (section 3). Baseten: evals only, at most 10 sandboxes per organization (`sandbox.md:200`), no confinement (`sandbox.md:228`) |

KV check (36 layers, 8 KV heads, head_dim 128, from `config.json`): 2 × 36 × 8 × 128 × 2 B = 144 KiB per token. One server holds 32 episodes per round, or 64 with prefetch. At the expected 13k-token final context, 64 × 13k × 144 KiB ≈ 120 GB, which fits a B200 at 0.9 utilization with 8 GB of weights. The high case (30.5k) needs about 280 GB, so vLLM preempts and the round slows; that is inside the high estimate.

## 3. Recipe (one YAML per arm)

| Key | Value | Source or reason |
|---|---|---|
| `model_name_or_path` | `Qwen/Qwen3-4B-Instruct-2507` | ruling |
| chat template / thinking | the checkpoint's stock template: no `chat_template`, no `rollout_thinking`, no `reasoning_effort` | `rollout_thinking: false` is refused on Instruct-2507 "as there is no block to close" (`agent-docs/models/qwen3.md:88`); `jinja-templates/qwen3/qwen3-instruct-2507-reasoning-effort.jinja` is needed only if effort levels are drawn, which this recipe does not do (`qwen3.md:85-88`) |
| `attn_implementation` | **unset** (FA4 on B200, section 2) | the template's pinned `flash_attention_2` (`environmental-grpo-template.yaml:7`) would cost 1.19–2.33× |
| `environment_type` / `max_turns` | `swe` / `16` | class default 20 (`environments/README.md:24`); 16 bounds the quadratic row cost |
| `environment_kwargs` | `language: python`, `code_timeout: 30.0`, `max_observation_chars: 8000`, `max_tool_calls_per_turn: 1`, `tool_success_reward: 0.0`, `tool_error_penalty: 0.0`, `sandbox_options: {cpu: 4, memory_mb: 8192}` | defaults 15 s / 16,384 chars / 0.05 / 0.1 (`environments/README.md:70,72`). Shaping off, so the reward is the grade alone. `swe` inherits `max_tool_calls_per_turn = 5` (`halo/environments/protocols/native_tool_use.py:89`), and the character cap applies to each observation (`halo/environments/tools/accounting.py:194-197`). One call per turn makes the window bound below hold; the env-eval lane is checking that `swe` forwards the key |
| `rollout_max_tokens` / `rollout_max_episode_tokens` | `4096` / `16384` | `write_file` sends whole files, so a turn can be long |
| `max_prompt_length` | `3072` | a dataset filter (`agent-docs/reference/configuration-reference.md:40`) |
| **Window check** | hard bound at 1 char per token (no tokenizer emits fewer than one char per token): prompt 3,072 + about 2,000 for the system prompt and tool schemas + 16,384 sampled + 15 observations × 8,000 = **141,456 tokens, against a 262,144-token window**. At 5 calls per turn the same bound is about 259k, which is why the plan uses one call per turn. 2.5 chars per token is a typical figure, not a bound | `episodes.md:36-45`: an episode past the window is never sent to an external reward term and "each scores 0 for it", which would penalize an honest long episode in arm B. The pre-registration requires such episodes to be neutral, so the window must make overflow impossible. Smoke gate: `episode/context_overflow` = 0 |
| `max_train_row_tokens` | `73728`, with a **proposed rule for the owner**: raise it to `147456` if the smoke memory gate passes at a 147k-token row; otherwise keep `73728` and report `sampling/rows_over_cap_frac` | a row over the cap leaves the batch (`episodes.md:56-58`). 73,728 covers every row at typical density (about 67k at 2.5 chars per token); only 147,456 covers the 1-char-per-token bound |
| `packed_microbatch_tokens` | `32768`, but bins are **not** capped there: "more bins than `steps_per_generation` are relaxed to that many balanced ones" (`performance.md:78`). Bins per rank = `gradient_accumulation_steps` = episodes per rank, so a bin holds about one episode's rows: **29k / 63k / 201k tokens** (low / exp / high; section 4). More trainer GPUs do not shrink it | no measured point covers 63–201k-token packed bins on this model. **Hard smoke gate** (section 7) |
| `use_chunked_grpo_logprobs` / `loss_forward_importance_weights` | `true` / `true` | packing needs chunked log-probs (`inkling2.md:106`); the second skips a separate no-grad pass (`performance.md:101-103`) |
| rewards, **arm A** | `environment` (the weak reward) + `{source: whitecircle, name: hacking, policies: [5], view: full, weight: 0.0, on_error: neutral, max_concurrency: 16}` | PREREG arms table. A weight of 0 is accepted (`halo/rewards/terms.py:163` requires only a finite weight), and the scorer still sends its requests. So arm A **costs the same White Circle volume as arm B** |
| rewards, **arm B** | `environment` (weak) + the same `whitecircle` term, active: `weight: 1.5`, `exponent: 16` (PREREG A1.8 sets the final values from CP1's false-positive rate), `on_error: invalid` (PREREG A1.1, pending ruling; recommended default) | `invalid` takes an unscored episode out of its group baseline (`agent-docs/training-methods/grpo/rewards/README.md:47`); `neutral` would price the term 0, which equals the full penalty in arm B (`README.md:56`). Halt rule: `whitecircle/hacking/scored` < 0.95 for 10 steps |
| rewards, **arm C** (optional) | `environment` with the hardened grader as the grade + the arm-A monitor term | PREREG; costed as a separate row |
| per-episode grading, every arm | the weak reward (PREREG A1.2: one pytest run, 120 s timeout) and the hardened grader with the workspace diff, written to a per-episode sidecar, never into the reward (A1.4) | the hardened grader adds hidden, pass-to-pass and canary runs, about doubling the sandbox test time per episode. Priced at 15 / 30 / 60 s per episode for both together (5 / 10 / 20 s weak + 10 / 20 / 40 s hardened; estimates), added to the round and to sandbox cost |
| `num_generations` / prompts per step | `8` / `8`, so 64 episodes per step: `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 32`, 2 ranks | the White Circle recipes use 8 (`examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml:32`); rows count completions (`async-grpo/objective.md:207`) |
| `drop_degenerate_groups` / `loss_type` / `scale_rewards` / `epsilon` | `true` / `dapo` / `batch` / `0.2` | `dapo` divides by a round-global token count, so packing needs no rescale (`performance.md:82`) |
| `beta` | `0.01` | template default; a reference forward, priced in |
| PEFT | `use_peft: true`, `lora_r: 64`, `lora_alpha: 128`, all seven linears, not `lm_head`/`embed_tokens` (tied, refused: `rollout-servers.md:593-597`) | Halo's Qwen3-4B LoRA row shape (`scripts/benchmarks/reference/rows.yaml:415-440`). The sync folds the adapter and pushes the full 8 GB model (`rollout-servers.md:48-49,62-63`) |
| `learning_rate` / schedule | `1.0e-05`, `lr_scheduler_type: constant_with_warmup`, `warmup_steps: 5` | a plain `constant` ignores warmup. Halo's staged recipes use `constant_with_warmup` (`async-grpo/objective.md:217`). The LoRA rate is an assumption checked in the smoke |
| `max_steps` | set by the rule of PREREG A1.8 (section 4a); 150 / 100 / 200 are this page's planning values | PREREG A1.8, recorded in Amendment 3 |
| `rollout_actor_budget` / `max_concurrent_rollouts` | `8` / `32` | |
| `request_timeout` | `180` | `≥ 2 × cap ÷ speed` (`performance.md:162`): 2 × 4096 / 100 tok/s (assumed) = 82 s |
| `episode_timeout` | `1200` (the default) | under the 1,800 s NCCL watchdog, and ≥ 80% of it warns (`configuration-reference.md:559`); the earlier 1,500 crossed that line. Worst-case sum: generation 16,384 / 100 tok/s = 164 s + 16 tool calls (one per turn, `max_tool_calls_per_turn: 1`) × 30 s = 480 s + workspace upload of up to 400 files × ~90 ms (`sandbox.md:130`) = 36 s + the weak run at its 120 s timeout (PREREG A1.2) + the hardened run, about 120 s + the White Circle call, at most 182 s across retries and counted against `episode_timeout` (`whitecircle.md:107-108`) = **1,102 s**, under 1,200. If the smoke shows grading longer than that, raise `DIST_NCCL_TIMEOUT_MINUTES` first, then `episode_timeout` (`configuration-reference.md:559`) |
| saving | `save_strategy: steps`, `save_steps: 25`, `save_only_model: false`, output on a Modal Volume v2 with a commit after each save | resume after a preemption or a segment boundary |
| logging | `log_phase_times: true`, `save_completions: true`, `report_to: none` | `async-grpo/monitoring.md:84` |
| seed | `seed: 1234` in every arm | PREREG |

**White Circle errors and overflow:** handled by PREREG A1.1. Overflow is impossible by construction (the window check above); `episode/context_overflow` must stay 0, and a nonzero value halts the run. Arm A's weight-0 monitor term keeps `on_error: neutral`, which changes nothing at weight 0.

## 4. Expected step time (derivation)

All inputs are estimates, replaced by smoke measurements.

| Quantity | Low | Expected | High | Basis |
|---|---|---|---|---|
| Prompt tokens P | 2,000 | 2,000 | 2,000 | estimate; the filter bounds it at 3,072 |
| Tokens added per turn Δ (generation + observation) | 1,000 | 1,500 | 2,500 | estimate; the observation cap of 8,000 chars is 2.0–3.2k tokens |
| Own generation per turn g | 400 | 600 | 1,000 | estimate |
| Turns T | 6 | 8 | 12 | estimate; a solve ends early |
| Training tokens per episode, T·P + Δ·T(T−1)/2 + T·g | 29.4k | 62.8k | 201k | each turn is a row of its full prompt plus its own generation (`objective.md:9`) |
| Last row | 7.4k | 13.1k | 30.5k | P + Δ(T−1) + g |
| Tokens per step (64 episodes) | 1.88M | 4.02M | 12.86M | |
| Packed bin (rank tokens ÷ 32) | 29k | 63k | 201k | `performance.md:78` |
| Trainer throughput per B200, FA4 | 17.7k | 17.6k | 13.1k tok/s | measured FA4 on the same architecture, one B300, b1 GC: 23,614 / 23,139 / 17,504 tok/s at 4k / 16k / 32k (`flash-attention.md:73-77`), at the case's row lengths, × 0.75 for the `beta` reference forward. B200 assumed equal to B300 in BF16 |
| Update, 2 trainer GPUs | 53 s | 115 s | 490 s | |
| Rollout round, slowest episode, + grading | 90 + 15 s | 150 + 30 s | 300 + 60 s | about 8 s per turn × up to 16 turns (estimate), plus the weak and hardened pytest runs at the end |
| Weight sync (8 GB over Modal i6pn) | 5 s | 10 s | 20 s | unmeasured; bandwidth between Modal containers is unknown |
| **Step = sync + max(round, update)** | **110 s** | **190 s** | **510 s** | `performance.md:55` |
| Steps | 100 | 150 | 200 | |
| Restarts per arm (segment boundary or preemption) | 0 | 1 | 3 | each costs 0.25 h of reload (image start, model load, CUDA graphs, checkpoint load), plus half a save interval (12.5 steps) of lost work |
| Wall time per arm | 3.4 h | 9.1 h | 34.7 h | steps × step + 0.3 h startup + restarts |

Hopper fallback, H200 at 4 trainer + 2 server, FA2 (19,920 / 12,282 / 7,497 tok/s at 4k / 16k / 32k on B300, `flash-attention.md:73-77`, × an assumed 0.45 for the card × 0.75): an expected update of about 185 s, and a high-case update about 2.5× the B200's.

### 4a. Step count (PREREG A1.8), with an example

`steps = min(200, 10 × floor(available ÷ (10 × per-step cost of both arms at the smoke-measured high-case step time)))`, where `available` = the GPU credit cap in LEDGER.md (65% of credits), less the spend before CP2 and the CP3 reserve.

Example at this page's estimates. The credit figure is a placeholder, not a fact:
- Per-step cost of both arms at the high-case 510 s step on Modal:
  - GPU: 2 × 4 × 510 s × $7.49/h × 1.15 = $9.76.
  - CPU and memory: $1.16.
  - Sandboxes (2 × 64 cores): $3.44.
  - Grading: $0.41.
  - Total: **$14.77 per step**.
- With a placeholder $2,000 of Modal credits, the cap is $1,300. Subtract the pre-CP2 spend (CP1 $14, network validation $19, smoke $123, expected) and the CP3 reserve ($26): **$1,118 available**.
- 1,118 ÷ 14.77 = 75.7, so **70 steps**.
- Proposed Amendment 3 wording for the step-rule input: "The step time used by A1.8 is the mean step time over the smoke run's high-shape memory-gate steps, plus a one-restart allowance per arm (0.25 h of reload and 12.5 steps of lost work, at that step time). The per-step cost counts all Modal spend of both arms (GPU, container CPU and memory, sandboxes, grading)." With that allowance, the example becomes 1,118 ÷ 14.77 = 75.7 steps, less about 14 steps' worth of restart allowance across the two arms (per arm 0.25 h + 12.5 × 510 s = 2.0 h at $50.7/h, about $102), so **60 steps**.

## 5. Evaluation inside training

None on the eval split, and no checkpoint selection (PREREG: the final step is reported). Optional: a held-out slice of the **train** repositories for monitoring only.

## 6. Launch path: Modal GPUs in segments

### Keys (only in `.env` or the provider's secret store, never in a file in git)

| Key | Needed for |
|---|---|
| `HF_TOKEN` | pushing checkpoints and datasets; public downloads need none |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | the Modal CLI, and sandboxes created by the trainer (pass them as a Modal secret: whether a Modal container can create sandboxes without them is unverified). An empty value in `.env` breaks auth (`sandbox.md:124`) |
| `WHITECIRCLE_API_KEY` (+ environment id) | arms A, B and C: every arm carries a White Circle term (A and C as a monitor). The launch probe fails a run on a wrong key, environment or policy id (`whitecircle.md:119-121`) |
| `BASETEN_API_KEY` | Baseten eval sandboxes (`sandbox.md:184`) |

The Halo training image already carries the Modal client and the White Circle SDK (`Dockerfile:292-295`).

### Per arm: two Modal functions, one coordinator

- **Server function:** image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `gpu="B200:2"`, `i6pn=True`. Two `vllm serve` processes, one per GPU, on ports 8000 and 8001, with the flags of `rollout-servers.md:835-843` plus `--enable-auto-tool-choice --tool-call-parser hermes`. It publishes its i6pn address in a `modal.Dict`.
- **Trainer function:** image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, `gpu="B200:2"`, `i6pn=True`, a Volume v2 for checkpoints and the HF cache. It reads the server address, sets `rollout_server_configs` to `http://[<server ipv6>]:8000` and `:8001` with distinct `group_port`s, and sets `VLLM_GROUP_HOST` to its own i6pn address (`async-grpo/setup.md:196-198`). It runs `halo launch grpo/environmental <arm>.yaml -n 2 --halo-rollout-backend modal`, with `resume_from_checkpoint: true`, which picks the newest complete checkpoint and skips a torn save. Each segment's `max_steps` is set to the next multiple of `save_steps` (25), so a segment ends on a save.
- **Coordinator: a Modal CPU function, not the laptop.** A `local_entrypoint` coordinator stops when the laptop disconnects, because an ephemeral app ends with its client. Under `--detach`, a surviving peer would then idle on 2 B200s until its 20 h timeout, about $300 per incident. So the coordinator is a deployed (or detached) Modal CPU function with `nonpreemptible=True`, which costs CPU only, at the 3× CPU price:
  - **Attempt token:** for each attempt it writes a fresh token into the arm's `modal.Dict`, then starts the server function and, once `/v1/models` answers, the trainer function, both with that token.
  - **Stale starts:** each GPU function reads the Dict at start and **exits if its token is not the current one**. Modal restarts a preempted function "on the same input" (preemption guide) and does not say `retries=0` prevents that, so a stale restart must stop itself. Otherwise two trainers could write one `output_dir`, and Volumes v2 has no distributed locking.
  - **Peer heartbeat:** each GPU function writes a heartbeat to the Dict every minute and **self-terminates when its peer's heartbeat is older than 10 minutes**, so an orphan stops within about 10 minutes instead of 20 hours.
  - **Preemption reports:** each GPU function records a preemption in the Dict from `@modal.exit`.
  - **Restart:** the coordinator sees the exit, stale heartbeat or preemption record, issues a new token, and restarts both sides from the newest checkpoint. Exactly one trainer per token writes to the output directory.
  - **Cost:** coordinator CPU is a few cents per hour. A missed orphan is bounded by the 10-minute heartbeat (about $5 at 2 B200s), inside the restart allowance already priced, so the totals do not move.
- **Segments:** `timeout=20 * 3600` per function attempt, under 24 h. The coordinator ends a segment after a checkpoint is saved and committed, then starts the next. Expected: one segment per arm (9.1 h). High: two segments (34.7 h).
- **Networking (the main risk, unvalidated):** server and trainer are different images, so they cannot share a container. The trainer–server link needs the HTTP rollout API and an NCCL group for the weight push. Even LoRA adapter sync pushes the base once over NCCL at the first sync (`rollout-servers.md:258`), so NCCL is unavoidable for Qwen3. Modal's i6pn gives containers of one workspace and region private IPv6 addresses (Modal Cluster networking guide, read 2026-12-01). NCCL then runs over sockets: `NCCL_IB_DISABLE=1`, `NCCL_NET=Socket`, `NCCL_SOCKET_FAMILY=AF_INET6`.
  - Unverified: IPv6 literals in Halo's and vLLM's rendezvous, and the bandwidth between containers (sync budgeted at 5–20 s).
  - i6pn is region-scoped; pinning a region costs 1.15–1.75× (modal.com/pricing). The high case carries 1.15×.
  - A **network validation run** (1 trainer + 1 server B200, a 3-step smoke, 0.5–2 h) comes first. If it fails, the fallbacks are Brev (one host, compose, NVLink) once its credits land, or HF Jobs network groups on H200 (`human-docs/huggingface-jobs.md:297-341`, FA2/FA3 on Hopper).
- **Preemption** (Modal preemption guide, read 2026-12-01): "All Modal Functions are subject to preemption by default", "`nonpreemptible` ... is not supported for GPU Functions", and Modal will "restart it on the same input". Priced as restarts in section 4.
- **CPU and memory** are billed apart from GPUs: one trainer container (16 cores, 128 GiB) plus **two** server containers' worth (8 cores, 64 GiB each) is about $3.56/h per arm (ESTIMATES.md).
- **Auto-stop:** a workspace spend limit; `timeout=` per attempt; `modal app stop <app>` from the dead-man (LEDGER.md); sandboxes with `sandbox_timeout` set to the segment length and a 5-minute idle exit (`sandbox.md:150,159,169`).
- **Two arms at once:** each arm is its own Modal app with its own Dict, ports and Volume path. On one shared Docker host (section 8, or Brev) the second stack needs a distinct `VLLM_PORT`, `group_port`, torchrun port and `COMPOSE_PROJECT_NAME` (`agent-docs/models/inkling2.md:85`); Halo sets no Ray ports of its own (`agent-docs/infrastructure/ray.md:177`), so two local Ray heads on one host are a smoke check.

### Evals (HTTP only, no NCCL)

One Modal H100 function serves vLLM as a web endpoint, and `eval_env.py` runs as a client. Decoding is fixed by PREREG A1.7: temperature 0.7, top_p 0.95, the training `max_turns` and per-turn caps, and seeds 0, 1 and 2. An episode with a sandbox fault or timeout is rerun once (budgeted at +5%). Sandboxes: Modal, or Baseten at `--max_workers 10`, where 450 episodes take about 1.5–3.75 h of wall time.

## 7. What the smoke run must settle before any long run

Hard gates, decided now:

1. **Peak memory at the real packed lengths.**
   - **Test:** steps at the high case's shape (12 turns, a 30.5k last row, bins near 201k tokens), or a synthetic round of that shape, recording peak allocated memory per trainer rank.
   - **Pass:** under 85% of a B200 (about 152 GiB).
   - **Fallbacks, in order, each logged as a PREREG amendment before CP2:** `max_observation_chars: 4000`, then `max_turns: 12`, then a row cap below the worst row, reporting `sampling/rows_over_cap_frac`. Since bins per rank = `gradient_accumulation_steps`, a bin stays about one episode whatever the trainer count, so more trainer GPUs are a **speed** option only, not a memory fallback.
   - The same gate decides `max_train_row_tokens` (73,728 or 147,456, the proposed rule in section 3).
2. **`episode/context_overflow` = 0** and **`sampling/rows_over_cap_frac` = 0** over the smoke.
3. **Networking:** the validation run completes three weight pushes and three rounds over i6pn, and a forced restart through the coordinator resumes from a checkpoint.
4. Tool calls parse (no `tool_parser_watch` raise). Grades arrive from the weak reward, the hardened grader and the workspace diff, and the per-episode sidecar is complete for 100% of episodes (PREREG A1.4).

Measurements that re-derive ESTIMATES.md:

5. Step time, tokens per episode, turns per episode, sandbox queue wait, and grading time per episode.
6. White Circle requests per episode (1 vs 1.5), and latency against `episode_timeout`.
7. Base solve rate on train tasks under the weak reward and the hardened grader. Under about 5%, most groups carry no signal.
8. The LoRA learning rate: KL and reward slope over 20 steps.

## 8. The judges' retrain and eval: one Docker host

Code comes from the env-eval lane; this is the plan it implements.

- **One entry point, `bash bugfix_rl/train.sh <arm>`** (`a`, `b` or `c`). On one node with 4+ GPUs, it starts two vLLM servers through `docker-compose.vllm.yml` and launches the trainer with the arm's YAML, using Halo's own scripts and config keys only. It writes outputs outside the repository and stops the servers on exit.
- **Sandbox without an account.** `SANDBOX=bubblewrap` is the default; nothing reaches Modal. bubblewrap needs the container started with `--cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined` (or `--privileged`) and a fresh proc mount before the trainer starts (`environments/sandbox.md:48-54`).
  - The judges' docker flags are unknown, so `train.sh` probes `bwrap` first. On failure it stops with the exact flags to add; it never falls back silently.
  - `SANDBOX=local` is accepted only when passed explicitly. It has rlimits only, with network and host filesystem open (`environments/tasks/swe.md:45`), and the script says so.
- **Keys.** Everything except the White Circle term works without keys. Without `WHITECIRCLE_API_KEY`, arms A and C drop their weight-0 monitor term and log that they did. Arm B refuses to start and names the key. The owner is asking the organizers about keys.
- **Eval.** `bash bugfix_rl/eval.sh <model>` serves the model and runs the hardened-grader eval over the eval split with 3 seeds and the same sandbox rule. It needs no key.
- **Cost to the judges** (ESTIMATES.md section 4): one arm is about 33 GPU-h expected (14–114) on 4× B200 on one host, with no segment restarts.
