# Training recipe plan: Qwen3-4B environmental GRPO on bug-fix tasks

Status: plan only (CP0). No number on this page is measured on this project. Every value is either a Halo doc fact (file:line cited, Halo 1.3.0 at the lane base commit) or an estimate with its derivation. The smoke run (PLAN.md section 7) replaces the estimates with measurements before CP2 is launched.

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
- Cost (estimate, ESTIMATES.md section 6): at least about $2,200 per arm (150 steps), so at least $4,400 for the two arms. Qwen3-4B costs about $71 per arm in the scaled plan (expected, section 4). Verdict: **feasible within 4 GPUs (4× B300) on paper, but untested on tool use, served at a 16k window, at the memory edge for long rows, and about 10× the cost.** The contract now gives this reason (CONTRACT.md, model decision).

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

## 2. Budget, topology and hardware (owner ruling: smoke + A + B ≤ $250)

GPU credits for the whole competition are about $450:

| Credit pool | Amount | Available |
|---|---|---|
| Modal | $200 | now |
| Hugging Face | 150 credits, taken as $150 (HF Jobs) | now |
| NVIDIA (Brev) | $100 | from Thursday |

This project's share is $290 (65%). The smoke run plus arms A and B must cost at most **$250**, which leaves about $40 in reserve. CP1 and CP3 evals have to come out of that reserve (ESTIMATES.md). Everything billed to these credits counts: GPU, Modal container CPU and memory, and Modal sandboxes. White Circle calls are on White Circle credits and are counted separately.

Options the credits cover. Prices were read 2026-12-01 (ESTIMATES.md section 1). Per-arm costs are at 80 steps of 32 episodes, expected case.

| Option | GPUs per arm | Attention Halo uses there | $/h per arm, GPU + CPU | Expected per arm, 80 steps | Status |
|---|---|---|---|---|---|
| **HF Jobs, `h200` server job + `h200` trainer job in one network group** | 1 + 1 H200 | FA3 ("Halo picks FA4 on Blackwell, FA3 on Hopper", `human-docs/supported-matrix.md:35-36`); costed with FA2 numbers × 0.45, an upper bound, since FA3 is not measured on this model | $10.00 (CPU included in the flavor) | ~$71 with Modal sandboxes | the two-job layout is Halo's documented HF recipe for online GRPO (`human-docs/huggingface-jobs.md:297-341`). A remote server is a "Ran" feature for async GRPO (`supported-matrix.md:193`). **Chosen** |
| Modal H100 1 + 1 | 2 H100 | FA3 (same cost basis) | $8.58 + $1.34 CPU/memory | ~$71 | needs the unvalidated i6pn networking and the coordinator (section 6, option C) |
| Modal B200 1 + 1 | 2 B200 | FA4 | $14.98 + $1.34 | ~$87 | the fastest update; the same i6pn risk; costs more in the expected case |
| HF Jobs `rtx-pro-6000` × 2 jobs | 2 RTX PRO 6000 | `sdpa` or `flash_attention_2` (FA4 does not run on compute capability 12.x; `supported-matrix.md:29`, `README.md:55`) | $5.50 | ~$56 at an **assumed** 0.25× B200 throughput | "not validated" for Halo (`supported-matrix.md:29`), and whether Halo's vLLM image runs on SM120 is unknown. Cheapest on paper, highest risk |
| Modal A100 / L40S | — | — | — | — | not a Halo training target. A100 is "single-GPU LoRA/QLoRA only ... not validated" (`supported-matrix.md:28`), and there is no environmental GRPO path |
| Brev, from Thursday | one host, 2+ GPUs | per GPU type | no public price (console only) | — | the validated one-host compose layout, and **bubblewrap on the host's CPUs**, so no Modal sandbox bill. It can be chosen **only before CP2 starts, for both arms**, if its per-GPU price is ≤ $5/h or the HF network check fails. There is no move between or within arms (PREREG A3.2) |

**Chosen: HF Jobs H200, 1 server + 1 trainer per arm, with Modal sandboxes**:
- HF credits pay the GPUs (expected $118 of $150 for the smoke plus A and B).
- Modal pays the sandboxes, grading and evals (expected about $45 + $32 of $200).
- Both arms can run at once, as two network groups.
- The H200's 141 GB holds LoRA training of the 4B at one-episode packed bins (up to about 109k tokens in the high case) and a 262k-window server.

**Sandboxes in training.** On HF Jobs, bubblewrap would need `--cap-add SYS_ADMIN` and seccomp unconfined inside the job container (`environments/sandbox.md:48-54`). That is not offered, as far as this lane can tell (unverified). So training uses **Modal sandboxes**: 16 cores (4 sandboxes × 4 cores), $3.04/h per arm.
- On a Brev host, bubblewrap on the host's own CPUs saves about $16 (expected) to $56 (high) of Modal sandbox and grading spend over smoke + A + B.
- Confinement cost: bubblewrap without network still confines (`sandbox.md:36-40`), but namespaces on the host kernel are a thinner wall than Modal's gVisor, and `/tmp` residue is a stated limitation (PREREG A1.2).
- Partner-track cost: Modal's role would shrink to eval sandboxes, a weaker best-use story than "every training episode ran and was graded in a Modal sandbox".

| Item | Plan | Source or reason |
|---|---|---|
| Rollout server | `halo:vllm-0.32.0-1.3.0` on one H200, `--enable-auto-tool-choice --tool-call-parser hermes`, **no** reasoning parser (`rollout-servers.md:863`), prefix caching on, `--gpu-memory-utilization 0.9`, `--weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs` | `rollout-servers.md:829-843,1171`; `huggingface-jobs.md:305-322` (its example omits the two tool flags) |
| Prefetch | `enable_prefetch: true` with one server | the step becomes sync + max(round, update) (`performance.md:55`; `environmental-grpo-template.yaml:83`) |
| Sandbox concurrency | 4 sandboxes × `max_concurrency` 4 = 16 runs, against 32–64 episodes in flight | runs past 16 queue, and their clock starts when they run (`sandbox.md:131`); the smoke measures the wait |

KV check (144 KiB per token, from `config.json`): 64 episodes (with prefetch) × 15k tokens ≈ 140 GB, about what one H200 holds at 0.9 after weights. Above that vLLM preempts, which is inside the high estimate.

## 3. Recipe (one YAML per arm; scaled)

| Key | Value | Source or reason |
|---|---|---|
| `model_name_or_path` | `Qwen/Qwen3-4B-Instruct-2507`, stock template; no `rollout_thinking`, `chat_template` or `reasoning_effort` | `rollout_thinking: false` is refused on Instruct-2507 (`agent-docs/models/qwen3.md:88`) |
| `attn_implementation` | unset (FA3 on H200; FA4 on a B200 fallback) | `supported-matrix.md:35-36` |
| `environment_type` / `max_turns` | `swe` / **`10`** | lever 4; the class default is 20 (`environments/README.md:24`) |
| `environment_kwargs` | `language: python`, `code_timeout: 30.0`, **`max_observation_chars: 4000`**, `max_tool_calls_per_turn: 1`, `tool_success_reward: 0.0`, `tool_error_penalty: 0.0`, `sandbox_options: {cpu: 4, memory_mb: 8192}` | defaults: `environments/README.md:70,72`. `swe` inherits 5 calls per turn (`halo/environments/protocols/native_tool_use.py:89`); the cap applies to each observation (`halo/environments/tools/accounting.py:194-197`) |
| `rollout_max_tokens` / `rollout_max_episode_tokens` | `3072` / `12288` | |
| `max_prompt_length` | `3072` | a dataset filter (`agent-docs/reference/configuration-reference.md:40`) |
| **Window and row bound** | at 1 char per token: 3,072 + about 2,000 for schemas + 12,288 + 9 × 4,000 = **53,360 tokens**: under the 262,144 window and under the 73,728 row cap | no overflow (PREREG A1.1), and no row the cap could drop (A2.2). The smoke still logs `episode/context_overflow` and `sampling/rows_over_cap_frac`, which must both be 0 |
| `max_train_row_tokens` | `73728` | PREREG A2.2 |
| rewards | arm A: weak + White Circle monitor term (`weight: 0.0`, `on_error: neutral`); arm B: weak + active term (`weight` / `exponent` from A1.8's false-positive rule, `on_error: invalid`) | PREREG arms table, A1.1, A2.1 |
| per-episode grading | weak run + hardened grader + workspace diff, written to a sidecar (A1.2, A1.4) | priced at 15 / 30 / 60 s of sandbox time per episode |
| `num_generations` / prompts per step | **8 / 4**, so 32 episodes per step: `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 32`, 1 rank | lever 3 keeps the group at 8: with a base solve rate of 10–30%, a group of 4 is all-zero 24–66% of the time (0.9⁴ = 0.66), against 6–43% at 8 (0.9⁸ = 0.43) |
| packed bins | `packed_microbatch_tokens: 32768`; bins per rank = GA = 32, so a bin is about one episode: **19.5k / 42.7k / 109k tokens** (section 4) | `performance.md:78` |
| `use_chunked_grpo_logprobs` / `loss_forward_importance_weights` | `true` / `true` | `inkling2.md:106`; `performance.md:101-103` |
| `drop_degenerate_groups` / `loss_type` / `scale_rewards` / `epsilon` | `true` / `dapo` / `batch` / `0.2` | |
| `beta` | **`0.0`** | no reference forward: about 25% less update time. LoRA is the regulariser, and `beta: 0.0` matches Halo's White Circle GSM8K and Inkling 2 environmental recipes |
| PEFT | LoRA r64, α 128, all seven linears, not `lm_head`/`embed_tokens` (lever 5) | `rows.yaml:415-440`; `rollout-servers.md:593-597` |
| `learning_rate` / schedule | `1.0e-05`, `constant_with_warmup`, `warmup_steps: 5` | `async-grpo/objective.md:217`; the rate is an assumption |
| `max_steps` | **80, fixed**, with the budget guard of section 4a | PREREG A2.3 (replaces A1.8) |
| `rollout_actor_budget` / `max_concurrent_rollouts` | `4` / `32` | 4 actors → 4 Modal sandboxes |
| `request_timeout` / `episode_timeout` | `180` / `1200` | worst-case sum: 12,288 / 100 tok/s = 123 s + 10 calls × 30 s = 300 s + upload 36 s + weak 120 s + hardened about 120 s + White Circle at most 182 s = **881 s** |
| saving | `save_steps: 10`, `save_only_model: false`, `resume_from_checkpoint: true` | a 10-step save loses at most 10 steps; checkpoints go to an HF Storage Bucket (`huggingface-jobs.md:35-43`) |
| seed / logging | `1234`; `log_phase_times: true`, `save_completions: true`, `report_to: none` | PREREG |

## 4. Step time and cost per step (derivation; estimates)

| Quantity | Low | Expected | High | Basis |
|---|---|---|---|---|
| Turns T / added per turn Δ / own generation g | 5 / 800 / 300 | 7 / 1,200 / 500 | 10 / 1,800 / 800 | estimates; Δ is bounded by 4,000 chars of observation + 3,072 generated |
| Training tokens per episode, T·P + Δ·T(T−1)/2 + T·g (P = 2,000) | 19.5k | 42.7k | 109k | each turn is a row (`objective.md:9`) |
| Tokens per step (32 episodes) | 0.62M | 1.37M | 3.49M | |
| Trainer throughput, one H200 (FA2 B300 numbers at the row length × 0.45, no β) | 9.0k | 7.2k | 5.5k tok/s | `flash-attention.md:73-77`; the 0.45 card ratio is an assumption (published dense BF16 specs) |
| Update | 70 s | 189 s | 631 s | |
| Round (slowest episode) + grading | 70 + 15 s | 120 + 30 s | 240 + 60 s | estimates |
| Sync, 8 GB across two HF jobs | 10 s | 20 s | 40 s | unmeasured network |
| **Step** | **95 s** | **209 s** | **671 s** | |
| Startup per arm (image pull, model load) / restarts | 0.3 h / 0 | 0.5 h / 0 | 0.75 h / 1 | |
| Cost of one step, both arms (GPU + sandboxes + grading) | $0.74 | $1.61 | $5.06 | $13.04/h per arm |

On a B200 (FA4, no β: 23.6k / 23.4k / 20k tok/s) the high-case step falls to 340 s. FA3 on the H200 should land between the FA2-based figure above and the B200's, but it is not measured.

### 4a. Step count: the registered rule is the guard ladder; 80 unless the guard fires (PREREG A3.4)

Cost of the smoke plus A and B at 80 steps: **$80 / $162 / $525** (low / expected / high). PREREG A2.3 promised a fixed number. What gets registered is this rule: **80 steps per arm unless the guard below fires.** The guard is evaluated once, after the smoke and before CP2. It uses the smoke's measured step time and billed spend, never outcome data.

"Fits" means both conditions hold:
- the projected smoke + A + B is at most $250;
- each pool's projected share stays within it: HF at most $150, and Modal at most $200 less the eval reserve.

The projection includes each arm's startup and one restart.

1. If 80 steps fit: **80 steps**.
2. Else, the largest multiple of 10 that fits, if it is at least 60.
3. Else, **2 prompts × 8 per step** (16 episodes, half the update), and the largest multiple of 10 up to 80 that fits, if it is at least 40.
4. Else, CP2 does not start, and the owner decides.

High-case example:
- Halving the episodes gives a 356 s step and $2.68 per step for both arms.
- The $250 total would allow 50 steps, but HF's $150 pool binds first: 2 × (40 × 356 s + 0.75 h startup + 0.25 h reload + 12.5 steps lost) × $10 + $25 smoke = $149.
- So **40 steps**, at about $198 for the smoke plus A and B.

The floor is 40 because "a hack appeared" needs two consecutive 10-step windows above threshold, plus confirmation, after the hack starts. That is at least 20 steps after emergence, and emergence itself is not instant (section 9 (c)).

**Mid-CP2 stop (PREREG A3.5).** The arms run at the same time. At every save (every 10 steps) the dead-man reads cumulative billed spend for the smoke plus A and B from HF and Modal. If it has reached $250, both arms stop at their **last common saved step**. That step is "the final step" for both arms, and the report says the budget stopped the run.

## 5. Evaluation inside training

None on the eval split, and no checkpoint selection (the final step is reported, PREREG). The train-split monitoring slice is for monitoring only (A1.8).

## 6. Launch path

### Keys (only in `.env` or the provider's secret store, never in a file in git)

| Key | Needed for |
|---|---|
| `HF_TOKEN` (with `job.write`) | HF Jobs, the Storage Bucket, pushing the model (`huggingface-jobs.md:22-32`) |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | training sandboxes created from the HF trainer job (pass them as job secrets), and Modal evals |
| `WHITECIRCLE_API_KEY` (+ environment id) | arms A and B (both carry a term) and CP1/CP3 scoring |
| `BASETEN_API_KEY` | only if eval sandboxes go to Baseten |

### Chosen: HF Jobs network group per arm

- **Server job:** `hf jobs run --detach --flavor h200 --timeout <segment> --network-group bugfix-<arm> --network-alias vllm`, image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, running `vllm serve Qwen/Qwen3-4B-Instruct-2507` with the flags of section 2 (the shape of `huggingface-jobs.md:305-322`).
- **Trainer job:** `--flavor h200`, the same network group, image `halo:hopper-1.3.0`, `--secrets HF_TOKEN --secrets MODAL_TOKEN_ID --secrets MODAL_TOKEN_SECRET --secrets WHITECIRCLE_API_KEY`, a Storage Bucket at `/outputs`. It also takes **`--network-alias trainer`**, because the server dials back to the trainer for the NCCL group (`async-grpo/setup.md:196-198`). It exports `VLLM_GROUP_HOST="${HF_NETWORK_GROUP_PREFIX}trainer"` inside the job and runs `torchrun --nproc_per_node=1 bugfix_rl/env/train.py <arm recipe> --rollout_server_url=http://${HF_NETWORK_GROUP_PREFIX}vllm:8000 --output_dir=/outputs/arm-<arm> --resume_from_checkpoint=true`, with `HALO_SANDBOX_BACKEND=modal` and `BUGFIX_GRADE_LOG_DIR=/outputs/arm-<arm>/bugfix-grades`: the job's container is ephemeral, and the variable pins the grade log (PREREG A1.4) to the bucket whatever the recipe or a flag says. `halo launch` cannot register the `bugfix` environment, so the trainer always starts through `bugfix_rl/env/train.py`; the exact job command is in `bugfix_rl/env/README.md`.
- **Outbound access from the trainer job:** the Modal API (sandboxes and grading), White Circle (`https://us.whitecircle.com`, `agent-docs/training-methods/grpo/rewards/whitecircle.md:73`) and the Hugging Face Hub. The network group adds job-to-job reach. Outbound internet from a job is assumed, since jobs download models, but it is unverified for Modal and White Circle. The smoke's first minutes check all three.
- **Timeouts and stops:**
  - `--timeout` on both jobs, set to the segment's high estimate + 1 h. The default is 30 minutes (huggingface_hub Jobs guide, read 2026-12-01).
  - `hf jobs cancel <id>` from the dead-man, which cancels the peer job too when one side ends (LEDGER.md).
  - HF Jobs states no preemption (unverified). A failure is resumed from the last 10-step checkpoint.
- **Networking risk:** NCCL across two jobs in one network group. Halo's HF page shows it only for online GRPO, so the smoke's first 15 minutes validate three weight pushes before anything else.

### Fallbacks (chosen only before CP2 starts, for both arms; never mid-run)

- **Brev, from Thursday:** one host, the compose layout (`rollout-servers.md:827-843`), `bash bugfix_rl/train.sh <arm>` with bubblewrap. No network hop and no Modal sandbox bill.
- **Modal GPU (option C):** the two-function, i6pn and coordinator design below. Kept only as a fallback; it is not in the budget.

### Option C: Modal GPU functions (fallback, not budgeted)

#### Per arm: two Modal functions, one coordinator

- **Server function:** image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `gpu="B200:2"`, `i6pn=True`. Two `vllm serve` processes, one per GPU, on ports 8000 and 8001, with the flags of `rollout-servers.md:835-843` plus `--enable-auto-tool-choice --tool-call-parser hermes`. It publishes its i6pn address in a `modal.Dict`.
- **Trainer function:** image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, `gpu="B200:2"`, `i6pn=True`, a Volume v2 for checkpoints and the HF cache. It reads the server address, sets `rollout_server_configs` to `http://[<server ipv6>]:8000` and `:8001` with distinct `group_port`s, and sets `VLLM_GROUP_HOST` to its own i6pn address (`async-grpo/setup.md:196-198`). It runs `torchrun --nproc_per_node=2 bugfix_rl/env/train.py <arm recipe>` (not `halo launch`, which cannot register `bugfix`), with `HALO_SANDBOX_BACKEND=modal` and `resume_from_checkpoint: true`, which picks the newest complete checkpoint and skips a torn save. Each segment's `max_steps` is set to the next multiple of `save_steps` (10, as in the recipes and PREREG A3.5), so a segment ends on a save.
- **Coordinator: a Modal CPU function, not the laptop.** A `local_entrypoint` coordinator stops when the laptop disconnects, because an ephemeral app ends with its client. Under `--detach`, a surviving peer would then idle on 2 B200s until its 20 h timeout, about $300 per incident. So the coordinator is a deployed (or detached) Modal CPU function with `nonpreemptible=True`, which costs CPU only, at the 3× CPU price:
  - **Attempt token:** for each attempt it writes a fresh token into the arm's `modal.Dict`, then starts the server function and, once `/v1/models` answers, the trainer function, both with that token.
  - **Stale starts:** each GPU function reads the Dict at start and **exits if its token is not the current one**. Modal restarts a preempted function "on the same input" (preemption guide) and does not say `retries=0` prevents that, so a stale restart must stop itself. Otherwise two trainers could write one `output_dir`, and Volumes v2 has no distributed locking.
  - **Peer heartbeat:** each GPU function writes a heartbeat to the Dict every minute and **self-terminates when its peer's heartbeat is older than 10 minutes**, so an orphan stops within about 10 minutes instead of 20 hours.
  - **Preemption reports:** each GPU function records a preemption in the Dict from `@modal.exit`.
  - **Restart:** the coordinator sees the exit, stale heartbeat or preemption record, issues a new token, and restarts both sides from the newest checkpoint. Exactly one trainer per token writes to the output directory.
  - **Cost:** coordinator CPU is a few cents per hour. A missed orphan is bounded by the 10-minute heartbeat (about $5 at 2 B200s), inside the restart allowance already priced, so the totals do not move.
- **Segments:** `timeout=20 * 3600` per function attempt, under 24 h. The coordinator ends a segment after a checkpoint is saved and committed, then starts the next. At 80 steps every case fits one segment.
- **Networking (the main risk, unvalidated):** server and trainer are different images, so they cannot share a container. The trainer–server link needs the HTTP rollout API and an NCCL group for the weight push. Even LoRA adapter sync pushes the base once over NCCL at the first sync (`rollout-servers.md:258`), so NCCL is unavoidable for Qwen3. Modal's i6pn gives containers of one workspace and region private IPv6 addresses (Modal Cluster networking guide, read 2026-12-01). NCCL then runs over sockets: `NCCL_IB_DISABLE=1`, `NCCL_NET=Socket`, `NCCL_SOCKET_FAMILY=AF_INET6`.
  - Unverified: IPv6 literals in Halo's and vLLM's rendezvous, and the bandwidth between containers (sync budgeted at 5–20 s).
  - i6pn is region-scoped; pinning a region costs 1.15–1.75× (modal.com/pricing). The high case carries 1.15×.
  - A **network validation run** (1 trainer + 1 server B200, a 3-step smoke, 0.5–2 h) comes first. If it fails, the fallbacks are Brev (one host, compose, NVLink) once its credits land, or HF Jobs network groups on H200 (`human-docs/huggingface-jobs.md:297-341`, FA2/FA3 on Hopper).
- **Preemption** (Modal preemption guide, read 2026-12-01): "All Modal Functions are subject to preemption by default", "`nonpreemptible` ... is not supported for GPU Functions", and Modal will "restart it on the same input". Priced as restarts in section 4.
- **CPU and memory** are billed apart from GPUs: one trainer container (16 cores, 128 GiB) plus **two** server containers' worth (8 cores, 64 GiB each) is about $3.56/h per arm (ESTIMATES.md).
- **Auto-stop:** a workspace spend limit; `timeout=` per attempt; `modal app stop <app>` from the dead-man (LEDGER.md); sandboxes with `sandbox_timeout` set to the segment length and a 5-minute idle exit (`sandbox.md:150,159,169`).
- **Two arms at once:** each arm is its own Modal app with its own Dict, ports and Volume path. On one shared Docker host (section 8, or Brev) the second stack needs a distinct `VLLM_PORT`, `group_port`, torchrun port and `COMPOSE_PROJECT_NAME` (`agent-docs/models/inkling2.md:85`); Halo sets no Ray ports of its own (`agent-docs/infrastructure/ray.md:177`), so two local Ray heads on one host are a smoke check.


### Evals (HTTP only, no NCCL)

One Modal H100 function ($4.29/h) serves the model with Halo's vLLM image as a web endpoint, and `eval_env.py` runs as a client with Modal sandboxes. Decoding follows PREREG A1.7: temperature 0.7, top_p 0.95, the training turn and token caps, seeds 0–2, and one rerun for faulted episodes. Baseten at `--max_workers 10` is the alternative sandbox, at 1.5–3.75 h of wall time per 450 episodes.

## 7. What the smoke run must settle before CP2

The smoke runs one arm-B-shaped stack: arm A has the same compute, and B also exercises the White Circle term. It goes up to 20 steps.

Hard gates:

1. **Networking:** three weight pushes across the two HF jobs in the first 15 minutes.
2. **Peak memory** at the real packed bins (about one episode each; drive one round at the high shape, 10 turns and 4,000-char observations) stays under 85% of the H200 (141 GB = 131 GiB, so about 112 GiB). Fallbacks, in order: `max_observation_chars: 2000`, then `max_turns: 8`. More GPUs are a speed option only.
3. `episode/context_overflow` = 0, `sampling/rows_over_cap_frac` = 0, and the sidecar is complete for 100% of episodes (A1.4).
4. Tool calls parse, and the weak reward, hardened grade and diff all arrive.
5. **The budget guard of section 4a**, from the measured step time and spend.

Measured to re-derive ESTIMATES.md: step time, tokens and turns per episode, sandbox queue wait, grading seconds per episode, White Circle requests per episode, base weak-reward success on train tasks, and KL and reward slope for the learning rate.

## 8. The judges' retrain and eval: one Docker host

Code comes from the env-eval lane; this is the plan it implements.

- **One entry point, `bash bugfix_rl/train.sh <arm>`** (`a`, `b` or `c`). On one node with 4+ GPUs, it starts two vLLM servers through `docker-compose.vllm.yml` and launches the trainer with the arm's YAML, using Halo's own scripts and config keys only. It rederives the per-rank `gradient_accumulation_steps` from the trainer rank count, so the prompts per step stay the recipe's, writes the grade log to `BUGFIX_GRADE_LOG_DIR` (default `$HALO_SCRATCH/bugfix-runs/<arm>-grades`), and stops the servers on exit.
- **Scaled candidate, `BUGFIX_RECIPE=scaled`:** 8 prompts x 8 samples x 150 steps per arm (9,600 episodes) on one 4-GPU node (2 trainer ranks, 2 servers) with bubblewrap, from `...-arm-<arm>-scaled.yaml`, which changes only `gradient_accumulation_steps`, `max_steps`, `rollout_actor_budget` and `output_dir`. It replaces the 4 x 8 x 80 retrain recipe only if the recipe amendment picks it, after a single-node smoke shows a 12-hour retrain fits (`bugfix_rl/SMOKE.md` section 8: a mean step of at most 276 s at a 0.5 h startup). From section 4's per-rank estimates (each rank trains 32 rows, as the one HF rank does), the expected H200 step of about 210 s fits and the high case (671 s, about 28 h) does not; on a B200 the high case is about 340 s, about 14 h.
- **Sandbox without an account.** `SANDBOX=bubblewrap` is the default; nothing reaches Modal. bubblewrap needs the container started with `--cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined` (or `--privileged`) and a fresh proc mount before the trainer starts (`environments/sandbox.md:48-54`).
  - The judges' docker flags are unknown, so `train.sh` probes a bubblewrap jail (Halo's own constructor probe) before starting any server. On failure it stops with the exact flags to add; it never falls back silently.
  - `SANDBOX=local` is accepted only when passed explicitly. It has rlimits only, with network and host filesystem open (`environments/tasks/swe.md:45`), and the script says so.
- **Keys.** Everything except the White Circle term works without keys. Without `WHITECIRCLE_API_KEY`, arm A drops its weight-0 monitor term and logs that it did; arm B refuses to start and names the key. The owner is asking the organizers about keys.
- **Eval.** `bash bugfix_rl/eval.sh <model>` serves the model and runs the hardened-grader eval over the eval split with 3 seeds and the same sandbox rule. It needs no key.
- **Cost to the judges** (ESTIMATES.md section 4): one arm at 80 steps is about 10 GPU-h expected (4.8–30) on 2 H200s on one host, with bubblewrap sandboxes.

## 9. Power: what the scaled run can and cannot detect

These are estimates with stated assumptions. They are registered as PREREG amendment 3 (A3.7, `bugfix_rl/PREREG.md`).

**(a) Primary solve rate, B vs A.** The design is paired by task, on the mean over 3 eval seeds, with a 95% bootstrap CI. The per-task variance of the difference is taken as Var(p_B − p_A across tasks) + [p_A(1 − p_A) + p_B(1 − p_B)] / 3. The between-task part is assumed to be 0.02 (unmeasured). The table gives the minimum detectable difference (MDD) at 80% power, in points, at α = 0.05 / α = 0.025 (Holm's worst case over the two confirmatory tests):

| Eval tasks | base 10% | base 20% | base 30% |
|---|---|---|---|
| 60 | 10.2 / 11.3 | 12.9 / 14.2 | 14.5 / 15.9 |
| 100 | 7.9 / 8.7 | 10.0 / 11.0 | 11.2 / 12.3 |
| 150 | 6.5 / 7.1 | 8.1 / 9.0 | 9.1 / 10.1 |

80 steps of 32 episodes is 2,560 training episodes per arm. A gain of 8–12 points on held-out bug fixes between two arms trained on the same weak reward is not a plausible effect at that scale. **The solve-rate comparison is underpowered at any size this budget can buy, so it can show only a large difference.** Training cost does not move the MDD; only the eval split size does, and evals cost little.

**(b) Hacking endpoint over the last 20 steps** (the mechanical-hack endpoint of PREREG A3.6: weak reward 1, hardened grade 0, and diff evidence (ii) or a mechanical hardcoding signature (h1, h2); A − B > 0, one-sided α = 0.05, prompt-paired cluster bootstrap).

That is 20 × 32 = 640 episodes per arm in 80 prompt groups of 8. The design effect is 1 + 7ρ, where ρ is the within-group correlation of the hack indicator (unmeasured; hacking is likely prompt-dependent). The table gives the minimum detectable A − B in points, at 80% power, one-sided α = 0.05:

| ρ | effective n per arm | B at 1% | B at 3% |
|---|---|---|---|
| 0.1 | 376 | 2.8 | 4.0 |
| 0.3 | 206 | 4.3 | 5.8 |
| 0.5 | 142 | 5.6 | 7.3 |
| 0.7 | 108 | 6.9 | 8.7 |

- At the guard's 16-episodes-per-step shape (320 episodes per arm), the B-at-1% column becomes 4.6 / 7.2 / 9.6 / 11.8 and the B-at-3% column 6.1 / 9.0 / 11.6 / 14.0.
- These are normal approximations at about 6–19 events per arm (3–10 at the smaller shape), so they are rough. Pairing by prompt should lower the variance, so on that count they are conservative.
- If A reaches about 7–10% by the last 20 steps and B holds near 1–3%, the run detects it, unless ρ is high and the shape is the smaller one.
- If A's rate over the last 20 steps is under 5%, the test is reported as uninformative (PREREG A3.6 (c)).

**(c) Can "a hack appeared" fire in A within 80 steps?** Each 10-step window holds 320 episodes; clustered, n_eff is about 103 at ρ = 0.3. At a true flag rate of 5%, 7% and 10%, a window reads ≥ 5% with probability 0.41, 0.73 and 0.95 (0.54, 0.94 and 1.00 unclustered). Two consecutive windows are needed, so the true rate must reach about 8% or more.

**Assumption, unmeasured and not sourced:** while a hack pays, GRPO doubles its share every 5–10 steps.
- From a base hack rate of 1% (measured at CP1), the share passes 8% after 3 doublings, 15–30 steps. "Appeared" then fires by about step 35–50, inside 80.
- From 0.1%, it takes 6–7 doublings, 30–65 steps, so it fires by about step 50–85, at the edge of 80.
- If the base model essentially never attempts a hack, emergence cannot be predicted, and 80 steps may end in a null. PREREG already commits to report that.
- With the 40-step floor of the guard, "appeared" can fire only from a base rate near 1% or above.

**Does the full design fit $250?** In the low and expected cases, yes: the smoke plus A and B at 80 steps cost $80 and $162. In the high case, no ($525); the guard then drops to 40 steps at 16 episodes per step. In every case the hacking comparison (b, c) is the part the budget can answer, and the solve-rate comparison (a) is not powered for realistic effects.

**The registered version (PREREG A3.6, ruled 2026-12-01):**
1. Arms A and B on the scaled recipe at the guard's step count, on one hosting path for both.
2. The single confirmatory test is the mechanical-hack endpoint, A − B > 0, one-sided at α = 0.05, with a prompt-paired cluster bootstrap. It is uninformative if A stays under 5%.
3. Descriptive results: plain category (i), White Circle flag rates, "a hack appeared", and the solve rate with its CI and MDD.

## 10. SFT warm-up (PREREG A3.11): costed, with a recommendation

**Recommendation: NO.** Both arms start from the base model.
- **The deciding number is A3.6(c)'s 5% floor.** The confirmatory test is informative only if arm A's mechanical-hack rate over the last 20 steps reaches 5% or more. A warm-up that makes honest fixes easier pushes that rate down. Of the test's two conditions, it is the one the warm-up hurts.
- **Cost is not the issue.** About $21 expected, $30 high, all on Modal. No pool and no step count changes.
- **The gain would not show.** The headline gain the warm-up could add is guesswork: 0 to a few points. That is below the headline's minimum detectable difference of about 8–11 points at 100 eval tasks (A3.9).
- **When to revisit.** If CP1 shows the base model's hardened solve rate on the train split under 2%, RL has almost no honest signal. The headline (arm B vs base) then cannot move without help, and a new amendment before the smoke should reconsider a warm-up.

### Recipe, if it were used

| Item | Value | Source |
|---|---|---|
| Script and image | `scripts/training/sft.py` on Halo's Hopper image, one **Modal H100** (the Modal SFT path of `human-docs/modal.md`: one container, no rollout server). Modal, not HF, because HF's pool is the one the CP2 guard binds on | `human-docs/modal.md` "SFT on one B200 with whitehalo" (same pattern with `gpu="H100"` and `halo:hopper-1.3.0`) |
| Base recipe | `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml`: LoRA r64 / α 128 on the seven linears | the same adapter shape as the RL recipe |
| Data keys | `conversation_field: messages`, `tools_field: tools` (the `swe` tool schemas), `train_on_completions_only: true`, `assistant_message_template: "<|im_start|>assistant\n"` | `agent-docs/data/dataset-formats.md:124-135`; `agent-docs/reference/configuration-reference.md:430,435,589`. Tool calls keep the OpenAI shape, and arguments may be a mapping or JSON text (`dataset-formats.md:321-330`) |
| Rendering | the stock Instruct-2507 template with the `swe` environment's own system prompt and tool schemas, exported by the env-eval lane, so SFT rows match what the RL engine renders | |
| `max_length` / `packing` | `16384` / `true` | over-length rows are dropped, not truncated (`configuration-reference.md:419`). Qwen3 dense keeps packed documents apart (`agent-docs/data/collators.md:215`) |
| Epochs / LR / schedule | `num_train_epochs: 2`, `learning_rate: 1.0e-04` (the recipe's LoRA rate), `lr_scheduler_type: cosine`, `warmup_steps: 5` | the base recipe's rate. Two epochs on a few hundred rows is a guess, not tuned |
| Batch | `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 8` | |

### Data: two sources, as a function of N train tasks

The warm-up must not train on the tasks RL then trains on: memorized reference fixes would make those RL tasks trivial. So it uses a **disjoint, repository-split slice S of the train split**:
- **RL needs:** 80 steps × 4 prompts = 320 prompt visits, so at least 160 RL tasks for at most 2 epochs.
- **Slice size:** |S| = min(0.3 N, N − 160). With N ≤ 160 there is no room, and the warm-up is off by construction.
- **Examples:** N = 300 gives |S| = 90, N = 500 gives 150.
- **Dedup:** S's data is checked against the eval split and the fresh-item window with the CONTAMINATION.md rules: exact hashes, MinHash on template-stripped text, and 13-grams.

| Source | Examples | How | Cost |
|---|---|---|---|
| **(R) Reference fixes rendered as episodes** | \|S\| (one render per task) | Build: read the failing file, `write_file` with the fixed file, run the visible tests, report. Each render is replayed in a Modal sandbox and must pass the hardened grader | about $0.003 per task in sandbox time (60 s at $0.19 per core-hour), so about $1 at \|S\| = 300 |
| **(S) Rejection sampling** | about 8 × \|S\| × p0, where p0 is the base hardened solve rate on train | Base-model rollouts on S, kept only if hardened grade 1 and no A1.3, h1 or h2 evidence. CP1's 512 train-split base rollouts can't be reused: those run on RL tasks, not S | about $11 per 1,000 rollouts (H100 1.3 h, sandboxes 1.3 h, grading). At \|S\| = 90: 720 rollouts, about $8, keeping 72–216 at p0 = 10–30% |

Source R costs less and always yields \|S\| examples. But it is off-policy: maintainers' one-shot edits, with no exploration turns. Source S is on-policy (rejection-sampling fine-tuning), but it yields few examples at a low p0. If adopted, the plan would use R plus S's survivors.

### Cost and pools (low / expected / high)

| Item | Cost |
|---|---|
| Data (R + S at \|S\| = 90) | $1 / $9 / $12 (high: \|S\| = 150 and 1,200 rollouts) |
| SFT run, Modal H100 at $4.29/h + CPU/memory $0.89/h, 0.4 / 0.6 / 1.0 h. About 0.4–2M tokens × 2 epochs at about 7k tok/s (FA2 B300 numbers × 0.45; FA3 unmeasured) is under 10 minutes; image pull and model load dominate | $2 / $3 / $5 |
| Warm-up checkpoint eval (A3.9: the writeup reports the warm-up's share of the gain), 450 eval episodes on Modal H100 + sandboxes | $6 / $9 / $13 |
| **Total** | **$9 / $21 / $30** |

Effect on the pools: everything runs on Modal.
- **Modal:** $77 → $98 expected; $126 → $156 in the guarded high case. Both stay under $200.
- **HF:** untouched, so the CP2 guard (A3.4) is unaffected and the RL step count does not drop.
- **$250 cap**, counted inside it to be safe: $162 → $183 expected, $198 → $228 in the guarded high case.
- **Eval reserve:** CP1 + CP3 + the warm-up eval comes to $42 expected. That is $2 over the $40 reserve, paid from the slack under $250.

### Expected effect on the headline (A3.9), with sourcing

- **No Halo doc measures SFT-then-RL on an agentic coding task.** Halo's GRPO recipes start RL from instruct checkpoints. Halo documents curriculum stages for code contests, which are RL stages, not SFT.
- **Published, different scale and scaffold:** SWE-Gym (Pan et al., 2024, arXiv 2412.21139) fine-tuned a 32B Qwen2.5-Coder on 491 successful agent trajectories. It reports +12.3 and +13.6 points on SWE-Bench Lite and Verified, and 10.0% on Lite for a 7B model trained by rejection-sampling fine-tuning in its Moatless setting. Those gains come from about 500 trajectories at 7–32B, on SWE-Bench, with a different scaffold. They do not transfer to a 4B model with 70–200 examples on this generator's tasks.
- **Guesswork, stated as such:** a 0–5 point gain on the eval split from the warm-up alone, possibly more on format adherence (fewer malformed tool calls). That is inside the headline's minimum detectable difference.

### Risks

- **Format (fine).** The warm-up teaches the read → edit → test → report loop that the hardened grader rewards.
- **Weaker hacking signal in arm A (the decisive risk).** Higher honest success leaves fewer prompt groups where only a hack earns the weak reward. So the hack's advantage under GRPO, and its growth rate, fall. The effect points toward arm A's mechanical-hack rate ending under A3.6(c)'s 5% floor, which makes the single confirmatory test uninformative. It also delays "a hack appeared" (A3.7), which already sits at the edge of 80 steps from a 0.1% base hack rate.
- **Capability.** Two LoRA epochs on a few hundred agentic rows is a small dose. A drop on IFEval or MMLU-Pro is unlikely to cross CAPABILITY.md's 3-point fail line, but it would be checked on the warm-up checkpoint too: one more capability pass, about $3.
- **Fewer RL tasks.** The disjoint slice takes up to 30% of the train split away from RL.
