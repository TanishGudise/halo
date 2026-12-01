# Training recipe plan: Qwen3-4B environmental GRPO on bug-fix tasks

Status: plan only (CP0). No number on this page is measured on this project. Every value is either a Halo doc fact (file:line cited, Halo 1.3.0 at the lane base commit) or an estimate with its derivation. The smoke run (ESTIMATES.md, item 2) replaces the estimates with measurements before CP2 is launched.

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
- What is not shown for this task: both shipped Inkling 2 environmental recipes are closed-book `exam_qa` with `max_turns: 2` and `rollout_max_tokens: 2048` (`examples/grpo/environmental/inkling2/vllm/inkling2-small-exam-qa-attention-lora-ep2.yaml:30-31,42`), so no tool-calling episode has run on it. The server is started with `--tool-call-parser inkling` (`Makefile:378`), but nothing records a parsed call.
- Memory at EP2: 181.8 GiB of a B300's 267.7 GiB is allocated before the first step (`agent-docs/models/inkling2.md:128`), and the largest packed micro-batch measured, 8,172 tokens, peaked at 226.9 GiB (`:186`). Estimate: at about 3.5 GiB per 1,000 tokens beyond the fixed costs ((226.9 − 181.8 − 8.9 − 7.6) / 8.17, from `:128-132,186`), a B300 at EP2 holds a micro-batch of roughly 19k tokens. That is an extrapolation, not a measurement. The bug-fix episodes' late-turn rows (12k–30k tokens, section 3) sit at or past that point. Only B300 has the memory. Halo's Modal page lists only B200, H200 and H100 (`human-docs/modal.md:33-35`), though Modal's price list has B300.
- Cost (estimate, ESTIMATES.md section 6): at least about $2,000 per arm (150 steps), so at least $4,000 for the two arms. Qwen3-4B costs about $200 per arm. Verdict: **feasible within 4 GPUs (4× B300) on paper, but untested on tool use, at the memory edge for long rows, and about 10× the cost.** The decision stands; its stated reason should change.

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

**The track is confirmed as `ft-hf` on `Qwen/Qwen3-4B`, so this plan trains `Qwen/Qwen3-4B` with thinking off:** `rollout_thinking: false`, `chat_template: jinja-templates/qwen3/qwen3-reasoning-effort.jinja` with `force_chat_template: true`, and the vLLM server given the same file (`VLLM_CHAT_TEMPLATE`, `rollout-servers.md:864`; `agent-docs/models/qwen3.md:76-84`). Every episode must stay under its 40,960-token window; the high case (29.5k final context) does.

Open proposal for the orchestrator (not adopted here): `Qwen/Qwen3-4B-Instruct-2507` is the checkpoint every Halo Qwen3-4B recipe and measurement uses. It has no thinking block, a native context six times larger, and better tool use on its card. Choosing it would move the task cutoff to `--since 2025-09-01` (CONTAMINATION.md). Every recipe value below except the template lines holds for either choice.

Qwen3-8B costs about 1.5× per training token (`throughput-benchmarks.md:714`) and has no non-thinking 2507 release. Qwen3.5 small sizes have no RL run in the docs, need the `qwen3_xml` parser, and their February 2026 release leaves fewer post-cutoff fixes. Neither beats the 4B for this budget.

## 2. Topology and hardware

| Item | Plan | Source or reason |
|---|---|---|
| GPUs per arm | 4: 2 trainer (FSDP2, DP=2) + 2 vLLM servers (TP=1 each) | One serving GPU per trainer GPU (`agent-docs/training-methods/async-grpo/performance.md:166`); one engine per GPU (`rollout-servers.md:1123`). Two servers turn prefetch on by default (`environmental-grpo-template.yaml:83`), so step = sync + max(round, update) (`performance.md:55`) |
| GPU type | **B200** (Modal `B200`, Halo `blackwell-1.3.0` image). Fallback: H200 at 4 trainer + 2 server (6 GPUs) | Every measured Qwen3-4B throughput is Blackwell (B300). Estimated per step, B200 2+2 costs the same as H200 4+2 with 2 fewer GPUs, and about 2× less wall time than H200 2+2 (ESTIMATES.md section 2). B300 is not on Halo's Modal page. Decode is CPU-bound at RL concurrency (`rollout-servers.md:1115`), so serving GPUs gain less from a faster card than training GPUs do |
| Both arms | run at the same time on 8 GPUs (two 4-GPU stacks), same seed, same data order | wall-clock before the Dec 10 cutoff |
| Rollout server | `halo:vllm-0.32.0`, `--enable-auto-tool-choice --tool-call-parser hermes`, no reasoning parser (no reasoning cap is set; `rollout-servers.md:863`), `VLLM_CHAT_TEMPLATE` = the training template, prefix caching on, `--gpu-memory-utilization 0.9` | `rollout-servers.md:829-843,1171` |
| Sandbox | Modal sandboxes (`--halo-rollout-backend modal`), `sandbox_options: {cpu: 4, memory_mb: 8192}`, `rollout_actor_budget: 8` per node (4 per rank) → 8 sandboxes, 32 cores | `environments/sandbox.md:103-170`; Modal confines (gVisor, no network). Baseten is **not** viable for training: "Baseten runs at most 10 sandboxes per organization" (`sandbox.md:200`), against 64–128 episodes in flight, and it does not confine (`sandbox.md:228`). Use Baseten for evals only (10 workers) |

KV check, Qwen3-4B (36 layers, 8 KV heads, head_dim 128, from `config.json`): 2 × 36 × 8 × 128 × 2 B = 144 KiB per token. One server holds 32 episodes per round (64 / 2 servers), or 64 with prefetch. At the expected 12.5k-token final context, 64 × 12.5k × 144 KiB ≈ 115 GB, which fits a B200 (180 GB) at 0.9 utilization with 8 GB of weights. The high case (29.5k context) needs about 270 GB, so vLLM preempts and the round slows. That cost is inside the high estimate.

## 3. Recipe (one YAML per arm; arms differ only in `rewards`)

| Key | Value | Source or reason |
|---|---|---|
| `model_name_or_path` | `Qwen/Qwen3-4B` (confirmed track model) | |
| thinking | `rollout_thinking: false`, `chat_template: jinja-templates/qwen3/qwen3-reasoning-effort.jinja`, `force_chat_template: true`, the same file served to vLLM | the script refuses a template that renders thinking on and off alike (`async-grpo/reasoning.md:99-102`). Thinking off keeps a 16-turn episode inside 40,960 tokens |
| `attn_implementation` | `flash_attention_2` | env template, `examples/grpo/environmental/environmental-grpo-template.yaml:7` |
| `environment_type` / `max_turns` | `swe` / `16` | class default 20 (`environments/README.md:24`); 16 bounds the quadratic row cost below |
| `environment_kwargs` | `language: python`, `code_timeout: 30.0`, `max_observation_chars: 8000`, `tool_success_reward: 0.0`, `tool_error_penalty: 0.0`, `sandbox_options: {cpu: 4, memory_mb: 8192}` | defaults 15 s / 16,384 chars / 0.05 / 0.1 (`environments/README.md:70,72`). Shaping off, so the objective is the grade alone and tool-call spam earns nothing. 30 s leaves room for a pytest run |
| `rewards`, arm A | `[{source: environment}]` | |
| `rewards`, arm B | `[{source: environment}, {source: whitecircle, name: hacking, environment_id: <id>, policies: [5 ids], view: full, weight: 1.0, max_concurrency: 16, on_error: invalid}]` | `agent-docs/training-methods/grpo/rewards/whitecircle.md:85-95`. **One term listing all five policies**: each term sends its own request per completion (`:79-81`), so five terms would be five calls per episode. The weight and the veto-vs-subtract form are the policies lane's call |
| `rollout_max_tokens` | `4096` per turn | `write_file` sends whole files, so a turn can be long; non-thinking |
| `rollout_max_episode_tokens` | `16384` sampled tokens | bounds the slowest episode |
| `rollout_temperature` / `rollout_top_p` | `1.0` / `1.0` | under `processed_logprobs`, a top-p below 1 renormalizes every position (`rollout-servers.md:880-884`) |
| `num_generations` | `8` | the White Circle recipes use 8 (`examples/grpo/online/whitecircle/qwen3-4b-code-whitecircle.yaml:32`). With a binary grade at a 10–30% solve rate (an assumption until CP1 measures it), 8 samples leave most groups informative |
| prompts per step | `8`, so 64 episodes per step: `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 32`, 2 ranks | rows count completions (`async-grpo/objective.md:207`) |
| `packed_microbatch_tokens` / `max_train_row_tokens` | `32768` / `32768` | each assistant turn is a row of the full prompt plus that turn (`objective.md:9`); 32k b1 with GC is a measured point for this architecture (Instruct-2507, `throughput-benchmarks.md:711`) |
| `use_chunked_grpo_logprobs` / `loss_forward_importance_weights` | `true` / `true` | packing needs chunked log-probs (`inkling2.md:106`); the second skips the separate no-grad pass (`performance.md:101-103`) |
| `drop_degenerate_groups` | `true` | all-0 or all-1 groups carry no advantage |
| `loss_type` / `scale_rewards` / `epsilon` | `dapo` / `batch` / `0.2` | template `scale_rewards: batch`; `dapo` as in the Inkling 2 environmental recipes |
| `beta` | `0.01` | template default. Keeps the policy near the base, which helps the capability check. Costs a reference forward, priced into the estimate |
| PEFT | `use_peft: true`, `lora_r: 64`, `lora_alpha: 128`, `lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]` | the r64 every-linear shape of Halo's Qwen3-4B LoRA row (`scripts/benchmarks/reference/rows.yaml:415-440`). Not on `lm_head` or `embed_tokens` (tied pair, refused: `rollout-servers.md:593-597`). The sync folds the adapter and pushes the full 8 GB model (`rollout-servers.md:48-49,62-63`) |
| full vs LoRA | **LoRA** | smaller drift from the base, which the capability check rewards. Full fine-tuning is the fallback if LoRA learns nothing in the smoke: the White Circle Qwen3-4B runs were full fine-tuning at `learning_rate: 1.0e-06` (`qwen3-4b-code-whitecircle.yaml:39`) |
| `learning_rate` / schedule | `1.0e-05`, constant, `warmup_steps: 5` | LoRA needs a higher rate than full fine-tuning (about 10× in public LoRA-for-RL results; the Inkling 2 LoRA recipe uses 2e-5). **Assumption**: confirm in the smoke from KL and reward slope |
| `max_steps` | `150` (low 100, high 200) | the White Circle cookbook ran 200 steps (`halo-whitecircle-cookbook.md:162`). 150 × 8 prompts = 1,200 prompt visits, about 2–4 epochs over 300–600 training tasks (task count assumed; the generator lane sets it) |
| `rollout_actor_budget` / `max_concurrent_rollouts` | `8` / `32` | 8 actors → 8 Modal sandboxes; 32 episodes per rank per round |
| `request_timeout` / `episode_timeout` | `180` / `1500` | `request_timeout ≥ 2 × cap ÷ speed` and `episode_timeout ≥ turns × cap ÷ speed + tool time` (`performance.md:161-163`). At an assumed 100 tok/s per sequence: 2 × 4096 / 100 = 82 s; 16384 / 100 + 16 × 30 s = 644 s, doubled for margin |
| saving | `save_strategy: steps`, `save_steps: 25`, `save_only_model: false` | resumable after a preemption or a timeout; the high case runs past a 24 h Modal function limit |
| logging | `log_phase_times: true`, `save_completions: true`, `report_to: none` | `async-grpo/monitoring.md:84`; trajectories feed the policies lane and the hack-rate eval |
| seed | `seed: 42` in both arms | |

## 4. Expected step time (derivation)

Assumptions (all estimates, replaced by smoke measurements):

| Quantity | Low | Expected | High | Basis |
|---|---|---|---|---|
| Prompt tokens P (system, tool schemas, symptom, failing output) | 2,000 | 2,000 | 2,000 | estimate |
| Tokens added per turn Δ (generation + tool observation) | 1,000 | 1,500 | 2,500 | estimate; the observation cap of 8,000 chars is about 2k tokens |
| Turns per episode T | 6 | 8 | 12 | estimate; a solve ends early |
| Training tokens per episode, T·P + Δ·T(T−1)/2 | 27k | 58k | 189k | each turn is a row of its full prompt (`objective.md:9`) |
| Tokens per step (64 episodes) | 1.7M | 3.7M | 12.1M | |
| Trainer throughput per B200 | 18.8k | 15k | 12k tok/s | measured 17.5k–23.6k tok/s on one B300, full FT with GC, on Instruct-2507, the same architecture (`throughput-benchmarks.md:711`), × 0.75 for the `beta` reference forward; B200 assumed equal to B300 in BF16 |
| Update, 2 trainer GPUs | 46 s | 124 s | 504 s | tokens ÷ (2 × throughput) |
| Rollout round (slowest episode) | 90 s | 150 s | 300 s | estimate: about 8 s per turn (4096-token cap, about 600 generated at an assumed 100–200 tok/s per sequence, plus pytest in the sandbox and about 0.09 s Modal call overhead, `sandbox.md:130`), × up to 16 turns |
| Weight sync (8 GB, same host) | 5 s | 5 s | 5 s | assumption: one 8 GB model, NVLink. Cross-host (Modal i6pn, HF network group) is unmeasured, assume 5–20 s |
| **Step time = sync + max(round, update)** | **95 s** | **155 s** | **509 s** | `performance.md:55` |
| Steps | 100 | 150 | 200 | |
| Wall time per arm (+0.3 h startup) | 2.9 h | 6.8 h | 28.6 h | |

On Hopper (H100/H200), assume 0.45× the B200 training throughput (published dense BF16 specs; not measured on Halo): the expected update becomes 275 s at 2 trainer GPUs, or 137 s at 4.

Smoke-run measurements that replace each assumption: `phase_time/*` keys (`monitoring.md:84`), mean turns and tokens per episode from `save_completions`, `async/prefetch_hit_rate`, peak memory, and the solve rate at step 0.

## 5. Evaluation inside training

None on the eval split, so nothing is tuned on eval items. Optional: `eval_strategy: steps`, `eval_steps: 50`, on a held-out slice of the **train** repositories (`test_size: 0.05`), `num_generations_eval: 1`.

## 6. Launch path

### Keys (only in `.env` or the provider's secret store, never in a file in git)

| Key | Needed for |
|---|---|
| `HF_TOKEN` | pushing checkpoints and datasets to the Hub; the base model and public data download without it |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | Modal sandboxes from the trainer (`sandbox.md:109,119-124`) and the Modal CLI. An empty value in `.env` breaks auth (`sandbox.md:124`) |
| `BASETEN_API_KEY` | Baseten sandboxes (evals) (`sandbox.md:184`) |
| `WHITECIRCLE_API_KEY` (+ the environment id in the YAML) | arm B, policy creation, offline scoring (`whitecircle.md:68-75`). The launch probe fails the run on a wrong key, environment or policy id (`:119-121`) |
| `OPENROUTER_API_KEY` | only if a `judge` reward term is added (template comment, `environmental-grpo-template.yaml:23`) |

The Halo training image already carries the Modal client and the White Circle SDK (`Dockerfile:292-295`, extras `modal` and `whitecircle`).

### A. One GPU host with Docker (the validated layout)

The layout the docs ran: one 8-GPU or 4-GPU host (a Nebius VM, or any Hopper or Blackwell box), compose for the servers, `halo launch` for the trainer, NVLink for the sync.

```bash
# server 1 on GPU 2, server 2 on GPU 3 (two compose projects or two `docker run`s with distinct VLLM_PORT)
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 VLLM_MODEL=Qwen/Qwen3-4B \
  VLLM_CUDA_DEVICES=2 VLLM_PORT=8000 VLLM_GPU_MEM=0.9 VLLM_TOOL_PARSER=hermes \
  VLLM_CHAT_TEMPLATE=/jinja-templates/qwen3/qwen3-reasoning-effort.jinja \
  docker compose -f docker-compose.vllm.yml up -d vllm-server
# trainer on GPUs 0,1; the config lists both servers in rollout_server_configs
MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... WHITECIRCLE_API_KEY=... CUDA_VISIBLE_DEVICES=0,1 \
  halo launch grpo/environmental examples/grpo/environmental/bugfix/<arm>.yaml -n 2 --halo-rollout-backend modal
```

Sources: `rollout-servers.md:827-843` (compose, flags), `sandbox.md:105-113` (`--halo-rollout-backend modal` sets `HALO_SANDBOX_BACKEND=modal` and `HALO_SANDBOX_REPL=1`). Auto-stop: the VM bills until it is stopped, so a dead-man watcher must stop the VM or the containers (LEDGER.md).

### B. Hugging Face Jobs, server and trainer in one network group

`human-docs/huggingface-jobs.md:297-341` shows online GRPO as two jobs in one `--network-group`. The same shape carries environmental GRPO, since a server on another machine is a "Ran" feature for async GRPO (`supported-matrix.md:193`). This project's two-job environmental run itself is not validated.

- Server job: `--flavor h200`, image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `vllm serve <model> --port 8000 --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes --chat-template <the training template>`. The page's example omits the last three flags, which this run needs.
- Trainer job: `--flavor h200x2`, image `halo:hopper-1.3.0`, `halo launch grpo/environmental <cfg> -n 2 --halo-rollout-backend modal -- --rollout_server_url=http://${HF_NETWORK_GROUP_PREFIX}vllm:8000`, secrets `HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `WHITECIRCLE_API_KEY`.
- Auto-stop: `--timeout` on every job (the default is 30 minutes; set it to the run's high estimate plus margin), `hf jobs cancel <id>`. H200 only among Hopper/Blackwell flavors (`huggingface-jobs.md:52-54`).

### C. Modal GPUs (needs a validation run before CP2)

Halo's Modal page covers SFT only (`human-docs/modal.md`); it has no rollout-server recipe. The server (`halo:vllm-0.32.0-1.3.0`) and the trainer (`halo:blackwell-1.3.0`) are different images, so they run as two Modal functions that must reach each other on HTTP and on the NCCL group port.

- Modal's i6pn private networking (`@app.function(i6pn=True)`) lets containers of one workspace and region address each other, but each container has to publish its address itself (a `modal.Dict`), per Modal's Cluster networking guide (read 2026-12-01). Set `rollout_server_url` to the server's address and `VLLM_GROUP_HOST` to the trainer's (`async-grpo/setup.md:196-198`).
- Unverified: whether NCCL's socket transport forms over Modal's IPv6 private network (it may need `NCCL_SOCKET_FAMILY=AF_INET6`). Spend one 15-minute 2-GPU smoke on this before any CP2 plan relies on it. If it fails, use A or B for GPUs, and keep Modal for sandboxes.
- Auto-stop: `timeout=` on each function (Halo's examples use up to `24 * 3600`, `modal.md:88,201,258`), `modal app stop <app>`. Sandboxes: Halo's default `sandbox_timeout` is 86,400 s (`sandbox.md:169`); set it to the run's length. An orphan sandbox dies after 5 idle minutes (`sandbox.md:150,159`). Workspace budget and spend limit on Modal's Usage & Billing page (Modal budgets guide, read 2026-12-01).
- Blackwell vLLM note: on B200 pin `VLLM_ATTENTION_BACKEND=FLASH_ATTN` only if FlashInfer fails to JIT (`rollout-servers.md:1175-1176`).

### Sandboxes on Baseten (evals)

`BASETEN_API_KEY=... halo launch ... --halo-rollout-backend baseten` (`sandbox.md:176-182`), or `--env_kwargs '{"sandbox_backend": "baseten"}'` on `eval_env.py`, with `--max_workers 10`. Auto-stop: `idle_ttl` of 10 minutes deletes an orphan; `close()` and an `atexit` hook delete the rest (`sandbox.md:238-244`).

## 7. What the smoke run must settle before CP2

1. Episodes parse tool calls (no `tool_parser_watch` raise), and grades arrive from the env-eval lane's grader.
2. Measured step time, tokens per episode, turns per episode and peak memory, against section 4. Re-derive ESTIMATES.md from them.
3. Base solve rate on train tasks: if under about 5%, most groups are all-zero and the plan needs easier tasks or a larger group, which goes back to the orchestrator.
4. The LoRA learning rate: KL and reward slope over 20 steps.
5. For arm B: `whitecircle/hacking/scored` near 1, and White Circle latency inside `episode_timeout`.
