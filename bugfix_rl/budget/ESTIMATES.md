# GPU-hours and dollars: low / expected / high

Everything here is an **estimate** from the derivation in PLAN.md section 4 and the prices below. Nothing on this page is measured on this project. Re-derive it after the smoke run. The calculator is a short script kept in the lane's scratch; its inputs are the tables on this page.

## 1. Prices used (all read 2026-12-01)

| Provider | Item | Price | Source |
|---|---|---|---|
| Modal | B300 / B200 / H200 / H100 GPU | $0.002497 / $0.002081 / $0.001386 / $0.001192 per s ($8.99 / $7.49 / $4.99 / $4.29 per h) | https://modal.com/pricing |
| Modal | Function CPU / memory | $0.0000131 per physical core-s ($0.0472/h); $0.00000222 per GiB-s ($0.0080/h) | https://modal.com/pricing |
| Modal | Sandbox CPU / memory (non-preemptible, 3× list) | $0.00003942 per core-s ($0.1419/h); $0.00000667 per GiB-s ($0.0240/h) | https://modal.com/pricing |
| Modal | Sandbox billing rule | "billed at `max(request, actual)`"; default lifetime 5 min, `timeout` up to 24 h | https://modal.com/docs/guide/sandbox |
| Modal | Free credits | Starter $30/month, Team $100/month; region selection 1.15–1.75×, non-preemptible 3× | https://modal.com/pricing |
| Baseten | Sandbox CPU / memory | $0.0655 per vCPU-h; $0.0211 per GiB-h | https://www.baseten.co/pricing/ |
| Baseten | Training / dedicated GPU | H100 $6.50/h, B200 $9.98/h, A100 $4.00/h; H200 not listed | https://www.baseten.co/pricing/ |
| Nebius | On-demand GPU-hour | B300 $9.50, B200 $8.50, H200 $5.40, H100 $4.50; CPU from $0.06–0.13 per CPU-h | https://nebius.com/prices |
| Hugging Face Jobs | Flavors | `h200` $5.00/h, `h200x2` $10.00/h, `h200x4` $20.00/h, `h200x8` $40.00/h, `rtx-pro-6000` $2.75/h; billed per second; default job timeout 30 min | https://huggingface.co/docs/huggingface_hub/guides/jobs |
| White Circle | API calls | **No public per-call price found**: the pricing page lists Startup and Enterprise tiers with no figures. Counted in calls only | https://whitecircle.com/pricing |
| OpenRouter | Judge calls | not used by this plan (no `judge` term); no price looked up | — |

Derived sandbox unit costs:

- Modal sandbox with Halo's default shape (`cpu: 4`, `memory_mb: 8192`): 4 × $0.1419 + 8 × $0.0240 = **$0.760 per sandbox-hour**. The plan's 8 sandboxes (32 cores) cost $6.08/h for as long as the run lives. Billed at the reservation, so idle time inside the run costs the same.
- Baseten sandbox: 8 GiB per vCPU (`agent-docs/training-methods/async-grpo/environments/sandbox.md:251`). At Halo's default `cpu: 2` that is 2 × $0.0655 + 16 × $0.0211 = $0.4686/h = **$0.00781 per episode-minute**; at `cpu: 1`, $0.00391 per episode-minute. One microVM per episode, at most 10 per organization (`sandbox.md:190,200`).
- Modal container CPU/memory beside the GPUs (an estimate of what we would request): trainer 16 cores + 128 GiB, server 8 cores + 64 GiB = **$2.67/h per 4-GPU stack**.

## 2. Per-arm training cost by GPU choice (150 expected steps)

From PLAN.md section 4. Modal prices; wall time includes 0.3 h of startup.

| Layout | Low (100 steps × 95 s) | Expected (150 × 155 s) | High (200 × 509 s) |
|---|---|---|---|
| B200, 2 train + 2 serve | 11.8 GPU-h, $88, 2.9 h | **27.0 GPU-h, $202, 6.8 h** | 114.3 GPU-h, $856, 28.6 h |
| H200, 2 + 2 (Hopper at 0.45×, assumed) | 13.1 GPU-h, $66, 3.3 h | 47.9 GPU-h, $239, 12.0 h | 251.2 GPU-h, $1,253, 62.8 h |
| H200, 4 + 2 | 17.6 GPU-h, $88, 2.9 h | 40.5 GPU-h, $202, 6.8 h | 190.1 GPU-h, $949, 31.7 h |

The plan uses B200 2+2. Its high case runs past a 24 h Modal function `timeout`, so it resumes from `save_steps: 25` checkpoints.

## 3. Cost per item (B200 for training, H100 for evals; Modal sandboxes)

Eval-size assumptions: an eval split of **100 tasks** (the generator lane sets the real number) × 3 seeds, plus 50 fresh tasks × 3 seeds = 450 episodes per model. `eval_env.py` at `--max_workers 32`, 2–5 minutes per episode. The capability suite is sized in CAPABILITY.md.

| Item | What runs | GPU-h low / exp / high | GPU $ low / exp / high | Sandbox $ low / exp / high | White Circle calls (`view: full`) low / exp / high |
|---|---|---|---|---|---|
| 1. CP1 baseline | base model: 450 task episodes + capability suite, 1 H100 | 1.0 / 2.0 / 4.0 | $4 / $9 / $17 | $2 / $3 / $6 (Modal, 16 cores) or $7 / $11 / $18 (Baseten, cpu 2) | 450 / 450 / 900 (hack-rate baseline) |
| 2. Smoke run | 20 steps at the full CP2 shape, 4× B200, with one restart in exp/high | 3.0 / 6.0 / 12.0 | $22 / $45 / $90 | $5 / $9 / $18 | 1,280 / 1,280 / 2,560 (arm B shape, 20 × 64 episodes) |
| 3. CP2, two arms | 2 × (4× B200, PLAN.md recipe) | 23.6 / 54.0 / 228.6 | $177 / $404 / $1,712 | $35 / $83 / $348 | arm B only: 6,400 / 9,600 / 25,600; optional offline scoring of an arm A sample: 0 / 1,000 / 2,000 |
| CP2 container CPU/memory | Modal, beside the GPUs | — | $15 / $36 / $153 | — | — |
| 4. CP3 final evals | both arms: 2 × (450 task episodes + capability suite), 1 H100 | 2.0 / 4.0 / 8.0 | $9 / $17 / $34 | $3 / $6 / $12 | 900 / 900 / 1,800 |
| **Total, this swarm (1–4)** | | **29.6 / 66.0 / 252.6** | **$212 / $475 / $1,853** | **$45 / $101 / $384** | **9,030 / 13,230 / 32,860** |
| Total $ incl. container CPU/memory | | | **$272 / $612 / $2,390** | | |
| With 25% contingency (reruns, failed launches) | | | **$340 / $765 / $2,988** | | |

Notes:

- White Circle calls: Halo sends one request per completion per term, plus one per further 50 events (`agent-docs/training-methods/grpo/rewards/whitecircle.md:66-67,79-81`). Expected 8 turns at about 3 events per turn (assistant text, tool call, tool output) plus 2 prompt events = 26 events, so 1 request per episode. The high case (12–16 turns, up to 50 events) is costed at 2. An episode with nothing to check sends none (`whitecircle.md:47`), and a sandbox fault skips external scorers (`sandbox.md:330`). The policies lane's offline validation (`halo run score-offline-grpo` on the labeled set) is counted in its own report, not here.
- Sandboxes in training cost about 20% of the GPU bill. To cut it, give fewer actors more cores: the cost tracks reserved cores × wall time, not the actor count.
- Eval episodes on Baseten: 450 episodes at 10 concurrent sandboxes take about 1.5–3.75 h of wall time. That is fine for evals and not for training.

## 4. Judges' retrain of our recipe

Their 30-minute rule excludes training and eval (`competition/submission.yaml:48`). One arm, the White Circle arm, from `finetune.command`:

| | Low | Expected | High |
|---|---|---|---|
| B200 2+2 (Modal prices) | 11.8 GPU-h, $88 | 27.0 GPU-h, $202 | 114.3 GPU-h, $856 |
| H200 2+2 (Modal or HF Jobs prices) | 13.1 GPU-h, $66 | 47.9 GPU-h, $239 | 251.2 GPU-h, $1,253 |
| Modal sandboxes | $18 | $41 | $174 |
| White Circle calls | 6,400 | 9,600 | 25,600 |

To keep the retrain reproducible without our accounts, the recipe must also run with `sandbox_backend: bubblewrap` (confined, no network, no key; `sandbox.md:36-40`) and with the judges' own White Circle key and environment, built from our `policies.json` by `halo run create-whitecircle-policies`. Name both in the writeup. Whether the judges hold White Circle credits is an open question (REPORT).

## 5. What is not costed

- Data generation (generator lane): CPU, plus any Nebius Token Factory or OpenRouter calls.
- Hub storage and the HF Space for the writeup.
- Modal free credits ($30 or $100 per month) are not subtracted.
- A 3-seed retrain of each arm. The plan trains one seed per arm and evaluates it with 3 eval seeds. Training-seed variance is not measured, and that is a limitation to state in the writeup.

## 6. Inkling-2-Small, for comparison only

Anchor: the DAPO-Math run on 8× B300, an EP4 trainer and two TP2 engines, 32 × 8 samples of up to 4,096 tokens, "forward and backward about 200 s" per step (`agent-docs/models/inkling2.md:182`). That is at most 256 × (about 200 + 4,096) ≈ 1.1M trained tokens in 200 s, so **at most about 5.5k tok/s across 4 trainer B300s**. The figure is an upper bound, since real completions were shorter than the cap.

Our expected 3.7M tokens per step take at least 675 s of training at EP4 on 8× B300, or at least 1,350 s at EP2 on 4× B300. Either way that is at least about 5,400 GPU-s per step, so 150 steps come to **at least about 225 GPU-h per arm: at least $2,000 at Modal's B300 price, at least $2,140 at Nebius's**, and at least about $4,000 for the two arms. Memory: rows near 19k tokens reach a B300's limit at EP2 (an extrapolation, PLAN.md section 1). That is about 10× the Qwen3-4B expected cost, before any tool-calling run has shown it works.
