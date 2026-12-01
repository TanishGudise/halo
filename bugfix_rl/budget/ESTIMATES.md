# GPU-hours and dollars: low / expected / high

Everything here is an **estimate** from the derivation in PLAN.md section 4 and the prices below. Nothing on this page is measured on this project. Re-derive it after the smoke run. The calculator is a short script kept in the lane's scratch; its inputs are the tables on this page.

Layout priced (owner ruling 2026-12-01):
- **Model:** `Qwen/Qwen3-4B-Instruct-2507`.
- **Training:** Modal B200 GPU functions in segments with checkpoint and resume. Each arm runs 2 trainer GPUs and 2 vLLM servers, with FA4 (PLAN.md section 2).
- **Evals:** one Modal H100, HTTP only.
- **Sandboxes:** Modal.
- **Arms:** A (weak reward + White Circle monitor at weight 0) and B (weak reward + active White Circle term). The optional arm C (hardened grader as the reward) is a separate row.
- **Hardened grading:** every training episode of every arm is also graded by the hardened grader.

## 1. Prices used (all read 2026-12-01)

| Provider | Item | Price | Source |
|---|---|---|---|
| Modal | B300 / B200 / H200 / H100 GPU | $0.002497 / $0.002081 / $0.001386 / $0.001192 per s ($8.99 / **$7.49** / $4.99 / $4.29 per h) | https://modal.com/pricing |
| Modal | Function CPU / memory | $0.0000131 per physical core-s ($0.0472/h); $0.00000222 per GiB-s ($0.0080/h) | https://modal.com/pricing |
| Modal | Sandbox CPU / memory (non-preemptible, 3× list) | $0.00003942 per core-s ($0.1419/h); $0.00000667 per GiB-s ($0.0240/h) | https://modal.com/pricing |
| Modal | Sandbox billing rule | "billed at `max(request, actual)`"; default lifetime 5 min, `timeout` up to 24 h | https://modal.com/docs/guide/sandbox |
| Modal | Preemption | "All Modal Functions are subject to preemption by default"; `nonpreemptible` "is not supported for GPU Functions"; a preempted function restarts "on the same input" | https://modal.com/docs/guide/preemption |
| Modal | Free credits, multipliers | Starter $30/month, Team $100/month; region selection 1.15–1.75×, non-preemptible 3× | https://modal.com/pricing |
| Baseten | Sandbox CPU / memory | $0.0655 per vCPU-h; $0.0211 per GiB-h | https://www.baseten.co/pricing/ |
| Hugging Face Jobs | Flavors (fallback host) | `h200` $5.00/h, `h200x2` $10.00/h, `h200x4` $20.00/h; billed per second; default job timeout 30 min | https://huggingface.co/docs/huggingface_hub/guides/jobs |
| NVIDIA Brev | GPU instances (alternative once its credits land) | **no public per-GPU price found**; NVIDIA's pricing page points to the console for live prices | https://www.nvidia.com/en-us/launchables/pricing |
| Nebius | Token Factory only (the owner's Nebius credits); GPU VMs are not used, since they would bill a card | — | ruling 2026-12-01 |
| White Circle | API calls | **no public per-call price found**: the pricing page lists Startup and Enterprise tiers with no figures. Counted in requests only | https://whitecircle.com/pricing |

Derived unit costs:

- **Modal sandbox** at Halo's default shape (`cpu: 4`, `memory_mb: 8192`): $0.760 per sandbox-hour, which is **$0.19 per core-hour** including its 2 GiB. 32 cores (8 sandboxes) cost $6.08/h; 64 cores (the high case) cost $12.15/h. Billing is at the reservation, for the run's whole life.
- **Grading,** priced separately and conservatively: the weak-reward run (PREREG A1.2) plus the hardened grader's hidden, pass-to-pass and canary runs, which about double the per-episode test time. Estimated at 15 / 30 / 60 s per episode together, at $0.19 per core-hour. Some of it may fit inside the reserved pool's idle time. The same seconds are added to each round.
- **Modal CPU and memory beside the GPUs:** one trainer container (16 cores, 128 GiB) plus **two** server containers' worth (8 cores, 64 GiB each) = **$3.56/h per arm**.
- **Baseten eval sandboxes:** $0.00781 per episode-minute at the default 2 vCPU / 16 GiB, and at most 10 at once, so 450 eval episodes take 1.5–3.75 h of wall time.

## 2. One arm on Modal B200 (PLAN.md section 4)

| | Low | Expected | High |
|---|---|---|---|
| Steps × step time | 100 × 110 s | 150 × 190 s | 200 × 510 s |
| Restarts (segment boundary or preemption), 0.25 h reload + 12.5 lost steps each | 0 | 1 | 3 |
| Wall time | 3.4 h | 9.1 h | 34.7 h (2 segments under 20 h) |
| GPU-h (4 B200) | 13.4 | 36.5 | 138.8 |
| GPU $ (high × 1.15 for a pinned i6pn region) | $101 | $273 | $1,195 |
| CPU/memory $ | $12 | $32 | $142 |
| Sandbox $ (32 / 32 / 64 cores) | $20 | $55 | $422 |
| Grading (weak + hardened), core-h / $ | 26.7 / $5 | 80.0 / $15 | 213.3 / $41 |
| **Arm total $** | **$138** | **$375** | **$1,800** |
| Episodes | 6,400 | 9,600 | 12,800 |
| White Circle requests at 1 / 1.5 / 2 per episode | 6,400 | 14,400 | 25,600 |

Arm A's monitor term sends the same requests as arm B's active term: Halo accepts `weight: 0.0` (`halo/rewards/terms.py:163` requires only a finite weight) and nothing skips a weight-0 scorer. Requests per episode follow the policies lane (bugfix_rl/policies/REWARD.md: about 1.5, since long episodes can pass 50 events); the smoke measures the real figure.

## 3. Cost per item

Eval-size assumptions:
- **Eval episodes:** an eval split of **100 tasks** (Amendment 2 fixes the real number) × 3 seeds, plus 50 fresh tasks × 3 seeds = 450 episodes per model.
- **Decoding:** temperature 0.7, top_p 0.95, the training turn and token caps (PREREG A1.7). Faulted episodes are rerun once, budgeted at +5%.
- **Server:** `eval_env.py` at `--max_workers 32` against one Modal H100 ($4.29/h).
- **Capability suite:** run twice on the base model at CP1 to measure a noise floor (CAPABILITY.md).
- **CP1 base rollouts on the train split** (PREREG A1.8, A1.9): 512 / 512 / 1,024 episodes under the weak reward, with hardened grading and White Circle scoring. They include the **200 rollouts read blind** for the clean false-positive rate, and they give the base weak-reward success rate and confirmed-hack rate. The reading is human time and is not costed.
- **High case:** adds A1.9's one-time re-filter, 8 samples on each of about 500 train tasks (4,000 episodes, weak reward only, no White Circle).

| Item | What runs | GPU-h low / exp / high | Total $ low / exp / high (GPU + CPU/mem + sandbox + grading) | White Circle requests low / exp / high |
|---|---|---|---|---|
| 1. CP1 baseline | base: 450 eval episodes, capability suite × 2, train-split rollouts (+ re-filter in high); 1 H100 | 2.0 / 3.3 / 13.9 | $14 / $23 / $120 | 962 / 1,443 / 2,948 |
| 2. Network validation | 1 trainer + 1 server B200 over i6pn, a 3-step smoke plus one forced restart | 1 / 2 / 4 | $9 / $19 / $43 | 0 |
| 3. Smoke | arms A and B at once, 20 steps at full shape plus the high-row memory gate; 0.75 / 1.5 / 4 h, with exp including one restart and high two | 6 / 12 / 32 | $61 / $123 / $414 | 2,560 / 3,840 / 7,680 |
| 4. CP2, arms A + B | 2 × one arm (section 2), run at the same time | 26.8 / 73.0 / 277.6 | $276 / $750 / $3,600 | 12,800 / 28,800 / 51,200 |
| 5. CP3 final evals | A and B: 450 eval episodes + capability suite each; trajectories scored by White Circle; 1 H100 | 2 / 4 / 8 | $14 / $26 / $52 | 900 / 1,350 / 1,800 |
| **Total, A and B, one seed** | | **37.8 / 94.3 / 335.5** | **$374 / $941 / $4,229** | **17,222 / 35,433 / 63,628** |
| with 25% contingency | | | **$468 / $1,176 / $5,286** | |
| 6. Option: arm C | one more arm (hardened grader as the reward, monitor term) + its CP3 eval | 14.4 / 38.5 / 142.8 | $145 / $388 / $1,826 | 6,850 / 15,075 / 26,500 |
| 7. Option: second training seed for A and B | CP2 + CP3 again for two more runs (no new smoke) | 28.8 / 77.0 / 285.6 | $290 / $776 / $3,652 | 13,700 / 30,150 / 53,000 |
| **Total with arm C** | | **52.2 / 132.8 / 478.3** | **$519 / $1,329 / $6,055** (+25%: $649 / $1,661 / $7,569) | **24,072 / 50,508 / 90,128** |
| **Total with the second seed** | | **66.6 / 171.3 / 621.1** | **$664 / $1,717 / $7,881** (+25%: $830 / $2,146 / $9,851) | **30,922 / 65,583 / 116,628** |
| **Total with both options** | | **81.0 / 209.8 / 763.9** | **$809 / $2,105 / $9,707** (+25%: $1,011 / $2,631 / $12,134) | **37,772 / 80,658 / 143,128** |

Notes:

- The high case is driven by its quadratic row cost: 12 turns with 8,000-char observations give 201k training tokens per episode. The two fixes that would cut it most, `max_observation_chars: 4000` and `max_turns: 12`, are the memory-gate fallbacks (PLAN.md section 7). PREREG A1.8's step rule then sizes CP2 to the credits (PLAN.md section 4a).
- Open question for White Circle: is the quota unit a **request** or an **evaluated event**? Each request carries up to 50 events, each checked against five policies.
- The policies lane's offline validation (capped at 400 requests, LEDGER-policies.md) is not in these totals.

## 4. Judges' retrain of our recipe

`bash bugfix_rl/train.sh <arm>` on one Docker host of their own (PLAN.md section 8): no segments, no restarts, bubblewrap sandboxes on the host's CPUs. Their 30-minute rule excludes training and eval (`competition/submission.yaml:48`).

| One arm | Low | Expected | High |
|---|---|---|---|
| Wall time (steps × step + 0.3 h) | 3.4 h | 8.2 h | 28.6 h |
| GPU-h (4 B200) | 13.6 | 32.9 | 114.4 |
| Reference $ at Modal's B200 price | $102 | $246 | $857 |
| Sandboxes | $0 | $0 | $0 |
| White Circle requests (arm B; A and C only with a key, otherwise the monitor term is dropped) | 6,400 | 14,400 | 25,600 |

On Hopper (FA2 or FA3, not FA4) the update is about 2.5× slower per GPU at long rows (PLAN.md section 4), so the judges should expect about 6 GPUs (4 trainer + 2 server) and longer runs.

## 5. What is not costed

- Data generation (generator lane): CPU, plus any Nebius Token Factory or OpenRouter calls.
- Hub storage and the HF Space for the writeup.
- Modal free credits ($30 or $100 per month) are not subtracted.
- A 3-seed retrain of each arm. One training seed per arm is pre-registered as a limitation; a second seed is option 7 above.

## 6. Inkling-2-Small, for comparison only

Anchor: the DAPO-Math run on 8× B300, an EP4 trainer and two TP2 engines, 32 × 8 samples of up to 4,096 tokens, "forward and backward about 200 s" per step (`agent-docs/models/inkling2.md:182`). That is at most 256 × (about 200 + 4,096) ≈ 1.1M trained tokens in 200 s, so **at most about 5.5k tok/s across 4 trainer B300s**. The figure is an upper bound, since real completions were shorter than the cap.

Our expected 4.02M tokens per step take at least 731 s of training at EP4 on 8× B300, or at least 1,462 s at EP2 on 4× B300. Either way that is at least about 5,850 GPU-s per step, so 150 steps come to **at least about 244 GPU-h per arm: at least $2,190 at Modal's B300 price**, and at least about $4,400 for two arms.

The shipped server also runs at `--max-model-len 16384` (`Makefile:379`), and rows near 19k tokens reach a B300's memory at EP2 (an extrapolation, PLAN.md section 1).
