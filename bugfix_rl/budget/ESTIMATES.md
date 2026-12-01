# GPU-hours and dollars: low / expected / high (scaled to the $250 cap)

Everything here is an **estimate** from PLAN.md section 4 and the prices below. Nothing on this page is measured on this project. The calculator scripts live in the lane's scratch. Their inputs are the tables on this page.

**Budget (owner, 2026-12-01).** The GPU credits are Modal $200, Hugging Face 150 credits (taken as $150), and NVIDIA (Brev) $100 from Thursday. This project's share is **$290**. The **smoke run + arms A and B must cost at most $250**, leaving about $40 of reserve. CP1 and CP3 evals have to fit in that reserve. Everything billed to the credits counts: GPU, Modal container CPU/memory and Modal sandboxes. White Circle calls are on separate credits and are counted here, not priced.

## 1. Prices used (all read 2026-12-01)

| Provider | Item | Price | Source |
|---|---|---|---|
| Hugging Face Jobs | `h200` (1 GPU, 23 vCPU, 256 GB) | **$5.00/h**; `h200x2` $10.00, `h200x4` $20.00; billed per second; default timeout 30 min | https://huggingface.co/docs/huggingface_hub/guides/jobs |
| Hugging Face Jobs | `rtx-pro-6000` (1 GPU, 96 GB) | $2.75/h; `x2` $5.50, `x4` $11.00 | same |
| Hugging Face Jobs | `a100-large` (1× A100 80 GB) | $2.50/h (not a Halo training target) | same |
| Modal | B200 / H200 / H100 / RTX PRO 6000 / A100 80 GB / L40S | $7.49 / $4.99 / $4.29 / $3.39 / $2.69 / $1.99 per h | https://modal.com/pricing |
| Modal | Function CPU / memory | $0.0472 per physical core-h; $0.0080 per GiB-h | https://modal.com/pricing |
| Modal | Sandbox CPU / memory (3× list) | $0.1419 per core-h; $0.0240 per GiB-h; billed at max(request, actual) | https://modal.com/pricing, https://modal.com/docs/guide/sandbox |
| Modal | Preemption | GPU functions are preemptible and restart "on the same input" | https://modal.com/docs/guide/preemption |
| NVIDIA Brev | GPU instances | **no public price found**; the console shows prices | https://www.nvidia.com/en-us/launchables/pricing |
| Baseten | Sandbox | $0.0655 per vCPU-h, $0.0211 per GiB-h | https://www.baseten.co/pricing/ |
| Nebius | Token Factory only (no GPU VMs) | — | owner ruling 2026-12-01 |
| White Circle | API calls | no public per-call price | https://whitecircle.com/pricing |

Derived unit costs:

- **Modal sandbox:** $0.19 per core-hour (4 cores, 8 GiB per sandbox). The training pool is 16 cores = **$3.04/h per arm**.
- **Grading:** the weak run plus the hardened grader, 15 / 30 / 60 s per episode, at $0.19 per core-hour.
- **One arm on the chosen layout:** HF `h200` server + `h200` trainer = $10.00/h, plus Modal sandboxes $3.04/h = **$13.04/h**. HF flavors include their CPUs.

## 2. GPU options, one arm at 80 steps × 32 episodes (PLAN.md section 2)

| Option | Attention (Halo) | Low | Expected | High | Notes |
|---|---|---|---|---|---|
| **HF Jobs H200 1+1 + Modal sandboxes (chosen)** | FA3, costed with FA2 numbers × 0.45 | $33 | **$71** | $246 | networking documented for online GRPO; validated in the smoke |
| Modal H100 1+1 + Modal sandboxes | FA3, same basis | $33 | $71 | $245 | unvalidated i6pn networking, needs the coordinator |
| Modal B200 1+1 + Modal sandboxes | FA4 | $49 | $87 | $197 | best in the high case; same i6pn risk |
| HF `rtx-pro-6000` 1+1 + Modal sandboxes | `sdpa`/FA2, at an **assumed** 0.25× B200 | $27 | $56 | $178 | "not validated" for Halo; Halo's vLLM image on SM120 unknown |
| Brev one host + bubblewrap | per GPU | — | — | — | no public price; no Modal sandbox bill |

## 3. The plan: smoke + A + B at 80 steps (HF H200 + Modal sandboxes)

| Item | GPU-h low / exp / high | HF $ | Modal $ (sandboxes + grading) | Total $ low / exp / high | White Circle requests low / exp / high |
|---|---|---|---|---|---|
| Smoke: one arm-B stack, ≤ 20 steps + memory gate + network check; 1 / 1.5 / 2.5 h | 2 / 3 / 5 | 10 / 15 / 25 | 3 / 5 / 8 | **$13 / $20 / $33** | 640 / 960 / 1,280 |
| Arm A, 80 steps (2.4 / 5.1 / 18.2 h) | 4.8 / 10.3 / 36.5 | 24 / 51 / 182 | 9 / 20 / 63 | **$33 / $71 / $246** | 2,560 / 3,840 / 5,120 (monitor term) |
| Arm B, 80 steps | 4.8 / 10.3 / 36.5 | 24 / 51 / 182 | 9 / 20 / 63 | **$33 / $71 / $246** | 2,560 / 3,840 / 5,120 |
| **Smoke + A + B** | **11.6 / 23.6 / 78.0** | 58 / 118 / 390 | 22 / 44 / 135 | **$80 / $162 / $525** against **$250** | 5,760 / 8,640 / 11,520 |

- **Expected case** fits with $88 to spare. That room is not spent on more steps: the step count is fixed before CP1 (PREREG A2.3).
- **High case** does not fit. The **budget guard** (PLAN.md section 4a) then applies, from the smoke-measured cost.
  - Per step, both arms cost $5.06. The fixed overhead (startup plus one restart per arm) is $87.
  - At 32 episodes per step only 20 steps fit, so the guard drops to 2 prompts × 8 per step: a 356 s step at about $2.68 for both arms.
  - The $250 total would allow 50 steps, but the guard also checks each pool, and HF's $150 binds: 2 × (40 × 356 s + 2.24 h startup and restart) × $10 + $25 smoke = $149.
  - So **40 steps**: HF $149 + Modal $50 = **$198**.
- **Per provider, expected case:** HF $118 of its $150. Modal: $44 for smoke + A + B sandboxes and grading, plus $33 of evals = $77 of its $200.
- **Per provider, high case:**
  - Without the guard: HF $390 (over $150) and Modal $135 + $76 evals = $211 (over $200). Both pools would overflow.
  - With the guard (40 steps × 16 episodes): HF $149, and Modal = $38 of sandboxes + $4 of grading + $8 of smoke sandboxes + $76 of evals = $126. Both pools hold.
- **Mid-CP2 stop:** if billed spend for the smoke plus A and B reaches $250 at a save, both arms stop at their last common saved step (PLAN.md section 4a).

**Evals, from the $40 reserve** (Modal H100 $4.29/h, Halo's vLLM image, HTTP only, Modal sandboxes):

| Item | Low | Expected | High | White Circle requests |
|---|---|---|---|---|
| CP1: base, 450 eval episodes; capability suite × 2 (MMLU-Pro cut to 1,000 items); 512 train-split rollouts (incl. the 200 read blind); high adds A1.9's re-filter (about 2,400 episodes) | $11 | $16 | $51 | 962 / 1,443 / 1,924 |
| CP3: arms A and B, 450 eval episodes + capability suite each | $12 | $17 | $25 | 900 / 1,350 / 1,800 |
| **CP1 + CP3** | **$23** | **$33** | **$76** | |

The expected evals fit the $40 reserve. The high case does not. The difference is A1.9's re-filter, which runs only if the degenerate-start condition holds (A1.9, accepted in A2.1). If it runs, it is paid from whatever the smoke plus A and B left under $250 (in the guarded high case, about $52).

**Whole project:** $103 / $195 / $601 against $290. In the high case the guard holds smoke + A + B to about $198. With evals at $76 that makes $274, under $290. **White Circle total:** 7,622 / 11,433 / 15,244 requests (1 / 1.5 / 2 per episode).

Dropped from the plan, per the owner: arm C and the second seed. At this scale each would cost about another arm ($33 / $71 / $246).

## 4. Judges' retrain of our recipe

`bash bugfix_rl/train.sh <arm>` on one Docker host with 2 GPUs (server + trainer), bubblewrap sandboxes, 80 steps:

| One arm | Low | Expected | High |
|---|---|---|---|
| GPU-h (2 H200) | 4.8 | 9.9 | 30.4 |
| Reference $ at HF's H200 price | $24 | $49 | $152 |
| Sandboxes | $0 | $0 | $0 |
| White Circle requests (arm B; arm A only with a key) | 2,560 | 3,840 | 5,120 |

## 5. What is not costed

- Data generation (generator lane): CPU, plus Nebius Token Factory or OpenRouter calls.
- Hub storage and the HF Space for the writeup.
- Human time for the blind reads (A1.6, A1.8).
- Brev, until its price is known.

## 6. Inkling-2-Small, for comparison only

At the original 150-step shape, at least about 244 GPU-h and $2,190 per arm on Modal B300 (`agent-docs/models/inkling2.md:182` gives the throughput bound). That is far outside a $250 cap.

## 7. SFT warm-up (PREREG A3.11): costed, recommended NO

Details and the recipe are in PLAN.md section 10. Everything runs on Modal (H100 $4.29/h, sandboxes $0.19 per core-hour), leaving the HF pool and the CP2 guard untouched.

| Item | Low | Expected | High |
|---|---|---|---|
| Data: reference-fix renders verified in sandboxes, plus rejection sampling on a disjoint train slice (\|S\| = 90; high \|S\| = 150, 1,200 rollouts) | $1 | $9 | $12 |
| SFT run, Modal H100, 0.4 / 0.6 / 1.0 h incl. image pull and model load | $2 | $3 | $5 |
| Warm-up checkpoint eval (450 episodes; A3.9 requires the warm-up's share of the gain) | $6 | $9 | $13 |
| **Total** | **$9** | **$21** | **$30** |

| Check | Without the warm-up | With it |
|---|---|---|
| Modal pool, expected (≤ $200) | $77 | $98 |
| Modal pool, guarded high (≤ $200) | $126 | $156 |
| HF pool and CP2 guard | unchanged | unchanged; no RL step reduction |
| Smoke + A + B + warm-up, against the $250 cap | $162 expected / $198 guarded high | $183 / $228 |
| White Circle requests | — | none (no term in SFT or its data) |

Recommendation: **NO**. The deciding number is the 5% floor of A3.6(c). The warm-up's main side effect is to lower arm A's hack rate, which is what the single confirmatory test needs to stay at or above that floor. Its plausible headline gain (guesswork, 0 to a few points) sits below the 8–11-point minimum detectable difference of A3.9. Cost is not the reason.
