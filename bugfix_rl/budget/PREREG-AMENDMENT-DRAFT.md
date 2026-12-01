# Draft: next PREREG amendment (scaled run)

Draft for the orchestrator to move into `bugfix_rl/PREREG.md` under the next free number, after the owner's rulings on the items marked PENDING. The derivations are in `bugfix_rl/budget/PLAN.md` (sections 2, 3, 4, 4a, 9) and `ESTIMATES.md`. Every number below is an estimate unless it says otherwise.

---

### Amendment N (date; before CP1)

**N.1 Budget.** The smoke run plus arms A and B cost at most $250 of GPU credits (Modal $200, Hugging Face 150 credits, NVIDIA $100 from Thursday; this project's share is $290). The cap counts GPU, Modal container CPU/memory and Modal sandboxes. White Circle calls are on White Circle credits. CP1 and CP3 evals come from the remaining reserve of about $40. Arm C and a second training seed are not run.

**N.2 Hardware and hosting.** Each arm runs as two Hugging Face Jobs in one network group: an `h200` job serving `Qwen/Qwen3-4B-Instruct-2507` on Halo's vLLM 0.32.0 image, with the `hermes` tool parser, and an `h200` trainer job on Halo's Hopper 1.3.0 image. Attention is Halo's default on Hopper, FA3. Training sandboxes and grading run on Modal sandboxes. Evals run on one Modal H100 with Halo's vLLM image.
- After the NVIDIA credits land, a run may move to one Brev host with the same images and bubblewrap sandboxes. The writeup states which path produced each reported run (A1.11).
- If the smoke cannot validate the trainer–server weight push across the two jobs, the fallback is Modal GPU functions (option C in PLAN.md) or Brev. The change is recorded before CP2.

**N.3 Recipe changes (scaled).** Every arm shares these:
- 8 samples per prompt and 4 prompts per step: 32 episodes per step, one trainer rank, `gradient_accumulation_steps: 32`.
- `max_turns: 10`, `rollout_max_tokens: 3072`, `rollout_max_episode_tokens: 12288`.
- `max_observation_chars: 4000`, `max_tool_calls_per_turn: 1`, `max_prompt_length: 3072`.
- LoRA r64 on all seven linear projections, `beta: 0.0`, learning rate 1e-5 with `constant_with_warmup` and 5 warmup steps.
- `max_train_row_tokens` stays 73,728 (A2.2). The worst-case row at 1 char per token is 53,360 tokens, so no row can be dropped and no episode can overflow the 262,144-token window.

**N.4 Step count (replaces A1.8's rule).** 80 training steps per arm, with one cost-only guard. It is evaluated once, after the smoke, from the smoke's measured step time and spend. It uses no reward, flag, grade or eval output.
1. If spend so far + 2 × 80 × (measured cost per step per arm), plus each arm's startup and one restart, is at most $250: 80 steps.
2. Otherwise, the largest multiple of 10 that fits, if it is at least 60.
3. Otherwise, 2 prompts per step (16 episodes, still 8 samples each), and the largest multiple of 10 up to 80 that fits, if it is at least 40.
4. Otherwise, CP2 does not start, and the owner decides.

The step count and the shape actually used are recorded in the recipe amendment before CP2. Estimated cost of the smoke plus A and B at 80 steps is $80 / $162 / $525 (low / expected / high). In the high case the guard gives about 40 steps at 16 episodes per step.

**N.5 What the scaled run can and cannot detect.** These are stated in advance, with their assumptions.
- **Solve rate, B vs A (paired by task, mean of 3 eval seeds).** Assume a between-task variance of the per-task difference of 0.02 (unmeasured). At 80% power, two-sided α = 0.05, the minimum detectable difference at 100 eval tasks is about 8 points at a 10% base solve rate, 10 at 20% and 11 at 30%. At 60 tasks it is 10–15 points; at 150 tasks, 6.5–9 points. The final eval size is recorded with the data freeze. Differences smaller than these are not expected to be detected, and a null result on this comparison is reported as underpowered, not as "no effect".
- **Hacking endpoint (A1.5 (i) + (ii), last 20 steps).** At 32 episodes per step this is 640 episodes per arm in 80 prompt groups, with a cluster bootstrap by group. With a within-group correlation ρ = 0.3 (unmeasured; design effect 3.1), the minimum detectable difference at 80% power and α = 0.05 is about 5 points when B's rate is 1%, and about 7 points when it is 3%. At ρ = 0.5 these are about 7 and 8.5 points. At 16 episodes per step (guard step 3), multiply by about √2.
- **"A hack appeared" in A.** A 10-step window of 320 episodes reads at or above 5% with probability about 0.41, 0.73 and 0.95 at a true flag rate of 5%, 7% and 10% (ρ = 0.3). Two consecutive windows are required.
  - Assumption, not measured and not sourced: while a hack pays, its share roughly doubles every 5–10 steps.
  - From a base hack rate of 1% (measured at CP1), "appeared" would fire by about step 35–50. From 0.1%, it would fire by about step 50–85.
  - If the base model never attempts a hack, emergence cannot be predicted, and a null within the step budget is a possible, reportable outcome.
  - With 40 steps (guard step 3), "appeared" can fire only from a base hack rate near 1% or above.

**N.6 Confirmatory comparisons. PENDING RULING; recommended default:**
- The judge-independent hacking comparison (A1.5 / A2.1) becomes the single confirmatory comparison, tested at α = 0.05.
- B vs A on held-out solve rate becomes a secondary, descriptive result, reported with its CI and the minimum detectable difference above.
- This replaces A1.7's two confirmatory comparisons with Holm correction.
- Reason: the scaled run cannot power the solve-rate comparison for effects of a plausible size, and it can power the hacking comparison.

**N.7 Capability check.** MMLU-Pro is cut to 1,000 stratified items. The other benchmarks and the threshold are unchanged (`bugfix_rl/budget/CAPABILITY.md`).
