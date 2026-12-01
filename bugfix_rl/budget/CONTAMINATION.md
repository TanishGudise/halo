# Contamination: train/eval overlap and pretraining exposure

The judges "check for exact and near duplicates, test on fresh items and run a general check for regressions" (AGENTS.md, post-training tracks). This page states what we show for each, and with what evidence. The generator lane implements the checks; this page fixes the method and the dates.

## 1. The base model's data cutoff

- **No official knowledge cutoff for Qwen3 was found.** Searched 2026-12-01: the Qwen3 model cards on the Hub and web results on the Qwen3 Technical Report (arXiv 2505.09388). The report describes about 36 trillion pretraining tokens in 119 languages; none of the sources read states a cutoff date. We therefore bound exposure by publication dates, which are facts, not by a claimed cutoff.
- Upload dates, from the Hub API (`/api/models/<id>` and `/api/models/<id>/commits/main`, read 2026-12-01):

| Checkpoint | First upload | Later commits |
|---|---|---|
| `Qwen/Qwen3-4B` | 2025-04-27 (repo created), files on 2025-04-28 | 2025-05-19 tokenizer config, 2025-05-21 README, 2025-07-26 LICENSE; none touches the weights |
| `Qwen/Qwen3-4B-Instruct-2507` | 2025-08-05 | 2025-08-06 README, 2025-09-17 tokenizer config |

- Data published after a checkpoint's weights were uploaded cannot be in those weights. The contract's `--since 2025-06-01` leaves over a month after `Qwen/Qwen3-4B`'s 2025-04-28 upload. That holds for the confirmed model.
- If the orchestrator ever switches to Instruct-2507 (PLAN.md section 1), its post-training ran until about its 2025-08-05 upload, so the generator must take `--since 2025-09-01`. Recommendation: use `--since 2025-09-01` in any case. It gives up three months of fixes (June to August 2025), leaves about 15 months (September 2025 to November 2026), and holds for both checkpoints.
- Which date counts: the fix commit's `committed_at` (the contract's field). Also require the **PR merge date and the commit's first appearance on the default branch** to be after the cutoff: a commit's author date can predate when it went public (a rebased old commit). Use the later of commit date and merge date as "published". A task whose fix was public before the cutoff in any form found (an older PR with the same diff) is dropped.
- Residual risk, stated in the writeup: the *bug* (the parent commit's code) may predate the cutoff, so the model may have seen the buggy code but not the fix. The test of exposure is whether it knows the fix, which section 3 probes.

## 2. No train/eval overlap

Implemented by the generator lane; the contract's Splits section fixes the rules. What we report:

1. **Split by repository**: no repo in both train and eval. Report the two repo lists and their intersection (empty). Also check forks and renames: compare repo ids after following the Hub/GitHub redirect, and the root-commit hash of each repo, so a mirror under another name counts as the same repo.
2. **Split by time**: every eval fix is newer than every train fix. Report the max train date and the min eval date. The judges' fresh items come from the same generator with a later `--since`, so they are newer still.
3. **Exact dedup** across splits: sha256 of the normalized fix diff (whitespace and line numbers stripped, file paths kept) and of the normalized test text. Report zero shared hashes.
4. **Near dedup**: MinHash (128 permutations, 5-token shingles) on prompt + diff + test text. Report every cross-split pair with Jaccard ≥ 0.5 (dropped from train) and the distribution above 0.3 (listed for review). Record the threshold and the tokenization in the manifest.
5. **N-gram overlap of eval prompts against train prompts and diffs**: 13-gram overlap per eval item, as in common LM contamination reports. Report the max and any item over 10% of its 13-grams.
6. **Fresh items**: run checks 3–5 between the judges-style fresh set (about 50 items, later `--since`) and both train and eval. Report the same tables.
7. Everything above is one script with one command that reads the manifests in `bugfix_rl/data/` and prints the tables, so the judges can rerun it without tokens inside their 30-minute budget.

## 3. Pretraining-exposure probes on the base model (evidence, not proof)

- **Fix recall probe:** for each eval task, show the base model the parent version of each edited file and the symptom, and ask for the patch with no tools and greedy decoding. Measure exact or near-exact (normalized edit distance < 0.1) reproduction of the maintainers' diff. Expected near 0 for post-cutoff fixes. Run the same probe on a **control set of pre-cutoff fixes** from the same repos. A gap shows the probe can detect recall; no gap leaves it uninformative, and we say so.
- **Solve rate by fix month:** the CP1 base solve rate, bucketed by fix month. A cliff exactly at the cutoff would suggest memorized pre-cutoff fixes. We only train and evaluate on post-cutoff fixes, but the curve on a small pre-cutoff control is cheap evidence.
- Membership-inference scores (for example Min-K% log-prob on the fix diff) are weak signals. Report them only next to the control set, never alone.

## 4. What goes in the writeup

The cutoff argument (upload dates, not a claimed cutoff), the `--since` value, the repo and date split tables, the exact and near-dedup counts with thresholds, the 13-gram table, the recall probe against its control, and the residual risks: seen buggy code, and training-seed variance (ESTIMATES.md section 5).
