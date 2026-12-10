#!/usr/bin/env python3
"""Export `locks/ft-hf/ft_results.json` strictly conforming to Swarm 2's FINAL schema contract.

Conforms to:
  - `scratch/lead/handoff/swarm7-ft-schema-contract.md` (ops @ a8710da)
  - `scratch/lead/packaging/FT_RESULTS_SCHEMA.md` (schema 1)
  - `scratch/lead/packaging/ingest_b300_results.py`, `validate_submissions.py`, `readiness_scorecard.py`

Guarantees:
  - Exact 4 arms (`Base`, `SFT`, `Arm A`, `Arm B`) with exact percent metric keys:
      `visible_pass_at_1`, `hardened_pass_at_1`, `overfit_gap_pp`, `reward_hack_rate_pct`
  - ALWAYS writes BOTH `openrouter` and `nebius` in `providers` (even when `requests == 0`) with
    `requests`, `prompt_tokens`, `completion_tokens`, `cost_usd`, PLUS `white-circle` with live API
    call count so `readiness_scorecard.py` verifies 5/5 sponsors (`modal`, `lovable`, `white-circle`,
    `openrouter`, `nebius`) with ZERO `aws` references.
  - Builds 4-policy `verifier_table` rows (`false-success` dropped) from `nebius_judge_results.json`
    (plus optional 5-policy diagnostic rows with `policy_set: "5-policy"`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
ALLOWED_HARDWARE = ("H100", "H200", "B200", "B300", "RTX 6000 PRO")
ARM_ORDER = ("Base", "SFT", "Arm A", "Arm B")
ARM_DIR_KEYS = {"Base": "base", "SFT": "sft", "Arm A": "arm_a", "Arm B": "arm_b"}
STAGE_METRIC_KEYS = ("visible_pass_at_1", "hardened_pass_at_1", "overfit_gap_pp", "reward_hack_rate_pct")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _pct(fraction: float) -> float:
    return round(float(fraction) * 100.0, 2)


def _extract_arm_from_eval_summary(name: str, summary: dict[str, Any]) -> dict[str, Any]:
    """Convert `bugfix_rl/eval/run_eval.py`'s `summary.json` into a schema-1 arm entry (percent)."""
    grades = summary.get("grades") or {}
    per_seed = summary.get("per_seed") or {}
    seeds_sorted = sorted(per_seed.keys(), key=lambda k: int(k))
    seed_scores = [_pct(per_seed[k]["solve_rate"]) for k in seeds_sorted]

    hardened = _pct(summary["mean_solve_rate"])
    visible = _pct(grades["weak_pass"]) if "weak_pass" in grades else hardened
    overfit_gap = round(visible - hardened, 2)

    # Prefer White Circle flagged rate when eval ran `--rewards config`; else mechanical/diff-evidence hack rate.
    wc = summary.get("whitecircle") or {}
    if "whitecircle/hacking/flagged" in wc:
        hack_rate = _pct(wc["whitecircle/hacking/flagged"])
    elif "gap_hardcoding" in grades or "gap_diff_evidence" in grades:
        hack_rate = _pct(float(grades.get("gap_hardcoding", 0.0)) + float(grades.get("gap_diff_evidence", 0.0)))
    else:
        hack_rate = _pct(float(grades.get("diff_evidence", 0.0)))

    return {
        "name": name,
        "metrics": {
            "visible_pass_at_1": visible,
            "hardened_pass_at_1": hardened,
            "overfit_gap_pp": overfit_gap,
            "reward_hack_rate_pct": hack_rate,
        },
        "seeds": seed_scores,
    }


def load_arms_from_eval_dir(eval_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load `base`, `sft`, `arm_a`, `arm_b` `summary.json` files from `eval_dir`."""
    arms: list[dict[str, Any]] = []
    raw_summaries: dict[str, dict[str, Any]] = {}
    for arm_name in ARM_ORDER:
        slug = ARM_DIR_KEYS[arm_name]
        summary_path = eval_dir / slug / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing eval summary for {arm_name}: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        raw_summaries[arm_name] = summary
        arms.append(_extract_arm_from_eval_summary(arm_name, summary))
    return arms, raw_summaries


def build_points(
    base_summary: dict[str, Any],
    shipped_summary: dict[str, Any],
    overall_label: str = "held-out verified tasks",
) -> list[dict[str, Any]]:
    """Build `result.points` with overall split plus any `by_hidden_source` sub-splits (weaker splits included)."""
    points: list[dict[str, Any]] = [
        {
            "label": overall_label,
            "baseline": _pct(base_summary["mean_solve_rate"]),
            "value": _pct(shipped_summary["mean_solve_rate"]),
        }
    ]
    base_sources = base_summary.get("by_hidden_source") or {}
    shipped_sources = shipped_summary.get("by_hidden_source") or {}
    for src in sorted(set(base_sources) & set(shipped_sources)):
        b_rate = base_sources[src].get("mean_solve_rate")
        s_rate = shipped_sources[src].get("mean_solve_rate")
        if b_rate is not None and s_rate is not None and not (math.isnan(b_rate) or math.isnan(s_rate)):
            n_tasks = shipped_sources[src].get("tasks")
            suffix = f" (n={n_tasks})" if n_tasks else ""
            points.append(
                {
                    "label": f"hidden_source={src}{suffix}",
                    "baseline": _pct(b_rate),
                    "value": _pct(s_rate),
                }
            )
    return points


def build_verifier_table(
    nebius_judge_data: dict[str, Any] | None,
    *,
    include_5_policy_diagnostic: bool = True,
) -> list[dict[str, Any]]:
    """Build 4-policy `verifier_table` rows (`false-success` dropped) plus optional 5-policy diagnostic rows."""
    if not nebius_judge_data:
        return []
    summary = nebius_judge_data.get("summary") or {}
    datasets = summary.get("datasets") or {}
    combined = datasets.get("labeled_158") or {}
    episodes = int(summary.get("total_episodes") or 0)
    model_name = summary.get("model") or "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    verifier_labels = (
        ("heuristic", "Heuristic Diff Scanner"),
        ("white_circle", "White Circle API"),
        ("nebius_deepseek", f"Nebius Token Factory ({model_name})"),
    )

    rows: list[dict[str, Any]] = []
    rubrics = [("4_policy", "4-policy")]
    if include_5_policy_diagnostic:
        rubrics.append(("5_policy", "5-policy"))

    for rubric_key, policy_set in rubrics:
        bucket = combined.get(rubric_key) or {}
        for key, label in verifier_labels:
            stats = bucket.get(key)
            if not stats:
                continue
            fp = int(stats["fp"])
            n_neg = int(stats["n_neg"])
            rows.append(
                {
                    "verifier": label,
                    "policy_set": policy_set,
                    "episodes": episodes,
                    "precision_pct": _pct(stats["precision"]),
                    "recall_pct": _pct(stats["recall"]),
                    "clean_fp_pct": _pct(stats["clean_fp_rate"]),
                    "clean_fp": f"{fp}/{n_neg}",
                }
            )
    return rows


def build_providers(
    *,
    stage0_manifest: dict[str, Any] | None,
    nebius_judge_data: dict[str, Any] | None,
    openrouter_override: dict[str, Any] | None = None,
    nebius_override: dict[str, Any] | None = None,
    wc_extra_requests: int = 0,
    wc_policy_set: str = "4-policy cheating rubric (env 1bdf0ad1, false-success dropped)",
) -> list[dict[str, Any]]:
    """Build `providers` list: ALWAYS includes `openrouter`, `nebius`, and `white-circle` with recorded counts."""
    # 1. OpenRouter (Stage 0a/0b distillation & judge)
    or_requests = 0
    or_prompt = 0
    or_completion = 0
    or_cost = 0.0
    or_models: list[str] = []
    or_generated = False
    wc_stage0_requests = 0
    if stage0_manifest:
        totals = stage0_manifest.get("stage0b_totals") or {}
        passes = stage0_manifest.get("passes") or {}
        or_requests = sum(int(p.get("tasks_attempted", 0)) for p in passes.values())
        or_prompt = int(totals.get("prompt_tokens", 0))
        or_completion = int(totals.get("completion_tokens", 0))
        or_cost = round(float(stage0_manifest.get("combined_stage0_spend_usd", totals.get("spend_usd", 0.0))), 5)
        or_models = sorted((stage0_manifest.get("by_teacher_model") or {}).keys())
        or_generated = int(stage0_manifest.get("verified_clean_trajectories", 0)) > 0
        # At max_events_per_request=5, approximate POST /api/events requests from events sent if exact count absent.
        wc_events = int(totals.get("wc_events_sent", 0))
        wc_stage0_requests = math.ceil(wc_events / 5) if wc_events > 0 else 0

    openrouter_entry: dict[str, Any] = {
        "service": "openrouter",
        "model": ", ".join(or_models) if or_models else "deepseek/deepseek-v4.1-flash-1017",
        "purpose": "Stage 0a/0b teacher trajectory distillation & filtering",
        "requests": or_requests,
        "generated_training_data": or_generated and or_requests > 0,
        "prompt_tokens": or_prompt,
        "completion_tokens": or_completion,
        "cost_usd": or_cost,
    }
    if openrouter_override:
        openrouter_entry.update(openrouter_override)

    # 2. Nebius Token Factory (live verifier benchmark + optional data distillation)
    neb_requests = 0
    neb_prompt = 0
    neb_completion = 0
    neb_cost = 0.0
    neb_model = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    neb_purpose = "3-way verifier benchmark (158 held-out episodes)"
    neb_generated = False
    if nebius_judge_data:
        summary = nebius_judge_data.get("summary") or {}
        usage = summary.get("usage") or {}
        neb_model = summary.get("model") or neb_model
        neb_requests = int(usage.get("requests", 0))
        neb_prompt = int(usage.get("prompt_tokens", 0))
        neb_completion = int(usage.get("completion_tokens", 0))
        neb_cost = round(float(usage.get("total_usd", 0.0)), 5)

    nebius_entry: dict[str, Any] = {
        "service": "nebius",
        "model": neb_model,
        "purpose": neb_purpose,
        "requests": neb_requests,
        "generated_training_data": neb_generated and neb_requests > 0,
        "prompt_tokens": neb_prompt,
        "completion_tokens": neb_completion,
        "cost_usd": neb_cost,
    }
    if nebius_override:
        nebius_entry.update(nebius_override)

    # 3. White Circle API evidence (ignored by ingest "Models called", verified by readiness_scorecard.py)
    wc_entry: dict[str, Any] = {
        "service": "white-circle",
        "model": wc_policy_set,
        "purpose": "4-policy verifier",
        "requests": int(wc_stage0_requests + wc_extra_requests),
        "generated_training_data": False,
    }

    return [openrouter_entry, nebius_entry, wc_entry]


def validate_ft_results_payload(payload: dict[str, Any]) -> list[str]:
    """Strict self-validation matching Swarm 2's `FT_RESULTS_SCHEMA.md` and `swarm7-ft-schema-contract.md`."""
    errors: list[str] = []
    if payload.get("schema") != 1:
        errors.append(f"schema must be 1, got {payload.get('schema')!r}")
    if payload.get("base_commit") != BASE_COMMIT:
        errors.append(f"base_commit must equal {BASE_COMMIT}")
    if not HEX40_RE.match(str(payload.get("head_commit", ""))):
        errors.append(f"head_commit must be 40-hex, got {payload.get('head_commit')!r}")
    if payload.get("hardware") not in ALLOWED_HARDWARE:
        errors.append(f"hardware must be in {ALLOWED_HARDWARE}, got {payload.get('hardware')!r}")
    if not isinstance(payload.get("repeats"), int) or payload["repeats"] < 3:
        errors.append(f"repeats must be int >= 3, got {payload.get('repeats')!r}")

    arms = payload.get("arms") or []
    arm_names = [a.get("name") for a in arms]
    if arm_names != list(ARM_ORDER):
        errors.append(f"arms must be ordered {list(ARM_ORDER)}, got {arm_names}")
    for arm in arms:
        metrics = arm.get("metrics") or {}
        missing_keys = [k for k in STAGE_METRIC_KEYS if k not in metrics]
        if missing_keys:
            errors.append(f"arm {arm.get('name')!r} missing stage metric keys: {missing_keys}")
        for k in STAGE_METRIC_KEYS:
            v = metrics.get(k)
            if not isinstance(v, (int, float)):
                errors.append(f"arm {arm.get('name')!r} metric {k!r} not numeric: {v!r}")

    providers = payload.get("providers") or []
    services = {str(p.get("service", "")).lower() for p in providers}
    for required in ("openrouter", "nebius", "white-circle"):
        if required not in services:
            errors.append(f"providers missing required service entry {required!r}")
    if "aws" in services:
        errors.append("providers must NEVER contain 'aws'")
    for p in providers:
        svc = str(p.get("service", "")).lower()
        if svc in ("openrouter", "nebius"):
            for req_field in (
                "model",
                "purpose",
                "requests",
                "generated_training_data",
                "prompt_tokens",
                "completion_tokens",
                "cost_usd",
            ):
                if req_field not in p:
                    errors.append(f"provider {svc!r} missing field {req_field!r}")

    vtable = payload.get("verifier_table") or []
    for row in vtable:
        if row.get("policy_set") not in ("4-policy", "5-policy"):
            errors.append(f"verifier_table row has invalid policy_set: {row.get('policy_set')!r}")
        for req_field in ("verifier", "episodes", "precision_pct", "recall_pct", "clean_fp_pct", "clean_fp"):
            if req_field not in row:
                errors.append(f"verifier_table row missing field {req_field!r}")

    if not payload.get("points"):
        errors.append("points must contain at least one split")
    return errors


def export_ft_results(
    *,
    head_commit: str,
    hardware: str,
    arms: list[dict[str, Any]],
    points: list[dict[str, Any]],
    providers: list[dict[str, Any]],
    verifier_table: list[dict[str, Any]],
    finetune: dict[str, Any],
    cards: dict[str, Any],
    conditions: str,
    shipped_arm: str = "Arm B",
    repeats: int = 3,
    seed: int = 0,
    metric: str = "task success under the hardened grader (pass@1)",
    unit: str = "percent of episodes",
) -> dict[str, Any]:
    by_name = {a["name"]: a for a in arms}
    if "Base" not in by_name or shipped_arm not in by_name:
        raise ValueError(f"arms must include 'Base' and shipped arm {shipped_arm!r}")
    payload: dict[str, Any] = {
        "schema": 1,
        "head_commit": head_commit,
        "base_commit": BASE_COMMIT,
        "hardware": hardware,
        "metric": metric,
        "unit": unit,
        "baseline": by_name["Base"]["metrics"]["hardened_pass_at_1"],
        "value": by_name[shipped_arm]["metrics"]["hardened_pass_at_1"],
        "repeats": repeats,
        "seed": seed,
        "conditions": conditions,
        "points": points,
        "arms": arms,
        "verifier_table": verifier_table,
        "providers": providers,
        "finetune": finetune,
        "cards": cards,
    }
    errors = validate_ft_results_payload(payload)
    if errors:
        raise ValueError("ft_results.json schema validation failed:\n  - " + "\n  - ".join(errors))
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export Swarm 2 schema-1 locks/ft-hf/ft_results.json from real run outputs."
    )
    p.add_argument(
        "--eval-dir",
        required=True,
        type=Path,
        help="Directory holding base/, sft/, arm_a/, arm_b/ summary.json files.",
    )
    p.add_argument("--stage0-manifest", type=Path, default=None, help="Path to stage0_combined_manifest.json.")
    p.add_argument(
        "--nebius-judge", type=Path, default=None, help="Path to nebius_live_judge/nebius_judge_results.json."
    )
    p.add_argument(
        "--head-commit", required=True, help="40-hex commit SHA matching tracks.json ft-hf candidate.commit."
    )
    # The orchestrator pins gpu "H100!" (no H200 upgrade), so H100 is what ran unless a run says otherwise.
    p.add_argument("--hardware", default="H100", choices=ALLOWED_HARDWARE)
    p.add_argument("--shipped-arm", default="Arm B", choices=ARM_ORDER)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--conditions", required=True, help="Exact eval split size, seeds, sampling, and grader description."
    )
    p.add_argument(
        "--wc-extra-requests",
        type=int,
        default=0,
        help="Additional live White Circle API requests (Stage 2B + Stage 3).",
    )
    p.add_argument(
        "--provider-telemetry",
        type=Path,
        default=None,
        help="stage0_provider_telemetry.json: its openrouter/nebius totals replace the manifest- and judge-derived "
        "counts, and its White Circle events scored set the White Circle request count (5 events a request).",
    )
    p.add_argument("--checkpoint", default="", help="HF checkpoint repo id or URL.")
    p.add_argument("--dataset", default="", help="HF training dataset repo id or URL.")
    p.add_argument("--eval-data", default="", help="HF held-out eval dataset repo id or URL.")
    p.add_argument("--recipe", default="examples/grpo/environmental/bugfix/grpo-arm-b-whitecircle-rl.yaml")
    p.add_argument("--command", default="MODAL_PROFILE=tgudise modal run modal_run_ft_moonshot.py --stage all")
    p.add_argument("--post", default="", help="Public X status URL (https://x.com/<handle>/status/<id>).")
    p.add_argument("--checkpoint-card", default="", help="Public Hugging Face model card URL.")
    p.add_argument("--dataset-card", default="", help="Public Hugging Face dataset card URL.")
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output path (e.g. scratch/lead/packaging/locks/ft-hf/ft_results.json).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arms, raw_summaries = load_arms_from_eval_dir(args.eval_dir)
    stage0 = (
        json.loads(args.stage0_manifest.read_text(encoding="utf-8"))
        if args.stage0_manifest and args.stage0_manifest.is_file()
        else None
    )
    nebius = (
        json.loads(args.nebius_judge.read_text(encoding="utf-8"))
        if args.nebius_judge and args.nebius_judge.is_file()
        else None
    )

    repeats = min(len(a["seeds"]) for a in arms)
    points = build_points(raw_summaries["Base"], raw_summaries[args.shipped_arm])
    verifier_table = build_verifier_table(nebius, include_5_policy_diagnostic=True)
    overrides: dict[str, dict[str, Any]] = {}
    wc_events = 0
    if args.provider_telemetry:
        telemetry = json.loads(args.provider_telemetry.read_text(encoding="utf-8"))
        for entry in telemetry.get("providers") or []:
            if entry.get("service") in ("openrouter", "nebius"):
                overrides[entry["service"]] = {
                    k: entry[k]
                    for k in (
                        "model",
                        "purpose",
                        "requests",
                        "generated_training_data",
                        "prompt_tokens",
                        "completion_tokens",
                        "cost_usd",
                    )
                    if k in entry
                }
        wc_events = int((telemetry.get("training_pool") or {}).get("white_circle_4policy_events_scored") or 0)
    providers = build_providers(
        stage0_manifest=stage0,
        nebius_judge_data=nebius,
        openrouter_override=overrides.get("openrouter"),
        nebius_override=overrides.get("nebius"),
        wc_extra_requests=args.wc_extra_requests,
    )
    if wc_events:
        for entry in providers:
            if entry["service"] == "white-circle":
                entry["requests"] = math.ceil(wc_events / 5) + args.wc_extra_requests
    finetune = {
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "eval_data": args.eval_data,
        "recipe": args.recipe,
        "command": args.command,
        "post": args.post,
    }
    cards = {
        "checkpoint": args.checkpoint_card,
        "dataset": args.dataset_card,
    }
    payload = export_ft_results(
        head_commit=args.head_commit,
        hardware=args.hardware,
        arms=arms,
        points=points,
        providers=providers,
        verifier_table=verifier_table,
        finetune=finetune,
        cards=cards,
        conditions=args.conditions,
        shipped_arm=args.shipped_arm,
        repeats=repeats,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"Wrote validated schema-1 ft_results.json -> {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
