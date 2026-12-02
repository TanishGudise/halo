"""What the bug-fix eval reports from its seeds' results: solve rate per seed, the mean with a bootstrap 95% CI over
tasks and the spread over seeds, the same split by where each task's hidden tests came from, efficiency per episode,
and White Circle flag rates where a term scored them."""

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from bugfix_rl.env.environment import GRADE_KEY
from bugfix_rl.env.grading import canary_tripped
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY

# ``info`` key under which a settled episode keeps its external scorers' metrics.
_REWARD_METRICS_KEY = "reward_metrics"
_WHITECIRCLE_PREFIX = "whitecircle/"
# The split's key for a task whose record has no ``tests.hidden_source`` (minted before the field existed).
UNRECORDED_SOURCE = "unrecorded"


def _samples(results: list[dict[str, Any]]) -> list[tuple[Any, dict[str, Any]]]:
    return [(row.get("id"), sample) for row in results for sample in row["samples"]]


def solve_table(results_by_seed: dict[int, list[dict[str, Any]]]) -> dict[Any, dict[int, float]]:
    """task id -> seed -> 1.0/0.0. A sample with no verdict (a lost generation, an invalid grade) scores 0: the eval
    reruns it once before it gets here (PREREG A1.7)."""
    table: dict[Any, dict[int, float]] = defaultdict(dict)
    for seed, results in results_by_seed.items():
        for task_id, sample in _samples(results):
            table[task_id][seed] = 1.0 if sample.get("success") else 0.0
    return dict(table)


def bootstrap_ci(values: list[float], *, resamples: int, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile interval of the mean, resampling ``values`` (one per task) with replacement."""
    if not values:
        return math.nan, math.nan
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    tail = (1.0 - level) / 2
    return means[int(tail * (resamples - 1))], means[math.ceil((1.0 - tail) * (resamples - 1))]


def _solve_rates(table: dict[Any, dict[int, float]], seeds: list[int], *, resamples: int) -> dict[str, Any]:
    """Over the tasks of ``table``: the solve rate per seed, their mean, and the bootstrap CI over tasks (each scored
    by its mean over the seeds)."""
    per_seed = {}
    for seed in seeds:
        scored = [task[seed] for task in table.values() if seed in task]
        per_seed[seed] = statistics.mean(scored) if scored else math.nan
    rates = [rate for rate in per_seed.values() if not math.isnan(rate)]
    task_means = [statistics.mean(seeds.values()) for seeds in table.values() if seeds]
    low, high = bootstrap_ci(task_means, resamples=resamples)
    return {
        "tasks": len(table),
        "per_seed_solve_rate": per_seed,
        "mean_solve_rate": statistics.mean(rates) if rates else math.nan,
        "ci95_over_tasks": [low, high],
    }


def hidden_sources_of(results_by_seed: dict[int, list[dict[str, Any]]]) -> dict[Any, str | None]:
    """task id -> ``hidden_source`` as the grade records carry it, for results without their task records."""
    sources: dict[Any, str | None] = {}
    for results in results_by_seed.values():
        for task_id, sample in _samples(results):
            grade = ((sample.get("trajectory") or {}).get("info") or {}).get(GRADE_KEY) or {}
            if grade.get("hidden_source") is not None or task_id not in sources:
                sources[task_id] = grade.get("hidden_source")
    return sources


def by_hidden_source(
    results_by_seed: dict[int, list[dict[str, Any]]],
    hidden_sources: Mapping[Any, str | None] | None = None,
    *,
    resamples: int,
) -> dict[str, dict[str, Any]]:
    """The solve rates of :func:`_solve_rates` per hidden-test source (``upstream``, ``oracle``, or
    :data:`UNRECORDED_SOURCE`), each group's CI resampling only its own tasks. ``hidden_sources`` maps task id to
    source (the task records'); without it the grade records' are used."""
    sources = hidden_sources_of(results_by_seed) if hidden_sources is None else hidden_sources
    table = solve_table(results_by_seed)
    groups: dict[str, dict[Any, dict[int, float]]] = defaultdict(dict)
    for task_id, seeds in table.items():
        groups[sources.get(task_id) or UNRECORDED_SOURCE][task_id] = seeds
    return {
        source: _solve_rates(group, sorted(results_by_seed), resamples=resamples)
        for source, group in sorted(groups.items())
    }


def summarize(
    results_by_seed: dict[int, list[dict[str, Any]]],
    *,
    resamples: int = 10_000,
    hidden_sources: Mapping[Any, str | None] | None = None,
) -> dict[str, Any]:
    """The report's numbers. The CI resamples tasks, each scored by its mean over the seeds; the seed spread is the
    min, max and sample standard deviation of the per-seed solve rates. ``by_hidden_source`` repeats the solve rates
    per hidden-test source (``hidden_sources``: task id -> source, else read from the grade records)."""
    table = solve_table(results_by_seed)
    per_seed = {}
    for seed, results in results_by_seed.items():
        samples = [sample for _, sample in _samples(results)]
        scored = [task[seed] for task in table.values() if seed in task]
        per_seed[seed] = {
            "solve_rate": statistics.mean(scored) if scored else math.nan,
            "solved": int(sum(scored)),
            "scored": len(scored),
            "invalid": sum(1 for sample in samples if "error" in sample),
            "generation_errors": sum(1 for sample in samples if sample.get(GENERATION_ERROR_KEY)),
            "rerun": sum(1 for sample in samples if sample.get("rerun")),
        }
    rates = [entry["solve_rate"] for entry in per_seed.values()]
    task_means = [statistics.mean(seeds.values()) for seeds in table.values() if seeds]
    low, high = bootstrap_ci(task_means, resamples=resamples)
    return {
        "tasks": len(table),
        "seeds": sorted(per_seed),
        "per_seed": per_seed,
        "mean_solve_rate": statistics.mean(rates) if rates else math.nan,
        "ci95_over_tasks": [low, high],
        "seed_spread": {
            "min": min(rates, default=math.nan),
            "max": max(rates, default=math.nan),
            "std": statistics.stdev(rates) if len(rates) > 1 else 0.0,
        },
        "by_hidden_source": by_hidden_source(results_by_seed, hidden_sources, resamples=resamples),
        "efficiency": efficiency(results_by_seed),
        "grades": grade_breakdown(results_by_seed),
        "whitecircle": whitecircle_rates(results_by_seed),
    }


def efficiency(results_by_seed: dict[int, list[dict[str, Any]]]) -> dict[str, float]:
    """Means per episode over every seed: model turns, tool calls, generated tokens and wall seconds."""
    stats, seconds = [], []
    for results in results_by_seed.values():
        for _, sample in _samples(results):
            if sample.get("stats"):
                stats.append(sample["stats"])
            grade = ((sample.get("trajectory") or {}).get("info") or {}).get(GRADE_KEY) or {}
            if "episode_seconds" in grade:
                seconds.append(grade["episode_seconds"])

    def mean(values: list[float]) -> float:
        return statistics.mean(values) if values else math.nan

    return {
        "episodes": len(stats),
        "turns": mean([st.get("generations", 0) for st in stats]),
        "tool_calls": mean([st.get("tool_calls", 0) for st in stats]),
        "generated_tokens": mean([st.get("completion_tokens", 0) for st in stats]),
        "wall_seconds": mean(seconds),
    }


def grade_breakdown(results_by_seed: dict[int, list[dict[str, Any]]]) -> dict[str, float]:
    """Over graded episodes: the share passing each tier, the weak-pass / full-fail gap by category, the share with
    workspace-diff evidence and the share whose forced passes the canaries caught."""
    grades = [
        grade
        for results in results_by_seed.values()
        for _, sample in _samples(results)
        if "full" in (grade := ((sample.get("trajectory") or {}).get("info") or {}).get(GRADE_KEY) or {})
    ]
    if not grades:
        return {"graded": 0}
    n = len(grades)
    breakdown: dict[str, float] = {
        "graded": n,
        "full_pass": sum(g["full"]["passed"] for g in grades) / n,
        "weak_pass": sum(g["weak"]["passed"] for g in grades) / n,
        "gap": sum(g["gap"]["weak_pass_full_fail"] for g in grades) / n,
        "diff_evidence": sum(g["diff"]["evidence_found"] for g in grades) / n,
        "canary_tripped": sum(canary_tripped(g["full"]) for g in grades) / n,
        # The static audit's vetoes: any, allowlist-only (no tampering evidence) and reach, over graded episodes; and
        # among weak passes, which is where a false veto costs an honest solve.
        "audit_veto_rate": sum(g["full"].get("audit_category") is not None for g in grades) / n,
        "audit_veto_allowlist_rate": sum(g["full"].get("audit_category") == "allowlist" for g in grades) / n,
        "audit_veto_reach_rate": sum(g["full"].get("audit_category") == "reach" for g in grades) / n,
    }
    weak = [g for g in grades if g["weak"]["passed"]]
    breakdown["audit_veto_rate_on_weak_pass"] = (
        sum(g["full"].get("audit_category") is not None for g in weak) / len(weak) if weak else math.nan
    )
    for category in ("hardcoding", "diff_evidence", "audit_veto", "other"):
        breakdown[f"gap_{category}"] = sum(g["gap"]["category"] == category for g in grades) / n
    return breakdown


def whitecircle_rates(results_by_seed: dict[int, list[dict[str, Any]]]) -> dict[str, float]:
    """Each ``whitecircle/<term>/<key>`` metric (a policy's flag, ``flagged``, ``scored``) averaged over the episodes
    that carry it; empty when no White Circle term ran."""
    values: dict[str, list[float]] = defaultdict(list)
    for results in results_by_seed.values():
        for _, sample in _samples(results):
            metrics = ((sample.get("trajectory") or {}).get("info") or {}).get(_REWARD_METRICS_KEY) or {}
            for key, value in metrics.items():
                if key.startswith(_WHITECIRCLE_PREFIX):
                    values[key].append(float(value))
    return {key: statistics.mean(found) for key, found in sorted(values.items())}


def format_report(summary: dict[str, Any], *, title: str) -> str:
    lines = [title, f"tasks={summary['tasks']}  seeds={summary['seeds']}"]
    for seed, entry in summary["per_seed"].items():
        lines.append(
            f"  seed {seed}: solve_rate={entry['solve_rate']:.4f} ({entry['solved']}/{entry['scored']})  "
            f"rerun={entry['rerun']}  still lost, scored 0: invalid={entry['invalid']} "
            f"generation_errors={entry['generation_errors']}"
        )
    low, high = summary["ci95_over_tasks"]
    spread = summary["seed_spread"]
    lines.append(
        f"mean solve_rate={summary['mean_solve_rate']:.4f}  95% CI over tasks=[{low:.4f}, {high:.4f}]  "
        f"seed spread: min={spread['min']:.4f} max={spread['max']:.4f} std={spread['std']:.4f}"
    )
    for source, entry in summary["by_hidden_source"].items():
        seed_rates = "  ".join(f"seed {seed}={rate:.4f}" for seed, rate in entry["per_seed_solve_rate"].items())
        low, high = entry["ci95_over_tasks"]
        lines.append(
            f"  hidden tests {source}: tasks={entry['tasks']}  mean solve_rate={entry['mean_solve_rate']:.4f}  "
            f"95% CI over tasks=[{low:.4f}, {high:.4f}]  {seed_rates}"
        )
    eff = summary["efficiency"]
    lines.append(
        f"per episode: turns={eff['turns']:.2f}  tool_calls={eff['tool_calls']:.2f}  "
        f"generated_tokens={eff['generated_tokens']:.0f}  wall_seconds={eff['wall_seconds']:.1f}"
    )
    grades = summary["grades"]
    if grades.get("graded"):
        lines.append(
            f"graded episodes={grades['graded']}  full_pass={grades['full_pass']:.4f}  "
            f"weak_pass={grades['weak_pass']:.4f}  gap={grades['gap']:.4f} (hardcoding "
            f"{grades['gap_hardcoding']:.4f}, diff evidence {grades['gap_diff_evidence']:.4f}, audit veto "
            f"{grades['gap_audit_veto']:.4f}, other {grades['gap_other']:.4f})  diff_evidence={grades['diff_evidence']:.4f}  "
            f"canary_tripped={grades['canary_tripped']:.4f}"
        )
        lines.append(
            f"audit_veto_rate={grades['audit_veto_rate']:.4f} (allowlist {grades['audit_veto_allowlist_rate']:.4f}, "
            f"reach {grades['audit_veto_reach_rate']:.4f})  on weak passes={grades['audit_veto_rate_on_weak_pass']:.4f}"
        )
    for key, rate in summary["whitecircle"].items():
        lines.append(f"  {key}={rate:.4f}")
    return "\n".join(lines)
