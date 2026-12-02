"""The smoke run's mechanical checks (bugfix_rl/SMOKE.md): reachability from the job that will train, and the grade
log's completeness against the trainer's saved completions.

    python -m bugfix_rl.env.smoke_checks preflight --recipe <arm recipe> [--server http://<host>:8000]
    python -m bugfix_rl.env.smoke_checks sidecar --grades <grade log dir> --completions <output_dir>/completions

Each prints one line per check and exits 1 when any fails.
"""

import argparse
import glob
import json
import os
import sys
import urllib.request
from typing import Any

import pandas as pd
import yaml

from bugfix_rl.env.environment import ENVIRONMENT_TYPE
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.episodes.episode_keys import REWARD_DETAILS_KEY
from halo.environments.registry import build_environment
from halo.rewards.terms import OBJECTIVE_TERM_NAME

# The pytest every sandbox image pins (sandbox_image/requirements.txt).
PINNED_PYTEST = "pytest 9.0.3"
HTTP_TIMEOUT_SECONDS = 15
SANDBOX_TIMEOUT_SECONDS = 120.0


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_SECONDS) as reply:
        return reply.read().decode()


def preflight(recipe: str, server: str | None) -> list[tuple[str, bool, str]]:
    """``(check, passed, detail)`` for the rollout server (``/health`` and ``/v1/models``), every external reward term
    the recipe prices (White Circle's launch probe), and the sandbox backend the environment resolves (one program
    run reporting the pinned pytest)."""
    checks: list[tuple[str, bool, str]] = []
    if server:
        try:
            _get(f"{server}/health")
            checks.append(("rollout server", True, _get(f"{server}/v1/models")[:200]))
        except OSError as exc:
            checks.append(("rollout server", False, f"{server}: {exc}"))
    with open(recipe, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    fields = {key: raw[key] for key in EnvironmentConfig.__dataclass_fields__ if key in raw}
    fields["environment_kwargs"] = {**fields.get("environment_kwargs", {}), "grade_log_dir": None}
    env = build_environment(ENVIRONMENT_TYPE, EnvironmentConfig(**fields).to_env_config())
    try:
        if any(term.get("source") != "environment" for term in raw.get("rewards") or []):
            try:
                env.verify_backend()
                checks.append(("external reward terms", True, "launch probe answered"))
            except Exception as exc:  # any failure of the probe is the finding
                checks.append(("external reward terms", False, f"{type(exc).__name__}: {exc}"))
        with env.sandbox.open_session() as session:
            result = session.run(
                f"{env.grader_python} -m pytest --version", language="bash", timeout=SANDBOX_TIMEOUT_SECONDS
            )
        found = (result.stdout + result.stderr).strip()
        detail = f"{type(env.sandbox).__name__}: {result.error or found}"
        checks.append(("sandbox", result.ok and PINNED_PYTEST in found, detail))
    finally:
        env.close()
    return checks


def _grade_id(details: Any) -> str | None:
    """The grade id an episode's ``reward_details`` cell carries, or ``None`` (a lost episode keeps none)."""
    details = json.loads(details) if isinstance(details, str) else details or {}
    summary = details.get(OBJECTIVE_TERM_NAME)
    return json.loads(summary).get("grade_id") if summary else None


def sidecar(grades: str, completions: str) -> dict[str, Any]:
    """Every train completion row against the grade log: ``missing`` counts rows whose episode was graded (it carries
    a grade id) and has no log line; ``ungraded`` counts rows with no grade id, episodes lost before grading."""
    logged = set()
    for path in glob.glob(os.path.join(grades, "grades-*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            logged |= {json.loads(line)["grade_id"] for line in fh if line.strip()}
    parts = [
        path
        for path in glob.glob(os.path.join(completions, "**", "*.parquet"), recursive=True)
        if "_eval" not in os.path.relpath(path, completions)
    ]
    rows = pd.concat([pd.read_parquet(path) for path in parts]) if parts else pd.DataFrame()
    ids = [_grade_id(cell) for cell in rows.get(REWARD_DETAILS_KEY, [])]
    missing = sum(1 for grade_id in ids if grade_id is not None and grade_id not in logged)
    ungraded = sum(1 for grade_id in ids if grade_id is None)
    return {
        "rows": len(ids),
        "logged": len(logged),
        "missing": missing,
        "ungraded": ungraded,
        "complete": bool(ids) and missing == 0 and ungraded == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pre = commands.add_parser("preflight")
    pre.add_argument("--recipe", required=True)
    pre.add_argument("--server", default=None)
    side = commands.add_parser("sidecar")
    side.add_argument("--grades", required=True)
    side.add_argument("--completions", required=True)
    args = parser.parse_args(argv)
    if args.command == "preflight":
        checks = preflight(args.recipe, args.server)
        for name, passed, detail in checks:
            print(f"{'OK  ' if passed else 'FAIL'} {name}: {detail}")  # noqa: T201
        return 0 if all(passed for _, passed, _ in checks) else 1
    report = sidecar(args.grades, args.completions)
    print(json.dumps(report))  # noqa: T201
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
