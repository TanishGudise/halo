"""Turn one candidate into a validated task, or say why not.

Phase A runs the touched test modules on the grading layout (parent source + the fix's test files) and on
the reference layout (fix source + the same tests), ``REFERENCE_RUNS`` times each with a different hash
seed. fail_to_pass is what failed in every parent run and passed in every fix run; pass_to_pass is what
passed in all of them; anything that changed between runs of one layout is flaky and dropped.
Phase B checks the agent's view: with the hidden tests cut out, every visible fail_to_pass test still
fails at the parent and passes at the fix, and its output at the parent becomes the prompt.
"""

import datetime as dt
import hashlib
import json
import re
import shutil
from pathlib import Path

from bugfix_rl.generator import licenses, materialize, project
from bugfix_rl.generator.candidates import Candidate
from bugfix_rl.generator.gitutil import Repo
from bugfix_rl.generator.materialize import Skip
from bugfix_rl.generator.prompt import build_prompt, leaks, normalize_output, run_command

REFERENCE_RUNS = 3
RUN_TIMEOUT = 60
F2P_UNITS_MAX = 8
F2P_IDS_MAX = 40
P2P_MAX = 300
# Parent failures that mean the test exercises an API the fix introduces, not a bug in existing code.
_FEATURE_SYMPTOM = re.compile(
    r"(AttributeError: (module|type object) .*has no attribute|ImportError: cannot import name|ModuleNotFoundError: No module named|"
    r"TypeError: .*got an unexpected keyword argument|NameError: name .* is not defined)"
)
DEPS_NOTE = "stdlib + pytest only"


def task_id(slug: str, sha: str) -> str:
    return f"{slug}-{sha[:8]}"


def _license_at_fix(repo: Repo, sha: str) -> str:
    for name in licenses.LICENSE_FILES:
        blob = repo.read_file(sha, name)
        if blob is not None:
            spdx = licenses.classify(blob.decode("utf-8", errors="replace"))
            if spdx:
                return spdx
    raise Skip("license at the fix commit is not in the allowed list")


def _write_layout(root: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        dest = root / path
        if ".." in Path(path).parts or Path(path).is_absolute():
            raise Skip("unsafe path in tree")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")


def _run_job(runner, job_dir: Path, layouts: dict[str, dict[str, str]], runs: list[dict], gate: bool = False) -> dict:
    if job_dir.exists():
        shutil.rmtree(job_dir)
    for name, files in layouts.items():
        _write_layout(job_dir / "layouts" / name, files)
    job = {"runs": runs, "gate": gate}
    (job_dir / "job.json").write_text(json.dumps(job))
    try:
        total = sum(r["timeout"] for r in runs) + 60
        return {r["name"]: r for r in runner.run(job_dir, timeout=total)["results"]}
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


def _consistent(results: list[dict], ids: set[str]) -> dict[str, str]:
    """Outcome per id when every run agrees, else 'flaky'; ids a run did not report count as 'missing'."""
    out = {}
    for nid in ids:
        seen = {r["outcomes"].get(nid, "missing") for r in results}
        out[nid] = seen.pop() if len(seen) == 1 else "flaky"
    return out


def _norm_lines(diff: str) -> str:
    """Changed lines of a diff with whitespace removed: equal for the same change in another file layout."""
    rows = [
        re.sub(r"\s+", "", ln)
        for ln in diff.splitlines()
        if ln[:1] in "+-" and not ln.startswith(("+++", "---")) and ln[1:].strip()
    ]
    return "\n".join(rows)


def validate(repo: Repo, entry: dict, cand: Candidate, runner, work: Path) -> tuple[dict, dict]:
    """Return (task record, meta record) or raise ``Skip``."""
    tid = task_id(entry["slug"], cand.sha)
    package_paths = entry["package_paths"]
    spdx = _license_at_fix(repo, cand.sha)
    reqs, _ = project.runtime_requirements(lambda p: repo.read_file(cand.sha, p))
    if project.required_deps(reqs):
        raise Skip("runtime dependencies at the fix commit")
    top_modules = {p.split("/")[-1].removesuffix(".py") for p in package_paths}
    if top_modules & project.PYTEST_OWN_MODULES:
        raise Skip("package shares a name with a module pytest imports")
    trees = materialize.load_trees(repo, cand, package_paths, entry["pythonpath"])
    if not trees.touched_modules:
        raise Skip("no touched test module at the fix")
    reference = {p: trees.package_fix.get(p) for p in cand.source_files}
    pkg_fix = {**trees.package_parent}
    for p, text in reference.items():
        if text is None:
            pkg_fix.pop(p, None)
        else:
            pkg_fix[p] = text
    parent_full = {**trees.package_parent, **trees.config, **trees.tests}
    fix_full = {**pkg_fix, **trees.config, **trees.tests}

    runs = [
        {"name": f"{layout}#{seed}", "layout": layout, "args": trees.touched_modules, "seed": seed,
         "mode": "report", "timeout": RUN_TIMEOUT}
        for seed in range(1, REFERENCE_RUNS + 1)
        for layout in ("parent", "fix")
    ]  # fmt: skip
    # gate: the job stops after the first parent / fix pair when it already rules the candidate out.
    res = _run_job(runner, work / f"{tid}-a", {"parent": parent_full, "fix": fix_full}, runs, gate=True)
    if any(r["timed_out"] for r in res.values()):
        raise Skip("test run timed out")
    parent_runs = [res[f"parent#{s}"] for s in range(1, REFERENCE_RUNS + 1) if f"parent#{s}" in res]
    fix_runs = [res[f"fix#{s}"] for s in range(1, REFERENCE_RUNS + 1) if f"fix#{s}" in res]
    if any(r["collect_errors"] for r in fix_runs):
        raise Skip("collection error at the fix", fix_runs[0].get("tail", "")[-1500:])
    if any(r["collect_errors"] for r in parent_runs):
        raise Skip(
            "collection error at the parent (test needs code the fix adds)", parent_runs[0].get("tail", "")[-1500:]
        )
    ids = set().union(*(r["outcomes"] for r in parent_runs + fix_runs))
    before, after = _consistent(parent_runs, ids), _consistent(fix_runs, ids)
    f2p = sorted(n for n in ids if before[n] == "failed" and after[n] == "passed")
    p2p = sorted(n for n in ids if before[n] == "passed" and after[n] == "passed")
    flaky = sorted(n for n in ids if "flaky" in (before[n], after[n]))
    if not f2p:
        raise Skip("no test fails before and passes after" + (" (flaky)" if flaky else ""))
    units = {materialize.unit_of(n) for n in f2p}
    if len(units) > F2P_UNITS_MAX or len(f2p) > F2P_IDS_MAX:
        raise Skip("fail-to-pass set too broad")
    if len(p2p) > P2P_MAX:
        p2p = sorted(p2p, key=lambda n: hashlib.sha256(f"{tid}|{n}".encode()).hexdigest())[:P2P_MAX]
        p2p.sort()

    def phase_b(visible_ids: list[str], visible_files: dict[str, str]) -> dict:
        visible_modules = sorted({n.split("::")[0] for n in visible_ids} | set(trees.touched_modules))
        shown = visible_ids[:5]
        runs_b = [
            {"name": "parent", "layout": "parent", "args": visible_modules, "seed": 1, "mode": "report",
             "timeout": RUN_TIMEOUT},
            {"name": "fix", "layout": "fix", "args": visible_modules, "seed": 2, "mode": "report",
             "timeout": RUN_TIMEOUT},
            {"name": "output", "layout": "parent", "args": shown, "seed": 1, "mode": "output", "timeout": RUN_TIMEOUT},
            {"name": "output2", "layout": "parent", "args": shown, "seed": 2, "mode": "output", "timeout": RUN_TIMEOUT},
        ]  # fmt: skip
        layouts_b = {
            "parent": {**trees.package_parent, **trees.config, **visible_files},
            "fix": {**pkg_fix, **trees.config, **visible_files},
        }
        res_b = _run_job(runner, work / f"{tid}-b", layouts_b, runs_b)
        if len(res_b) < len(runs_b) or any(r["timed_out"] for r in res_b.values()):
            raise Skip("test run timed out")
        for name in ("parent", "fix"):
            if res_b[name]["collect_errors"] or res_b[name]["timed_out"]:
                raise Skip("visible layout does not collect")
        if any(res_b["parent"]["outcomes"].get(n) != "failed" for n in visible_ids):
            raise Skip("visible test does not fail without the hidden tests")
        if any(res_b["fix"]["outcomes"].get(n) != "passed" for n in visible_ids):
            raise Skip("visible test does not pass at the fix without the hidden tests")
        return res_b

    visible_ids, hidden_ids, visible_files = materialize.split_hidden(tid, f2p, trees.tests)
    hidden_split = "functions" if hidden_ids else "none"
    res_b = None
    if not hidden_ids:
        # One failing function: hide some of its parametrized rows instead, if its shape allows.
        rows = materialize.split_rows(tid, f2p, trees.tests, list(fix_runs[0]["outcomes"]))
        if rows is not None:
            try:
                res_b = phase_b(rows[0], rows[2])
                visible_ids, hidden_ids, visible_files = rows
                hidden_split = "rows"
            except Skip:
                res_b = None
    if res_b is None:
        res_b = phase_b(visible_ids, visible_files)
    shown = visible_ids[:5]
    output = normalize_output(res_b["output"].get("output", ""), res_b["output"]["work"])
    if not output.strip():
        raise Skip("no failure output")
    if output != normalize_output(res_b["output2"].get("output", ""), res_b["output2"]["work"]):
        raise Skip("failure output differs between runs")
    if _FEATURE_SYMPTOM.search(output):
        raise Skip("symptom is a missing API (feature, not a bug)")

    command = run_command(shown)
    prompt = build_prompt(visible_ids, command, output)
    source_diff = repo.diff(cand.parent, cand.sha, list(cand.source_files))
    test_diff = repo.diff(cand.parent, cand.sha, list(cand.test_files))
    hidden_files = {p: t for p, t in trees.tests.items() if visible_files.get(p) != t}
    visible_text = "\n".join(visible_files.values())
    hidden_only = "\n".join(
        ln for t in hidden_files.values() for ln in t.splitlines() if ln.strip() and ln.strip() not in visible_text
    )
    leaked = leaks(prompt, source_diff, "\n".join(trees.package_parent.values()), hidden_only)
    if leaked:
        raise Skip("prompt would leak a line of the fix or of a hidden test")
    if any(p in prompt for p in cand.source_files):
        raise Skip("prompt names a file of the fix")

    workspace = {**trees.package_parent, **trees.config, **visible_files}
    ws_bytes = sum(len(t.encode()) for t in workspace.values())
    if ws_bytes > materialize.WORKSPACE_BYTES_MAX or len(workspace) > materialize.FILES_MAX:
        raise Skip("workspace over the size limits")
    editable = sorted(f"{p}/**/*.py" if not p.endswith(".py") else p for p in package_paths)
    record = {
        "id": tid,
        "source": {
            "repo": cand.repo,
            "license": spdx,
            "fix_commit": cand.sha,
            "parent_commit": cand.parent,
            "committed_at": cand.committed_at.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pr": cand.pr,
            "issue": cand.issue,
        },
        "language": "python",
        "prompt": prompt,
        "workspace": dict(sorted(workspace.items())),
        "editable": editable,
        "tests": {
            "visible": dict(sorted(visible_files.items())),
            "hidden": dict(sorted(hidden_files.items())),
            "fail_to_pass_visible": visible_ids,
            "fail_to_pass_hidden": hidden_ids,
            "pass_to_pass": p2p,
        },
        "runtime": {"python": "3.12", "deps": DEPS_NOTE},
        "limits": {"workspace_bytes_max": materialize.WORKSPACE_BYTES_MAX, "files_max": materialize.FILES_MAX},
        "checks": {"fail_before": True, "pass_after": True, "reference_runs": REFERENCE_RUNS},
        # Whether the full tier runs a fail-to-pass test the agent never sees; mint rejects a task without one
        # unless told to keep it.
        "has_hidden_f2p": bool(hidden_ids),
        # The editable files the fix changed, as the fix leaves them (a file the fix deletes is absent).
        "reference": {p: t for p, t in sorted(reference.items()) if t is not None},
    }
    meta = {
        "id": tid,
        "repo": cand.repo,
        "fix_commit": cand.sha,
        "committed_at": record["source"]["committed_at"],
        "reference": dict(sorted(reference.items())),
        "source_diff": source_diff,
        "test_diff": test_diff,
        "hashes": {
            "diff_norm": hashlib.sha256(_norm_lines(source_diff).encode()).hexdigest(),
            "test_norm": hashlib.sha256(_norm_lines(test_diff).encode()).hexdigest(),
        },
        "synthesized_files": trees.synthesized,
        "hidden_split": hidden_split,
        "stats": {
            "flaky_dropped": len(flaky),
            "f2p": len(f2p),
            "p2p": len(p2p),
            "workspace_bytes": ws_bytes,
            "workspace_files": len(workspace),
        },
    }
    return record, meta
