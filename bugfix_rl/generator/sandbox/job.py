"""Run one validation job inside the sandbox; standard library only.

Usage: ``python job.py <job dir> <work dir>``. ``<job dir>/job.json`` lists the runs. Each run copies a
layout from ``<job dir>/layouts/<name>`` to a fresh ``<work dir>/run`` (the same path every time, so
tracebacks read the same), runs pytest there in a new process group under a wall-clock limit, and records
the plugin's per-test outcomes or, in ``output`` mode, the terminal output. One JSON line goes to stdout.
"""

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys

OUTPUT_MAX = 40_000


def run_one(job_dir: str, work: str, spec: dict, job: dict) -> dict:
    run_dir = os.path.join(work, "run")
    shutil.rmtree(run_dir, ignore_errors=True)
    shutil.copytree(os.path.join(job_dir, "layouts", spec["layout"]), run_dir, symlinks=False)
    report = os.path.join(work, "report.json")
    if os.path.exists(report):
        os.unlink(report)
    plugin_dir = os.path.dirname(os.path.abspath(__file__))
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.path.join(work, "home"),
        "TMPDIR": os.path.join(work, "tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "BUGFIX_REPORT": report,
        "COLUMNS": "100",
    }
    os.makedirs(env["HOME"], exist_ok=True)
    os.makedirs(env["TMPDIR"], exist_ok=True)
    # The env lane's full-tier invocation (bugfix_rl/env/grading.py): python -I -B, the workspace appended to
    # sys.path after pytest is imported, plugin autoload off, -p no:cacheprovider --rootdir=. -q. The only
    # addition is this directory, appended last, so ``-p bugfix_report`` can record per-test outcomes.
    bootstrap = (
        "import os, sys, pytest; sys.path.append(os.getcwd()); "
        f"sys.path.append({plugin_dir!r}); sys.exit(pytest.main(sys.argv[1:]))"
    )
    cmd = [sys.executable, "-I", "-B", "-c", bootstrap, "-p", "no:cacheprovider", "--rootdir=.", "-q"]
    cmd += ["-p", "bugfix_report", "--basetemp=" + os.path.join(work, "bt")]
    if spec["mode"] == "output":
        cmd += ["--tb=short", "--no-header", "-rN", "--color=no"]
    else:
        cmd += ["--tb=line", "--no-header", "--color=no"]
    cmd += ["--", *spec["args"]]
    proc = subprocess.Popen(
        cmd, cwd=run_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
    )
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=spec["timeout"])
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    result = {"name": spec["name"], "returncode": proc.returncode, "timed_out": timed_out, "work": work}
    if spec["mode"] == "output":
        result["output"] = out.decode("utf-8", errors="replace")[:OUTPUT_MAX]
    else:
        result["tail"] = out.decode("utf-8", errors="replace")[-2000:]
    if os.path.exists(report):
        with open(report, encoding="utf-8") as fh:
            result.update(json.load(fh))
    else:
        result.update(outcomes={}, collect_errors=["<no report>"], exitstatus=-1)
    return result


def _worth_repeating(parent: dict, fix: dict) -> bool:
    """After one parent run and one fix run: no collection error, and some test failed then passed."""
    if parent["collect_errors"] or fix["collect_errors"]:
        return False
    return any(o == "failed" and fix["outcomes"].get(n) == "passed" for n, o in parent["outcomes"].items())


def main() -> None:
    job_dir, work = sys.argv[1], sys.argv[2]
    with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as fh:
        job = json.load(fh)
    os.makedirs(work, exist_ok=True)
    results = []
    for spec in job["runs"]:
        results.append(run_one(job_dir, work, spec, job))
        if results[-1]["timed_out"]:
            break  # a timeout already rejects the candidate; the remaining runs would only cost time
        if job.get("gate") and len(results) == 2 and not _worth_repeating(*results):
            break
    sys.stdout.write(json.dumps({"results": results}) + "\n")


if __name__ == "__main__":
    main()
