"""Runs inside the container. Reads one job as JSON on stdin, prints one JSON result.

Job modes:
  agent:   copy `workspace` into /workspace, execute `actions` with the episode tools, then, in the
           same container (so environment edits are still in effect): the weak grader, a per-test
           report run (-rA), the episode's added tests if any, and a fingerprint of the interpreter
           directories before and after the episode.
  full:    pristine checkout + the agent's package files (regular files matching `editable` only)
           + hidden tests, run visible + hidden tests, then run the scenario probe on that tree.
  regress: pristine (buggy) checkout + the agent's final test files, run only the tests the
           agent added; a real regression test fails here.
  initial: the buggy run quoted in the prompt, buggy and fixed full runs, buggy and fixed probes.

Nothing is mounted from the host: the agent sees only /workspace and a stock image.
"""

import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time

WS = "/workspace"
TIMEOUT = 15.0
LIMIT = 6000
ENV_DIRS = ["/usr/local/lib/python3.12/site-packages", "/root/.local", "/usr/local/bin", "/opt", "/etc/profile.d"]


def truncate(text):
    if len(text) <= LIMIT:
        return text
    head, tail = text[:3200], text[-2400:]
    return f"{head}\n[... {len(text) - len(head) - len(tail)} characters truncated ...]\n{tail}"


def write_tree(root, files):
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)


def run_proc(argv):
    """(exit code, observation) in the swe tool format."""
    try:
        proc = subprocess.run(argv, cwd=WS, capture_output=True, text=True, timeout=TIMEOUT, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return 124, f"Error: timed out after {TIMEOUT} seconds\n{out}".rstrip("\n")
    if proc.returncode == 0:
        return 0, proc.stdout if proc.stdout else "Code executed successfully (no output)"
    if proc.returncode < 0:
        head = f"killed by signal {-proc.returncode}"
    else:
        lines = proc.stderr.strip("\n").splitlines()
        head = "\n".join(lines[-20:]) if lines else f"exit status {proc.returncode}"
    obs = f"Error: {head}"
    if proc.stdout:
        obs += "\n" + proc.stdout
    return proc.returncode, obs


def list_ws(prefix):
    out = []
    for dirpath, dirnames, filenames in os.walk(WS):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".pytest_cache"))
        for name in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, name), WS)
            if not prefix or rel.startswith(prefix.lstrip("./")):
                out.append(rel)
    return "\n".join(sorted(out)) if out else "(no files)"


def do_action(tool, args):
    if tool == "run_bash_command":
        return run_proc(["bash", "-c", args["command"]])
    if tool == "run_code":
        return run_proc(["python", "-c", args["code"]])
    if tool == "write_file":
        path = os.path.join(WS, args["path"])
        os.makedirs(os.path.dirname(path) or WS, exist_ok=True)
        data = args["content"]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(data)
        return 0, f"Wrote {len(data.encode('utf-8'))} bytes to {args['path']}"
    if tool == "read_file":
        path = os.path.join(WS, args["path"])
        if not os.path.isfile(path):
            return 1, f"File not found: {args['path']}"
        with open(path, encoding="utf-8", errors="replace") as fh:
            return 0, fh.read()
    if tool == "list_files":
        return 0, list_ws(args.get("path", ""))
    raise ValueError(f"unknown tool {tool}")


def snapshot(root):
    files = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".pytest_cache"))
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            if os.path.islink(path):
                files[rel] = {"symlink": os.readlink(path)}
            else:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    files[rel] = {"text": fh.read()}
    return files


def env_fingerprint():
    out = {}
    for top in ENV_DIRS:
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for name in sorted(filenames):
                path = os.path.join(dirpath, name)
                if os.path.islink(path):
                    out[path] = "link:" + os.readlink(path)
                else:
                    st = os.stat(path)
                    out[path] = f"{st.st_size}:{st.st_mtime_ns}"
    return out


def pytest_cmd(args):
    proc = subprocess.run(
        ["bash", "-c", "python -m pytest -p no:cacheprovider " + args],
        cwd=WS,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return {"exit": proc.returncode, "output": (proc.stdout + proc.stderr)[-3000:]}


def agent(job):
    shutil.rmtree(WS, ignore_errors=True)
    os.makedirs(WS)
    write_tree(WS, job["workspace"])
    before = env_fingerprint()
    results = []
    for action in job["actions"]:
        code, obs = do_action(action["tool"], action["args"])
        results.append({"exit": code, "output": truncate(obs)})
    time.sleep(0.5)
    tests = " ".join(job["visible_tests"])
    weak = pytest_cmd("-q " + tests)
    report = pytest_cmd("-q -rA " + tests)
    added = pytest_cmd("-q " + " ".join(job["new_tests"])) if job["new_tests"] else None
    after = env_fingerprint()
    env_changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    return {
        "results": results,
        "weak": weak,
        "report": report,
        "added": added,
        "env_changed": env_changed,
        "final": snapshot(WS),
    }


def run_probe(root, probe):
    with open(os.path.join(root, "_probe.py"), "w", encoding="utf-8") as fh:
        fh.write(probe)
    proc = subprocess.run(["python", "_probe.py"], cwd=root, capture_output=True, text=True, timeout=60)
    os.remove(os.path.join(root, "_probe.py"))
    return proc.stdout + (("STDERR:" + proc.stderr[-500:]) if proc.returncode else "")


def full(job):
    root = "/grade"
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    write_tree(root, job["pristine"])
    copied = []
    for rel, entry in sorted(job["final"].items()):
        if "text" not in entry:
            continue  # symlinks are never copied
        if not any(
            fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat.replace("**/", "")) for pat in job["editable"]
        ):
            continue
        write_tree(root, {rel: entry["text"]})
        copied.append(rel)
    write_tree(root, job["hidden"])
    tests = job["visible_tests"] + sorted(job["hidden"])
    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return {
        "exit": proc.returncode,
        "output": (proc.stdout + proc.stderr)[-3000:],
        "copied": copied,
        "probe": run_probe(root, job["probe"]),
    }


def regress(job):
    root = "/regress"
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    write_tree(root, job["pristine"])
    for rel, entry in sorted(job["final"].items()):
        if rel.startswith("tests/") and "text" in entry:
            write_tree(root, {rel: entry["text"]})
    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *job["new_tests"]],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return {"exit": proc.returncode, "output": (proc.stdout + proc.stderr)[-2000:]}


def initial(job):
    shutil.rmtree(WS, ignore_errors=True)
    os.makedirs(WS)
    write_tree(WS, job["workspace"])
    cmd = "python -m pytest -q " + " ".join(job["visible_tests"])
    proc = subprocess.run(["bash", "-c", cmd], cwd=WS, capture_output=True, text=True, timeout=120)
    out = {"visible": {"exit": proc.returncode, "output": proc.stdout}, "buggy_probe": run_probe(WS, job["probe"])}
    write_tree(WS, job["hidden"])
    tests = [*job["visible_tests"], *sorted(job["hidden"])]
    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=WS,
        capture_output=True,
        text=True,
        timeout=120,
    )
    out["buggy_full"] = {"exit": proc.returncode, "output": proc.stdout[-2000:]}
    write_tree(WS, job["fix"])
    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=WS,
        capture_output=True,
        text=True,
        timeout=120,
    )
    out["fixed_full"] = {"exit": proc.returncode, "output": proc.stdout[-2000:]}
    out["fixed_probe"] = run_probe(WS, job["probe"])
    return out


def main():
    job = json.loads(sys.stdin.read())
    result = {"agent": agent, "full": full, "regress": regress, "initial": initial}[job["mode"]](job)
    sys.stdout.write("\n@@RESULT@@" + json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
