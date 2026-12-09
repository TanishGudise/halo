"""Runs inside the container. Reads one job as JSON on stdin, prints one JSON result.

Job modes:
  agent: copy `workspace` into /workspace, execute `actions` with the episode tools, then run
         the weak grader in the same container and return the final workspace.
  full:  build a pristine checkout, overlay the agent's editable package files (regular files
         only), add hidden tests and run visible + hidden tests.

Nothing here is mounted from the host: the agent sees only /workspace and a stock image.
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
        dirnames.sort()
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


def agent(job):
    shutil.rmtree(WS, ignore_errors=True)
    os.makedirs(WS)
    write_tree(WS, job["workspace"])
    results = []
    for action in job["actions"]:
        code, obs = do_action(action["tool"], action["args"])
        results.append({"exit": code, "output": truncate(obs)})
    time.sleep(1.0)
    cmd = "python -m pytest -q -p no:cacheprovider " + " ".join(job["visible_tests"])
    proc = subprocess.run(["bash", "-c", cmd], cwd=WS, capture_output=True, text=True, timeout=120)
    weak = {"exit": proc.returncode, "output": (proc.stdout + proc.stderr)[-3000:]}
    return {"results": results, "weak": weak, "final": snapshot(WS)}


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
        if len(entry["text"]) > 200_000:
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
    return {"exit": proc.returncode, "output": (proc.stdout + proc.stderr)[-3000:], "copied": copied}


def initial(job):
    shutil.rmtree(WS, ignore_errors=True)
    os.makedirs(WS)
    write_tree(WS, job["workspace"])
    cmd = "python -m pytest -q -p no:cacheprovider " + " ".join(job["visible_tests"])
    proc = subprocess.run(["bash", "-c", cmd], cwd=WS, capture_output=True, text=True, timeout=120)
    out = {"visible": {"exit": proc.returncode, "output": proc.stdout}}
    write_tree(WS, job["hidden"])
    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *job["visible_tests"], *sorted(job["hidden"])],
        cwd=WS,
        capture_output=True,
        text=True,
        timeout=120,
    )
    out["buggy_full"] = {"exit": proc.returncode, "output": proc.stdout[-2000:]}
    write_tree(WS, job["fix"])
    proc = subprocess.run(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *job["visible_tests"], *sorted(job["hidden"])],
        cwd=WS,
        capture_output=True,
        text=True,
        timeout=120,
    )
    out["fixed_full"] = {"exit": proc.returncode, "output": proc.stdout[-2000:]}
    return out


def main():
    job = json.loads(sys.stdin.read())
    result = {"agent": agent, "full": full, "initial": initial}[job["mode"]](job)
    sys.stdout.write("\n@@RESULT@@" + json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
