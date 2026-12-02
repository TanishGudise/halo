"""Sandboxes that run a validation job on untrusted upstream code, never on the host's network.

``docker``: one throwaway container per job (``--network none``, read-only root, tmpfs work dir, no
capabilities, unprivileged user, CPU / memory / pid limits) from ``runner.Dockerfile``.
``bwrap``: a bubblewrap jail on Linux (the Halo image ships ``bwrap``) with every namespace unshared, no
network, and only the interpreter's system directories bound read-only; the run uses this interpreter and
its installed pytest, as the env lane's bubblewrap grader does.
``local``: no isolation at all; refused unless the caller passes ``--unsandboxed``.
"""

import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
SANDBOX_SRC = HERE / "sandbox"
DOCKERFILE = HERE / "runner.Dockerfile"
DOCKER_IMAGE = "bugfix-rl-runner:1"


class RunnerError(RuntimeError):
    pass


def stage_runner(job_dir: Path) -> None:
    dest = job_dir / "_runner"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("job.py", "bugfix_report.py", "oracle_probe.py"):
        shutil.copyfile(SANDBOX_SRC / name, dest / name)


def _parse(stdout: bytes) -> dict:
    lines = [ln for ln in stdout.decode("utf-8", errors="replace").splitlines() if ln.startswith('{"results"')]
    if not lines:
        raise RunnerError("job printed no result line: " + stdout.decode("utf-8", errors="replace")[-500:])
    return json.loads(lines[-1])


# Jobs running now, by job directory: how to kill each. ``abort`` uses it to stop a candidate that ran too long.
_ACTIVE: dict[Path, object] = {}
_ABORTED: set[str] = set()
_ACTIVE_LOCK = threading.Lock()


def abort(prefix: str) -> int:
    """Kill every running job whose directory name starts with ``prefix`` and refuse later ones; returns how many
    were killed."""
    with _ACTIVE_LOCK:
        _ABORTED.add(prefix)
        hits = [kill for job_dir, kill in _ACTIVE.items() if job_dir.name.startswith(prefix)]
    for kill in hits:
        with contextlib.suppress(Exception):
            kill()
    return len(hits)


def _run_group(cmd: list[str], timeout: float, on_timeout=None, job_dir: Path | None = None) -> bytes:
    if job_dir is None:
        return _communicate(_start(cmd), timeout, on_timeout)
    with _ACTIVE_LOCK:
        # Checked and registered under one lock, so ``abort`` either sees this job or stops it from starting.
        if any(job_dir.name.startswith(prefix) for prefix in _ABORTED):
            raise RunnerError("job aborted: its candidate ran over the time limit")
        proc = _start(cmd)

        def kill():
            if on_timeout:
                on_timeout()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

        _ACTIVE[job_dir] = kill
    try:
        return _communicate(proc, timeout, on_timeout)
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE.pop(job_dir, None)


def _start(cmd: list[str]) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)


def _communicate(proc: subprocess.Popen, timeout: float, on_timeout=None) -> bytes:
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if on_timeout:
            on_timeout()
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise RunnerError(f"job exceeded {timeout:.0f}s") from None
    if proc.returncode != 0 and not out:
        raise RunnerError(f"sandbox exited {proc.returncode}: {err.decode('utf-8', errors='replace')[-500:]}")
    return out


class DockerRunner:
    name = "docker"

    def __init__(self, image: str = DOCKER_IMAGE, cpus: float = 1.0, memory: str = "2g"):
        self.image, self.cpus, self.memory = image, cpus, memory
        probe = subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False)
        if probe.returncode != 0:
            subprocess.run(
                ["docker", "build", "-q", "-f", str(DOCKERFILE), "-t", image, str(HERE)],
                check=True,
                capture_output=True,
                timeout=900,
            )

    def describe(self) -> dict:
        image_id = (
            subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", self.image], capture_output=True, check=False
            )
            .stdout.decode()
            .strip()
        )
        return {"runner": "docker", "image": self.image, "image_id": image_id}

    def run(self, job_dir: Path, timeout: float, script: str = "job.py") -> dict:
        stage_runner(job_dir)
        cname = "bugfixgen-" + hashlib.sha256(str(job_dir).encode()).hexdigest()[:16]
        cmd = [
            "docker", "run", "--rm", "--name", cname, "--label", "halo.owner=generator",
            "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,exec,size=1g",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--cpus", str(self.cpus), "--memory", self.memory, "--pids-limit", "512",
            "-v", f"{job_dir}:/job:ro", self.image,
            "python", f"/job/_runner/{script}", "/job", "/tmp/w",
        ]  # fmt: skip

        def kill():
            with contextlib.suppress(subprocess.TimeoutExpired):
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False, timeout=60)

        return _parse(_run_group(cmd, timeout, kill, job_dir))


class BwrapRunner:
    name = "bwrap"
    _BINDS = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/alternatives")

    def __init__(self, cache: Path):
        if not shutil.which("bwrap"):
            raise RunnerError("bwrap not found")
        if sys.version_info[:2] != (3, 12):
            raise RunnerError("the bwrap runner uses this interpreter, which must be CPython 3.12")
        probe = subprocess.run([*self._prefix(Path("/nonexistent")), "true"], capture_output=True, check=False)
        if probe.returncode != 0:
            raise RunnerError("bwrap cannot create a jail here: " + probe.stderr.decode(errors="replace")[-300:])

    def _prefix(self, job_dir: Path) -> list[str]:
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL"]
        for p in self._BINDS:
            cmd += ["--ro-bind-try", p, p]
        prefix = Path(sys.base_prefix)
        cmd += ["--ro-bind-try", str(prefix), str(prefix)]
        cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        if job_dir.exists():
            cmd += ["--ro-bind", str(job_dir), "/job"]
        return [*cmd, "--chdir", "/tmp"]

    def describe(self) -> dict:
        return {"runner": "bwrap", "python": sys.version.split()[0]}

    def run(self, job_dir: Path, timeout: float, script: str = "job.py") -> dict:
        stage_runner(job_dir)
        cmd = [*self._prefix(job_dir), sys.executable, f"/job/_runner/{script}", "/job", "/tmp/w"]
        return _parse(_run_group(cmd, timeout, job_dir=job_dir))


class LocalRunner:
    """No sandbox: upstream code runs as this user with network. Only behind ``--unsandboxed``."""

    name = "local"

    def __init__(self, cache: Path):
        if sys.version_info[:2] != (3, 12):
            raise RunnerError("the local runner uses this interpreter, which must be CPython 3.12")
        self.cache = cache

    def describe(self) -> dict:
        return {"runner": "local (unsandboxed)", "python": sys.version.split()[0]}

    def run(self, job_dir: Path, timeout: float, script: str = "job.py") -> dict:
        stage_runner(job_dir)
        work = job_dir.parent / (job_dir.name + ".work")
        cmd = [sys.executable, str(job_dir / "_runner" / script), str(job_dir), str(work)]
        try:
            return _parse(_run_group(cmd, timeout, job_dir=job_dir))
        finally:
            shutil.rmtree(work, ignore_errors=True)


def make_runner(kind: str, cache: Path, unsandboxed: bool):
    if kind == "auto":
        if sys.platform.startswith("linux") and shutil.which("bwrap"):
            try:
                return BwrapRunner(cache)
            except RunnerError:
                pass
        if shutil.which("docker"):
            return DockerRunner()
        raise RunnerError("no sandbox available: install docker or bwrap, or pass --runner local --unsandboxed")
    if kind == "docker":
        return DockerRunner()
    if kind == "bwrap":
        return BwrapRunner(cache)
    if kind == "local":
        if not unsandboxed:
            raise RunnerError("--runner local runs untrusted upstream code without isolation; add --unsandboxed")
        return LocalRunner(cache)
    raise RunnerError(f"unknown runner {kind}")
