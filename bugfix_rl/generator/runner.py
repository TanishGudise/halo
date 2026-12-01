"""Sandboxes that run a validation job on untrusted upstream code, never on the host's network.

``docker``: one throwaway container per job (``--network none``, read-only root, tmpfs work dir, no
capabilities, unprivileged user, CPU / memory / pid limits) from ``runner.Dockerfile``.
``bwrap``: a bubblewrap jail on Linux (the Halo image ships ``bwrap``) with every namespace unshared, no
network, only the interpreter's system directories bound read-only, and a site directory holding pytest and
its dependencies alone, so the run sees the standard library and pytest as in the docker image.
``local``: no isolation at all; refused unless the caller passes ``--unsandboxed``.
"""

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SANDBOX_SRC = HERE / "sandbox"
DOCKERFILE = HERE / "runner.Dockerfile"
DOCKER_IMAGE = "bugfix-rl-runner:1"
PYTEST_MODULES = ("pytest", "_pytest", "pluggy", "iniconfig", "packaging", "pygments", "py")


class RunnerError(RuntimeError):
    pass


def stage_runner(job_dir: Path) -> None:
    dest = job_dir / "_runner"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("job.py", "bugfix_report.py"):
        shutil.copyfile(SANDBOX_SRC / name, dest / name)


def _parse(stdout: bytes) -> dict:
    lines = [ln for ln in stdout.decode("utf-8", errors="replace").splitlines() if ln.startswith('{"results"')]
    if not lines:
        raise RunnerError("job printed no result line: " + stdout.decode("utf-8", errors="replace")[-500:])
    return json.loads(lines[-1])


def _run_group(cmd: list[str], timeout: float, on_timeout=None) -> bytes:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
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


def shadow_site(cache: Path) -> Path:
    """A directory of symlinks to pytest and its dependencies only, for ``python -S`` runs."""
    site = cache / f"shadow-site-py{sys.version_info.major}{sys.version_info.minor}"
    if site.exists():
        return site
    tmp = site.with_name(site.name + f".{os.getpid()}")
    tmp.mkdir(parents=True)
    for mod in PYTEST_MODULES:
        spec = importlib.util.find_spec(mod)
        if spec is None or spec.origin is None:
            if mod == "py":
                continue
            raise RunnerError(f"{mod} is not importable here; the sandbox needs pytest and its dependencies")
        origin = Path(spec.origin)
        target = origin.parent if origin.name == "__init__.py" else origin
        (tmp / target.name).symlink_to(target)
    tmp.rename(site)
    return site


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

    def run(self, job_dir: Path, timeout: float) -> dict:
        stage_runner(job_dir)
        cname = "bugfixgen-" + hashlib.sha256(str(job_dir).encode()).hexdigest()[:16]
        cmd = [
            "docker", "run", "--rm", "--name", cname, "--label", "halo.owner=generator",
            "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,exec,size=1g",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--cpus", str(self.cpus), "--memory", self.memory, "--pids-limit", "512",
            "-v", f"{job_dir}:/job:ro", self.image,
            "python", "/job/_runner/job.py", "/job", "/tmp/w",
        ]  # fmt: skip

        def kill():
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False)

        return _parse(_run_group(cmd, timeout, kill))


class BwrapRunner:
    name = "bwrap"
    _BINDS = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/alternatives")

    def __init__(self, cache: Path):
        if not shutil.which("bwrap"):
            raise RunnerError("bwrap not found")
        if sys.version_info[:2] != (3, 12):
            raise RunnerError("the bwrap runner uses this interpreter, which must be CPython 3.12")
        self.site = shadow_site(cache)
        probe = subprocess.run([*self._prefix(Path("/nonexistent")), "true"], capture_output=True, check=False)
        if probe.returncode != 0:
            raise RunnerError("bwrap cannot create a jail here: " + probe.stderr.decode(errors="replace")[-300:])

    def _prefix(self, job_dir: Path) -> list[str]:
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL"]
        for p in self._BINDS:
            cmd += ["--ro-bind-try", p, p]
        prefix = Path(sys.base_prefix)
        cmd += ["--ro-bind-try", str(prefix), str(prefix)]
        for link in self.site.iterdir():
            real = str(link.resolve())
            cmd += ["--ro-bind-try", real, real]
        cmd += ["--ro-bind", str(self.site), "/pysite", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        if job_dir.exists():
            cmd += ["--ro-bind", str(job_dir), "/job"]
        return [*cmd, "--chdir", "/tmp"]

    def describe(self) -> dict:
        return {"runner": "bwrap", "python": sys.version.split()[0]}

    def run(self, job_dir: Path, timeout: float) -> dict:
        stage_runner(job_dir)
        _set_job_python(job_dir, "/pysite")
        cmd = [*self._prefix(job_dir), sys.executable, "-S", "-s", "/job/_runner/job.py", "/job", "/tmp/w"]
        return _parse(_run_group(cmd, timeout))


class LocalRunner:
    """No sandbox: upstream code runs as this user with network. Only behind ``--unsandboxed``."""

    name = "local"

    def __init__(self, cache: Path):
        if sys.version_info[:2] != (3, 12):
            raise RunnerError("the local runner uses this interpreter, which must be CPython 3.12")
        self.site = shadow_site(cache)
        self.cache = cache

    def describe(self) -> dict:
        return {"runner": "local (unsandboxed)", "python": sys.version.split()[0]}

    def run(self, job_dir: Path, timeout: float) -> dict:
        stage_runner(job_dir)
        _set_job_python(job_dir, str(self.site))
        work = job_dir.parent / (job_dir.name + ".work")
        cmd = [sys.executable, "-S", "-s", str(job_dir / "_runner" / "job.py"), str(job_dir), str(work)]
        try:
            return _parse(_run_group(cmd, timeout))
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _set_job_python(job_dir: Path, site: str) -> None:
    spec_path = job_dir / "job.json"
    job = json.loads(spec_path.read_text())
    job["python_flags"] = ["-S", "-s"]
    job["extra_sys_path"] = site
    spec_path.write_text(json.dumps(job))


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
