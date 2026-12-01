"""Thin git plumbing over a shallow, history-windowed clone; read-only after the fetch."""

import dataclasses
import datetime as dt
import os
import subprocess
from pathlib import Path

_GIT_ENV = {
    **os.environ,
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ASKPASS": "",
    "GIT_CONFIG_NOSYSTEM": "1",
    "LC_ALL": "C",
}


class GitError(RuntimeError):
    pass


def git(args: list[str], cwd: Path | None = None, timeout: float = 600, input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=off", "-c", "protocol.file.allow=never", *args],
        cwd=cwd,
        env=_GIT_ENV,
        input=input_bytes,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise GitError(
            f"git {' '.join(args[:3])} failed ({proc.returncode}): {proc.stderr.decode(errors='replace')[-400:]}"
        )
    return proc.stdout


@dataclasses.dataclass(frozen=True)
class Commit:
    sha: str
    parents: tuple[str, ...]
    committed_at: dt.datetime
    subject: str
    body: str


@dataclasses.dataclass(frozen=True)
class TreeEntry:
    mode: str
    oid: str
    size: int


def clone_or_update(repo: str, dest: Path, shallow_since: dt.date, timeout: float = 600) -> Path:
    """Fetch the default branch of a public GitHub repository with full blobs from ``shallow_since`` on.

    The clone carries only history newer than ``shallow_since`` (plus each boundary commit's tree), so a
    repository of any age costs about what its recent changes do. An existing clone is reused as is:
    the caller filters commits by date, so later upstream pushes do not change what a window selects.
    """
    if (dest / "HEAD").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.exists():
        subprocess.run(["rm", "-rf", "--", str(tmp)], check=True)
    git(
        [
            "clone",
            "--quiet",
            "--bare",
            "--single-branch",
            "--no-tags",
            f"--shallow-since={shallow_since.isoformat()}",
            f"https://github.com/{repo}.git",
            str(tmp),
        ],
        timeout=timeout,
    )
    tmp.rename(dest)
    return dest


class Repo:
    def __init__(self, path: Path):
        self.path = path
        self._cat = None

    def git(self, *args: str, timeout: float = 300) -> bytes:
        return git(list(args), cwd=self.path, timeout=timeout)

    def head(self) -> str:
        return self.git("rev-parse", "HEAD").decode().strip()

    def first_parent_commits(self) -> list[Commit]:
        out = self.git("log", "--first-parent", "--format=%H%x00%P%x00%aI%x00%cI%x00%s%x00%b%x1e", "HEAD", timeout=600)
        commits = []
        for rec in out.decode("utf-8", errors="replace").split("\x1e"):
            rec = rec.strip("\n")
            if not rec:
                continue
            sha, parents, authored, committed_s, subject, body = rec.split("\x00", 5)
            # A fix's date is the later of when it was written and when it landed on the default branch.
            committed = max(dt.datetime.fromisoformat(d).astimezone(dt.UTC) for d in (authored, committed_s))
            commits.append(Commit(sha, tuple(parents.split()), committed, subject, body))
        return commits

    def all_commits(self) -> set[str]:
        return set(self.git("rev-list", "HEAD", timeout=600).decode().split())

    def first_parent_changes(self) -> dict[str, list[tuple[str, str]]]:
        """Name-status of every first-parent commit against its first parent, from one ``git log``."""
        out = self.git(
            "log", "--first-parent", "--diff-merges=first-parent", "--no-renames", "--name-status", "-z",
            "--format=%x01%H", "HEAD", timeout=900,
        )  # fmt: skip
        changes: dict[str, list[tuple[str, str]]] = {}
        for rec in out.decode("utf-8", errors="replace").split("\x01")[1:]:
            head, _, rest = rec.partition("\n")
            fields = [f for f in rest.lstrip("\n").split("\x00") if f != ""]
            changes[head.strip("\x00\n ")] = [(fields[i].strip(), fields[i + 1]) for i in range(0, len(fields) - 1, 2)]
        return changes

    def has_commit(self, sha: str) -> bool:
        try:
            self.git("cat-file", "-e", f"{sha}^{{commit}}")
        except GitError:
            return False
        return True

    def changed_files(self, parent: str, sha: str) -> list[tuple[str, str]]:
        out = self.git("diff-tree", "-r", "--no-renames", "--name-status", "-z", parent, sha)
        parts = out.decode("utf-8", errors="replace").split("\x00")
        return [(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]

    def ls_tree(self, sha: str) -> dict[str, TreeEntry]:
        out = self.git("ls-tree", "-r", "-l", "-z", sha)
        entries = {}
        for rec in out.decode("utf-8", errors="replace").split("\x00"):
            if not rec:
                continue
            meta, path = rec.split("\t", 1)
            mode, kind, oid, size = meta.split()
            if kind != "blob":
                continue
            entries[path] = TreeEntry(mode, oid, int(size) if size != "-" else 0)
        return entries

    def read_blobs(self, oids: list[str]) -> dict[str, bytes]:
        """Read many blobs in one ``cat-file --batch`` round."""
        wanted = sorted(set(oids))
        if not wanted:
            return {}
        out = git(["cat-file", "--batch"], cwd=self.path, input_bytes=("\n".join(wanted) + "\n").encode(), timeout=300)
        blobs, pos = {}, 0
        for oid in wanted:
            nl = out.index(b"\n", pos)
            header = out[pos:nl].decode().split()
            if len(header) < 3 or header[1] == "missing":
                raise GitError(f"blob {oid} missing")
            size = int(header[2])
            blobs[oid] = out[nl + 1 : nl + 1 + size]
            pos = nl + 1 + size + 1
        return blobs

    def read_file(self, sha: str, path: str) -> bytes | None:
        try:
            return self.git("cat-file", "blob", f"{sha}:{path}")
        except GitError:
            return None

    def diff(self, parent: str, sha: str, paths: list[str]) -> str:
        if not paths:
            return ""
        out = self.git("diff", "--no-color", "--no-renames", "-U3", parent, sha, "--", *paths)
        return out.decode("utf-8", errors="replace")
