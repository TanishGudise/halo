"""Screen candidate repositories into the repo pool: license, dependencies, layout, size, fix history."""

import concurrent.futures as cf
import datetime as dt
import re
import sys
from pathlib import Path

from bugfix_rl.generator import licenses, project
from bugfix_rl.generator.candidates import find_candidates
from bugfix_rl.generator.gitutil import GitError, Repo, clone_or_update

HISTORY_MARGIN = dt.timedelta(days=60)
# Room left in the contract's workspace limits for config and test files.
PACKAGE_BYTES_MAX = 1_900_000
PACKAGE_FILES_MAX = 300


# Modules CPython 3.12 still ships that later versions removed, so the check below does not depend on the
# interpreter the generator itself runs on.
_STDLIB_312_REMOVED_LATER = frozenset(
    {
        "aifc", "audioop", "cgi", "cgitb", "chunk", "crypt", "imghdr", "mailcap", "msilib", "nis", "nntplib",
        "ossaudiodev", "pipes", "sndhdr", "spwd", "sunau", "telnetlib", "uu", "xdrlib", "lib2to3", "distutils",
    }
)  # fmt: skip


def stdlib_collisions(package_paths: list[str]) -> set[str]:
    """Top-level package names that are also standard-library modules: the graders put the standard library before
    the workspace on ``sys.path``, so such a package could never be the one the tests import."""
    names = {p.split("/")[-1].removesuffix(".py") for p in package_paths}
    return names & (set(sys.stdlib_module_names) | _STDLIB_312_REMOVED_LATER)


def slug(repo: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", repo.split("/", 1)[1].lower()).strip("-")


def clone_dir(cache: Path, repo: str) -> Path:
    return cache / (repo.replace("/", "__") + ".git")


def read_candidates_file(path: Path) -> list[tuple[str, dict]]:
    """Rows of ``owner/name [package_paths=a,b] [pythonpath=p]``; the options override layout detection."""
    rows = []
    for ln in path.read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        name, *opts = ln.split()
        override = {}
        for opt in opts:
            key, _, value = opt.partition("=")
            override[key] = value.split(",") if key == "package_paths" else value
        rows.append((name, override))
    return rows


def license_at(repo: Repo, sha: str, tree: dict) -> tuple[str | None, str | None, str | None]:
    """Return (spdx, file, blob oid) of the first permissive license file at the root of ``sha``."""
    for name in licenses.LICENSE_FILES:
        if name in tree:
            text = repo.read_blobs([tree[name].oid])[tree[name].oid].decode("utf-8", errors="replace")
            spdx = licenses.classify(text)
            if spdx:
                return spdx, name, tree[name].oid
    return None, None, None


def package_size(tree: dict, package_paths: list[str]) -> tuple[int, int]:
    files = [e for p, e in tree.items() if project.under(p, package_paths) and not project.is_test_path(p)]
    return sum(e.size for e in files), len(files)


def screen_one(repo_name: str, override: dict, cache: Path, since: dt.date, until: dt.date) -> dict:
    row: dict = {"repo": repo_name, "slug": slug(repo_name)}
    try:
        repo = Repo(clone_or_update(repo_name, clone_dir(cache, repo_name), since - HISTORY_MARGIN))
        head = repo.head()
    except (GitError, OSError) as exc:
        row["reject"] = f"clone failed: {str(exc)[:200]}"
        return row
    tree = repo.ls_tree(head)
    row["checked_at_commit"] = head

    def read(path: str) -> bytes | None:
        return repo.read_blobs([tree[path].oid])[tree[path].oid] if path in tree else None

    spdx, lic_file, lic_oid = license_at(repo, head, tree)
    row.update(license=spdx, license_file=lic_file, license_blob=lic_oid)
    reqs, where = project.runtime_requirements(read)
    row["deps"] = project.required_deps(reqs)
    row["deps_source"] = where
    pkgs, pythonpath = project.propose_packages(tree, project.project_name(read))
    pkgs = override.get("package_paths", pkgs)
    pythonpath = override.get("pythonpath", pythonpath)
    row.update(package_paths=pkgs, pythonpath=pythonpath)
    size, nfiles = package_size(tree, pkgs)
    row.update(package_bytes=size, package_files=nfiles)
    if not spdx:
        row["reject"] = "license not in the allowed list"
    elif row["deps"]:
        row["reject"] = "runtime dependencies: " + ", ".join(row["deps"])
    elif not pkgs:
        row["reject"] = "package layout not recognized"
    elif {p.split("/")[-1].removesuffix(".py") for p in pkgs} & project.PYTEST_OWN_MODULES:
        row["reject"] = "package shares a name with a module pytest imports"
    elif stdlib_collisions(pkgs):
        row["reject"] = "package shares a name with a standard-library module"
    elif size > PACKAGE_BYTES_MAX or nfiles > PACKAGE_FILES_MAX:
        row["reject"] = "package tree over the workspace budget"
    cands, skipped = find_candidates(repo, repo_name, pkgs, since, until) if pkgs else ([], {})
    row["candidates_in_window"] = len(cands)
    row["skipped"] = skipped
    if "reject" not in row and not cands:
        row["reject"] = "no candidate fix commits in the window"
    return row


def screen(repos: list[tuple[str, dict]], cache: Path, since: dt.date, until: dt.date, workers: int) -> list[dict]:
    with cf.ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda r: screen_one(r[0], r[1], cache, since, until), repos))
    return rows


def pool_entry(row: dict) -> dict:
    keys = (
        "repo",
        "slug",
        "license",
        "license_file",
        "license_blob",
        "checked_at_commit",
        "package_paths",
        "pythonpath",
        "deps_source",
        "package_bytes",
        "package_files",
        "candidates_in_window",
    )
    return {k: row[k] for k in keys}
