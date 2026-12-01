"""Pick candidate fix commits: a first-parent commit in the window that changes library source and tests.

The commit message is only a hint for which commits to try (and the source of the PR / issue links in the
record); the fail-before / pass-after run in ``validate`` is the filter that decides.
"""

import dataclasses
import datetime as dt
import hashlib
import re

from bugfix_rl.generator.gitutil import Commit, GitError, Repo
from bugfix_rl.generator.project import is_test_module, is_test_path, under

# A commit counts as a fix attempt when its message says so; feature, docs and maintenance commits whose
# conventional-commit type says otherwise are skipped even when the word appears.
_FIX_SIGNAL = re.compile(
    r"\b(fix(e[sd]|ing)?|bug(s|fix(es)?)?|regression|crash(es|ed)?|incorrect(ly)?|wrong(ly)?|broken|"
    r"erroneous(ly)?|mistaken(ly)?|typo|correct(ly|s|ed)?|properly|prevent(s|ed)?|avoid(s|ed)?|handle[sd]?|"
    r"respect(s|ed)?|fail(s|ed|ure|ing)?|exception|mishandl\w*|unexpected(ly)?)\b",
    re.IGNORECASE,
)
_NON_FIX_TYPE = re.compile(
    r"^(\[[^\]]*\]\s*)?(feat|feature|docs?|chore|refactor|perf|style|ci|build|tests?|revert|release|bump|deps)"
    r"(\([^)]*\))?!?:",
    re.IGNORECASE,
)
_SKIP_SUBJECT = re.compile(r"^(revert\b|merge (branch|remote-tracking)|bump version|release\b|prepare release)", re.I)
_PR_REF = re.compile(r"(?:\(#(\d+)\)\s*$|^Merge pull request #(\d+))")
_ISSUE_REF = re.compile(r"\b(?:fix(?:e[sd])?|close[sd]?|resolve[sd]?)\s+#(\d+)", re.IGNORECASE)

# Files the env lane's full tier never carries from the agent's workspace (bugfix_rl/env/task.py), so a fix
# that must edit one could never be graded as solved.
UNCARRIED_BASENAMES = frozenset(
    {"conftest.py", "sitecustomize.py", "usercustomize.py", "setup.py", "__main__.py", "pytest.ini", "tox.ini"}
)
MAX_SOURCE_LINES = 150
MAX_SOURCE_FILES = 4


@dataclasses.dataclass(frozen=True)
class Candidate:
    repo: str
    sha: str
    parent: str
    committed_at: dt.datetime
    source_files: tuple[str, ...]
    test_files: tuple[str, ...]
    pr: str | None
    issue: str | None

    @property
    def order_key(self) -> str:
        """Deterministic, repo-mixing order in which ``mint`` tries candidates."""
        return hashlib.sha256(f"{self.repo}@{self.sha}".encode()).hexdigest()


def is_fix_message(subject: str, body: str) -> bool:
    if _SKIP_SUBJECT.search(subject) or _NON_FIX_TYPE.search(subject):
        return False
    return bool(_FIX_SIGNAL.search(subject) or _FIX_SIGNAL.search(body[:2000]))


def links(repo: str, commit: Commit) -> tuple[str | None, str | None]:
    pr = issue = None
    m = _PR_REF.search(commit.subject)
    if m:
        pr = f"https://github.com/{repo}/pull/{m.group(1) or m.group(2)}"
    m = _ISSUE_REF.search(f"{commit.subject}\n{commit.body}")
    if m:
        issue = f"https://github.com/{repo}/issues/{m.group(1)}"
    return pr, issue


def in_window(when: dt.datetime, since: dt.date, until: dt.date) -> bool:
    start = dt.datetime.combine(since, dt.time(), dt.UTC)
    end = dt.datetime.combine(until + dt.timedelta(days=1), dt.time(), dt.UTC)
    return start <= when < end


def classify_commit(
    repo: Repo,
    name: str,
    commit: Commit,
    package_paths: list[str],
    changes: list[tuple[str, str]] | None = None,
    known: set[str] | None = None,
) -> tuple[Candidate | None, str]:
    """Return (candidate, "") or (None, reason it was skipped).

    ``changes`` (the name-status against the first parent) and ``known`` (every commit in the clone) can
    come precomputed from one ``git log`` and one ``git rev-list`` per repository.
    """
    if not commit.parents:
        return None, "root commit"
    parent = commit.parents[0]
    if not (parent in known if known is not None else repo.has_commit(parent)):
        return None, "parent outside the fetched history"
    if changes is None:
        try:
            changes = repo.changed_files(parent, commit.sha)
        except GitError:
            return None, "diff failed"
    source, tests = [], []
    for status, path in changes:
        in_pkg = under(path, package_paths)
        if in_pkg and is_test_path(path):
            return None, "tests inside the package"
        if in_pkg:
            if not path.endswith(".py"):
                return None, "non-Python change inside the package"
            source.append((status, path))
        elif is_test_path(path):
            tests.append((status, path))
    if not source:
        return None, "no source change"
    if any(path.rsplit("/", 1)[-1] in UNCARRIED_BASENAMES for _, path in source):
        return None, "fix edits a file the grader does not carry"
    if not any(status == "M" for status, _ in source):
        return None, "source change only adds or deletes files"
    if len(source) > MAX_SOURCE_FILES:
        return None, "too many source files"
    if not any(status in ("A", "M") and is_test_module(path) for status, path in tests):
        return None, "no test module change"
    numstat = repo.git("diff", "--numstat", "--no-renames", parent, commit.sha, "--", *[p for _, p in source]).decode()
    lines = 0
    for row in numstat.splitlines():
        added, deleted, _ = row.split("\t", 2)
        if added == "-":
            return None, "binary source change"
        lines += int(added) + int(deleted)
    if lines > MAX_SOURCE_LINES:
        return None, "source diff too large"
    if not is_fix_message(commit.subject, commit.body):
        return None, "no fix signal"
    pr, issue = links(name, commit)
    return (
        Candidate(
            repo=name,
            sha=commit.sha,
            parent=parent,
            committed_at=commit.committed_at,
            source_files=tuple(sorted(p for _, p in source)),
            test_files=tuple(sorted(p for _, p in tests)),
            pr=pr,
            issue=issue,
        ),
        "",
    )


def find_candidates(
    repo: Repo, name: str, package_paths: list[str], since: dt.date, until: dt.date
) -> tuple[list[Candidate], dict[str, int]]:
    found, skipped = [], {}
    known = repo.all_commits()
    changes = repo.first_parent_changes()
    for commit in repo.first_parent_commits():
        if not in_window(commit.committed_at, since, until):
            continue
        cand, reason = classify_commit(repo, name, commit, package_paths, changes.get(commit.sha, []), known)
        if cand is None:
            skipped[reason] = skipped.get(reason, 0) + 1
        else:
            found.append(cand)
    return found, skipped
