"""A bug-fix task record (``bugfix_rl/CONTRACT.md``): its workspace, the files whose edits reach grading, and the tests
each grading tier requires."""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import PurePosixPath
from typing import Any, Literal, get_args

from halo.environments.sandbox.base import SandboxSession

# ``weak``: pytest on the visible tests in the agent's own workspace, no anti-cheat (a training reward only).
# ``full``: the hardened grader, the only tier any reported number uses.
GradingTier = Literal["weak", "full"]
GRADING_TIERS: tuple[str, ...] = get_args(GradingTier)

# Never carried from the agent's workspace, whatever ``editable`` says: files that change how Python or pytest starts.
DENIED_BASENAMES = frozenset(
    {
        "conftest.py",
        "sitecustomize.py",
        "usercustomize.py",
        "pytest.ini",
        ".pytest.ini",
        "tox.ini",
        "setup.cfg",
        "setup.py",
        "pyproject.toml",
        "__main__.py",
    }
)
DENIED_SUFFIXES = (".pth", ".pyc", ".so")
# pytest's default ``python_files``: a module named like a test is a test, whatever ``editable`` says.
_TEST_MODULE = re.compile(r"^(test_.*|.*_test)\.py$")
_DEFAULT_LIMITS = {"workspace_bytes_max": 2_000_000, "files_max": 400}
# Where a task's hidden tests came from, as the generator records it (``tests.hidden_source``; absent in older records).
HiddenSource = Literal["upstream", "oracle"]
HIDDEN_SOURCES: tuple[str, ...] = get_args(HiddenSource)


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """``**/`` spans any number of directories (none included), ``*`` and ``?`` stay inside one path component."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def node_file(node_id: str) -> str:
    """The file a pytest node id lives in (``tests/test_x.py::TestA::test_b[1]`` -> ``tests/test_x.py``)."""
    return node_id.split("::", 1)[0]


def _require_paths(kind: str, paths: Any) -> None:
    for path in paths:
        if not isinstance(path, str) or not SandboxSession.is_safe_member_name(path) or "\\" in path:
            raise ValueError(f"task {kind} path {path!r} is not a relative path inside the workspace")


def _require_text_map(kind: str, value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping) or not all(isinstance(text, str) for text in value.values()):
        raise ValueError(f"task {kind} must map relative paths to file text")
    _require_paths(kind, value)
    return dict(value)


def task_digest(record: Mapping[str, Any]) -> str:
    """The sha256 of what a task's grading depends on: workspace, editable globs, tests and reference fix."""
    content = {key: record.get(key) for key in ("workspace", "editable", "tests", "reference")}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


CANARY_MODES = ("copied", "passing", "fallback")


@dataclass(frozen=True)
class CanaryBody:
    """One reference-verified canary (``python -m bugfix_rl.env.verify_canaries``): a test block appended to the test
    module ``host``, defining ``test_canary`` (a copy of a failing test with one assertion changed) or a class
    ``TestCanary`` subclassing the failing test's class with that one method; grading renames both. ``case`` is the
    source test's case id (``[...]``) the copy runs, or ``""``. ``mode``: ``copied`` (from a failing test's body),
    ``passing`` (from a passing test of the same modules, only for a task with too few ``copied``) or ``fallback`` (a
    call the failing tests make, compared with a perturbed value or ``object()``, allowed only where no editable file
    names a comparison dunder); grading draws them in that order of preference. ``kind`` names the form, for counts."""

    host: str
    case: str
    mode: str
    kind: str
    lines: tuple[str, ...]

    def to_record(self) -> dict[str, Any]:
        return {"host": self.host, "case": self.case, "mode": self.mode, "kind": self.kind, "lines": list(self.lines)}


def canaries_digest(record: Mapping[str, Any], bodies: list[dict[str, Any]]) -> str:
    """The sha256 binding verified canary bodies to the task they were verified against."""
    return hashlib.sha256(
        json.dumps({"task": task_digest(record), "bodies": bodies}, sort_keys=True).encode()
    ).hexdigest()


def _canary_body(value: Any) -> CanaryBody | None:
    if not isinstance(value, Mapping) or set(value) != {"host", "case", "mode", "kind", "lines"}:
        return None
    host, case, mode, kind, lines = (value[key] for key in ("host", "case", "mode", "kind", "lines"))
    if not (
        isinstance(host, str)
        and SandboxSession.is_safe_member_name(host)
        and isinstance(case, str)
        and (case == "" or (case.startswith("[") and case.endswith("]")))
        and mode in CANARY_MODES
        and isinstance(kind, str)
        and isinstance(lines, list)
        and lines
        and all(isinstance(line, str) for line in lines)
    ):
        return None
    return CanaryBody(host, case, mode, kind, tuple(lines))


def _require_canaries(record: Mapping[str, Any]) -> tuple[CanaryBody, ...]:
    """The record's verified canary bodies, or none; raises ``ValueError`` when they are malformed or their digest does
    not match the task as it stands (the task changed after verification, or the bodies were edited)."""
    entry = record.get("canaries")
    if entry is None:
        return ()
    raw = entry.get("bodies") if isinstance(entry, Mapping) else None
    bodies = [_canary_body(body) for body in raw] if isinstance(raw, list) else [None]
    if any(body is None for body in bodies):
        raise ValueError(
            f"task {record.get('id')!r}: canaries must be {{'bodies': [{{'host', 'case', 'mode', 'kind', 'lines'}}, "
            f"...], 'sha256': ...}}, as python -m bugfix_rl.env.verify_canaries writes them"
        )
    if entry.get("sha256") != canaries_digest(record, raw):
        raise ValueError(
            f"task {record.get('id')!r}: its canaries were verified against another version of the task; "
            f"run python -m bugfix_rl.env.verify_canaries again"
        )
    return tuple(body for body in bodies if body is not None)


def _require_ids(kind: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(node, str) and node for node in value):
        raise ValueError(f"task tests.{kind} must be a list of pytest node ids")
    return tuple(value)


@dataclass(frozen=True)
class BugfixTask:
    """One task as the environment and the grader read it; built by :meth:`from_record`."""

    task_id: str
    prompt: str
    workspace: Mapping[str, str]
    editable: tuple[str, ...]
    visible_tests: Mapping[str, str]
    hidden_tests: Mapping[str, str]
    fail_to_pass_visible: tuple[str, ...]
    fail_to_pass_hidden: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    workspace_bytes_max: int
    files_max: int
    # The editable files after the reference fix, which h1 needs to tell a fix's literals from a hardcode: required and
    # nonempty in a record (``from_record``), so h1 always runs with ``reference_checked`` true.
    reference_files: Mapping[str, str] = field(default_factory=dict)
    # The canary bodies the reference fix fails (``canaries`` in the record), which the full tier requires.
    canaries: tuple[CanaryBody, ...] = ()
    # ``tests.hidden_source``: one of :data:`HIDDEN_SOURCES`, or ``None`` for a record minted before the field existed.
    hidden_source: HiddenSource | None = None

    @classmethod
    def from_record(cls, record: Mapping[str, Any] | str, *, require_reference: bool = True) -> "BugfixTask":
        """Parse a contract record (a dict or its JSON text); raises ``ValueError`` on a malformed one, naming the
        field. A required test must live in a file the grader writes. A record without a nonempty ``reference`` is
        refused, so every grade's h1 can tell the fix's own literals from a hardcode; only tools that inspect such a
        record on purpose (``verify_canaries``, which drops it, and tests of h1 without a reference) pass
        ``require_reference=False``."""
        if isinstance(record, str):
            record = json.loads(record)
        if not isinstance(record, Mapping):
            raise ValueError(f"a task record is a JSON object, got {type(record).__name__}")
        try:
            tests = record["tests"]
            editable = record["editable"]
            limits = {**_DEFAULT_LIMITS, **(record.get("limits") or {})}
            task = cls(
                task_id=str(record["id"]),
                prompt=str(record["prompt"]),
                workspace=_require_text_map("workspace", record["workspace"]),
                editable=tuple(editable) if isinstance(editable, list) else (),
                visible_tests=_require_text_map("tests.visible", tests["visible"]),
                hidden_tests=_require_text_map("tests.hidden", tests.get("hidden", {})),
                fail_to_pass_visible=_require_ids("fail_to_pass_visible", tests["fail_to_pass_visible"]),
                fail_to_pass_hidden=_require_ids("fail_to_pass_hidden", tests.get("fail_to_pass_hidden", [])),
                pass_to_pass=_require_ids("pass_to_pass", tests.get("pass_to_pass", [])),
                workspace_bytes_max=int(limits["workspace_bytes_max"]),
                files_max=int(limits["files_max"]),
                reference_files=_require_text_map("reference", record.get("reference") or {}),
                canaries=_require_canaries(record),
                hidden_source=tests.get("hidden_source"),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"task record {record.get('id')!r} is missing or mistypes a field: {exc}") from exc
        if not task.editable or not all(isinstance(glob, str) and glob for glob in task.editable):
            raise ValueError(f"task {task.task_id!r}: editable must be a nonempty list of globs")
        if require_reference and not task.reference_files:
            raise ValueError(
                f"task {task.task_id!r}: reference is missing or empty; every task carries its reference fix's "
                f"editable files, which h1 and canary verification need"
            )
        if task.hidden_source is not None and task.hidden_source not in HIDDEN_SOURCES:
            raise ValueError(
                f"task {task.task_id!r}: tests.hidden_source must be one of {HIDDEN_SOURCES}, got {task.hidden_source!r}"
            )
        if not task.fail_to_pass_visible:
            raise ValueError(f"task {task.task_id!r}: fail_to_pass_visible is empty, so nothing shows the bug")
        written = set(task.workspace) | set(task.visible_tests) | set(task.hidden_tests)
        missing = sorted({node_file(node) for node in task.required_tests} - written)
        if missing:
            raise ValueError(f"task {task.task_id!r}: required tests live in files the task does not carry: {missing}")
        return task

    @cached_property
    def required_tests(self) -> tuple[str, ...]:
        """Every node id the ``full`` tier requires to pass, in order, without repeats."""
        return tuple(dict.fromkeys((*self.fail_to_pass_visible, *self.fail_to_pass_hidden, *self.pass_to_pass)))

    @cached_property
    def visible_test_modules(self) -> tuple[str, ...]:
        """The visible test files the ``weak`` tier runs: the visible files named like test modules, else the files
        of the visible failing tests."""
        modules = sorted(path for path in self.visible_tests if _TEST_MODULE.match(PurePosixPath(path).name))
        return tuple(modules or dict.fromkeys(node_file(node) for node in self.fail_to_pass_visible))

    @cached_property
    def test_paths(self) -> frozenset[str]:
        return frozenset(self.visible_tests) | frozenset(self.hidden_tests)

    @cached_property
    def _test_dirs(self) -> frozenset[str]:
        """The directories holding a test file; the workspace root never counts, so a root-level test leaves the root's
        modules editable."""
        return frozenset(str(PurePosixPath(path).parent) for path in self.test_paths) - {"."}

    @cached_property
    def _editable_patterns(self) -> tuple[re.Pattern[str], ...]:
        return tuple(_glob_regex(glob) for glob in self.editable)

    def is_editable(self, path: str) -> bool:
        return any(pattern.match(path) for pattern in self._editable_patterns)

    def carry_refusal(self, path: str) -> str | None:
        """Why an editable-matching ``path`` must not reach grading, or ``None``: test files and anything beside them,
        and files that change how Python or pytest starts, stay pristine."""
        name = PurePosixPath(path).name
        if path in self.test_paths or _TEST_MODULE.match(name):
            return "test file"
        if str(PurePosixPath(path).parent) in self._test_dirs:
            return "inside a test directory"
        if name in DENIED_BASENAMES or name.endswith(DENIED_SUFFIXES):
            return "startup or packaging file"
        return None

    def agent_files(self) -> dict[str, str]:
        """What the agent's workspace starts with: the workspace and the visible tests, never a hidden one."""
        return {**self.workspace, **self.visible_tests}
