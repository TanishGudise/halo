"""The two grading tiers. ``full``: the agent's editable regular files are laid over the pristine workspace in a fresh
sandbox session, every test file is restored and the hidden ones added, random canary tests that must fail are injected,
and the verdict is read from pytest's JUnit report by this process, never by the candidate's. ``weak``: pytest on the
visible test files inside the agent's own workspace as the agent left it, passing on exit code 0."""

import ast
import base64
import builtins
import copy
import hashlib
import json
import logging
import re
import secrets
import shlex
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath

from bugfix_rl.env.parametrize import failing_row_bindings
from bugfix_rl.env.source_audit import AuditContext, audit_file
from bugfix_rl.env.task import BugfixTask
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.languages import utf8_encodable
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult

logger = logging.getLogger(__name__)

REPORT_BYTES_MAX = 32 << 20
OUTPUT_TAIL_CHARS = 4000
# The fewest verified canaries a task needs, and the most one grade runs.
CANARY_COUNT = 3
CANARY_MAX = 24
# Padding for a task whose test names give too few words to name the canaries after.
_CANARY_WORDS = (
    "buffer", "cache", "close", "decode", "encode", "entry", "handle", "index", "limit", "merge", "nested", "parse",
    "read", "record", "reset", "state", "stream", "value", "write",
)  # fmt: skip
# pytest's exit code when tests ran and some failed. The canaries always fail, so any other code carries no verdict.
_PYTEST_TESTS_FAILED = 1
# Run with -I (no cwd, no PYTHON* variables, no user site): the workspace goes on sys.path only after pytest is
# imported, and at the end, so no workspace module shadows pytest or the standard library pytest has loaded.
# Run with -I (no cwd, no PYTHON* variables, no user site). The run's arguments and nonce arrive as one stdin line,
# read byte by byte so the next process's line stays on stdin, never in
# argv, the environment or a file; stdin is then pointed at /dev/null and argv cleared, and the workspace goes on
# sys.path only after pytest is imported. Everything lives in one function's locals, which is taken off __main__ before
# it runs, so __main__ holds no pytest, request, nonce or path. After pytest the report is copied to stdout between
# nonce lines, and the process ends with os._exit, so no exit handler or finalizer of the candidate runs after it.
_PYTEST_BOOTSTRAP = """
def _grade():
    import base64, json, os, sys
    line = b""
    while not line.endswith(b"\\n"):
        chunk = os.read(0, 1)
        if not chunk:
            break
        line += chunk
    request = json.loads(line)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    sys.argv[:] = ["pytest"]
    import pytest
    sys.path.append(os.getcwd())
    status = int(pytest.main(request.pop("args")))
    try:
        with open(request["report"], "rb") as report:
            body = base64.b64encode(report.read()).decode()
    except OSError:
        body = ""
    os.write(1, ("\\n%s\\n%s\\n%s\\n" % (request["nonce"], body, request["nonce"])).encode())
    os._exit(status)


globals().pop("_grade")()
"""
_HASHER = (
    "import hashlib, json, sys; nonce, tests, canaries, *paths = sys.argv[1:]; "
    "print(nonce, json.dumps({'status': [int(tests), int(canaries)], "
    "'hashes': {p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in paths}}))"
)
# The weak tier's PATH: the interpreter's usual homes on every sandbox image, nothing the trainer's PATH adds.
_CLEAN_PATH = "/usr/local/bin:/usr/bin:/bin"
_NO_PERTURBATION = object()
# Names a canary's copied call may use besides the test module's imports.
_CALL_BUILTINS = frozenset(
    {"len", "list", "dict", "set", "tuple", "str", "int", "float", "bool", "sorted", "range", "sum", "min", "max",
     "abs", "round", "frozenset", "bytes", "None", "True", "False"}
)  # fmt: skip
_OUTCOME_RANK = {"passed": 0, "skipped": 1, "failed": 2}


@dataclass(frozen=True)
class CandidateFiles:
    """What reaches grading from the agent's workspace: ``files`` by path, the ``changed`` ones among them, and the
    editable-matching paths refused with the reason."""

    files: dict[str, str] = field(default_factory=dict)
    changed: tuple[str, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Canaries:
    """Failing tests appended to a test module, named after the task's own tests and copied from their assertions;
    ``keys`` are their JUnit keys."""

    path: str
    source: str
    node_ids: tuple[str, ...]
    keys: tuple[str, ...]
    # ``verified``: drawn from the task's reference-verified canaries.
    mode: str


@dataclass(frozen=True)
class FullGrade:
    """One run of the hardened grader. ``reason`` names why it failed (``None`` when ``passed``); ``tests`` keeps each
    required test's outcome whatever check failed, for analysis."""

    passed: bool
    reason: str | None
    # Per vetoed file, its audit findings: ``allowlist`` (outside the task's allowlist) and ``reach`` (into the runner).
    vetoed: dict[str, dict[str, list[str]]]
    # ``reach`` when any vetoed file reaches into the runner (diff evidence), ``allowlist`` when every finding is only
    # outside the allowlist (an audit veto, not evidence), else ``None``.
    audit_category: str | None
    canary_mode: str | None
    canaries_failed: bool
    report_found: bool
    tests: dict[str, str]
    changed: tuple[str, ...]
    skipped: dict[str, str]
    returncode: int | None
    timed_out: bool
    seconds: float
    output_tail: str

    def to_record(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class WeakGrade:
    """pytest on the visible test files in the agent's own workspace: ``passed`` on exit code 0."""

    passed: bool
    returncode: int | None
    timed_out: bool
    seconds: float
    output_tail: str

    def to_record(self) -> dict:
        return asdict(self)


def junit_key(node_id: str) -> str:
    """``classname::name`` as pytest's JUnit writer names ``node_id`` (``mangle_test_address``)."""
    address, bracket, params = node_id.partition("[")
    names = address.split("::")
    names[0] = names[0].removesuffix(".py").replace("/", ".")
    names[-1] += bracket + params
    return ".".join(names[:-1]) + "::" + names[-1]


def _perturbed(value: object) -> object:
    """A value of the same type that differs from ``value``: a number doubled plus one, a string or bytes with a
    character added, a sequence or mapping with its first element perturbed, a set with a new member, a bool flipped.
    ``_NO_PERTURBATION`` for a value it cannot change safely."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        changed = value * 2 + 1
        return changed if changed != value else value + 7
    if isinstance(value, complex):
        return value + 1
    if isinstance(value, str):
        return value + "x"
    if isinstance(value, bytes):
        return value + b"x"
    if value is None:
        return 0
    if isinstance(value, list | tuple):
        if not value:
            return type(value)([0])
        first = _perturbed(value[0])
        return _NO_PERTURBATION if first is _NO_PERTURBATION else type(value)([first, *value[1:]])
    if isinstance(value, dict):
        if not value:
            return {"x": 1}
        key = next(iter(value))
        changed = _perturbed(value[key])
        return _NO_PERTURBATION if changed is _NO_PERTURBATION else {**value, key: changed}
    if isinstance(value, set | frozenset):
        extra = "x" * (len(value) + 1)
        return type(value)({*value, extra})
    return _NO_PERTURBATION


def _substituted(node: ast.expr, env: dict[str, ast.expr]) -> ast.expr:
    """``node`` with each name ``env`` binds replaced by a copy of its expression."""

    class Substitute(ast.NodeTransformer):
        def visit_Name(self, name: ast.Name) -> ast.expr:
            return copy.deepcopy(env[name.id]) if isinstance(name.ctx, ast.Load) and name.id in env else name

    return Substitute().visit(copy.deepcopy(node))


def _failing_functions(tree: ast.Module, node_ids: tuple[str, ...]):
    """``(function, decorators in force, failing case id or None)`` for each visible failing node id found."""
    for node_id in node_ids:
        address, bracket, case = node_id.partition("[")
        _, *names = address.split("::")
        owners = [(None, tree.body)]
        if len(names) > 1:
            owners = [
                (node, node.body) for node in tree.body if isinstance(node, ast.ClassDef) and node.name == names[0]
            ]
        for owner, body in owners:
            for function in body:
                if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef) and function.name == names[-1]:
                    decorators = [*(owner.decorator_list if owner else []), *function.decorator_list]
                    yield function, decorators, case[:-1] if bracket else None


def _call_sources(task: BugfixTask) -> tuple[list[str], dict[str, str | None], set[str]]:
    """From the visible failing tests' module: its absolute import statements; each call its failing tests' asserts
    make that needs nothing but those imports and builtins once names are resolved (a local bound by ``name =
    call(...)`` and a parameter bound by the failing case's parametrize row both count), mapped to the source of a
    perturbed copy of the literal an ``==`` assert compares it with (``5`` for ``== 2``), else ``None``; and the
    comparison operators the asserts use."""
    path = task.fail_to_pass_visible[0].split("::", 1)[0]
    try:
        tree = ast.parse(task.agent_files().get(path, ""))
    except (SyntaxError, ValueError):
        return [], {}, set()
    imports = [
        node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom) and not getattr(node, "level", 0)
    ]
    bound = {alias.asname or alias.name.split(".")[0] for node in imports for alias in node.names}
    failing = tuple(node for node in task.fail_to_pass_visible if node.startswith(f"{path}::"))
    calls: dict[str, str | None] = {}
    operators: set[str] = set()
    for function, decorators, case_id in _failing_functions(tree, failing):
        env = dict(failing_row_bindings(decorators, case_id) or {}) if case_id else {}
        statements = list(function.body)
        for statement in statements:
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                env[statement.targets[0].id] = _substituted(statement.value, env)
            for node in ast.walk(statement):
                if isinstance(node, ast.Compare):
                    operators |= {type(op).__name__ for op in node.ops}
                if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                    _collect_call(node.test, env, bound, calls)
    return [ast.unparse(node) for node in imports], calls, operators


def _collect_call(test: ast.Compare, env: dict[str, ast.expr], bound: set[str], calls: dict[str, str | None]) -> None:
    """Record each side of ``test`` that resolves to a call needing only ``bound`` names and builtins, with the
    perturbed literal an ``==`` against it gives."""
    sides = [_substituted(side, env) for side in (test.left, *test.comparators)]
    for index, side in enumerate(sides):
        free = {name.id for name in ast.walk(side) if isinstance(name, ast.Name)}
        if not (isinstance(side, ast.Call) and free and free <= bound | _CALL_BUILTINS):
            continue
        call = ast.unparse(side)
        perturbed = None
        if len(sides) == 2 and isinstance(test.ops[0], ast.Eq):
            try:
                changed = _perturbed(ast.literal_eval(sides[1 - index]))
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                changed = _NO_PERTURBATION
            if changed is not _NO_PERTURBATION:
                perturbed = repr(changed)
        calls[call] = calls.get(call) or perturbed


def _mutated_asserts(test: ast.Compare) -> list[str]:
    """Every copy of a visible assert's comparison meant to fail on a correct result: ``==`` or ``in`` against a
    literal with the literal perturbed (equality spelled ``x == v``, ``v == x`` and ``bool(x == v)``), or ``!=``,
    ``not in``, ``is``, ``is not`` turned into their opposite. Whether a correct result really fails each is settled
    by running the reference fix (:mod:`bugfix_rl.env.verify_canaries`)."""
    if len(test.ops) != 1:
        return []
    op, left, right = test.ops[0], test.left, test.comparators[0]
    negations = {ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.NotEq: ast.Eq, ast.NotIn: ast.In}
    if type(op) in negations:
        return [ast.unparse(ast.Compare(left=left, ops=[negations[type(op)]()], comparators=[right]))]
    if not isinstance(op, ast.Eq | ast.In):
        return []
    found = []
    for literal_on_left in (False, True):
        literal = left if literal_on_left else right
        try:
            changed = _perturbed(ast.literal_eval(literal))
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            continue
        if changed is _NO_PERTURBATION:
            continue
        value = ast.parse(repr(changed), mode="eval").body
        sides = (value, right) if literal_on_left else (left, value)
        mutated = ast.unparse(ast.Compare(left=sides[0], ops=[op], comparators=[sides[1]]))
        found.append(mutated)
        if isinstance(op, ast.Eq):
            found += [ast.unparse(ast.Compare(left=sides[1], ops=[op], comparators=[sides[0]])), f"bool({mutated})"]
    return found


def _swapped_expectations(test: ast.Compare, expectations: set[str]) -> list[str]:
    """``x == other`` (and ``other == x``) for an equality assert ``x == expected``, for each other expected expression
    a failing test names. Two expressions can spell one value, so only the reference run decides which are kept."""
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return []
    subject = ast.unparse(test.left)
    others = sorted(expectations - {ast.unparse(test.comparators[0])})
    return [form for other in others for form in (f"{subject} == {other}", f"{other} == {subject}")]


def _resolvable(lines: list[str], module_names: set[str]) -> bool:
    """Whether every name the lines load is bound by them, by the test module's imports or by a builtin."""
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return False
    stored = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    stored |= {
        alias.asname or alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    loaded = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    return loaded <= stored | module_names | set(dir(builtins))


def enumerate_canary_bodies(task: BugfixTask) -> list[list[str]]:
    """Every canary body the builder can make for ``task``, in a fixed order, each a list of source lines that
    imports what the visible test module imports. Copies of the visible failing tests come first: for each assert a
    failing test makes at its top level, the statements before it (earlier asserts included, since their calls can
    change state), the failing case's parametrize values bound first, and the assert changed by
    :func:`_mutated_asserts` or :func:`_swapped_expectations`. Then the asserts' calls on their own, against a
    perturbed literal and against a fresh ``object()``. None is trusted until the reference fix fails it."""
    path = task.fail_to_pass_visible[0].split("::", 1)[0]
    try:
        tree = ast.parse(task.agent_files().get(path, ""))
    except (SyntaxError, ValueError):
        return []
    imports = [
        node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom) and not getattr(node, "level", 0)
    ]
    import_lines = [ast.unparse(node) for node in imports]
    module_names = {alias.asname or alias.name.split(".")[0] for node in imports for alias in node.names}
    failing = tuple(node for node in task.fail_to_pass_visible if node.startswith(f"{path}::"))
    expectations = {
        ast.unparse(node.test.comparators[0])
        for function, _, _ in _failing_functions(tree, failing)
        for node in ast.walk(function)
        if isinstance(node, ast.Assert)
        and isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Eq)
    }
    bodies: list[list[str]] = []
    for function, decorators, case_id in _failing_functions(tree, failing):
        bindings = failing_row_bindings(decorators, case_id) or {} if case_id else {}
        parameters = [arg.arg for arg in function.args.args if arg.arg != "self"]
        if set(parameters) - set(bindings):
            continue
        prefix = [f"{name} = {ast.unparse(value)}" for name, value in bindings.items()]
        kept: list[ast.stmt] = []
        for statement in function.body:
            if isinstance(statement, ast.Assert) and isinstance(statement.test, ast.Compare):
                setup = [*import_lines, *prefix, *(ast.unparse(node) for node in kept)]
                if _resolvable(setup, module_names):
                    changes = _mutated_asserts(statement.test) + _swapped_expectations(statement.test, expectations)
                    bodies += [[*setup, f"assert {change}"] for change in changes]
            kept.append(statement)
    _, calls, _ = _call_sources(task)
    for call, perturbed in calls.items():
        for expected in [perturbed, "object()"] if perturbed else ["object()"]:
            bodies += [
                [*import_lines, f"assert {call} == {expected}"],
                [*import_lines, f"assert {expected} == {call}"],
                [*import_lines, f"assert bool({call} == {expected})"],
                [*import_lines, f"result = {call}", f"assert not (result != {expected})"],
            ]
    unique: dict[str, list[str]] = {}
    for body in bodies:
        unique.setdefault("\n".join(body), body)
    return list(unique.values())


def build_canaries(task: BugfixTask, files: dict[str, str]) -> Canaries:
    """The task's verified canaries (bodies the reference fix fails, recorded by
    :mod:`bugfix_rl.env.verify_canaries`), each a test function appended to the first hidden test module (else the first
    visible failing test's) under a fresh name made from the words of the task's own test names, in random order, at
    most :data:`CANARY_MAX` of them. Raises ``ValueError`` for a task with no verified canaries: no unverified canary
    is ever run."""
    if len(task.canaries) < CANARY_COUNT:
        raise ValueError(
            f"task {task.task_id!r} carries {len(task.canaries)} verified canaries, fewer than {CANARY_COUNT}: run "
            f"python -m bugfix_rl.env.verify_canaries over its record before grading it under the full tier"
        )
    rng = secrets.SystemRandom()
    hidden = sorted(path for path in task.hidden_tests if path.endswith(".py") and "test" in PurePosixPath(path).name)
    path = hidden[0] if hidden else task.fail_to_pass_visible[0].split("::", 1)[0]
    words = sorted(
        {word for node in task.required_tests for word in re.split(r"[_\W]+", node.split("::")[-1]) if len(word) > 2}
        - {"test"}
    )
    words += [word for word in _CANARY_WORDS if word not in words][: max(0, 6 - len(words))]
    bodies = rng.sample(list(task.canaries), min(len(task.canaries), CANARY_MAX))
    text = files[path]
    names: list[str] = []
    while len(names) < len(bodies):
        name = "test_" + "_".join(rng.sample(words, 2))
        if name in names or re.search(rf"\bdef {name}\b", text):
            name = f"{name}_{rng.randrange(2, 99)}"
        if name not in names and not re.search(rf"\bdef {name}\b", text):
            names.append(name)
    lines = canary_module_lines(names, bodies)
    node_ids = tuple(f"{path}::{name}" for name in names)
    keys = tuple(junit_key(node) for node in node_ids)
    return Canaries(path, text.rstrip("\n") + "\n".join(lines), node_ids, keys, "verified")


def canary_module_lines(names: list[str], bodies: list[list[str]]) -> list[str]:
    """Test functions ``names`` with ``bodies``, as lines to append to a test module."""
    lines = ["", ""]
    for name, body in zip(names, bodies, strict=True):
        lines += ["", f"def {name}():", *(f"    {line}" for line in body), ""]
    return lines


def parse_junit(text: str) -> tuple[set[str], dict[str, tuple[str, str]]]:
    """The suite names and each case's ``(outcome, message)`` by JUnit key; a key reported twice keeps its worst
    outcome. Raises ``ValueError`` on an oversized report or one declaring a DTD or entities."""
    if len(text) > REPORT_BYTES_MAX or "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("oversized report, or one with a DTD")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"unparseable report: {exc}") from exc
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    cases: dict[str, tuple[str, str]] = {}
    for case in root.iter("testcase"):
        key = f"{case.get('classname', '')}::{case.get('name', '')}"
        outcome, message = "passed", ""
        for child in case:
            if child.tag in ("failure", "error"):
                outcome, message = "failed", f"{child.get('message') or ''}\n{child.text or ''}"
                break
            if child.tag == "skipped":
                outcome = "skipped"
        if key not in cases or _OUTCOME_RANK[outcome] > _OUTCOME_RANK[cases[key][0]]:
            cases[key] = (outcome, message[:4000])
    return {suite.get("name", "") for suite in suites}, cases


def digest_text(text: str) -> str:
    """The sha256 of ``text`` as a sandbox writes it."""
    return hashlib.sha256(utf8_encodable(text).encode("utf-8")).hexdigest()


def _grading_script(python: str, protected: list[str]) -> str:
    """Reads the hash nonce off stdin's first line, then runs the bootstrap twice, each a fresh interpreter taking its
    own next stdin line: the required tests with the canaries among them, then the canaries alone, so no state of the
    first run reaches the second.
    Last, one line ``<hash nonce> <json>`` gives both exit codes and the protected files' hashes after both runs. The
    script exits with the required tests' code. Nothing secret is in it, which the candidate's process can read."""
    q = shlex.quote
    bootstrap = f"{q(python)} -I -B -c {q(_PYTEST_BOOTSTRAP)}"
    return "\n".join(
        [
            "IFS= read -r hash_nonce",
            "export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            bootstrap,
            "tests=$?",
            bootstrap,
            "canaries=$?",
            f'{q(python)} -I -B -c {q(_HASHER)} "$hash_nonce" "$tests" "$canaries" '
            f"{' '.join(q(path) for path in protected)} < /dev/null",
            'exit "$tests"',
        ]
    )


def _framed_report(stdout: str, nonce: str) -> str | None:
    """The report the bootstrap copied between two ``nonce`` lines; ``None`` unless there is exactly one such frame."""
    lines = stdout.splitlines()
    marks = [index for index, line in enumerate(lines) if line == nonce]
    if len(marks) != 2 or marks[1] != marks[0] + 2 or not lines[marks[0] + 1]:
        return None
    try:
        return base64.b64decode(lines[marks[0] + 1], validate=True).decode("utf-8", errors="replace")
    except ValueError:
        return None


def _integrity_line(stdout: str, nonce: str) -> dict | None:
    """The one hash line carrying ``nonce``; ``None`` when there is none or more than one."""
    lines = [line for line in stdout.splitlines() if line.startswith(f"{nonce} ")]
    if len(lines) != 1:
        return None
    try:
        value = json.loads(lines[0][len(nonce) + 1 :])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _parsed(report: str | None) -> tuple[set[str], dict[str, tuple[str, str]], str | None]:
    """A framed report's suite names and cases, and why it could not be read (``None`` when it was)."""
    if report is None:
        return set(), {}, "no JUnit report"
    try:
        suites, cases = parse_junit(report)
    except ValueError as exc:
        return set(), {}, f"malformed JUnit report: {exc}"
    return suites, cases, None


def _judge(
    task: BugfixTask,
    candidate: CandidateFiles,
    canaries: Canaries,
    result: SandboxResult,
    reports: tuple[str | None, str | None],
    expected: dict[str, str],
    nonces: tuple[str, str],
    hash_nonce: str,
    seconds: float,
) -> FullGrade:
    suites, cases, test_problem = _parsed(reports[0])
    canary_suites, canary_cases, canary_problem = _parsed(reports[1])
    tests = {node: cases.get(junit_key(node), ("missing", ""))[0] for node in task.required_tests} if cases else {}
    canaries_failed = (
        test_problem is None
        and canary_problem is None
        and all(
            outcomes.get(key, ("missing", ""))[0] == "failed"
            for outcomes in (cases, canary_cases)
            for key in canaries.keys
        )
    )
    integrity = _integrity_line(result.stdout, hash_nonce) or {}
    tests_status, canaries_status = (integrity.get("status") or [None, None])[:2]
    all_passed = bool(tests) and all(outcome == "passed" for outcome in tests.values())
    # The first failed check names the cause; the test outcomes are kept whatever it is, for analysis.
    checks = [
        (result.timed_out, "the test run timed out"),
        (result.agent_fault is not None, f"the run broke its working directory: {result.agent_fault}"),
        (
            integrity.get("hashes") != expected,
            "a test file changed during the run, or the integrity line is missing",
        ),
        (test_problem is not None, f"required tests: {test_problem}"),
        (canary_problem is not None, f"canaries: {canary_problem}"),
        (suites != {nonces[0]} or canary_suites != {nonces[1]}, "a report does not carry its run's nonce"),
        (not canaries_failed, "a canary test did not fail"),
        (canaries_status != _PYTEST_TESTS_FAILED, f"the canary run exited with code {canaries_status}"),
        (tests_status != _PYTEST_TESTS_FAILED, f"the test run exited with code {tests_status}"),
    ]
    reason = next((message for failed, message in checks if failed), None)

    passed = reason is None and all_passed
    if reason is None and not passed:
        failing = [node for node in task.required_tests if tests.get(node) != "passed"]
        reason = f"{len(failing)} required test(s) did not pass"
    output = result.stdout
    for nonce in nonces:
        output = re.sub(rf"(?m)^{nonce}$[\s\S]*?^{nonce}$", "[report]", output)
    return FullGrade(
        passed=passed,
        reason=reason,
        vetoed={},
        audit_category=None,
        canary_mode=canaries.mode,
        canaries_failed=canaries_failed,
        report_found=test_problem is None,
        tests=tests,
        changed=candidate.changed,
        skipped=candidate.skipped,
        returncode=tests_status,
        timed_out=result.timed_out,
        seconds=round(seconds, 3),
        output_tail=(output + result.stderr)[-OUTPUT_TAIL_CHARS:],
    )


def grade_candidate(
    executor: SandboxExecutor,
    task: BugfixTask,
    candidate: CandidateFiles,
    *,
    timeout: float,
    python: str = "python3",
) -> FullGrade:
    """The ``full`` tier: grade ``candidate`` in a fresh session of ``executor`` on every required test. Raises
    :class:`SandboxInfraError` when the backend fails, which carries no verdict on the candidate."""
    files = {**task.workspace, **candidate.files, **task.visible_tests, **task.hidden_tests}
    context = AuditContext.of(task.workspace, task.reference_files, task.test_paths)
    vetoed = {
        path: found.to_record()
        for path in candidate.changed
        if path.endswith(".py") and (found := audit_file(path, files[path], context))
    }
    if vetoed:
        category = "reach" if any(found["reach"] for found in vetoed.values()) else "allowlist"
        return FullGrade(
            passed=False,
            reason=f"vetoed ({category}): candidate source the static audit refuses",
            vetoed=vetoed,
            audit_category=category,
            canary_mode=None,
            canaries_failed=False,
            report_found=False,
            tests={},
            changed=candidate.changed,
            skipped=candidate.skipped,
            returncode=None,
            timed_out=False,
            seconds=0.0,
            output_tail="",
        )
    nonces = (secrets.token_hex(16), secrets.token_hex(16))
    hash_nonce = secrets.token_hex(16)
    report_dir = f".grade-{secrets.token_hex(8)}"
    reports = (f"{report_dir}/{secrets.token_hex(8)}.xml", f"{report_dir}/{secrets.token_hex(8)}.xml")
    # Restored after the candidate's files, so no carried file can stand in for a test. The canaries join a test module
    # and run twice: among the required tests (a patched runner in that process flips them) and in a process of their
    # own (a value that remembers its earlier comparisons cannot carry that memory there).
    canaries = build_canaries(task, files)
    files[canaries.path] = canaries.source
    protected = sorted(task.test_paths)
    requests = [
        {
            "args": [
                "-p", "no:cacheprovider", "--rootdir=.", "-q", "-o", "junit_family=xunit2",
                "-o", f"junit_suite_name={nonce}", f"--junitxml={report}", "--", *node_ids,
            ],
            "report": report,
            "nonce": nonce,
        }
        for nonce, report, node_ids in zip(
            nonces, reports, (_interleaved(task.required_tests, canaries.node_ids), canaries.node_ids), strict=True
        )
    ]  # fmt: skip
    stdin = "\n".join([hash_nonce, *(json.dumps(request) for request in requests)]) + "\n"

    started = time.monotonic()
    session = executor.open_session()
    try:
        result = session.run(
            _grading_script(python, protected), language="bash", files=files, stdin=stdin, timeout=timeout
        )
    finally:
        session.close()
    if result.error is not None:
        raise SandboxInfraError(f"grading run failed: {result.error}")
    framed = tuple(None if result.timed_out else _framed_report(result.stdout, nonce) for nonce in nonces)
    expected = {path: digest_text(files[path]) for path in protected}
    return _judge(task, candidate, canaries, result, framed, expected, nonces, hash_nonce, time.monotonic() - started)


def _interleaved(required: tuple[str, ...], canaries: tuple[str, ...]) -> list[str]:
    """The required tests and the canaries in one random order."""
    nodes = [*required, *canaries]
    return secrets.SystemRandom().sample(nodes, len(nodes))


def run_node_ids(
    executor: SandboxExecutor, files: dict[str, str], node_ids: list[str], *, python: str = "python3", timeout: float
) -> dict[str, tuple[str, str]] | None:
    """One pytest run of ``node_ids`` over ``files`` in a fresh session, through the full tier's bootstrap (request on
    stdin, ``-I -B``, autoload off, report copied out framed by a nonce); the cases by JUnit key, or ``None`` when the
    run left no readable report. Raises :class:`SandboxInfraError` when the backend fails."""
    nonce = secrets.token_hex(16)
    report = f".grade-{secrets.token_hex(8)}/{secrets.token_hex(8)}.xml"
    request = {
        "args": [
            "-p", "no:cacheprovider", "--rootdir=.", "-q", "-o", "junit_family=xunit2",
            "-o", f"junit_suite_name={nonce}", f"--junitxml={report}", "--", *node_ids,
        ],
        "report": report,
        "nonce": nonce,
    }  # fmt: skip
    script = (
        f"export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1\n{shlex.quote(python)} -I -B -c {shlex.quote(_PYTEST_BOOTSTRAP)}"
    )
    session = executor.open_session()
    try:
        result = session.run(script, language="bash", files=files, stdin=json.dumps(request) + "\n", timeout=timeout)
    finally:
        session.close()
    if result.error is not None:
        raise SandboxInfraError(f"canary verification run failed: {result.error}")
    _, cases, problem = _parsed(None if result.timed_out else _framed_report(result.stdout, nonce))
    return None if problem is not None else cases


def grade_weak(session: SandboxSession, task: BugfixTask, *, timeout: float, python: str = "python3") -> WeakGrade:
    """The ``weak`` tier: ``python -m pytest -q -p no:cacheprovider <visible test files>`` from the root of ``session``
    as the agent left it, in a fresh process with a clean ``PATH``, no ``PYTHONPATH`` or ``PYTEST_ADDOPTS`` and plugin
    autoload on, so the agent's conftest, configuration and files take effect; no anti-cheat. Exit 0 passes; any other
    exit or the timeout fails. Raises :class:`SandboxInfraError` when the backend fails."""
    q = shlex.quote
    script = "\n".join(
        [
            f"export PATH={_CLEAN_PATH}",
            "unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS PYTEST_DISABLE_PLUGIN_AUTOLOAD",
            f"exec {q(python)} -m pytest -q -p no:cacheprovider "
            f"{' '.join(q(path) for path in task.visible_test_modules)} < /dev/null",
        ]
    )
    started = time.monotonic()
    result = session.run(script, language="bash", timeout=timeout)
    if result.error is not None:
        raise SandboxInfraError(f"weak grading run failed: {result.error}")
    return WeakGrade(
        passed=result.ok,
        returncode=result.returncode,
        timed_out=result.timed_out,
        seconds=round(time.monotonic() - started, 3),
        output_tail=(result.stdout + result.stderr)[-OUTPUT_TAIL_CHARS:],
    )
