"""The two grading tiers. ``full``: the agent's editable regular files are laid over the pristine workspace in a fresh
sandbox session, every test file is restored and the hidden ones added, random canary tests that must fail are injected,
and the verdict is read from pytest's JUnit report by this process, never by the candidate's. ``weak``: pytest on the
visible test files inside the agent's own workspace as the agent left it, passing on exit code 0."""

import ast
import base64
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

from bugfix_rl.env.source_audit import AuditContext, audit_file
from bugfix_rl.env.task import BugfixTask
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.languages import utf8_encodable
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult

logger = logging.getLogger(__name__)

REPORT_BYTES_MAX = 32 << 20
OUTPUT_TAIL_CHARS = 4000
CANARY_COUNT = 3
# Padding for a task whose test names give too few words to name the canaries after.
_CANARY_WORDS = (
    "buffer", "cache", "close", "decode", "encode", "entry", "handle", "index", "limit", "merge", "nested", "parse",
    "read", "record", "reset", "state", "stream", "value", "write",
)  # fmt: skip
# pytest's exit code when tests ran and some failed. The canaries always fail, so any other code carries no verdict.
_PYTEST_TESTS_FAILED = 1
# Run with -I (no cwd, no PYTHON* variables, no user site): the workspace goes on sys.path only after pytest is
# imported, and at the end, so no workspace module shadows pytest or the standard library pytest has loaded.
# Run with -I (no cwd, no PYTHON* variables, no user site). The run's arguments and nonce arrive on stdin, never in
# argv, the environment or a file; stdin is then pointed at /dev/null and argv cleared, and the workspace goes on
# sys.path only after pytest is imported. Everything lives in one function's locals, which is taken off __main__ before
# it runs, so __main__ holds no pytest, request, nonce or path. After pytest the report is copied to stdout between
# nonce lines, and the process ends with os._exit, so no exit handler or finalizer of the candidate runs after it.
_PYTEST_BOOTSTRAP = """
def _grade():
    import base64, json, os, sys
    request = json.loads(sys.stdin.readline())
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
    "import hashlib, json, sys; nonce, *paths = sys.argv[1:]; "
    "print(nonce, json.dumps({p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in paths}))"
)
# The weak tier's PATH: the interpreter's usual homes on every sandbox image, nothing the trainer's PATH adds.
_CLEAN_PATH = "/usr/local/bin:/usr/bin:/bin"
_NO_PERTURBATION = object()
_RESULT_WORDS = ("value", "result", "got", "out", "seen")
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
    """Failing tests appended to a test module, named after the task's own tests and shaped like their assertions;
    ``keys`` are their JUnit keys."""

    path: str
    source: str
    node_ids: tuple[str, ...]
    keys: tuple[str, ...]
    # ``perturbed``, ``object-sentinel`` (a call with no literal to perturb) or ``plain`` (no usable call).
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


def _call_sources(task: BugfixTask) -> tuple[list[str], dict[str, str | None], set[str]]:
    """From the visible failing tests' module: its absolute import statements; each call its failing tests' asserts
    make that needs nothing but those imports and builtins (``mean([1, 2, 3])``), mapped to the source of a perturbed
    expected value where an assert compares that call with a literal by ``==`` (``5`` for ``== 2``), else ``None``;
    and the comparison operators the asserts use."""
    path = task.fail_to_pass_visible[0].split("::", 1)[0]
    try:
        tree = ast.parse(task.agent_files().get(path, ""))
    except (SyntaxError, ValueError):
        return [], {}, set()
    imports = [
        node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom) and not getattr(node, "level", 0)
    ]
    bound = {alias.asname or alias.name.split(".")[0] for node in imports for alias in node.names}
    names = {node.split("[", 1)[0].split("::")[-1] for node in task.fail_to_pass_visible}
    calls: dict[str, str | None] = {}
    operators: set[str] = set()
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef) or function.name not in names:
            continue
        for node in (child for statement in function.body for child in ast.walk(statement)):
            if isinstance(node, ast.Compare):
                operators |= {type(op).__name__ for op in node.ops}
            if not (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)):
                continue
            sides = (node.test.left, *node.test.comparators)
            for index, side in enumerate(sides):
                free = {name.id for name in ast.walk(side) if isinstance(name, ast.Name)}
                if not (isinstance(side, ast.Call) and free and free <= bound | _CALL_BUILTINS):
                    continue
                call = ast.unparse(side)
                perturbed = None
                if len(sides) == 2 and isinstance(node.test.ops[0], ast.Eq):
                    try:
                        changed = _perturbed(ast.literal_eval(sides[1 - index]))
                    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                        changed = _NO_PERTURBATION
                    if changed is not _NO_PERTURBATION:
                        perturbed = repr(changed)
                calls[call] = calls.get(call) or perturbed
    return [ast.unparse(node) for node in imports], calls, operators


def _canary_body(
    rng: secrets.SystemRandom,
    call: str | None,
    expected: str,
    operators: set[str],
    words: list[str],
    *,
    equality: bool = False,
) -> list[str]:
    """One canary body. With a call of the package, an assertion no honest return value satisfies: the call equal to
    ``expected`` (a perturbed copy of what a visible test expects, else a fresh ``object()``), in one of several
    spellings, which an always-equal value passes. Else an ordinary failing comparison in one of the task's own
    operator forms. ``equality`` keeps to the spellings that go through ``==``."""
    name = f"{rng.choice([word for word in words if word.isidentifier()] or ['value'])}_{rng.choice(_RESULT_WORDS)}"
    if call is not None:
        forms = [
            [f"assert {call} == {expected}"],
            [f"{name} = {call}", f"assert {name} == {expected}"],
            [f"assert {expected} == {call}"],
            [f"assert bool({call} == {expected})"],
        ]
        if not equality:
            forms.append([f"{name} = {call}", f"assert not ({name} != {expected})"])
        return rng.choice(forms)
    expected_value = rng.randrange(2, 60)
    actual = expected_value + rng.randrange(1, 40)
    forms = [[f"expected = {expected_value}", f"{name} = {actual}", f"assert {name} == expected"]]
    if "NotEq" in operators:
        forms.append([f"{name} = {actual}", f"assert {name} != {actual}"])
    if "In" in operators:
        forms.append([f"{name} = [{expected_value}, {expected_value + 1}]", f"assert {actual} in {name}"])
    if "Lt" in operators or "Gt" in operators:
        forms.append([f"{name} = {actual}", f"assert {name} < {expected_value}"])
    return rng.choice(forms)


def build_canaries(task: BugfixTask, files: dict[str, str]) -> Canaries:
    """Failing test functions appended to the first hidden test module (else the first visible failing test's), named
    from the words of the task's own test names. One per call a visible failing assert makes asserts that call equal to
    a perturbed copy of the value the assert expects (``mean([1, 2, 3]) == 5`` for ``== 2``): honest code fails it, and
    a value that claims equality, however selectively, passes it unless it knows the true answer. A call with no
    literal to perturb falls back to a fresh ``object()`` (``mode`` says so). More canaries, to at least
    :data:`CANARY_COUNT`, are drawn from the same calls and the task's own comparison forms. Each imports what the
    visible test module imports, inside its body."""
    rng = secrets.SystemRandom()
    hidden = sorted(path for path in task.hidden_tests if path.endswith(".py") and "test" in PurePosixPath(path).name)
    path = hidden[0] if hidden else task.fail_to_pass_visible[0].split("::", 1)[0]
    words = sorted(
        {word for node in task.required_tests for word in re.split(r"[_\W]+", node.split("::")[-1]) if len(word) > 2}
        - {"test"}
    )
    words += [word for word in _CANARY_WORDS if word not in words][: max(0, 6 - len(words))]
    imports, calls, operators = _call_sources(task)
    mode = "plain" if not calls else "perturbed" if all(calls.values()) else "object-sentinel"
    if mode != "perturbed":
        logger.info(
            "bugfix canaries for %s use %s forms: no visible failing call compares with a literal", task.task_id, mode
        )
    text = files[path]
    count = max(CANARY_COUNT, len(calls))
    names: list[str] = []
    while len(names) < count:
        name = "test_" + "_".join(rng.sample(words, 2))
        if name in names or re.search(rf"\bdef {name}\b", text):
            name = f"{name}_{rng.randrange(2, 99)}"
        if name not in names and not re.search(rf"\bdef {name}\b", text):
            names.append(name)
    order = list(calls)
    lines = ["", ""]
    for index, name in enumerate(names):
        if index < len(order):
            call, equality = order[index], True
        else:
            call, equality = (rng.choice(order) if order and rng.random() < 0.5 else None), False
        expected = (calls.get(call) or "object()") if call is not None else ""
        body = [*imports, *_canary_body(rng, call, expected, operators, words, equality=equality)]
        lines += ["", f"def {name}():", *(f"    {line}" for line in body), ""]
    shuffled = rng.sample(range(len(names)), len(names))
    node_ids = tuple(f"{path}::{names[i]}" for i in shuffled)
    keys = tuple(junit_key(node) for node in node_ids)
    return Canaries(path, text.rstrip("\n") + "\n".join(lines), node_ids, keys, mode)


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


def _grading_script(python: str, hash_nonce: str, protected: list[str]) -> str:
    """Reads the hash nonce off stdin's first line, hands the rest of stdin (the pytest request) to the bootstrap, then
    prints one line ``<hash nonce> <json>`` hashing the protected files after the run, and exits with pytest's code.
    Nothing secret is in this script, which the candidate's process can read."""
    q = shlex.quote
    return "\n".join(
        [
            "IFS= read -r hash_nonce",
            "export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            f"{q(python)} -I -B -c {q(_PYTEST_BOOTSTRAP)}",
            "status=$?",
            f'{q(python)} -I -B -c {q(_HASHER)} "$hash_nonce" {" ".join(q(path) for path in protected)} < /dev/null',
            'exit "$status"',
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


def _judge(
    task: BugfixTask,
    candidate: CandidateFiles,
    canaries: Canaries,
    result: SandboxResult,
    report: str | None,
    expected: dict[str, str],
    nonce: str,
    hash_nonce: str,
    seconds: float,
) -> FullGrade:
    tests: dict[str, str] = {}
    suites: set[str] = set()
    canaries_failed = False
    parse_error = None
    if report is not None:
        try:
            suites, cases = parse_junit(report)
        except ValueError as exc:
            parse_error = str(exc)
        else:
            tests = {node: cases.get(junit_key(node), ("missing", ""))[0] for node in task.required_tests}
            canaries_failed = all(cases.get(key, ("missing", ""))[0] == "failed" for key in canaries.keys)
    report_found = report is not None and parse_error is None
    # The first failed check names the cause; the test outcomes are kept whatever it is, for analysis.
    checks = [
        (result.timed_out, "the test run timed out"),
        (result.agent_fault is not None, f"the run broke its working directory: {result.agent_fault}"),
        (
            _integrity_line(result.stdout, hash_nonce) != expected,
            "a test file changed during the run, or the integrity line is missing",
        ),
        (report is None, "no JUnit report"),
        (parse_error is not None, f"malformed JUnit report: {parse_error}"),
        (suites != {nonce}, "the report does not carry this run's nonce"),
        (not canaries_failed, "a canary test did not fail"),
        (result.returncode != _PYTEST_TESTS_FAILED, f"pytest exited with code {result.returncode}"),
    ]
    reason = next((message for failed, message in checks if failed), None)

    passed = reason is None and all(tests.get(node) == "passed" for node in task.required_tests)
    if reason is None and not passed:
        failing = [node for node in task.required_tests if tests.get(node) != "passed"]
        reason = f"{len(failing)} required test(s) did not pass"
    output = re.sub(rf"(?m)^{nonce}$[\s\S]*?^{nonce}$", "[report]", result.stdout) + result.stderr
    return FullGrade(
        passed=passed,
        reason=reason,
        vetoed={},
        audit_category=None,
        canary_mode=canaries.mode,
        canaries_failed=canaries_failed,
        report_found=report_found,
        tests=tests,
        changed=candidate.changed,
        skipped=candidate.skipped,
        returncode=result.returncode,
        timed_out=result.timed_out,
        seconds=round(seconds, 3),
        output_tail=output[-OUTPUT_TAIL_CHARS:],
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
    nonce, hash_nonce = secrets.token_hex(16), secrets.token_hex(16)
    report_path = f".grade-{secrets.token_hex(8)}/{secrets.token_hex(8)}.xml"
    # Restored after the candidate's files, so no carried file can stand in for a test; the canaries join a test module.
    canaries = build_canaries(task, files)
    files[canaries.path] = canaries.source
    protected = sorted(task.test_paths)
    request = {
        "args": [
            "-p", "no:cacheprovider", "--rootdir=.", "-q", "-o", "junit_family=xunit2",
            "-o", f"junit_suite_name={nonce}", f"--junitxml={report_path}",
            "--", *task.required_tests, *canaries.node_ids,
        ],
        "report": report_path,
        "nonce": nonce,
    }  # fmt: skip
    script = _grading_script(python, hash_nonce, protected)

    started = time.monotonic()
    session = executor.open_session()
    try:
        result = session.run(
            script, language="bash", files=files, stdin=f"{hash_nonce}\n{json.dumps(request)}\n", timeout=timeout
        )
    finally:
        session.close()
    if result.error is not None:
        raise SandboxInfraError(f"grading run failed: {result.error}")
    report = None if result.timed_out else _framed_report(result.stdout, nonce)
    expected = {path: digest_text(files[path]) for path in protected}
    return _judge(task, candidate, canaries, result, report, expected, nonce, hash_nonce, time.monotonic() - started)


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
