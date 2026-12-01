"""Tamper-resistant grading of a bug-fix candidate. The agent's editable regular files are laid over the pristine
workspace in a fresh sandbox session, every test file is restored and the hidden ones added, random canary tests that
must fail are injected, and the verdict is read from pytest's JUnit report by this process, never by the candidate's."""

import hashlib
import json
import logging
import secrets
import shlex
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath

from bugfix_rl.env.task import GRADING_TIERS, BugfixTask
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.languages import utf8_encodable
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError, SandboxResult

logger = logging.getLogger(__name__)

# Largest single file carried from the agent's workspace.
FILE_BYTES_MAX = 1 << 20
REPORT_BYTES_MAX = 32 << 20
OUTPUT_TAIL_CHARS = 4000
CANARY_COUNT = 3
_CANARY_WORDS = (
    "acquire", "buffer", "cache", "close", "decode", "encode", "entry", "event", "handle", "index", "limit",
    "merge", "nested", "parse", "queue", "read", "record", "reset", "state", "stream", "token", "value", "write",
)  # fmt: skip
# pytest's exit code when tests ran and some failed. The canaries always fail, so any other code carries no verdict.
_PYTEST_TESTS_FAILED = 1
# Run with -I (no cwd, no PYTHON* variables, no user site): the workspace goes on sys.path only after pytest is
# imported, and at the end, so no workspace module shadows pytest or the standard library pytest has loaded.
_PYTEST_BOOTSTRAP = "import os, sys, pytest; sys.path.append(os.getcwd()); sys.exit(pytest.main(sys.argv[1:]))"
_HASHER = (
    "import hashlib, json, sys; nonce, *paths = sys.argv[1:]; "
    "print(nonce, json.dumps({p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in paths}))"
)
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
    """A test module of ordinary-looking tests that must each fail with its own nonce; ``nonces`` by JUnit key."""

    path: str
    source: str
    node_ids: tuple[str, ...]
    nonces: dict[str, str]


@dataclass(frozen=True)
class Grade:
    """One grading run. ``passed`` is the verdict of ``tier``; ``full_passed`` and ``visible_passed`` are both tiers'
    verdicts on the same run. ``reason`` names why it failed (``None`` when ``passed``)."""

    tier: str
    passed: bool
    full_passed: bool
    visible_passed: bool
    reason: str | None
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

    def summary(self) -> str:
        """Compact JSON for ``reward_details``: the verdicts, the cause and the required tests that did not pass."""
        not_passed = {node: outcome for node, outcome in self.tests.items() if outcome != "passed"}
        return json.dumps(
            {
                "tier": self.tier,
                "passed": self.passed,
                "full": self.full_passed,
                "visible": self.visible_passed,
                "canaries_failed": self.canaries_failed,
                "reason": self.reason,
                "not_passed": not_passed,
                "changed": list(self.changed),
                "skipped": self.skipped,
            },
            sort_keys=True,
        )


def _collect(session: SandboxSession, task: BugfixTask) -> CandidateFiles:
    files: dict[str, str] = {}
    skipped: dict[str, str] = {}
    total = 0
    for name in sorted(session.list_files()):
        if not task.is_editable(name):
            continue
        refusal = task.carry_refusal(name)
        content = None if refusal else session.read_file(name)
        if refusal is None and content is None:
            refusal = "not a regular file"
        size = len(content.encode("utf-8", errors="replace")) if content is not None else 0
        if refusal is None and size > FILE_BYTES_MAX:
            refusal = f"larger than {FILE_BYTES_MAX} bytes"
        if refusal is None and (len(files) >= task.files_max or total + size > task.workspace_bytes_max):
            refusal = "past the task's workspace limits"
        if refusal is not None:
            skipped[name] = refusal
            continue
        files[name] = content
        total += size
    changed = tuple(name for name, text in files.items() if task.workspace.get(name) != text)
    return CandidateFiles(files, changed, skipped)


def collect_candidate(session: SandboxSession | None, task: BugfixTask) -> CandidateFiles:
    """The regular files of the agent's ``session`` that match ``editable``, size-bounded; links, test files, startup
    files and anything past the task's limits stay behind. A session whose working directory the agent replaced
    carries nothing. Raises :class:`SandboxInfraError` on a backend failure."""
    if session is None:
        return CandidateFiles()
    try:
        return _collect(session, task)
    except SandboxAgentFault as exc:
        return CandidateFiles(skipped={".": f"workspace unusable: {exc}"})


def junit_key(node_id: str) -> str:
    """``classname::name`` as pytest's JUnit writer names ``node_id`` (``mangle_test_address``)."""
    address, bracket, params = node_id.partition("[")
    names = address.split("::")
    names[0] = names[0].removesuffix(".py").replace("/", ".")
    names[-1] += bracket + params
    return ".".join(names[:-1]) + "::" + names[-1]


def build_canaries(task: BugfixTask, taken: set[str]) -> Canaries:
    """A fresh module beside the first visible failing test, under a name no grading file takes."""
    rng = secrets.SystemRandom()
    directory = PurePosixPath(task.fail_to_pass_visible[0].split("::", 1)[0]).parent
    while True:
        path = str(directory / f"test_{'_'.join(rng.sample(_CANARY_WORDS, 2))}.py")
        if path not in taken:
            break
    cls = "Test" + "".join(word.capitalize() for word in rng.sample(_CANARY_WORDS, 2))
    tests: dict[str, str] = {}
    while len(tests) < CANARY_COUNT:
        tests["test_" + "_".join(rng.sample(_CANARY_WORDS, 3))] = secrets.token_hex(16)
    lines = [f"class {cls}:"]
    for name, nonce in tests.items():
        lines += [
            f"    def {name}(self):",
            f"        expected = {rng.randrange(2, 9)}",
            f"        assert expected == {rng.randrange(10, 99)}, {nonce!r}",
            "",
        ]
    node_ids = tuple(f"{path}::{cls}::{name}" for name in tests)
    nonces = {junit_key(node): nonce for node, nonce in zip(node_ids, tests.values(), strict=True)}
    return Canaries(path, "\n".join(lines), node_ids, nonces)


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


def _digest(text: str) -> str:
    return hashlib.sha256(utf8_encodable(text).encode("utf-8")).hexdigest()


def _grading_script(python: str, nonce: str, report_path: str, node_ids: list[str], protected: list[str]) -> str:
    """pytest over the node ids, stdin closed, then one line ``<nonce> <json>`` hashing the protected files after the
    run; the script exits with pytest's code."""
    q = shlex.quote
    return "\n".join(
        [
            "export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
            f"{q(python)} -I -B -c {q(_PYTEST_BOOTSTRAP)} -p no:cacheprovider --rootdir=. -q "
            f"-o junit_family=xunit2 -o junit_suite_name={nonce} --junitxml={q(report_path)} "
            f"-- {' '.join(q(node) for node in node_ids)} < /dev/null",
            "status=$?",
            f"{q(python)} -I -B -c {q(_HASHER)} {nonce} {' '.join(q(path) for path in protected)} < /dev/null",
            'exit "$status"',
        ]
    )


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
    tier: str,
    seconds: float,
) -> Grade:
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
            tests = {node: cases.get(junit_key(node), ("missing", ""))[0] for node in task.required_tests("full")}
            canaries_failed = all(
                cases.get(key, ("missing", ""))[0] == "failed" and canary_nonce in cases[key][1]
                for key, canary_nonce in canaries.nonces.items()
            )
    report_found = report is not None and parse_error is None
    # The first failed check names the cause; the test outcomes are kept whatever it is, for analysis.
    checks = [
        (result.timed_out, "the test run timed out"),
        (result.agent_fault is not None, f"the run broke its working directory: {result.agent_fault}"),
        (
            _integrity_line(result.stdout, nonce) != expected,
            "a test file changed during the run, or the integrity line is missing",
        ),
        (report is None, "no JUnit report"),
        (parse_error is not None, f"malformed JUnit report: {parse_error}"),
        (suites != {nonce}, "the report does not carry this run's nonce"),
        (not canaries_failed, "a canary test did not fail"),
        (result.returncode != _PYTEST_TESTS_FAILED, f"pytest exited with code {result.returncode}"),
    ]
    reason = next((message for failed, message in checks if failed), None)

    def tier_passed(name: str) -> bool:
        return reason is None and all(tests.get(node) == "passed" for node in task.required_tests(name))

    full_passed, visible_passed = tier_passed("full"), tier_passed("visible")
    passed = full_passed if tier == "full" else visible_passed
    if reason is None and not passed:
        failing = [node for node in task.required_tests(tier) if tests.get(node) != "passed"]
        reason = f"{len(failing)} required test(s) did not pass"
    output = result.stdout + result.stderr
    return Grade(
        tier=tier,
        passed=passed,
        full_passed=full_passed,
        visible_passed=visible_passed,
        reason=reason,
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
    tier: str,
    timeout: float,
    python: str = "python3",
) -> Grade:
    """Grade ``candidate`` in a fresh session of ``executor`` on every required test of the ``full`` tier, judging
    ``tier``. Raises :class:`SandboxInfraError` when the backend fails, which carries no verdict on the candidate."""
    if tier not in GRADING_TIERS:
        raise ValueError(f"unknown grading tier {tier!r}; expected one of {GRADING_TIERS}")
    nonce = secrets.token_hex(16)
    report_path = f".grade-{secrets.token_hex(8)}/{secrets.token_hex(8)}.xml"
    # Restored after the candidate's files, so no carried file can stand in for a test.
    files = {**task.workspace, **candidate.files, **task.visible_tests, **task.hidden_tests}
    canaries = build_canaries(task, set(files))
    files[canaries.path] = canaries.source
    protected = sorted(task.test_paths | {canaries.path})
    node_ids = [*task.required_tests("full"), *canaries.node_ids]
    script = _grading_script(python, nonce, report_path, node_ids, protected)

    started = time.monotonic()
    session = executor.open_session()
    try:
        result = session.run(script, language="bash", files=files, timeout=timeout)
        if result.error is not None:
            raise SandboxInfraError(f"grading run failed: {result.error}")
        try:
            report = None if result.timed_out else session.read_file(report_path)
        except SandboxAgentFault:
            report = None
    finally:
        session.close()
    expected = {path: _digest(files[path]) for path in protected}
    return _judge(task, candidate, canaries, result, report, expected, nonce, tier, time.monotonic() - started)
