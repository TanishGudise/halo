"""Pytest plugin loaded inside the sandbox: writes one outcome per test node id to ``$BUGFIX_REPORT``.

Standard library and pytest only; it runs under the upstream project's interpreter setup.
"""

import json
import os

_outcomes: dict[str, str] = {}
_collect_errors: list[str] = []


def _merge(nodeid: str, outcome: str) -> None:
    rank = {"passed": 0, "skipped": 1, "failed": 2}
    if rank[outcome] >= rank.get(_outcomes.get(nodeid, "passed"), 0):
        _outcomes[nodeid] = outcome


def pytest_runtest_logreport(report):
    if hasattr(report, "wasxfail"):
        # An expected failure, or a non-strict unexpected pass: neither can prove a fix.
        _merge(report.nodeid, "skipped")
        return
    if report.failed:
        _merge(report.nodeid, "failed")
    elif report.skipped:
        _merge(report.nodeid, "skipped")
    else:
        _outcomes.setdefault(report.nodeid, "passed")


def pytest_collectreport(report):
    if report.failed:
        _collect_errors.append(report.nodeid or "<session>")


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("BUGFIX_REPORT")
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"outcomes": _outcomes, "collect_errors": _collect_errors, "exitstatus": int(exitstatus)}, fh)
