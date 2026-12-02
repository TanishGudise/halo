"""Time bounds of the fresh-item run: a slow candidate is skipped by mint, a slow task is dropped by verify_canaries,
and a total deadline stops verify_canaries keeping what it wrote."""

import datetime as dt
import json
import threading
import time
from pathlib import Path

import pytest

from bugfix_rl.generator import mint as mintmod
from bugfix_rl.generator import runner as runnermod
from bugfix_rl.generator.__main__ import build_parser
from bugfix_rl.generator.candidates import Candidate


def test_abort_kills_a_running_job_and_refuses_later_ones(tmp_path: Path):
    job = tmp_path / "calc-1234abcd-a"
    out: dict = {}

    def go():
        t0 = time.monotonic()
        try:
            runnermod._run_group(["sleep", "30"], timeout=60, job_dir=job)
        except runnermod.RunnerError as exc:
            out["error"] = str(exc)
        out["seconds"] = time.monotonic() - t0

    th = threading.Thread(target=go)
    th.start()
    for _ in range(100):
        if runnermod._ACTIVE:
            break
        time.sleep(0.02)
    assert runnermod.abort("calc-1234abcd-") == 1
    th.join(10)
    assert out["seconds"] < 10 and "error" in out
    with pytest.raises(runnermod.RunnerError, match="aborted"):
        runnermod._run_group(["true"], timeout=10, job_dir=tmp_path / "calc-1234abcd-oracle-probe")
    runnermod._run_group(["true"], timeout=10, job_dir=tmp_path / "other-00000000-a")


class _Runner:
    def describe(self) -> dict:
        return {"runner": "fake"}


def test_mint_skips_a_candidate_over_the_time_limit(tmp_path: Path, monkeypatch):
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"repos": [{"repo": "o/calc", "slug": "calc", "package_paths": ["calc"]}]}))
    when = dt.datetime(2026, 3, 1, tzinfo=dt.UTC)
    cands = [
        Candidate("o/calc", f"{i:040x}", "0" * 40, when, ("calc/a.py",), ("tests/t.py",), None, None)
        for i in (1, 2, 3)
    ]
    slow = cands[1].sha  # Candidates are taken in order_key order; which one is slow does not matter.
    monkeypatch.setattr(mintmod, "_clone_all", lambda entries, cache, since, workers: {"o/calc": object()})
    monkeypatch.setattr(mintmod, "find_candidates", lambda *a, **k: (list(cands), {}))

    def fake_one(repo, entry, cand, runner, cache, version, keep_no_hidden):
        if cand.sha == slow:
            time.sleep(1.5)
        return None, None, "no test fails before and passes after"

    monkeypatch.setattr(mintmod, "_mint_one", fake_one)
    report = mintmod.mint(
        pool, dt.date(2025, 9, 1), dt.date(2026, 11, 30), tmp_path / "out", tmp_path / "cache", _Runner(),
        None, None, 3, candidate_timeout=0.3,
    )  # fmt: skip
    assert report["skips"] == {"no test fails before and passes after": 2, "over the per-candidate time limit": 1}
    assert report["candidates_tried"] == 3


def _fixture_record() -> dict:
    # Imported here: the fixtures load the env package (torch), which the generator-only tests do not need.
    from tests.cpu.bugfix_rl.fixture_tasks import FIXTURE_TASKS  # noqa: PLC0415

    return json.loads(json.dumps(FIXTURE_TASKS[0]))


def test_verify_canaries_drops_a_task_over_its_time_limit(monkeypatch):
    vc = pytest.importorskip("bugfix_rl.env.verify_canaries")

    def slow_run(*args, **kwargs):
        time.sleep(0.3)
        return {}

    monkeypatch.setattr(vc, "run_node_ids", slow_run)
    t0 = time.monotonic()
    verified, summary = vc.verify_record(_fixture_record(), None, task_timeout=0.1)
    assert verified is None and summary["dropped"] == vc.DROP_TASK_TIMEOUT
    assert time.monotonic() - t0 < 2


def test_verify_canaries_deadline_stops_and_keeps_what_it_wrote(tmp_path: Path, monkeypatch):
    vc = pytest.importorskip("bugfix_rl.env.verify_canaries")

    class _Executor:
        def close(self):
            pass

    monkeypatch.setattr(vc, "build_bugfix_sandbox", lambda backend=None: _Executor())
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps(_fixture_record()) + "\n" for _ in range(3)))
    out = tmp_path / "verified.jsonl"
    proc_out = []
    monkeypatch.setattr("builtins.print", lambda line: proc_out.append(line))
    assert vc.main([str(tasks), "--out", str(out), "--deadline", "0"]) == 0
    assert out.read_text() == ""
    assert json.loads(proc_out[-1])["not_run_after_deadline"] == 3


def test_candidate_timeout_flag_reaches_mint():
    args = build_parser().parse_args(["mint", "--out", "o", "--cache", "c"])
    assert args.candidate_timeout == mintmod.CANDIDATE_TIMEOUT


def test_verify_canaries_time_limit_covers_work_outside_the_sandbox(monkeypatch):
    vc = pytest.importorskip("bugfix_rl.env.verify_canaries")
    monkeypatch.setattr(vc, "run_node_ids", lambda *a, **k: None)

    def busy(*args, **kwargs):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            pass
        return []

    monkeypatch.setattr(vc, "_verify_record", busy)
    t0 = time.monotonic()
    verified, summary = vc.verify_record(_fixture_record(), None, task_timeout=0.2)
    assert verified is None and summary["dropped"] == vc.DROP_TASK_TIMEOUT
    assert time.monotonic() - t0 < 2
