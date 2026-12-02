"""Reference-derived ("oracle") hidden tests and the record checks of the task generator.

No network and no docker: a synthetic git repository stands in for upstream and the sandbox job runs with this
interpreter (the code is the tests' own)."""

import ast
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest

from bugfix_rl.generator import oracle, records
from bugfix_rl.generator.candidates import find_candidates
from bugfix_rl.generator.gitutil import Repo
from bugfix_rl.generator.materialize import Skip
from bugfix_rl.generator.runner import _parse, stage_runner
from bugfix_rl.generator.validate import validate

MIT = "Permission is hereby granted, free of charge, to any person obtaining a copy of this software"
MESSAGE = "Fix off-by-one in add when carrying the overflow flag (closes #7)"
PARENT_SRC = "def add(a, b):\n    total = a + b\n    return total + 1\n\n\ndef label(n):\n    return 'n=' + str(n)\n"
FIX_SRC = "def add(a, b):\n    total = a + b\n    return total\n\n\ndef label(n):\n    return 'n=' + str(n)\n"
BASE_TEST = "from calc.core import add, label\n\n\ndef test_label():\n    assert label(3) == 'n=3'\n"


class TrustedRunner:
    """Runs the sandbox scripts with this interpreter: only for the synthetic code these tests write."""

    def run(self, job_dir: Path, timeout: float, script: str = "job.py") -> dict:
        stage_runner(job_dir)
        work = job_dir.parent / (job_dir.name + ".work")
        out = subprocess.run(
            [sys.executable, str(job_dir / "_runner" / script), str(job_dir), str(work)],
            capture_output=True,
            timeout=timeout,
            check=True,
        )
        return _parse(out.stdout)


def _git(repo: Path, *args: str, date: str = "2026-03-01T12:00:00+00:00") -> None:
    env = {
        "GIT_AUTHOR_NAME": "a",
        "GIT_AUTHOR_EMAIL": "a@example.invalid",
        "GIT_COMMITTER_NAME": "a",
        "GIT_COMMITTER_EMAIL": "a@example.invalid",
        "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_DATE": date,
        "HOME": str(repo),
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    }
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def _mint(tmp_path: Path, fix_test: str) -> tuple[dict, dict]:
    repo = tmp_path / "upstream"
    (repo / "src" / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "LICENSE").write_text(f"MIT License\n\n{MIT}\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "calc"\ndependencies = []\n')
    (repo / "src" / "calc" / "__init__.py").write_text("")
    (repo / "src" / "calc" / "core.py").write_text(PARENT_SRC)
    (repo / "tests" / "test_core.py").write_text(BASE_TEST)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial", date="2026-02-01T12:00:00+00:00")
    (repo / "src" / "calc" / "core.py").write_text(FIX_SRC)
    (repo / "tests" / "test_core.py").write_text(fix_test)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", MESSAGE)
    r = Repo(repo)
    cands, _ = find_candidates(r, "example/calc", ["src/calc"], dt.date(2025, 9, 1), dt.date(2026, 11, 30))
    entry = {"repo": "example/calc", "slug": "calc", "package_paths": ["src/calc"], "pythonpath": "src"}
    return validate(r, entry, cands[0], TrustedRunner(), tmp_path / "work")


ONE_TEST = (
    BASE_TEST
    + "\n\ndef test_add():\n    x = add(2, 2)\n    assert x == 4, 'sum of 2 and 2'\n    assert label(7) == 'n=7'\n"
)
PARAM_TEST = BASE_TEST + (
    "\n\nimport pytest\n\n\n@pytest.mark.parametrize('a, b, out', [(1, 2, 3)])\n"
    "def test_add_rows(a, b, out):\n    assert add(a, b) == out\n"
)
LOOP_TEST = BASE_TEST + (
    "\n\ndef test_add_many():\n    for a, b, out in [(1, 2, 3), (4, 4, 8)]:\n        assert add(a, b) == out\n"
)
CLASS_TEST = BASE_TEST + "\n\nclass TestAdd:\n    def test_add(self):\n        assert add(10, 5) == 15\n"


def test_single_test_task_gets_oracle_tests_that_fail_before_and_pass_after(tmp_path: Path):
    task, meta = _mint(tmp_path, ONE_TEST)
    assert not task["tests"]["fail_to_pass_hidden"] and task["tests"]["fail_to_pass_visible"] == [
        "tests/test_core.py::test_add"
    ]
    out, out_meta = oracle.derive(task, meta, TrustedRunner(), tmp_path / "oracle")
    hidden = out["tests"]["fail_to_pass_hidden"]
    assert oracle.ORACLE_MIN <= len(hidden) <= oracle.ORACLE_MAX
    assert out["tests"]["hidden_source"] == "oracle" and out["has_hidden_f2p"]
    text = out["tests"]["hidden"]["tests/test_core.py"]
    assert text.startswith(task["tests"]["visible"]["tests/test_core.py"].rstrip("\n"))
    # The oracle tests assert plain values computed by the reference at changed inputs, never the visible ones.
    tree = ast.parse(text)
    names = {n.split("::")[-1] for n in hidden}
    fns = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert len(fns) == len(hidden)
    for fn in fns:
        src = ast.unparse(fn)
        assert "add(2, 2)" not in src and "_bugfix_oracle" not in src
    # Hidden tests never reach the agent.
    assert "_oracle" not in json.dumps(out["workspace"]) + json.dumps(out["tests"]["visible"]) + out["prompt"]
    assert out_meta["oracle"]["tests"] and all(
        t["from"] == "tests/test_core.py::test_add" for t in out_meta["oracle"]["tests"]
    )


def test_oracle_methods_stay_in_their_class(tmp_path: Path):
    task, meta = _mint(tmp_path, CLASS_TEST)
    out, _ = oracle.derive(task, meta, TrustedRunner(), tmp_path / "oracle")
    assert all(
        n.startswith("tests/test_core.py::TestAdd::test_add_oracle") for n in out["tests"]["fail_to_pass_hidden"]
    )


def test_parametrized_failing_row_is_bound_and_varied(tmp_path: Path):
    task, meta = _mint(tmp_path, PARAM_TEST)
    out, out_meta = oracle.derive(task, meta, TrustedRunner(), tmp_path / "oracle")
    hidden = out["tests"]["fail_to_pass_hidden"]
    assert len(hidden) >= oracle.ORACLE_MIN and all("[" not in n for n in hidden)
    tree = ast.parse(out["tests"]["hidden"]["tests/test_core.py"])
    fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == hidden[0].split("::")[-1])
    assert not fn.decorator_list and not fn.args.args


def test_loop_asserts_compare_in_order(tmp_path: Path):
    task, meta = _mint(tmp_path, LOOP_TEST)
    out, _ = oracle.derive(task, meta, TrustedRunner(), tmp_path / "oracle")
    text = out["tests"]["hidden"]["tests/test_core.py"]
    assert "_oracle_expected_0 = [" in text and "assert _oracle_expected_0 == []" in text


def test_input_constants_skip_expectations_messages_and_patterns():
    fn = ast.parse(
        "def test_x():\n"
        "    '''doc'''\n"
        "    v = parse('in1', strict=True)\n"
        "    assert render(v, 'in2') == 'expected', 'message'\n"
        "    assert 'needle' in render(v, 'in3')\n"
        "    with pytest.raises(ValueError, match='pattern'):\n"
        "        parse('in4')\n"
    ).body[0]
    values = [c.value for c in oracle.input_constants(fn)]
    assert values == ["in1", True, "in2", "in3", "in4"]
    # A name read only as an expectation holds an expected value, whichever side of == it is on.
    fn = ast.parse(
        "def test_y():\n"
        "    expected = 'out'\n"
        "    want = 'w'\n"
        "    arg = 'in'\n"
        "    assert expected == f(arg)\n"
        "    assert want in g(arg, 'in2')\n"
    ).body[0]
    assert [c.value for c in oracle.input_constants(fn)] == ["in", "in2"]
    sites, _ = oracle._sites(fn)
    assert ast.unparse(sites[0].actual) == "f(arg)"


def test_perturb_keeps_the_type_and_changes_the_value():
    for v in (0, 7, -3, "abc", "", b"xy", True, 1.5):
        alts = oracle.perturb(v)
        assert alts and all(type(a) is type(v) and a != v for a in alts)


def _rec(status, sites):
    return {"status": status, "sites": {i: [v] for i, v in sites.items()}}


def lit(v):
    return {"kind": "lit", "v": repr(v)}


def test_selection_rules():
    # k=0 is the unchanged visible test: parent gives 5, reference 4 at site 0; site 1 agrees.
    parent = {0: _rec("ok", {0: lit(5), 1: lit("n=7")})}
    ref = {0: _rec("ok", {0: lit(4), 1: lit("n=7")})}
    cases = {
        1: (_rec("ok", {0: lit(6), 1: lit("n=7")}), _rec("ok", {0: lit(5), 1: lit("n=7")})),  # keep
        2: (_rec("ok", {0: lit(5), 1: lit("n=7")}), _rec("ok", {0: lit(4), 1: lit("n=7")})),  # same as visible
        3: (_rec("ok", {0: lit(6), 1: lit("n=8")}), _rec("ok", {0: lit(5), 1: lit("n=9")})),  # other assert differs
        4: (_rec("ok", {0: lit(6), 1: lit("n=7")}), _rec("raises ValueError", {0: lit(5)})),  # reference raises
        5: (_rec("ok", {0: lit(6), 1: lit("n=7")}), _rec("ok", {0: lit(6), 1: lit("n=7")})),  # no difference
        6: (_rec("raises KeyError", {}), _rec("ok", {0: lit(5), 1: lit("n=7")})),  # parent fails differently
    }
    for k, (p, r) in cases.items():
        parent[k], ref[k] = p, r
    runs_p = [json.loads(json.dumps(parent)) for _ in range(3)]
    runs_r = [json.loads(json.dumps(ref)) for _ in range(3)]
    runs_p = [{int(k): v for k, v in r.items()} for r in runs_p]
    runs_r = [{int(k): v for k, v in r.items()} for r in runs_r]
    keep, why = oracle.select_variants(runs_p, runs_r, dict.fromkeys(range(7), 2), dict.fromkeys(range(7), 0))
    assert keep == [1]
    assert why[2] == "expected values equal the visible test's"
    assert why[3] == "differs at an assert the visible test does not fail on"
    assert why[4] == "reference raises"
    assert why[5] == "parent and reference agree"
    assert why[6] == "the parent fails differently from the visible test"
    # A change that only reaches a bare-name or bool assert, or comes back unchanged, does not count.
    keep, why = oracle.select_variants(
        runs_p, runs_r, dict.fromkeys(range(7), 2), dict.fromkeys(range(7), 0), {1: {1}}, {1: 5}
    )
    assert keep == [] and why[1] == "expected values equal the visible test's"
    keep, why = oracle.select_variants(
        runs_p, runs_r, dict.fromkeys(range(7), 2), dict.fromkeys(range(7), 0), {1: {0}}, {1: 5}
    )
    assert keep == [] and why[1] == "the asserted value is the changed literal itself"
    # The parent raises before any assert; a literal changed inside the first assert (a lookup on the result)
    # never reaches the failing computation.
    for runs in (runs_p,):
        for r in runs:
            r[0] = _rec("raises KeyError", {})
            r[1] = _rec("raises KeyError", {})
    runs_r[1] = {**runs_r[1], 1: _rec("ok", {0: lit(5), 1: lit("n=7")})}
    keep, why = oracle.select_variants(runs_p, runs_r, {0: 2, 1: 2}, {0: 0, 1: 0}, None, None, {1: [False, False]})
    assert keep == [] and why[1] == "the changed literal comes after the point where the parent fails"
    keep, _ = oracle.select_variants(runs_p, runs_r, {0: 2, 1: 2}, {0: 0, 1: 0}, None, None, {1: [True, True]})
    assert keep == [1]
    # A value that changes between runs is flaky.
    runs_r[1] = {**runs_r[1], 1: _rec("ok", {0: lit(99), 1: lit("n=7")})}
    keep, why = oracle.select_variants(runs_p, runs_r, dict.fromkeys(range(7), 2), dict.fromkeys(range(7), 0))
    assert 1 not in keep and why[1] == "flaky or missing"


def test_too_few_oracle_tests_is_a_skip(tmp_path: Path):
    # The visible test has no input literal to vary.
    test = BASE_TEST + "\n\nTWO = 2\n\n\ndef test_add():\n    assert add(TWO, TWO) == 4\n"
    task, meta = _mint(tmp_path, test)
    with pytest.raises(Skip, match="oracle"):
        oracle.derive(task, meta, TrustedRunner(), tmp_path / "oracle")


def test_records_without_a_reference_are_refused(tmp_path: Path):
    task, _ = _mint(tmp_path, ONE_TEST)
    records.label_hidden_source(task)
    assert "hidden_source" not in task["tests"]  # no hidden fail-to-pass test: the field stays absent
    records.check_record(task)
    upstream = {
        **task,
        "tests": {**task["tests"], "fail_to_pass_hidden": ["tests/test_core.py::test_x"]},
        "has_hidden_f2p": True,
    }
    with pytest.raises(ValueError, match="hidden_source"):
        records.check_record(upstream)
    records.check_record(records.label_hidden_source(upstream))
    assert upstream["tests"]["hidden_source"] == "upstream"
    for bad in ({**task, "reference": {}}, {k: v for k, v in task.items() if k != "reference"}):
        with pytest.raises(ValueError, match="reference"):
            records.check_record(bad)
    with pytest.raises(ValueError, match="hidden_source"):
        records.check_record({**task, "tests": {**task["tests"], "hidden_source": "made-up"}})


def test_indices_into_results_are_not_inputs():
    # Changing lines[0] -> lines[1] or cmd[i + 1] -> cmd[i + 2] picks another part of the same output: a hardcode of
    # the visible answer would still pass, so those literals are never varied.
    fn = ast.parse(
        "def test_z():\n"
        "    lines = render('in1').splitlines()\n"
        "    assert lines[0] == 'a'\n"
        "    cmd = build(['x', 'in2'])\n"
        "    i = cmd.index('--flag')\n"
        "    assert cmd[i + 1] == 'v'\n"
        "    assert table['key'] == 3\n"
    ).body[0]
    # '--flag' only feeds the index, so it is not an input either.
    assert [c.value for c in oracle.input_constants(fn)] == ["in1", "x", "in2"]


def test_a_change_that_repeats_a_visible_call_is_not_a_variant():
    fn = ast.parse(
        "def test_r():\n"
        "    assert render(d, use_ascii=False) == 'u'\n"
        "    assert render(d, use_ascii=True) == 'a'\n"
        "    x = 'p'\n"
        "    y = 'q'\n"
        "    assert f(x) + f(y) == 'pq'\n"
    ).body[0]
    consts = oracle.input_constants(fn)
    assert [c.value for c in consts] == [False, True, "p", "q"]
    assert oracle.repeats_visible_input(fn, 1, False)  # use_ascii=True -> False is the first call again
    assert oracle.repeats_visible_input(fn, 2, "q")  # x = 'q' is y's input again
    assert not oracle.repeats_visible_input(fn, 2, "r")
    target = oracle.Target("t.py::test_r", "t.py", ["test_r"], "", fn, 0)
    plans = oracle._plans(target, __import__("random").Random(0))
    # A repeat the text cannot show (a default argument spelled out) is caught on the values: the copy's new values
    # are ones the visible test already computes.
    parent = {0: _rec("raises KeyError", {}), 1: _rec("raises KeyError", {})}
    ref = {0: _rec("ok", {0: lit("u"), 1: lit("a")}), 1: _rec("ok", {0: lit("u"), 1: lit("u")})}
    keep, why = oracle.select_variants([parent] * 3, [ref] * 3, {0: 2, 1: 2}, {0: 0, 1: 0})
    assert keep == [] and why[1] == "the new values already occur in the visible test"
    assert (1, False) not in plans and (0, True) not in plans and (2, "q") not in plans and (3, "p") not in plans
