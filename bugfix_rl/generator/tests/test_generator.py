"""CPU tests for the task generator: no network, no docker; a synthetic git repository stands in for upstream."""

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest

from bugfix_rl.generator import dedup, licenses, materialize, pool, project, split
from bugfix_rl.generator.candidates import find_candidates, is_fix_message
from bugfix_rl.generator.gitutil import Repo
from bugfix_rl.generator.prompt import build_prompt, leaks, normalize_output
from bugfix_rl.generator.runner import _parse, stage_runner
from bugfix_rl.generator.validate import validate

MIT = "Permission is hereby granted, free of charge, to any person obtaining a copy of this software"
COMMIT_MESSAGE = "Fix off-by-one in add when carrying the overflow flag (closes #7)"

PARENT_SRC = """def add(a, b):
    total = a + b
    return total + 1


def sub(a, b):
    return a - b
"""
FIX_SRC = """def add(a, b):
    total = a + b
    return total  # overflow carry handled by caller


def sub(a, b):
    return a - b
"""
PARENT_TEST = """from calc.core import add, sub


def test_sub():
    assert sub(3, 1) == 2
"""
FIX_TEST = """from calc.core import add, sub


def test_sub():
    assert sub(3, 1) == 2


def test_add_small():
    assert add(2, 2) == 4


def test_add_negative_operands_secret():
    assert add(-5, -7) == -12


class TestMore:
    def test_add_zero(self):
        assert add(0, 0) == 0
"""


class TrustedRunner:
    """Runs the sandbox job with this interpreter: only for the synthetic code these tests write."""

    def run(self, job_dir: Path, timeout: float) -> dict:
        stage_runner(job_dir)
        work = job_dir.parent / (job_dir.name + ".work")
        out = subprocess.run(
            [sys.executable, str(job_dir / "_runner" / "job.py"), str(job_dir), str(work)],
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


@pytest.fixture
def synthetic_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "upstream"
    (repo / "src" / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "LICENSE").write_text(f"MIT License\n\n{MIT}\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "calc"\ndependencies = []\n')
    (repo / "src" / "calc" / "__init__.py").write_text("")
    (repo / "src" / "calc" / "core.py").write_text(PARENT_SRC)
    (repo / "tests" / "test_core.py").write_text(PARENT_TEST)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial", date="2026-02-01T12:00:00+00:00")
    (repo / "src" / "calc" / "core.py").write_text(FIX_SRC)
    (repo / "tests" / "test_core.py").write_text(FIX_TEST)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", COMMIT_MESSAGE)
    return repo


ENTRY = {"repo": "example/calc", "slug": "calc", "package_paths": ["src/calc"], "pythonpath": "src"}


def _mint_one(repo_path: Path, work: Path) -> tuple[dict, dict]:
    repo = Repo(repo_path)
    cands, _ = find_candidates(repo, "example/calc", ["src/calc"], dt.date(2025, 9, 1), dt.date(2026, 11, 30))
    assert len(cands) == 1
    return validate(repo, ENTRY, cands[0], TrustedRunner(), work)


def test_synthetic_task_is_valid_and_never_leaks_the_fix(synthetic_repo: Path, tmp_path: Path):
    task, meta = _mint_one(synthetic_repo, tmp_path / "work")
    assert task["id"] == "calc-" + meta["fix_commit"][:8]
    tests = task["tests"]
    f2p = tests["fail_to_pass_visible"] + tests["fail_to_pass_hidden"]
    assert sorted(f2p) == [
        "tests/test_core.py::TestMore::test_add_zero",
        "tests/test_core.py::test_add_negative_operands_secret",
        "tests/test_core.py::test_add_small",
    ]
    assert "tests/test_core.py::test_sub" in tests["pass_to_pass"]
    assert tests["fail_to_pass_hidden"], "three failing functions must leave at least one hidden"
    prompt = task["prompt"]
    # Nothing from the commit, the fix or the fix's file names.
    for secret in (
        COMMIT_MESSAGE,
        "closes #7",
        "overflow carry handled by caller",
        "return total  #",
        "src/calc/core.py",
        "calc/core",
    ):
        assert secret not in prompt
    assert not leaks(prompt, meta["source_diff"], PARENT_SRC, "")
    # Hidden tests are in neither the prompt nor the workspace.
    for hidden in tests["fail_to_pass_hidden"]:
        name = hidden.split("::")[-1]
        assert name not in prompt
        assert all(name not in text for text in task["workspace"].values())
        assert name in tests["hidden"]["tests/test_core.py"]
    assert task["workspace"]["src/calc/core.py"] == PARENT_SRC
    assert meta["reference"] == {"src/calc/core.py": FIX_SRC}
    assert task["reference"] == {"src/calc/core.py": FIX_SRC}
    assert "pythonpath =\n    src" in task["workspace"]["pytest.ini"]
    assert task["editable"] == ["src/calc/**/*.py"]


def test_minting_is_deterministic(synthetic_repo: Path, tmp_path: Path):
    first = _mint_one(synthetic_repo, tmp_path / "w1")
    second = _mint_one(synthetic_repo, tmp_path / "w2")
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_leaks_flags_a_fix_line_in_the_prompt():
    diff = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-    return total + 1\n+    return total  # carry handled\n"
    clean = build_prompt(["tests/t.py::test_a"], "python -m pytest tests/t.py::test_a", "E   assert 5 == 4")
    assert leaks(clean, diff, "return total + 1", "") == []
    dirty = build_prompt(["tests/t.py::test_a"], "python -m pytest", "    return total  # carry handled")
    assert leaks(dirty, diff, "return total + 1", "") == ["return total  # carry handled"]


def test_output_keeps_test_frames_and_drops_library_frames():
    raw = (
        "F [100%]\n= FAILURES =\n_ test_add _\ntests/test_x.py:5: in test_add\n    assert add(2, 2) == 4\n"
        "src/calc/core.py:3: in add\n    return a + b + 1\nE   assert 5 == 4\n= 1 failed in 0.01s =\n"
    )
    out = normalize_output(raw)
    assert "tests/test_x.py:5" in out and "E   assert 5 == 4" in out
    assert "src/calc/core.py" not in out and "return a + b + 1" not in out


def test_remove_hidden_method_with_decorator():
    text = "import pytest\n\n\nclass T:\n    @pytest.mark.x\n    def test_a(self):\n        pass\n\n    def test_b(self):\n        pass\n"
    _, hidden, files = materialize.split_hidden("id", ["t.py::T::test_a", "t.py::T::test_b"], {"t.py": text})
    removed = hidden[0].split("::")[-1]
    assert f"def {removed}" not in files["t.py"]
    assert "@pytest.mark.x" not in files["t.py"] or removed == "test_b"


def _task(i: int, repo: str, when: str) -> dict:
    return {"id": f"{repo.split('/')[1]}-{i:08x}", "source": {"repo": repo, "committed_at": when}}


def test_split_is_disjoint_by_repo_and_time():
    tasks = [_task(i, f"o/r{i % 7}", f"2026-{1 + i % 10:02d}-15T00:00:00Z") for i in range(140)]
    doc = split.choose_split(tasks, dt.date(2026, 7, 1), eval_target=20, eval_max=40)
    split.check_disjoint(doc, tasks)
    assert doc["eval_ids"] and doc["train_ids"]
    assert not set(doc["eval_repos"]) & set(doc["train_repos"])
    assert doc["latest_train_fix"] < doc["earliest_eval_fix"]
    bad = {**doc, "train_ids": doc["train_ids"] + doc["eval_ids"][:1]}
    with pytest.raises(ValueError):
        split.check_disjoint(bad, tasks)


def test_dedup_catches_a_planted_near_duplicate():
    src = "--- a/m.py\n+++ b/m.py\n@@\n-    if key in self._cache:\n+    if key in self._cache and not self._expired(key):\n"
    tst = "+def test_expired_entry_is_refetched():\n+    c = Cache(ttl=1)\n+    c['a'] = 1\n+    clock.advance(2)\n+    assert 'a' not in c\n"
    prompt = build_prompt(
        ["tests/test_cache.py::test_expired_entry_is_refetched"], "python -m pytest", "E   assert 'a' not in c"
    )
    original = dedup.Item("train-1", "train", prompt, src, tst)
    planted = dedup.Item(
        "eval-1", "eval", prompt.replace("refetched", "reloaded"), src, tst.replace("refetched", "reloaded")
    )
    other = dedup.Item(
        "eval-2", "eval",
        build_prompt(["tests/test_url.py::test_quote"], "python -m pytest", "E   assert '%20' == '+'"),
        "+    return quote(s, safe='')\n", "+def test_quote():\n+    assert enc(' ') == '%20'\n",
    )  # fmt: skip
    pairs = dedup.compare([original], [planted, other])
    assert [(p["a"], p["b"]) for p in pairs] == [("train-1", "eval-1")]
    assert pairs[0]["exact"] == ["diff"]
    paraphrased = dedup.Item("eval-3", "eval", prompt, src.replace("_expired", "_is_expired"), tst)
    assert dedup.compare([original], [paraphrased])[0]["jaccard"] >= dedup.THRESHOLD


def test_license_and_marker_rules():
    assert licenses.classify(MIT) == "MIT"
    assert licenses.classify("Apache License\nVersion 2.0, January 2004") == "Apache-2.0"
    bsd = "Redistribution and use in source and binary forms ... this list of conditions and the following disclaimer"
    assert licenses.classify(bsd) == "BSD-2-Clause"
    assert licenses.classify(bsd + " Neither the name of the copyright holder") == "BSD-3-Clause"
    assert licenses.classify(MIT + "\nGNU GENERAL PUBLIC LICENSE") is None
    assert (
        project.required_deps(['typing-extensions>=4; python_version < "3.11"', 'colorama; sys_platform == "win32"'])
        == []
    )
    assert project.required_deps(["attrs>=22"]) == ["attrs"]
    assert is_fix_message("Fix crash when key is missing", "")
    assert not is_fix_message("feat: add a fix() helper", "")


def test_layout_helpers():
    assert (
        project.version_file('[tool.hatch.build.hooks.vcs]\nversion-file = "src/p/version.py"\n') == "src/p/version.py"
    )
    assert project.version_file('[tool.setuptools_scm]\nwrite_to = "p/_v.py"\n') == "p/_v.py"
    assert project.version_file('[project]\nname = "p"\n') is None
    assert project.in_test_dir("tests/helpers.py") and not project.in_test_dir("markdown/test_tools.py")
    assert project.is_test_path("tests/data/x.txt") and project.is_test_module("tests/test_a.py")


def test_record_loads_through_the_env_task_loader(synthetic_repo: Path, tmp_path: Path):
    env_task = pytest.importorskip("bugfix_rl.env.task", reason="needs the Halo image (torch)")
    record, _ = _mint_one(synthetic_repo, tmp_path / "work")
    task = env_task.BugfixTask.from_record(json.dumps(record))
    assert task.reference_files == {"src/calc/core.py": FIX_SRC}
    assert all(task.is_editable(p) and task.carry_refusal(p) is None for p in task.reference_files)
    for hidden in task.fail_to_pass_hidden:
        assert all(hidden.split("::")[-1] not in text for text in task.agent_files().values())


ROWS_TEST = """import pytest

from calc.core import add


@pytest.mark.parametrize(
    "a, b, out",
    [
        (1, 1, 2),
        (2, 2, 4),
        (5, 7, 12),
        (0, 0, 0),
    ],
    ids=["one", "two", "five", "zero"],
)
def test_add_rows(a, b, out):
    assert add(a, b) == out
"""


def test_row_split_hides_parametrized_rows():
    collected = [f"tests/test_rows.py::test_add_rows[{i}]" for i in ("one", "two", "five", "zero")]
    split = materialize.split_rows("calc-1", collected, {"tests/test_rows.py": ROWS_TEST}, collected)
    assert split is not None
    visible, hidden, files = split
    assert len(visible) == 2 and len(hidden) == 2 and not set(visible) & set(hidden)
    text = files["tests/test_rows.py"]
    for node in hidden:
        row = node.split("[")[1].rstrip("]")
        assert f'"{row}"' not in text
    for node in visible:
        assert f'"{node.split("[")[1].rstrip("]")}"' in text
    # Not parametrized, or stacked parametrize decorators: no row split.
    assert (
        materialize.split_rows("calc-1", ["t.py::test_a", "t.py::test_b"], {"t.py": "def test_a(): pass\n"}, [])
        is None
    )


def test_synthetic_row_task_gets_hidden_rows(tmp_path: Path):
    repo = tmp_path / "upstream"
    (repo / "src" / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "LICENSE").write_text(f"MIT License\n\n{MIT}\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "calc"\ndependencies = []\n')
    (repo / "src" / "calc" / "__init__.py").write_text("")
    (repo / "src" / "calc" / "core.py").write_text(PARENT_SRC)
    (repo / "tests" / "test_core.py").write_text(PARENT_TEST)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial", date="2026-02-01T12:00:00+00:00")
    (repo / "src" / "calc" / "core.py").write_text(FIX_SRC)
    (repo / "tests" / "test_rows.py").write_text(ROWS_TEST)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", COMMIT_MESSAGE)
    task, meta = _mint_one(repo, tmp_path / "work")
    assert task["has_hidden_f2p"] and meta["hidden_split"] == "rows"
    hidden = task["tests"]["fail_to_pass_hidden"]
    assert hidden and task["tests"]["hidden"]["tests/test_rows.py"] == ROWS_TEST
    for node in hidden:
        row = node.split("[")[1].rstrip("]")
        assert f'"{row}"' not in task["workspace"]["tests/test_rows.py"]
        assert row not in task["prompt"].split("Output")[0]


def test_stdlib_named_packages_are_refused():
    assert pool.stdlib_collisions(["src/json", "calc"]) == {"json"}
    assert pool.stdlib_collisions(["imghdr.py"]) == {"imghdr"}
    assert not pool.stdlib_collisions(["src/calc", "markdown"])
