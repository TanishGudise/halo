"""Build the file layouts of a task: workspace, visible and hidden tests, and the reference fix.

Every layout is a ``{path: text}`` map. Validation runs on exactly these maps, so a file the tests need
but the task left out shows up as a failed validation, never as a broken task.
"""

import ast
import dataclasses
import hashlib
import math
import posixpath
import re

from bugfix_rl.generator import project
from bugfix_rl.generator.candidates import Candidate
from bugfix_rl.generator.gitutil import Repo

WORKSPACE_BYTES_MAX = 2_000_000
FILES_MAX = 400
SUPPORT_FILE_BYTES_MAX = 256_000


class Skip(Exception):
    """The candidate cannot become a task; the message says why, ``detail`` shows the evidence."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.detail = detail


@dataclasses.dataclass
class Trees:
    """Text of the files a candidate's layouts draw from, at the parent and the fix commit."""

    package_parent: dict[str, str]
    package_fix: dict[str, str]
    config: dict[str, str]
    tests: dict[str, str]
    touched_modules: list[str]
    synthesized: list[str] = dataclasses.field(default_factory=list)


def _decode(blob: bytes) -> str | None:
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return None if "\x00" in text else text


def _read_texts(repo: Repo, tree: dict, paths: list[str]) -> dict[str, str]:
    entries = {p: tree[p] for p in paths if p in tree and tree[p].mode != "120000"}
    blobs = repo.read_blobs([e.oid for e in entries.values()])
    out = {}
    for p, e in entries.items():
        text = _decode(blobs[e.oid])
        if text is not None:
            out[p] = text
    return out


def _ancestors(path: str) -> list[str]:
    parts = path.split("/")[:-1]
    return ["/".join(parts[:i]) for i in range(len(parts), 0, -1)]


def support_paths(fix_tree: dict, touched: list[str], only_py: bool) -> list[str]:
    """Test support files at the fix: conftest / __init__ above each touched test, helpers beside it."""
    chosen = set()
    test_dirs = {posixpath.dirname(t) for t in touched}
    for d in test_dirs:
        for anc in [*_ancestors(d + "/x"), ""]:
            for name in ("conftest.py", "__init__.py"):
                p = f"{anc}/{name}" if anc else name
                if p in fix_tree:
                    chosen.add(p)
            if anc and any(part in project.TEST_DIR_NAMES for part in anc.split("/")):
                for p in fix_tree:
                    if posixpath.dirname(p) == anc and p.endswith(".py") and not project.is_test_module(p):
                        chosen.add(p)
    # Python helpers anywhere under the test root of a touched test (tests/utils/, tests/helpers.py, ...).
    roots = set()
    for t in touched:
        parts = t.split("/")[:-1]
        for i, part in enumerate(parts):
            if part in project.TEST_DIR_NAMES:
                roots.add("/".join(parts[: i + 1]))
                break
    for p, e in fix_tree.items():
        helper = p.endswith(".py") and not project.is_test_module(p) and e.mode != "120000"
        if helper and e.size <= SUPPORT_FILE_BYTES_MAX and any(p.startswith(r + "/") for r in roots):
            chosen.add(p)
    nested = [d for d in test_dirs if d]
    for p, e in fix_tree.items():
        if p in chosen or e.size > SUPPORT_FILE_BYTES_MAX or e.mode == "120000":
            continue
        if project.is_test_module(p) or (only_py and not p.endswith(".py")):
            continue
        if any(p.startswith(d + "/") for d in nested):
            chosen.add(p)
    return sorted(chosen)


def load_trees(repo: Repo, cand: Candidate, package_paths: list[str], pythonpath: str = ".") -> Trees:
    parent_tree, fix_tree = repo.ls_tree(cand.parent), repo.ls_tree(cand.sha)
    pkg_parent = [p for p in parent_tree if project.under(p, package_paths) and not project.in_test_dir(p)]
    if not pkg_parent:
        raise Skip("package path missing at the parent")
    pkg_fix = [p for p in fix_tree if project.under(p, package_paths) and not project.in_test_dir(p)]
    package_parent = _read_texts(repo, parent_tree, pkg_parent)
    package_fix = _read_texts(repo, fix_tree, pkg_fix)
    config = _read_texts(repo, fix_tree, [p for p in project.PYTEST_CONFIG_FILES if p in fix_tree])
    synthesized = []
    vfile = project.version_file(config.get("pyproject.toml"))
    if vfile and project.under(vfile, package_paths) and vfile not in parent_tree and vfile not in fix_tree:
        # Written by the build backend from git tags in a real install; a fixed stub stands in for it.
        package_parent[vfile] = package_fix[vfile] = project.VERSION_STUB
        synthesized.append(vfile)
    # The graders' fixed pytest invocation reads only the task's files; this makes it run the project's tests.
    config["pytest.ini"] = project.generated_pytest_ini(config, pythonpath)
    synthesized.append("pytest.ini")
    for p in cand.source_files:
        if p in fix_tree and p not in package_fix:
            raise Skip("source file is not UTF-8 text")
    touched = [p for p in cand.test_files if p in fix_tree]
    touched_modules = [p for p in touched if project.is_test_module(p)]
    tests: dict[str, str] = {}
    for only_py in (False, True):
        wanted = sorted(set(touched) | set(support_paths(fix_tree, touched, only_py)))
        tests = _read_texts(repo, fix_tree, wanted)
        size = sum(len(t.encode()) for t in [*package_parent.values(), *config.values(), *tests.values()])
        if size <= WORKSPACE_BYTES_MAX and len(package_parent) + len(config) + len(tests) <= FILES_MAX:
            break
    else:
        raise Skip("workspace over the size limits")
    missing = [p for p in touched_modules if p not in tests]
    if missing:
        raise Skip("touched test module is not UTF-8 text")
    return Trees(package_parent, package_fix, config, tests, touched_modules, synthesized)


def unit_of(nodeid: str) -> str:
    """The test function a node id belongs to: the id without its parametrization."""
    return re.sub(r"\[.*\]$", "", nodeid)


def _find_defs(body: list[ast.stmt], path: list[str]) -> list[ast.stmt]:
    """The function definitions at qualified name ``path`` (``["TestA", "test_b"]``) in ``body``."""
    hits = [
        n for n in body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and n.name == path[0]
    ]
    if len(path) == 1:
        return [n for n in hits if not isinstance(n, ast.ClassDef)]
    return [h for c in hits if isinstance(c, ast.ClassDef) for h in _find_defs(c.body, path[1:])]


def _remove_defs(text: str, qualnames: list[list[str]]) -> str | None:
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    cut: list[tuple[int, int]] = []
    emptied: list[ast.ClassDef] = []

    for qn in qualnames:
        nodes = _find_defs(tree.body, qn)
        if not nodes:
            return None
        for n in nodes:
            start = min([n.lineno, *[d.lineno for d in n.decorator_list]])
            cut.append((start, n.end_lineno))
    removed = {i for a, b in cut for i in range(a, b + 1)}
    for cls in ast.walk(tree):
        if (
            isinstance(cls, ast.ClassDef)
            and cls.body
            and all(
                set(range(min([s.lineno, *[d.lineno for d in getattr(s, "decorator_list", [])]]), s.end_lineno + 1))
                <= removed
                for s in cls.body
            )
        ):
            emptied.append(cls)
    out = []
    for i, line in enumerate(lines, start=1):
        if i in removed:
            for cls in emptied:
                if i == cls.body[0].lineno:
                    indent = re.match(r"\s*", lines[cls.body[0].lineno - 1]).group(0)
                    out.append(f"{indent}pass\n")
            continue
        out.append(line)
    new = "".join(out)
    try:
        ast.parse(new)
    except SyntaxError:
        return None
    return new


def split_hidden(task_id: str, f2p: list[str], tests: dict[str, str]) -> tuple[list[str], list[str], dict[str, str]]:
    """Choose visible and hidden fail-to-pass tests and the visible text of every test file.

    Tests are grouped by function; ``ceil(n/2)`` functions stay visible, picked by a hash of the task id so
    the choice is deterministic but not "the first one". A hidden function is cut out of the visible copy
    of its file (decorators included); the hidden map then holds the file as the fix commit has it.
    Returns (visible ids, hidden ids, visible test files).
    """
    units = sorted({unit_of(n) for n in f2p})
    if len(units) < 2:
        return sorted(f2p), [], dict(tests)
    ordered = sorted(units, key=lambda u: hashlib.sha256(f"{task_id}|{u}".encode()).hexdigest())
    visible_units = set(ordered[: math.ceil(len(units) / 2)])
    hidden_units = [u for u in ordered if u not in visible_units]
    by_file: dict[str, list[list[str]]] = {}
    for u in hidden_units:
        path, *qual = u.split("::")
        by_file.setdefault(path, []).append(qual)
    visible_files = dict(tests)
    for path, quals in by_file.items():
        new = _remove_defs(tests[path], quals) if path in tests else None
        if new is None:
            return sorted(f2p), [], dict(tests)
        visible_files[path] = new
    visible = sorted(n for n in f2p if unit_of(n) in visible_units)
    hidden = sorted(n for n in f2p if unit_of(n) not in visible_units)
    return visible, hidden, visible_files


def _offset(text: str, line_starts: list[int], lineno: int, col: int) -> int:
    """Character offset of an AST position (``col`` counts UTF-8 bytes)."""
    start = line_starts[lineno - 1]
    line = text[start:]
    return start + len(line.encode("utf-8")[:col].decode("utf-8", errors="ignore"))


def _drop_rows(text: str, qual: list[str], drop: set[int], rows: int) -> str | None:
    """Remove entries ``drop`` of the one ``parametrize`` list (and a literal ``ids`` list) on function ``qual``.

    Only a function with exactly one ``parametrize`` decorator whose ``argvalues`` is a literal list or tuple
    of ``rows`` entries qualifies; anything else returns ``None``.
    """
    tree = ast.parse(text)
    nodes = _find_defs(tree.body, qual)
    if len(nodes) != 1:
        return None
    marks = [
        d
        for d in nodes[0].decorator_list
        if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "parametrize"
    ]
    if len(marks) != 1:
        return None
    call = marks[0]
    values = (
        call.args[1] if len(call.args) >= 2 else next((k.value for k in call.keywords if k.arg == "argvalues"), None)
    )
    ids = call.args[2] if len(call.args) >= 3 else next((k.value for k in call.keywords if k.arg == "ids"), None)
    lists = [values]
    if isinstance(ids, ast.List | ast.Tuple):
        lists.append(ids)
    for node in lists:
        if not isinstance(node, ast.List | ast.Tuple) or len(node.elts) != rows:
            return None
        if any(isinstance(e, ast.Starred) for e in node.elts):
            return None
    line_starts = [0]
    for line in text.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    edits = []
    for node in lists:
        kept = [ast.get_source_segment(text, e) for i, e in enumerate(node.elts) if i not in drop]
        if any(k is None for k in kept):
            return None
        start = _offset(text, line_starts, node.lineno, node.col_offset)
        end = _offset(text, line_starts, node.end_lineno, node.end_col_offset)
        edits.append((start, end, "[" + ", ".join(kept) + "]"))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    try:
        ast.parse(text)
    except SyntaxError:
        return None
    return text


def split_rows(
    task_id: str, f2p: list[str], tests: dict[str, str], collected: list[str]
) -> tuple[list[str], list[str], dict[str, str]] | None:
    """Hide parametrized rows when the failing tests are rows of one function.

    ``collected`` is every node id the fix run reported, in collection order, which is the order of the
    ``parametrize`` list. ``ceil(k/2)`` of the k failing rows stay visible (picked by a hash of the task id);
    the others are cut from the visible copy's ``parametrize`` list, and the hidden copy at the same path is
    the file as the fix has it. Returns ``None`` when the test does not have that shape.
    """
    units = {unit_of(n) for n in f2p}
    if len(units) != 1 or len(f2p) < 2 or not all(n.endswith("]") for n in f2p):
        return None
    unit = units.pop()
    path, *qual = unit.split("::")
    if path not in tests or not qual:
        return None
    rows = [n for n in collected if unit_of(n) == unit]
    if not set(f2p) <= set(rows):
        return None
    ordered = sorted(f2p, key=lambda n: hashlib.sha256(f"{task_id}|{n}".encode()).hexdigest())
    visible = set(ordered[: math.ceil(len(f2p) / 2)])
    hidden = [n for n in ordered if n not in visible]
    new = _drop_rows(tests[path], qual, {rows.index(n) for n in hidden}, len(rows))
    if new is None:
        return None
    return sorted(visible), sorted(hidden), {**tests, path: new}
