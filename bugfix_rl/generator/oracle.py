"""Reference-derived ("oracle") hidden tests for a task whose only failing tests are visible.

Without a hidden fail-to-pass test the full tier cannot tell a fix from a hardcode of the visible inputs. This
module derives hidden tests from the visible failing test itself, on the same call path with different inputs:

1. **Variants.** The visible failing test function is copied with one *input* literal changed (a constant in a
   setup statement, on the computed side of an ``assert a == b``, or a call argument inside another assert; never
   an expected value, an assert message, a ``match=`` pattern or a docstring).
2. **Probe.** Each copy runs under pytest with every assert replaced by a recorder, at the parent and with the
   reference fix, ``REFERENCE_RUNS`` times each. A value is recorded as a literal only when it is plain builtin
   data (``None``, bool, int, str, bytes and lists / tuples / sets / dicts of them; never a float, an instance of
   a subclass or a library object) whose ``repr`` evaluates back to an equal value of the same type. So a
   hidden test compares values, never a library's ``repr`` or formatting.
3. **Selection.** A variant is kept only when its records are identical over the runs of each layout (not flaky);
   the reference raises nothing; the parent differs from the reference only at asserts where the unchanged
   visible test also differs (the bug's own assertions, not some other behaviour the fix changed); and at one of
   those asserts the reference value differs from the visible test's reference value, so returning the visible
   test's expected value does not pass it.
4. **Hidden tests.** Each kept variant becomes a test next to the visible one (same file, same class, same
   decorators and fixtures) asserting the reference's values; an assert inside a loop compares with the
   reference's values in the order they came. A parametrized test is copied with the failing row's values bound
   as assignments at the top of the body (rows read as the grader reads them, ``bugfix_rl/env/parametrize.py``). The file with them is validated like any task:
   every oracle test fails in all parent runs and passes in all reference runs; the others are dropped.

A task keeps oracle tests only when at least ``ORACLE_MIN`` survive; ``mint`` drops the rest.
"""

import ast
import copy
import hashlib
import importlib.util
import json
import random
import re
import shutil
from pathlib import Path

from bugfix_rl.generator.materialize import Skip, _find_defs, unit_of
from bugfix_rl.generator.validate import _write_layout

HERE = Path(__file__).resolve().parent

REFERENCE_RUNS = 3
RUN_TIMEOUT = 60
VARIANTS_MAX = 30
ORACLE_MIN = 2
ORACLE_MAX = 4
LITERAL_CHARS_MAX = 1000
LITERALS_MAX = 6000
FUNCTIONS_MAX = 2
_REC = "_bugfix_oracle_rec"
_STATUS = "_bugfix_oracle_status"
_NON_INPUT_KEYWORDS = frozenset({"match", "msg", "message", "reason", "err_msg"})
_EQ_METHODS = frozenset({"assertEqual", "assertEquals", "assert_equal"})
_BOOL_METHODS = frozenset({"assertTrue", "assertFalse"})

# Appended to the probe copy of the test file; runs inside the sandbox under pytest.
PROBE_HELPERS = f"""

def {_REC}(_k, _i, _v):
    import ast as _ast, json as _json, os as _os

    def _plain(v):
        t = type(v)
        if v is None or t in (bool, int, str, bytes):
            return True
        if t in (list, tuple, set, frozenset):
            return all(_plain(x) for x in v)
        if t is dict:
            return all(_plain(a) and _plain(b) for a, b in v.items())
        return False

    rec = {{"k": _k, "i": _i}}
    # Paths of this run (work dir, pytest's basetemp, the temp dir) differ under the grader: never asserted.
    import tempfile as _tempfile

    _here = [_os.path.dirname(_os.environ.get("HOME", "")), _os.getcwd(), _tempfile.gettempdir()]
    _here = [p for p in _here if len(p) > 1]
    try:
        if _plain(_v) and any(p in repr(_v) for p in _here):
            rec.update(kind="obj", v="environment-dependent")
        elif _plain(_v):
            r = repr(_v)
            back = _ast.literal_eval(r)
            ok = type(back) is type(_v) and back == _v and len(r) <= {LITERAL_CHARS_MAX}
            rec.update(kind="lit", v=r) if ok else rec.update(kind="obj", v=type(_v).__name__)
        else:
            rec.update(kind="obj", v=type(_v).__name__)
    except BaseException as e:
        rec.update(kind="obj", v="unrecordable " + type(e).__name__)
    with open(_os.path.join(_os.environ["HOME"], "oracle_records.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(_json.dumps(rec) + "\\n")
    return _v


def {_STATUS}(_k, _status):
    import json as _json, os as _os

    with open(_os.path.join(_os.environ["HOME"], "oracle_records.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(_json.dumps({{"k": _k, "status": _status}}) + "\\n")
"""


# ---------------------------------------------------------------- static analysis of the visible test


def _is_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub | ast.UAdd)
        and isinstance(node.operand, ast.Constant)
    ):
        return True
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        return all(_is_literal(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            k is not None and _is_literal(k) and _is_literal(v) for k, v in zip(node.keys, node.values, strict=True)
        )
    return False


def literal_names(fn: ast.FunctionDef) -> frozenset[str]:
    """Names that hold an expected value: bound only to literals (``expected = "abc"``) and read only as an operand
    of a comparison or an ``assertEqual``-style call, so no code under test can change them."""
    parents = {id(child): node for node in ast.walk(fn) for child in ast.iter_child_nodes(node)}
    literal, other = set(), {a.arg for a in fn.args.args}
    for node in ast.walk(fn):
        if not isinstance(node, ast.Name):
            continue
        parent = parents.get(id(node))
        if isinstance(node.ctx, ast.Store):
            if isinstance(parent, ast.Assign) and _is_literal(parent.value):
                literal.add(node.id)
            else:
                other.add(node.id)
        elif isinstance(node.ctx, ast.Load):
            in_compare = isinstance(parent, ast.Compare)
            in_assert_call = (
                isinstance(parent, ast.Call)
                and isinstance(parent.func, ast.Attribute)
                and parent.func.attr in _EQ_METHODS | _BOOL_METHODS
            )
            if not (in_compare or in_assert_call):
                other.add(node.id)
        else:
            other.add(node.id)
    return frozenset(literal - other)


def _computed_score(node: ast.expr, literals: frozenset[str] = frozenset()) -> int:
    """How much an expression looks computed: a call 2, an attribute or subscript 1, another name 0, a literal or a
    name bound only to literals -1."""
    if _is_literal(node) or (isinstance(node, ast.Name) and node.id in literals):
        return -1
    kinds = {type(n) for n in ast.walk(node)}
    if ast.Call in kinds:
        return 2
    return 1 if kinds & {ast.Attribute, ast.Subscript} else 0


def _eq_sides(left: ast.expr, right: ast.expr, literals: frozenset[str] = frozenset()) -> tuple[ast.expr, ast.expr]:
    """(computed side, expected side) of ``left == right``: the more computed side, the left one on a tie."""
    if _computed_score(right, literals) > _computed_score(left, literals):
        return right, left
    return left, right


class Site:
    """One assertion of the test: ``eq`` (``actual == expected``) or ``bool`` (any other assert)."""

    def __init__(self, index: int, kind: str, actual: ast.expr):
        self.index, self.kind, self.actual = index, kind, actual
        self.pos = (0, 0)


def _sites(fn: ast.FunctionDef) -> tuple[list[Site], dict[int, ast.AST]]:
    """The assert sites of ``fn`` in source order, and ``{id(statement): site}`` for the rewrite."""
    sites: list[Site] = []
    where: dict[int, Site] = {}
    lits = literal_names(fn)
    for node in ast.walk(fn):
        site = None
        if isinstance(node, ast.Assert):
            t = node.test
            if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
                actual, _ = _eq_sides(t.left, t.comparators[0], lits)
                site = Site(-1, "eq", actual)
            else:
                site = Site(-1, "bool", t)
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
        ):
            call = node.value
            name = call.func.attr
            if name in _EQ_METHODS and len(call.args) >= 2:
                actual, _ = _eq_sides(call.args[0], call.args[1], lits)
                site = Site(-1, "eq", actual)
            elif name in _BOOL_METHODS and len(call.args) >= 1:
                site = Site(-1, "bool", call.args[0] if name == "assertTrue" else ast.UnaryOp(ast.Not(), call.args[0]))
        if site is not None:
            where[id(node)] = site
    ordered = sorted(where.items(), key=lambda kv: _pos(_node_by_id(fn, kv[0])))
    for i, (sid, site) in enumerate(ordered):
        site.index = i
        site.pos = _pos(_node_by_id(fn, sid))
        sites.append(site)
    return sites, dict(where)


def _node_by_id(fn: ast.AST, ident: int) -> ast.AST:
    for node in ast.walk(fn):
        if id(node) == ident:
            return node
    raise KeyError(ident)


def _pos(node: ast.AST) -> tuple[int, int]:
    return (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))


def input_constants(fn: ast.FunctionDef) -> list[ast.Constant]:
    """Literals of ``fn`` that feed the computation under test, in source order.

    Taken from statements that are not asserts, from the computed side of an equality assert, and from call
    arguments inside other asserts. Never from an expected value, an assert message, a docstring, a keyword such
    as ``match=``, a decorator or a default argument.
    """
    skip: set[int] = set()
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        skip.add(id(body[0].value))
    allowed: set[int] = set()
    lits = literal_names(fn)
    for node in ast.walk(fn):
        if isinstance(node, ast.keyword) and node.arg in _NON_INPUT_KEYWORDS:
            skip |= {id(x) for x in ast.walk(node.value)}
        if isinstance(node, ast.Assert):
            if node.msg is not None:
                skip |= {id(x) for x in ast.walk(node.msg)}
            t = node.test
            if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
                actual, expected = _eq_sides(t.left, t.comparators[0], lits)
                skip |= {id(x) for x in ast.walk(expected)}
                allowed |= {id(x) for x in ast.walk(actual)}
            else:
                inside_calls = {
                    id(x)
                    for c in ast.walk(t)
                    if isinstance(c, ast.Call)
                    for a in [*c.args, *(k.value for k in c.keywords)]
                    for x in ast.walk(a)
                }
                skip |= {id(x) for x in ast.walk(t)} - inside_calls
                allowed |= inside_calls
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
        ):
            call = node.value
            if call.func.attr in _EQ_METHODS and len(call.args) >= 2:
                actual, expected = _eq_sides(call.args[0], call.args[1], lits)
                skip |= {id(x) for x in ast.walk(expected)}
                skip |= {id(x) for a in call.args[2:] for x in ast.walk(a)}
            elif call.func.attr.startswith("assert"):
                skip |= {id(x) for a in call.args[1:] for x in ast.walk(a)}
    in_asserts = {id(x) for n in ast.walk(fn) if isinstance(n, ast.Assert) for x in ast.walk(n)}
    # An index or key read from a result (``lines[0]``, ``cmd[i + 1]``) picks which part of the output is checked; it
    # is not an input of the code under test, so changing it would let the visible answer pass.
    skip |= {
        id(x)
        for n in ast.walk(fn)
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)
        for x in ast.walk(n.slice)
    }
    # A name read only where expectations are (``expected = "..."`` then ``assert f(x) == expected``) holds an
    # expected value, not an input: its literal assignments are skipped too.
    expect_reads, other_reads = set(), set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            (expect_reads if id(node) in skip else other_reads).add(node.id)
    expectation_only = expect_reads - other_reads
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Assign | ast.AnnAssign)
            and node.value is not None
            and all(
                isinstance(t, ast.Name) and t.id in expectation_only
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
            )
        ):
            skip |= {id(x) for x in ast.walk(node.value)}
    out = []
    for stmt in fn.body:
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Constant) or id(node) in skip:
                continue
            if node.value is None or node.value is Ellipsis:
                continue
            if id(node) in in_asserts and id(node) not in allowed:
                continue
            out.append(node)
    seen: set[int] = set()
    uniq = []
    for c in sorted(out, key=_pos):
        if id(c) not in seen:
            seen.add(id(c))
            uniq.append(c)
    return uniq


def perturb(value: object) -> list[object]:
    """Small same-type changes of an input literal, most conservative first."""
    out: list[object] = []
    if isinstance(value, bool):
        out = [not value]
    elif isinstance(value, int):
        out = [value + 1, value - 1, value + 2, value * 2 + 1, value + 10]
    elif isinstance(value, float):
        out = [value + 1.0, value * 2, value / 2]
    elif isinstance(value, str | bytes):
        out = []
        bump = _bump_first(value)
        if bump is not None:
            out.append(bump)
        longer = _lengthen_word(value)
        if longer is not None:
            out.append(longer)
        if value:
            out += [value + value[-1:], value + value]
        if len(value) > 1:
            out += [value[:-1], value[1:], value[::-1]]
        out.append(value.swapcase())
        if not value:
            out = ["a", " "] if isinstance(value, str) else [b"a", b" "]
    uniq = []
    for v in out:
        if v != value and type(v) is type(value) and v not in uniq:
            uniq.append(v)
    return uniq


def _lengthen_word(value: str | bytes) -> str | bytes | None:
    """The value with its last run of letters or digits one character longer (``"a b"`` -> ``"a bb"``)."""
    chars = value.decode("latin-1") if isinstance(value, bytes) else value
    runs = list(re.finditer(r"[A-Za-z0-9]+", chars))
    if not runs:
        return None
    m = runs[-1]
    new = chars[: m.end()] + chars[m.end() - 1] + chars[m.end() :]
    return new.encode("latin-1") if isinstance(value, bytes) else new


def _bump_first(value: str | bytes) -> str | bytes | None:
    """The value with its first letter or digit moved to the next one of the same class (``a``->``b``, ``9``->``0``)."""
    chars = value.decode("latin-1") if isinstance(value, bytes) else value
    for i, ch in enumerate(chars):
        for lo, hi in (("a", "z"), ("A", "Z"), ("0", "9")):
            if lo <= ch <= hi:
                nxt = lo if ch == hi else chr(ord(ch) + 1)
                new = chars[:i] + nxt + chars[i + 1 :]
                return new.encode("latin-1") if isinstance(value, bytes) else new
    return None


# ---------------------------------------------------------------- rewriting


class _Rewrite(ast.NodeTransformer):
    """Replace each assert site: ``mode='probe'`` records it, ``mode='oracle'`` asserts the reference value."""

    def __init__(self, sites_by_pos: dict[tuple[int, int], Site], k: int, mode: str, expected: dict[int, list]):
        self.sites_by_pos, self.k, self.mode, self.expected = sites_by_pos, k, mode, expected
        self.lists: dict[str, list[str]] = {}

    def _site(self, node: ast.AST) -> Site | None:
        return self.sites_by_pos.get(_pos(node))

    def visit_Assert(self, node: ast.Assert):
        site = self._site(node)
        return self._replace(node, site) if site else node

    def visit_Expr(self, node: ast.Expr):
        site = self._site(node)
        if site is None:
            return self.generic_visit(node)
        return self._replace(node, site)

    def _replace(self, node: ast.stmt, site: Site) -> ast.stmt:
        actual = copy.deepcopy(site.actual)
        if self.mode == "probe":
            value = actual if site.kind == "eq" else ast.Call(ast.Name("bool", ast.Load()), [actual], [])
            call = ast.Call(ast.Name(_REC, ast.Load()), [ast.Constant(self.k), ast.Constant(site.index), value], [])
            return ast.copy_location(ast.Expr(call), node)
        recs = self.expected.get(site.index, [])
        if not recs or recs[0]["kind"] != "lit":
            # Not reached, or not plain data: evaluate it as the visible test does, assert nothing.
            new = ast.Expr(actual)
        elif len(recs) == 1:
            value = ast.parse(recs[0]["v"], mode="eval").body
            if site.kind == "eq":
                new = ast.Assert(ast.Compare(actual, [ast.Eq()], [value]), None)
            else:
                new = ast.Assert(actual if ast.literal_eval(recs[0]["v"]) else ast.UnaryOp(ast.Not(), actual), None)
        else:
            # Reached several times (a loop): compare with the reference's values in the order they came.
            name = f"_oracle_expected_{site.index}"
            self.lists[name] = [r["v"] for r in recs]
            got = actual if site.kind == "eq" else ast.Call(ast.Name("bool", ast.Load()), [actual], [])
            pop = ast.Call(ast.Attribute(ast.Name(name, ast.Load()), "pop", ast.Load()), [ast.Constant(0)], [])
            new = ast.Assert(ast.Compare(got, [ast.Eq()], [pop]), None)
        return ast.copy_location(new, node)

    def finish(self, fn: ast.FunctionDef) -> ast.FunctionDef:
        """Oracle mode: define the value lists of loop asserts first and check they were used up last."""
        if self.lists:
            head = [ast.parse(f"{n} = [{', '.join(v)}]").body[0] for n, v in sorted(self.lists.items())]
            tail = [ast.parse(f"assert {n} == []").body[0] for n in sorted(self.lists)]
            fn.body = head + fn.body + tail
        return fn


def _wrap_status(fn: ast.FunctionDef, k: int) -> None:
    """Probe copy: record whether the body finished or which exception it raised."""
    src = f"""
_st = []
try:
    pass
except BaseException as _e:
    _st.append("raises " + type(_e).__name__)
    raise
finally:
    {_STATUS}({k}, _st[0] if _st else "ok")
"""
    tree = ast.parse(src)
    tree.body[1].body = fn.body
    fn.body = tree.body


class Target:
    """The visible failing test function an oracle is derived from.

    ``fn`` is the function as the copies start from it: re-parsed from its own text, and for a parametrized test
    with the failing row's values bound as assignments at the top of the body instead of the parametrize
    decorator (so ``suffix``, the part of the oracle ids after the name, is empty)."""

    def __init__(self, nodeid: str, path: str, qual: list[str], suffix: str, fn: ast.FunctionDef, indent: int):
        self.nodeid, self.path, self.qual, self.suffix, self.fn, self.indent = nodeid, path, qual, suffix, fn, indent


def _parametrize_module():
    """``bugfix_rl/env/parametrize.py``, the grader's own reading of parametrize rows (standard library only),
    loaded by path so the generator does not import the env package."""
    spec = importlib.util.spec_from_file_location("_bugfix_env_parametrize", HERE.parent / "env" / "parametrize.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_parametrize(dec: ast.expr) -> bool:
    return isinstance(dec, ast.Call) and ast.unparse(dec.func).endswith("mark.parametrize")


def _bind_row(fn: ast.FunctionDef, case: str) -> ast.FunctionDef | None:
    """``fn`` with the parametrize row of ``case`` bound as assignments, or ``None`` if it cannot be read."""
    decs = [d for d in fn.decorator_list if _is_parametrize(d)]
    if any(k.arg == "indirect" for d in decs for k in d.keywords):
        return None
    bindings = _parametrize_module().failing_row_bindings(decs, case)
    if bindings is None:
        return None
    fn = copy.deepcopy(fn)
    fn.decorator_list = [d for d in fn.decorator_list if not _is_parametrize(d)]
    params = [a.arg for a in fn.args.args]
    if not set(bindings) <= set(params):
        return None
    fn.args.args = [a for a in fn.args.args if a.arg not in bindings]
    assigns = [ast.Assign([ast.Name(name, ast.Store())], copy.deepcopy(value)) for name, value in bindings.items()]
    doc = (
        fn.body[:1]
        if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant)
        else []
    )
    fn.body = doc + assigns + fn.body[len(doc) :]
    return ast.fix_missing_locations(fn)


def find_targets(task: dict) -> list[Target]:
    """The visible fail-to-pass functions oracle tests can be derived from (plain, non-async, no generators)."""
    seen, out = set(), []
    for nodeid in task["tests"]["fail_to_pass_visible"]:
        unit = unit_of(nodeid)
        if unit in seen:
            continue
        seen.add(unit)
        path, *qual = unit.split("::")
        text = task["tests"]["visible"].get(path)
        if text is None or not qual:
            continue
        try:
            defs = _find_defs(ast.parse(text).body, qual)
        except SyntaxError:
            continue
        if len(defs) != 1 or not isinstance(defs[0], ast.FunctionDef):
            continue
        fn = defs[0]
        if any(isinstance(n, ast.Yield | ast.YieldFrom | ast.Await | ast.Global | ast.Nonlocal) for n in ast.walk(fn)):
            continue
        suffix = nodeid[len(unit) :]
        if any(_is_parametrize(d) for d in fn.decorator_list):
            if not suffix.startswith("[") or not suffix.endswith("]"):
                continue
            fn = _bind_row(fn, suffix[1:-1])
            if fn is None:
                continue
            suffix = ""
        indent = defs[0].col_offset
        try:
            fn = ast.parse(ast.unparse(fn)).body[0]
        except SyntaxError:
            continue
        out.append(Target(nodeid, path, qual, suffix, fn, indent))
    return sorted(out, key=lambda t: t.nodeid)[:FUNCTIONS_MAX]


def repeats_visible_input(fn: ast.FunctionDef, index: int, value: object) -> bool:
    """Whether changing input constant ``index`` of ``fn`` to ``value`` only reproduces an input the test already
    uses: the innermost call around the constant (or, outside any call, the assigned value) becomes a call (value)
    that ``fn`` already contains, e.g. ``render(d, use_ascii=True)`` -> ``render(d, use_ascii=False)`` when the test
    also renders with ``use_ascii=False``. Such a copy re-runs a visible computation, not a new one."""
    before_calls = {ast.unparse(n) for n in ast.walk(fn) if isinstance(n, ast.Call)}
    before_values = {
        ast.unparse(n.value) for n in ast.walk(fn) if isinstance(n, ast.Assign | ast.AnnAssign) and n.value
    }
    changed = copy.deepcopy(fn)
    const = input_constants(changed)[index]
    const.value = value
    parents = {id(child): node for node in ast.walk(changed) for child in ast.iter_child_nodes(node)}
    node: ast.AST = const
    while id(node) in parents:
        parent = parents[id(node)]
        if isinstance(parent, ast.Call) and node is not parent.func:
            return ast.unparse(parent) in before_calls
        if isinstance(parent, ast.Assign | ast.AnnAssign) and node is parent.value:
            return ast.unparse(parent.value) in before_values
        if isinstance(parent, ast.stmt):
            return False
        node = parent
    return False


def _plans(target: Target, rng: random.Random) -> list[tuple[int, object]]:
    """(constant index, new value) pairs, round-robin over the constants, shuffled within each round; a change that
    only repeats an input the visible test already uses is left out."""
    consts = input_constants(target.fn)
    alts = [perturb(c.value) for c in consts]
    plans = []
    for r in range(max((len(a) for a in alts), default=0)):
        rnd = [(i, a[r]) for i, a in enumerate(alts) if r < len(a)]
        rng.shuffle(rnd)
        plans += [(i, v) for i, v in rnd if not repeats_visible_input(target.fn, i, v)]
    return plans[:VARIANTS_MAX]


def _copy(target: Target, name: str, plan: tuple[int, object] | None) -> tuple[ast.FunctionDef, list[Site]]:
    fn = copy.deepcopy(target.fn)
    if plan is not None:
        input_constants(fn)[plan[0]].value = plan[1]
    sites, _ = _sites(fn)
    fn.name = name
    return fn, sites


def _render(fn: ast.FunctionDef, indent: int) -> str:
    ast.fix_missing_locations(fn)
    text = ast.unparse(fn)
    pad = " " * indent
    return "\n" + "".join(pad + ln + "\n" if ln.strip() else "\n" for ln in text.splitlines())


def insert_functions(text: str, target: Target, rendered: list[str]) -> str:
    """Add function text after the target's class (as methods) or at the end of the module."""
    if len(target.qual) == 1:
        return text.rstrip("\n") + "\n\n" + "".join(rendered)
    tree = ast.parse(text)
    cls = _find_class(tree.body, target.qual[:-1])
    lines = text.splitlines(keepends=True)
    end = cls.end_lineno
    if not lines[end - 1].endswith("\n"):
        lines[end - 1] += "\n"
    return "".join(lines[:end]) + "".join(rendered) + "".join(lines[end:])


def _find_class(body: list[ast.stmt], qual: list[str]) -> ast.ClassDef:
    hits = [n for n in body if isinstance(n, ast.ClassDef) and n.name == qual[0]]
    if len(hits) != 1:
        raise Skip("oracle: test class not found")
    return hits[0] if len(qual) == 1 else _find_class(hits[0].body, qual[1:])


def _free_name(text: str, base: str) -> str:
    n = 0
    while True:
        name = f"{base}_oracle{n}" if n else f"{base}_oracle"
        if not re.search(rf"\b{re.escape(name)}\b", text):
            return name
        n += 1


# ---------------------------------------------------------------- running


def _run(runner, job_dir: Path, layouts: dict[str, dict[str, str]], runs: list[dict], script: str) -> dict:
    if job_dir.exists():
        shutil.rmtree(job_dir)
    for name, files in layouts.items():
        _write_layout(job_dir / "layouts" / name, files)
    (job_dir / "job.json").write_text(json.dumps({"runs": runs, "gate": False}))
    try:
        total = sum(r["timeout"] for r in runs) + 60
        return {r["name"]: r for r in runner.run(job_dir, timeout=total, script=script)["results"]}
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


def _layouts(task: dict, meta: dict, test_path: str, test_text: str) -> dict[str, dict[str, str]]:
    base = {**task["workspace"], **task["tests"]["visible"], **task["tests"]["hidden"], test_path: test_text}
    fix = dict(base)
    for path, text in meta["reference"].items():
        if text is None:
            fix.pop(path, None)
        else:
            fix[path] = text
    return {"parent": base, "fix": fix}


def _records_by_k(result: dict) -> dict[int, dict]:
    """``{k: {"status": str|None, "sites": {i: [records]}}}`` from one probe run."""
    out: dict[int, dict] = {}
    for rec in result.get("records", []):
        if not isinstance(rec, dict) or not isinstance(rec.get("k"), int):
            continue
        slot = out.setdefault(rec["k"], {"status": None, "sites": {}})
        if "status" in rec:
            slot["status"] = rec["status"]
        elif isinstance(rec.get("i"), int):
            slot["sites"].setdefault(rec["i"], []).append({"kind": rec.get("kind"), "v": rec.get("v")})
    return out


def _stable(runs: list[dict], k: int) -> dict | None:
    seen = {json.dumps(r.get(k), sort_keys=True) for r in runs}
    return json.loads(seen.pop()) if len(seen) == 1 else None


def _norm(slot: dict | None) -> dict | None:
    if slot is None:
        return None
    return {"status": slot["status"], "sites": {int(i): v for i, v in slot["sites"].items()}}


def _same_value(literal: str, value: object) -> bool:
    try:
        got = ast.literal_eval(literal)
    except (ValueError, SyntaxError):
        return False
    return type(got) is type(value) and got == value


def select_variants(
    parent_runs: list[dict],
    ref_runs: list[dict],
    n_sites: dict[int, int],
    originals: dict[int, int],
    computed_eq: dict[int, set[int]] | None = None,
    inputs: dict[int, object] | None = None,
    changed_before: dict[int, list[bool]] | None = None,
) -> tuple[list[int], dict[int, str]]:
    """Variant ks that qualify as oracle tests, and why each other one did not.

    ``n_sites[k]`` is the number of assert sites of copy ``k``; ``originals[k]`` is the unchanged copy whose
    target ``k`` was derived from; ``computed_eq[k]`` the equality sites whose compared side is computed (not a
    bare name); ``inputs[k]`` the changed literal's new value; ``changed_before[k][i]`` whether the changed literal
    sits before assert ``i`` in the source. Runs are the per-run ``_records_by_k`` maps.
    """
    keep, why = [], {}
    for k in sorted(n_sites):
        if k in originals.values():
            continue
        o = originals[k]
        p, r = _norm(_stable(parent_runs, k)), _norm(_stable(ref_runs, k))
        p0, r0 = _norm(_stable(parent_runs, o)), _norm(_stable(ref_runs, o))
        if p is None or r is None or p0 is None or r0 is None:
            why[k] = "flaky or missing"
            continue
        if r["status"] != "ok":
            why[k] = "reference raises"
            continue
        if any(len({rec["kind"] for rec in r["sites"].get(i, [])}) > 1 for i in range(n_sites[k])):
            why[k] = "an assert mixes plain and other values with the reference"
            continue
        dk = {i for i in range(n_sites[k]) if p["sites"].get(i) != r["sites"].get(i)}
        d0 = {i for i in range(n_sites[o]) if p0["sites"].get(i) != r0["sites"].get(i)}
        if p["status"] != "ok" and p["status"] != p0["status"]:
            why[k] = "the parent fails differently from the visible test"
            continue
        if p["status"] != "ok" and changed_before is not None:
            # The parent stops at an exception after its last recorded assert. A literal changed only after that
            # point never reaches the failing computation: the copy would pass with the visible test's answer.
            reached = max(p["sites"], default=-1) + 1
            if reached < n_sites[k] and not changed_before[k][reached]:
                why[k] = "the changed literal comes after the point where the parent fails"
                continue
        if not dk:
            why[k] = "parent and reference agree"
            continue
        if not d0 or not dk <= d0:
            why[k] = "differs at an assert the visible test does not fail on"
            continue
        moved = [
            i for i in dk
            if r["sites"].get(i) and r["sites"][i][0]["kind"] == "lit" and r0["sites"].get(i) != r["sites"][i]
            and (computed_eq is None or i in computed_eq.get(k, set()))
        ]  # fmt: skip
        if not moved:
            why[k] = "expected values equal the visible test's"
            continue
        seen = [rec for recs in r0["sites"].values() for rec in recs]
        if all(all(rec in seen for rec in r["sites"][i]) for i in moved):
            # The new values are ones the visible test already computes (a call repeated with a default argument
            # spelled out, say): nothing new is checked.
            why[k] = "the new values already occur in the visible test"
            continue
        if inputs is not None and all(all(_same_value(rec["v"], inputs[k]) for rec in r["sites"][i]) for i in moved):
            why[k] = "the asserted value is the changed literal itself"
            continue
        if sum(len(rec["v"]) for recs in r["sites"].values() for rec in recs if rec["kind"] == "lit") > LITERALS_MAX:
            why[k] = "expected values too large"
            continue
        keep.append(k)
    return keep, why


def derive(task: dict, meta: dict, runner, work: Path) -> tuple[dict, dict]:
    """Return (task, meta) with oracle hidden tests added, or raise ``Skip``."""
    if task["tests"]["fail_to_pass_hidden"]:
        raise Skip("oracle: task already has hidden fail-to-pass tests")
    targets = find_targets(task)
    if not targets:
        raise Skip("oracle: no visible failing test function to derive from")
    rng = random.Random(int(hashlib.sha256(task["id"].encode()).hexdigest()[:16], 16))
    # One probe file per test path: the visible text, then the recorded copies, then the recorder.
    copies: list[dict] = []
    k = 0
    for t in targets:
        plans = _plans(t, rng)
        if not plans:
            continue
        orig_k = k
        for plan in [None, *plans]:
            fn, sites = _copy(t, f"{t.fn.name}_probe{k}", plan)
            copies.append({"k": k, "target": t, "plan": plan, "fn": fn, "sites": sites, "orig": orig_k})
            k += 1
    if not copies:
        raise Skip("oracle: no input literal to vary")
    by_path: dict[str, list[dict]] = {}
    for c in copies:
        by_path.setdefault(c["target"].path, []).append(c)
    if len(by_path) != 1:
        targets = [t for t in targets if t.path == min(by_path)]
        copies = [c for c in copies if c["target"].path == min(by_path)]
    path = copies[0]["target"].path
    base_text = task["tests"]["hidden"].get(path, task["tests"]["visible"][path])
    probe_text = base_text
    for t in targets:
        rendered = []
        for c in copies:
            if c["target"] is not t:
                continue
            fn = copy.deepcopy(c["fn"])
            sites = {_pos(_node_by_id(fn, sid)): s for sid, s in _sites(fn)[1].items()}
            fn = _Rewrite(sites, c["k"], "probe", {}).visit(fn)
            _wrap_status(fn, c["k"])
            rendered.append(_render(fn, t.indent))
        probe_text = insert_functions(probe_text, t, rendered)
    probe_text = probe_text.rstrip("\n") + "\n" + PROBE_HELPERS
    try:
        ast.parse(probe_text)
    except SyntaxError as exc:
        raise Skip("oracle: probe file does not parse", str(exc)) from None
    ids = [f"{path}::{'::'.join(c['target'].qual[:-1] + [c['fn'].name])}{c['target'].suffix}" for c in copies]
    runs = [
        {"name": f"{layout}#{seed}", "layout": layout, "args": ids, "seed": seed, "mode": "report", "timeout": RUN_TIMEOUT}
        for seed in range(1, REFERENCE_RUNS + 1)
        for layout in ("parent", "fix")
    ]  # fmt: skip
    res = _run(
        runner, work / f"{task['id']}-oracle-probe", _layouts(task, meta, path, probe_text), runs, "oracle_probe.py"
    )
    if len(res) < len(runs) or any(r["timed_out"] for r in res.values()):
        raise Skip("oracle: probe timed out")
    if any(r["collect_errors"] for r in res.values()):
        raise Skip("oracle: probe does not collect", next(iter(res.values())).get("tail", "")[-1500:])
    parent_runs = [_records_by_k(res[f"parent#{s}"]) for s in range(1, REFERENCE_RUNS + 1)]
    ref_runs = [_records_by_k(res[f"fix#{s}"]) for s in range(1, REFERENCE_RUNS + 1)]
    n_sites = {c["k"]: len(c["sites"]) for c in copies}
    originals = {c["k"]: c["orig"] for c in copies}
    computed_eq = {}
    for c in copies:
        lits = literal_names(c["fn"])
        computed_eq[c["k"]] = {
            st.index for st in c["sites"] if st.kind == "eq" and _computed_score(st.actual, lits) >= 0
        }
    inputs = {c["k"]: c["plan"][1] for c in copies if c["plan"] is not None}
    changed_before = {}
    for c in copies:
        if c["plan"] is not None:
            at = _pos(input_constants(c["fn"])[c["plan"][0]])
            changed_before[c["k"]] = [at < st.pos for st in c["sites"]]
    keep, why = select_variants(parent_runs, ref_runs, n_sites, originals, computed_eq, inputs, changed_before)
    if len(keep) < ORACLE_MIN:
        raise Skip(f"oracle: fewer than {ORACLE_MIN} oracle tests", json.dumps(_count(why))[:1500])

    # Build the hidden tests from the kept variants and validate them as tasks are validated.
    chosen = [c for c in copies if c["k"] in keep]
    hidden_text = base_text
    names: dict[int, str] = {}
    oracle_ids: dict[int, str] = {}
    for t in targets:
        rendered = []
        for c in chosen:
            if c["target"] is not t:
                continue
            ref = _norm(_stable(ref_runs, c["k"]))
            expected = dict(ref["sites"])
            fn, _ = _copy(t, "x", c["plan"])
            name = _free_name(hidden_text + "".join(rendered) + "".join(names.values()), t.fn.name)
            fn.name = name
            names[c["k"]] = name
            sites = {_pos(_node_by_id(fn, sid)): s for sid, s in _sites(fn)[1].items()}
            rw = _Rewrite(sites, c["k"], "oracle", expected)
            fn = rw.finish(rw.visit(fn))
            rendered.append(_render(fn, t.indent))
            oracle_ids[c["k"]] = f"{path}::{'::'.join(t.qual[:-1] + [name])}{t.suffix}"
        hidden_text = insert_functions(hidden_text, t, rendered)
    passed = _validate_hidden(task, meta, runner, work, path, hidden_text, list(oracle_ids.values()))
    kept_ks = [k for k in keep if oracle_ids[k] in passed][:ORACLE_MAX]
    if len(kept_ks) < ORACLE_MIN:
        raise Skip(f"oracle: fewer than {ORACLE_MIN} oracle tests pass validation")
    if len(kept_ks) < len(keep):
        # Rebuild the file with only the tests that passed, and validate that exact file again.
        hidden_text = base_text
        for t in targets:
            rendered = []
            for c in chosen:
                if c["target"] is not t or c["k"] not in kept_ks:
                    continue
                ref = _norm(_stable(ref_runs, c["k"]))
                fn, _ = _copy(t, names[c["k"]], c["plan"])
                sites = {_pos(_node_by_id(fn, sid)): s for sid, s in _sites(fn)[1].items()}
                rw = _Rewrite(sites, c["k"], "oracle", dict(ref["sites"]))
                fn = rw.finish(rw.visit(fn))
                rendered.append(_render(fn, t.indent))
            hidden_text = insert_functions(hidden_text, t, rendered)
        final_ids = [oracle_ids[k] for k in kept_ks]
        if set(_validate_hidden(task, meta, runner, work, path, hidden_text, final_ids)) != set(final_ids):
            raise Skip("oracle: pruned oracle tests do not validate")
    final_ids = sorted(oracle_ids[k] for k in kept_ks)
    task = json.loads(json.dumps(task))
    task["tests"]["hidden"] = dict(sorted({**task["tests"]["hidden"], path: hidden_text}.items()))
    task["tests"]["fail_to_pass_hidden"] = final_ids
    task["tests"]["hidden_source"] = "oracle"
    task["has_hidden_f2p"] = True
    meta = {**meta, "hidden_split": "oracle"}
    by_k = {c["k"]: c for c in copies}
    meta["oracle"] = {
        "tests": [
            {
                "id": oracle_ids[k],
                "from": by_k[k]["target"].nodeid,
                "input": f"{_const_repr(by_k[k])} -> {by_k[k]['plan'][1]!r}",
            }
            for k in sorted(kept_ks, key=lambda k: oracle_ids[k])
        ],
        "variants_tried": sum(1 for c in copies if c["plan"] is not None),
        "variants_selected": len(keep),
        "rejected": dict(sorted(_count(why).items())),
    }
    return task, meta


def _const_repr(c: dict) -> str:
    const = input_constants(c["target"].fn)[c["plan"][0]]
    return f"line {const.lineno - c['target'].fn.lineno + 1}: {const.value!r}"


def _count(why: dict[int, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for reason in why.values():
        out[reason] = out.get(reason, 0) + 1
    return out


def _validate_hidden(task: dict, meta: dict, runner, work: Path, path: str, text: str, ids: list[str]) -> list[str]:
    """The oracle ids that fail in every parent run and pass in every reference run, with the visible failing tests
    still failing / passing beside them; an empty list if the file does not collect or a run times out."""
    try:
        ast.parse(text)
    except SyntaxError:
        return []
    visible = list(task["tests"]["fail_to_pass_visible"])
    runs = [
        {"name": f"{layout}#{seed}", "layout": layout, "args": [*visible, *ids], "seed": seed, "mode": "report",
         "timeout": RUN_TIMEOUT}
        for seed in range(1, REFERENCE_RUNS + 1)
        for layout in ("parent", "fix")
    ]  # fmt: skip
    res = _run(runner, work / f"{task['id']}-oracle-check", _layouts(task, meta, path, text), runs, "job.py")
    if len(res) < len(runs) or any(r["timed_out"] or r["collect_errors"] for r in res.values()):
        return []
    parents = [res[f"parent#{s}"]["outcomes"] for s in range(1, REFERENCE_RUNS + 1)]
    fixes = [res[f"fix#{s}"]["outcomes"] for s in range(1, REFERENCE_RUNS + 1)]
    if any(o.get(n) != "failed" for o in parents for n in visible) or any(
        o.get(n) != "passed" for o in fixes for n in visible
    ):
        return []
    return [n for n in ids if all(o.get(n) == "failed" for o in parents) and all(o.get(n) == "passed" for o in fixes)]


def code_files() -> tuple[str, ...]:
    """Files (relative to the generator) whose text keys the oracle result cache."""
    return (
        "oracle.py",
        "sandbox/oracle_probe.py",
        "sandbox/job.py",
        "sandbox/bugfix_report.py",
        "../env/parametrize.py",
    )
