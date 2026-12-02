"""Every canary body the builder can make for a task, before verification. None is trusted until the task's reference
fix fails it (:mod:`bugfix_rl.env.verify_canaries`).

``copied`` bodies are copies of a failing test (visible or hidden, module-level function or method) appended to the
test's own module, so its imports, helpers, fixtures and parametrize ids all hold. In each copy one assertion site,
at any depth (inside ``with``, ``for``, ``while``, ``if`` or ``try`` too), is changed so that a correct result fails it,
and is followed by ``pytest.skip``: when the changed assertion holds, the canary ends skipped, never failed, whatever
the statements after it or around it would do. Sites: ``assert`` (a compared literal perturbed, ``approx`` included,
spelled ``x == v``, ``v == x`` and ``bool(x == v)``; another expected value of the same test swapped in; the
comparison turned around); unittest assertions (``assertEqual`` and the other equality forms perturbed and inverted,
``assertTrue``/``False``, ``In``/``NotIn``, ``Is``/``IsNot``, ``IsNone``, ``IsInstance``, ``AlmostEqual``, ``Regex``
and the orderings inverted); ``pytest.raises``/``assertRaises`` (context manager or call form) inverted. A method's copy
is the only method of a subclass of its class. A parametrized or fixture-taking test keeps its decorators and
signature, and the copy runs the failing case's id.

``fallback`` bodies, for a task with fewer than three verified copies: each call the failing tests assert on, compared
with a perturbed literal and with a fresh ``object()``. Only for a task none of whose editable files (as given or as
the reference leaves them) names a comparison dunder: the static audit then refuses any new one, so no value can be
built that equals everything or tells a sentinel from a real expectation."""

import ast
import builtins
import copy
import re
from dataclasses import dataclass

from bugfix_rl.env.canary_inline import INLINE_DEPTH, Expander, Resolver, free_names
from bugfix_rl.env.parametrize import failing_row_bindings
from bugfix_rl.env.task import BugfixTask, CanaryBody

PLACEHOLDER_FUNCTION = "test_canary"
PLACEHOLDER_CLASS = "TestCanary"
# The most bodies of each mode one task verifies, spread over its assertion sites.
VERIFY_COPIED_MAX = 64
VERIFY_FALLBACK_MAX = 32
COMPARISON_DUNDERS = (
    "__eq__", "__ne__", "__bool__", "__hash__", "__lt__", "__le__", "__gt__", "__ge__", "__contains__", "__len__",
)  # fmt: skip
_COMPARISON_DUNDER = re.compile(r"__(?:eq|ne|bool|hash|lt|le|gt|ge|contains|len)__")
_SKIP = 'import pytest as _canary_pytest\n_canary_pytest.skip("")'
_NO_PERTURBATION = object()
# Perturbs a value at run time when the test names no literal for it: only exact builtin types change (``type()`` is
# exact, and no element's comparison or hash is called; a list, tuple or dict whose first element cannot change grows
# by one instead); anything else comes back unchanged, so a canary built on it passes, and is never kept, for correct
# code, and passes, and is caught, for a value that equals everything.
_CHANGED = "_canary_changed"
_CHANGED_SOURCE = f"""
def {_CHANGED}(value):
    kind = type(value)
    if kind is bool:
        return not value
    if kind is int or kind is float:
        changed = value * 2 + 1
        return changed if changed != value else value + 7
    if kind is complex:
        return value + 1
    if kind is str:
        return value + 'x'
    if kind is bytes:
        return value + b'x'
    if value is None:
        return 0
    if kind is list or kind is tuple:
        if not value:
            return kind([0])
        first = {_CHANGED}(value[0])
        return kind([first, *value[1:]]) if first is not value[0] else kind([*value, value[0]])
    if kind is dict:
        if not value:
            return {{'x': 1}}
        key = next(iter(value))
        changed = {_CHANGED}(value[key])
        return {{**value, key: changed}} if changed is not value[key] else {{**value, object(): 0}}
    if kind is set or kind is frozenset:
        return value | kind(['x' * (len(value) + 1)])
    return value
"""
_NEGATED_OPS = {
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.Gt: ast.LtE, ast.LtE: ast.Gt,
    ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is,
}  # fmt: skip
_UNITTEST_EQUAL = frozenset(
    {
        "assertEqual", "assertEquals", "failUnlessEqual", "assertListEqual", "assertTupleEqual", "assertDictEqual",
        "assertSetEqual", "assertSequenceEqual", "assertMultiLineEqual", "assertCountEqual", "assertAlmostEqual",
        "assertAlmostEquals",
    }
)  # fmt: skip
_UNITTEST_INVERSE = {
    **{name: "assertNotEqual" for name in _UNITTEST_EQUAL - {"assertAlmostEqual", "assertAlmostEquals"}},
    "assertAlmostEqual": "assertNotAlmostEqual", "assertAlmostEquals": "assertNotAlmostEqual",
    "assertNotEqual": "assertEqual", "assertNotEquals": "assertEqual", "assertNotAlmostEqual": "assertAlmostEqual",
    "assertTrue": "assertFalse", "assertFalse": "assertTrue", "assert_": "assertFalse",
    "assertIn": "assertNotIn", "assertNotIn": "assertIn", "assertIs": "assertIsNot", "assertIsNot": "assertIs",
    "assertIsNone": "assertIsNotNone", "assertIsNotNone": "assertIsNone",
    "assertIsInstance": "assertNotIsInstance", "assertNotIsInstance": "assertIsInstance",
    "assertRegex": "assertNotRegex", "assertNotRegex": "assertRegex",
    "assertGreater": "assertLessEqual", "assertLessEqual": "assertGreater",
    "assertLess": "assertGreaterEqual", "assertGreaterEqual": "assertLess",
}  # fmt: skip
_RAISES = frozenset({"raises", "assertRaises", "assertRaisesRegex", "assertRaisesRegexp"})


@dataclass(frozen=True)
class Candidate:
    """A body to verify and, for a copy, its twin: the same test with the changed site replaced by the skip alone, which
    must end skipped under the reference (the canary cannot fail once its assertion holds)."""

    body: CanaryBody
    twin: tuple[str, ...] | None


@dataclass(frozen=True)
class _Source:
    path: str
    tree: ast.Module
    # The class the node id names (the copy subclasses it by that name), and the class definition the method was
    # found in (the named class, a base, or one a factory builds), with its file and dotted module.
    owner_name: str | None
    owner: ast.ClassDef | None
    function: ast.FunctionDef | ast.AsyncFunctionDef
    case: str
    # The test function with its assertion helpers inlined, and the statements that came from a helper.
    expanded: ast.FunctionDef | ast.AsyncFunctionDef
    inlined: frozenset[int]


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


def _perturbed_expr(node: ast.expr, env: dict[str, ast.expr] | None = None) -> ast.expr | None:
    """``node`` as a different value of its type: a literal perturbed, or an ``approx(literal, ...)`` call around a
    perturbed literal, once the names ``env`` binds (the failing case's parametrize values, literals the test or its
    module assigns once) are substituted; ``None`` otherwise."""
    if env:
        node = _substituted(node, env)
    try:
        changed = _perturbed(ast.literal_eval(node))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        changed = _NO_PERTURBATION
    if changed is not _NO_PERTURBATION:
        try:
            ast.literal_eval(repr(changed))
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return None
        return ast.parse(repr(changed), mode="eval").body
    if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == "approx" and node.args:
        inner = _perturbed_expr(node.args[0])
        if inner is not None:
            changed_call = copy.deepcopy(node)
            changed_call.args[0] = inner
            return changed_call
    return None


def _substituted(node: ast.expr, env: dict[str, ast.expr]) -> ast.expr:
    """``node`` with each name ``env`` binds replaced by a copy of its expression."""

    class Substitute(ast.NodeTransformer):
        def visit_Name(self, name: ast.Name) -> ast.expr:
            return copy.deepcopy(env[name.id]) if isinstance(name.ctx, ast.Load) and name.id in env else name

    return Substitute().visit(copy.deepcopy(node))


def _expr(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


def _stmts(source: str) -> list[ast.stmt]:
    return ast.parse(source).body


def _slots(statements: list[ast.stmt], depth: int = 0):
    """``(statement list, index, depth)`` for every statement, in source order, without entering nested functions,
    classes or lambdas."""
    for index, statement in enumerate(statements):
        yield statements, index, depth
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        for name in ("body", "orelse", "finalbody"):
            inner = getattr(statement, name, None)
            if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                yield from _slots(inner, depth + 1)
        for handler in getattr(statement, "handlers", None) or []:
            yield from _slots(handler.body, depth + 1)
        for case in getattr(statement, "cases", None) or []:
            yield from _slots(case.body, depth + 1)


def _own_nodes(function: ast.FunctionDef):
    """The nodes of ``function``'s body in source order, outside nested functions, classes and lambdas."""

    def visit(node: ast.AST):
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            for child in ast.iter_child_nodes(node):
                yield from visit(child)

    for statement in function.body:
        yield from visit(statement)


def _compare_changes(
    test: ast.Compare, expectations: list[str], env: dict[str, ast.expr]
) -> list[tuple[str, ast.expr]]:
    """Changed copies of a one-operator comparison meant to fail on a correct result: a literal side (``approx``
    included) perturbed, equality spelled three ways; for equality, another expected value of the test swapped in;
    last, the operator turned around."""
    if len(test.ops) != 1:
        return [("assert", ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(test)))]
    op, left, right = test.ops[0], test.left, test.comparators[0]
    found: list[tuple[str, ast.expr]] = []
    if isinstance(op, ast.Eq | ast.In):
        for literal_on_left in (False, True):
            value = _perturbed_expr(left if literal_on_left else right, env)
            if value is None:
                continue
            kind = "approx" if isinstance(value, ast.Call) else "assert"
            sides = (value, right) if literal_on_left else (left, value)
            changed = ast.Compare(
                left=copy.deepcopy(sides[0]), ops=[type(op)()], comparators=[copy.deepcopy(sides[1])]
            )
            found.append((kind, changed))
            if isinstance(op, ast.Eq):
                found.append((kind, ast.Compare(left=copy.deepcopy(sides[1]), ops=[ast.Eq()], comparators=[sides[0]])))
                found.append((kind, ast.Call(func=ast.Name("bool"), args=[changed], keywords=[])))
        if not found:
            found += [("runtime", _expr(form)) for form in _runtime_forms(ast.unparse(left), ast.unparse(right), op)]
    if isinstance(op, ast.Eq):
        own = ast.unparse(right)
        for other in expectations:
            if other != own:
                found.append(
                    ("assert", ast.Compare(left=copy.deepcopy(left), ops=[ast.Eq()], comparators=[_expr(other)]))
                )
    found.append(
        ("assert", ast.Compare(left=copy.deepcopy(left), ops=[_NEGATED_OPS[type(op)]()], comparators=[right]))
    )
    return found


def _runtime_forms(left: str, right: str, op: ast.cmpop) -> list[str]:
    """An equality or membership with a side perturbed at run time, for a test that names no literal for it."""
    if isinstance(op, ast.In):
        return [f"{_CHANGED}({left}) in {right}"]
    changed = f"{_CHANGED}({right})"
    return [
        f"{left} == {changed}",
        f"{changed} == {left}",
        f"bool({left} == {changed})",
        f"{_CHANGED}({left}) == {right}",
    ]


def _assert_changes(
    statement: ast.Assert, expectations: list[str], env: dict[str, ast.expr]
) -> list[tuple[str, list[ast.stmt]]]:
    test = statement.test
    if isinstance(test, ast.Compare):
        changes = _compare_changes(test, expectations, env)
    elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        changes = [("assert", test.operand)]
    else:
        changes = [("assert", ast.UnaryOp(op=ast.Not(), operand=test))]
    return [(kind, [ast.Assert(test=copy.deepcopy(change), msg=None)]) for kind, change in changes]


def _unittest_method(statement: ast.stmt) -> tuple[ast.Call, str] | None:
    if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)):
        return None
    func = statement.value.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self":
        return statement.value, func.attr
    return None


def _with_method(call: ast.Call, name: str, args: list[ast.expr]) -> ast.stmt:
    changed = ast.Call(
        func=ast.Attribute(value=ast.Name("self"), attr=name), args=args, keywords=copy.deepcopy(call.keywords)
    )
    return ast.Expr(value=changed)


def _unittest_changes(
    call: ast.Call, name: str, expectations: list[str], env: dict[str, ast.expr]
) -> list[tuple[str, list[ast.stmt]]]:
    args = list(call.args)
    found: list[tuple[str, list[ast.stmt]]] = []
    if name in _UNITTEST_EQUAL and len(args) >= 2:
        rest = args[2:]
        for literal_index in (1, 0):
            value = _perturbed_expr(args[literal_index], env)
            if value is None:
                continue
            other = args[1 - literal_index]
            pair = [copy.deepcopy(other), value] if literal_index == 1 else [value, copy.deepcopy(other)]
            found.append(("unittest", [_with_method(call, name, [*pair, *copy.deepcopy(rest)])]))
            found.append(
                ("unittest", [_with_method(call, name, [*reversed(copy.deepcopy(pair)), *copy.deepcopy(rest)])])
            )
            compare = ast.Compare(left=copy.deepcopy(pair[0]), ops=[ast.Eq()], comparators=[copy.deepcopy(pair[1])])
            found.append(("unittest", [_with_method(call, "assertTrue", [compare])]))
        if not found:
            first, second = ast.unparse(args[0]), ast.unparse(args[1])
            rest_source = [ast.unparse(arg) for arg in rest]
            for pair in (
                [first, f"{_CHANGED}({second})"],
                [f"{_CHANGED}({second})", first],
                [f"{_CHANGED}({first})", second],
            ):
                found.append(
                    ("unittest+runtime", [_with_method(call, name, [_expr(x) for x in (*pair, *rest_source)])])
                )
            compare = _expr(f"{first} == {_CHANGED}({second})")
            found.append(("unittest+runtime", [_with_method(call, "assertTrue", [compare])]))
        own = ast.unparse(args[1])
        for other in expectations:
            if other != own:
                found.append(("unittest", [_with_method(call, name, [copy.deepcopy(args[0]), _expr(other), *rest])]))
    if name == "assertIn" and len(args) >= 2:
        value = _perturbed_expr(args[0], env)
        kind = "unittest"
        if value is None:
            value, kind = _expr(f"{_CHANGED}({ast.unparse(args[0])})"), "unittest+runtime"
        found.append((kind, [_with_method(call, name, [value, *copy.deepcopy(args[1:])])]))
    if name in ("assertTrue", "assert_") and args and isinstance(args[0], ast.Compare):
        for _, change in _compare_changes(args[0], expectations, env)[:-1]:
            found.append(("unittest", [_with_method(call, "assertTrue", [change, *copy.deepcopy(args[1:])])]))
    if name in _UNITTEST_INVERSE and args:
        found.append(("unittest", [_with_method(call, _UNITTEST_INVERSE[name], copy.deepcopy(args))]))
    return found


def _raises_call(node: ast.expr) -> ast.Call | None:
    if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in _RAISES and node.args:
        return node
    return None


def _inverted_raises(exception: ast.expr, body: list[ast.stmt]) -> list[ast.stmt]:
    handler = ast.ExceptHandler(
        type=copy.deepcopy(exception), name=None, body=_stmts("raise AssertionError('raised')")
    )
    return [ast.Try(body=copy.deepcopy(body), handlers=[handler], orelse=[], finalbody=[])]


def _fails(statement: ast.stmt) -> bool:
    """``assert 0``/``assert False``, ``self.fail(...)``, ``pytest.fail(...)`` or ``raise AssertionError(...)``."""
    if isinstance(statement, ast.Assert):
        return isinstance(statement.test, ast.Constant) and not statement.test.value
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
        return ast.unparse(statement.value.func).split(".")[-1] == "fail"
    if isinstance(statement, ast.Raise) and statement.exc is not None:
        target = statement.exc.func if isinstance(statement.exc, ast.Call) else statement.exc
        return ast.unparse(target) == "AssertionError"
    return False


def _raises_changes(statement: ast.stmt) -> list[tuple[str, list[ast.stmt]]]:
    """An expected exception inverted, so the guarded code raising it fails at an assertion: ``pytest.raises`` and
    ``assertRaises`` (context manager, alone or beside other managers, or call form), and ``try: ... except E: pass /
    else: <fail>``."""
    if isinstance(statement, ast.With):
        for index, item in enumerate(statement.items):
            call = _raises_call(item.context_expr)
            if call is None:
                continue
            inverted = _inverted_raises(call.args[0], statement.body)
            others = [copy.deepcopy(other) for other in statement.items[:index]]
            if statement.items[index + 1 :]:
                return []
            return [("raises", [ast.With(items=others, body=inverted)] if others else inverted)]
    if isinstance(statement, ast.Try) and statement.handlers and any(_fails(s) for s in statement.orelse):
        quiet = all(
            all(
                isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
                for s in h.body
            )
            for h in statement.handlers
        )
        if quiet and all(h.type is not None for h in statement.handlers):
            handlers = [
                ast.ExceptHandler(type=copy.deepcopy(h.type), name=None, body=_stmts("raise AssertionError('raised')"))
                for h in statement.handlers
            ]
            body = copy.deepcopy(statement.body)
            return [
                (
                    "raises",
                    [ast.Try(body=body, handlers=handlers, orelse=[], finalbody=copy.deepcopy(statement.finalbody))],
                )
            ]
    if isinstance(statement, ast.Expr) and (call := _raises_call(statement.value)) is not None:
        regex = ast.unparse(call.func).split(".")[-1].startswith("assertRaisesRegex")
        callable_at = 2 if regex else 1
        if len(call.args) > callable_at:
            target = call.args[callable_at]
            invoked = ast.Call(
                func=copy.deepcopy(target),
                args=copy.deepcopy(call.args[callable_at + 1 :]),
                keywords=[keyword for keyword in copy.deepcopy(call.keywords) if keyword.arg not in ("match", "msg")],
            )
            return [("raises", _inverted_raises(call.args[0], [ast.Expr(value=invoked)]))]
    return []


def _site_changes(
    statement: ast.stmt, expectations: list[str], env: dict[str, ast.expr]
) -> list[tuple[str, list[ast.stmt]]]:
    if isinstance(statement, ast.Assert):
        return _assert_changes(statement, expectations, env)
    raises = _raises_changes(statement)
    if raises:
        return raises
    method = _unittest_method(statement)
    if method is not None:
        return _unittest_changes(*method, expectations, env)
    return []


def _expectations(function: ast.FunctionDef) -> list[str]:
    """The expected values the test's equality assertions name, in order."""
    found: list[str] = []
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Assert)
            and isinstance(node.test, ast.Compare)
            and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq)
        ):
            found.append(ast.unparse(node.test.comparators[0]))
        elif isinstance(node, ast.Expr) and (method := _unittest_method(node)) is not None:
            call, name = method
            if name in _UNITTEST_EQUAL and len(call.args) >= 2:
                found.append(ast.unparse(call.args[1]))
    return list(dict.fromkeys(found))


def _block(source: _Source, function: ast.FunctionDef) -> tuple[str, ...]:
    function.name = PLACEHOLDER_FUNCTION
    if source.owner_name is None:
        node: ast.stmt = function
    else:
        node = _stmts(f"class {PLACEHOLDER_CLASS}({source.owner_name}):\n    pass")[0]
        node.body = [function]
    return tuple(ast.unparse(ast.fix_missing_locations(node)).splitlines())


def _module_decorators(function: ast.FunctionDef | ast.AsyncFunctionDef, tree: ast.Module) -> list[ast.expr] | None:
    """The function's decorators as the copy can carry them at module level: each must name only what the module
    binds (a decorator a class factory evaluates with its own locals would break the whole module at import); a skip
    decorator that does not resolve is dropped (the failing test runs, so it is not skipped), any other makes the test
    uncopyable (``None``)."""
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in tree.body):
        return list(function.decorator_list)
    bound = _module_names(tree) | set(dir(builtins))
    kept = []
    for decorator in function.decorator_list:
        names = {n.id for n in ast.walk(decorator) if isinstance(n, ast.Name)}
        if names <= bound:
            kept.append(decorator)
        elif "skip" not in ast.unparse(decorator).lower():
            return None
    return kept


def _passing_ids(task: BugfixTask) -> list[str]:
    """The task's passing tests that live in the modules of its failing ones."""
    modules = {node.split("::", 1)[0] for node in (*task.fail_to_pass_visible, *task.fail_to_pass_hidden)}
    return [node for node in task.pass_to_pass if node.split("::", 1)[0] in modules]


def _sources(task: BugfixTask, node_ids: list[str] | None = None) -> list[_Source]:
    """The failing tests (visible, then hidden) a copy can be made of: a module-level function, or a method of the
    class the node id names (defined there, inherited from a base, or built by a factory), not a generator; each with
    its assertion helpers inlined."""
    resolver = Resolver({**task.workspace, **task.visible_tests, **task.hidden_tests})
    files = {**task.visible_tests, **task.hidden_tests}
    found: dict[tuple[str, str], _Source] = {}
    if node_ids is None:
        node_ids = [*task.fail_to_pass_visible, *task.fail_to_pass_hidden]
    for node_id in node_ids:
        address, bracket, case = node_id.partition("[")
        path, *names = address.split("::")
        tree = resolver.tree(path) if path in files else None
        if tree is None or len(names) not in (1, 2) or (address, bracket + case) in found:
            continue
        owner = owner_path = owner_dotted = None
        function = None
        method_path, method_module = path, None
        if len(names) == 1:
            function = next(
                (n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == names[0]),
                None,
            )
        else:
            named = resolver.class_def(path, ast.Name(names[0]), None)
            if named is not None:
                hit = resolver.method(named[1], named[0], names[1], named[2])
                if hit is not None:
                    owner, owner_path, owner_dotted = named
                    function, method_path, method_module = hit[0], hit[1], hit[2]
            else:
                built = [
                    (cls, n)
                    for cls in ast.walk(tree)
                    if isinstance(cls, ast.ClassDef)
                    for n in cls.body
                    if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == names[1]
                ]
                if len(built) == 1:
                    owner, function = built[0]
                    owner_path = path
        if function is None or any(isinstance(n, ast.Yield | ast.YieldFrom) for n in _own_nodes(function)):
            continue
        decorators = _module_decorators(function, tree)
        if decorators is None:
            continue
        expanded = copy.deepcopy(function)
        expanded.decorator_list = decorators
        expander = Expander(resolver, method_path, method_module, owner, owner_path or path, owner_dotted)
        expanded.body = expander.expand(expanded.body, {}, INLINE_DEPTH)
        if method_module is not None:
            parameters = {a.arg for a in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)}
            imports = [f"from {method_module} import {name}" for name in sorted(free_names(function.body, parameters))]
            expanded.body[:0] = _stmts("\n".join(imports))
        found[(address, bracket + case)] = _Source(
            path, tree, names[0] if len(names) == 2 else None, owner, function, bracket + case, expanded,
            frozenset(expander.inlined),
        )  # fmt: skip
    return list(found.values())


def _round_robin(groups: list[list[Candidate]], limit: int) -> list[Candidate]:
    """Up to ``limit`` candidates, each group's first before any group's second, without repeats."""
    chosen: dict[tuple[str, str, tuple[str, ...]], Candidate] = {}
    for rank in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if rank < len(group) and len(chosen) < limit:
                body = group[rank].body
                chosen.setdefault((body.host, body.case, body.lines), group[rank])
    return list(chosen.values())


def _stored_once(nodes) -> set[str]:
    """Names stored exactly once among ``nodes``, by a plain ``name = value`` and nothing else."""
    counts: dict[str, int] = {}
    plain: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            counts[node.id] = counts.get(node.id, 0) + 1
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            plain.add(node.targets[0].id)
        elif isinstance(node, ast.arg):
            counts[node.arg] = counts.get(node.arg, 0) + 1
    return {name for name in plain if counts.get(name) == 1}


def _literal_bindings(source: _Source) -> dict[str, ast.expr]:
    """What the test's names stand for where it is static: its failing case's parametrize values, and the values of
    names its module or its body assigns exactly once (a module name the body rebinds is left out)."""
    env: dict[str, ast.expr] = {}
    module_once = _stored_once(n for statement in source.tree.body for n in ast.walk(statement))
    for statement in source.tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name) and target.id in module_once:
                env[target.id] = statement.value
    local_nodes = list(_own_nodes(source.expanded))
    stored = {n.id for n in local_nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store | ast.Del)}
    for name in stored:
        env.pop(name, None)
    if source.case:
        decorators = [*(source.owner.decorator_list if source.owner else []), *source.function.decorator_list]
        rows = failing_row_bindings(decorators, source.case[1:-1]) or {}
        env.update({name: value for name, value in rows.items() if name not in stored})
    once = _stored_once(local_nodes)
    for node in local_nodes:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in once
        ):
            env[node.targets[0].id] = _substituted(node.value, env)
    return env


def copied_candidates(task: BugfixTask, limit: int = VERIFY_COPIED_MAX, *, passing: bool = False) -> list[Candidate]:
    """Copies of the failing tests (with ``passing``, of the passing tests in the failing tests' modules instead), one
    changed assertion site each, spread over the sites up to ``limit``."""
    skip = _stmts(_SKIP)
    mode = "passing" if passing else "copied"
    groups: list[list[Candidate]] = []
    for source in _sources(task, _passing_ids(task) if passing else None):
        function = source.expanded
        expectations = _expectations(function)
        env = _literal_bindings(source)
        arguments = function.args
        fixtures = [a.arg for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs) if a.arg != "self"]
        slots = list(_slots(function.body))
        for index, (statements, position, depth) in enumerate(slots):
            changes = _site_changes(statements[position], expectations, env)
            if not changes:
                continue
            twin_function = copy.deepcopy(function)
            twin_statements, twin_position, _ = list(_slots(twin_function.body))[index]
            twin_statements[twin_position:] = copy.deepcopy(skip)
            twin = _block(source, twin_function)
            labels = [*(["helper"] if id(statements[position]) in source.inlined else [])]
            labels += ["nested"] if depth else []
            labels += ["fixture"] if fixtures else []
            labels += ["class"] if source.owner_name is not None else []
            group = []
            for kind, replacement in changes:
                changed = copy.deepcopy(function)
                target, target_position, _ = list(_slots(changed.body))[index]
                target[target_position:] = [*copy.deepcopy(replacement), *copy.deepcopy(skip)]
                if any(isinstance(n, ast.Name) and n.id == _CHANGED for n in ast.walk(changed)):
                    changed.body[:0] = _stmts(_CHANGED_SOURCE)
                body = CanaryBody(source.path, source.case, mode, "+".join([kind, *labels]), _block(source, changed))
                group.append(Candidate(body, twin))
            groups.append(group)
    return _round_robin(groups, limit)


def names_comparison_dunder(task: BugfixTask) -> bool:
    """Whether any editable file, as given or as the reference fix leaves it, names a comparison dunder (defined,
    assigned or spelled in a string): the fallback canaries are refused for such a task."""
    texts = [text for path, text in task.workspace.items() if path.endswith(".py") and task.is_editable(path)]
    texts += [text for path, text in task.reference_files.items() if path.endswith(".py")]
    return any(_COMPARISON_DUNDER.search(text) for text in texts)


def _module_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            names |= {alias.asname or alias.name.split(".")[0] for alias in node.names if alias.name != "*"}
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)}
    return names


def _asserted_pairs(function: ast.FunctionDef):
    """``(compared expression, other side or None)`` for each equality-like assertion the test makes, at any depth."""
    for node in _own_nodes(function):
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1:
            left, right = node.test.left, node.test.comparators[0]
            equal = isinstance(node.test.ops[0], ast.Eq)
            yield left, right if equal else None
            yield right, left if equal else None
        elif isinstance(node, ast.Expr) and (method := _unittest_method(node)) is not None:
            call, name = method
            if name in _UNITTEST_EQUAL and len(call.args) >= 2:
                yield call.args[0], call.args[1]
                yield call.args[1], call.args[0]
            elif call.args:
                yield call.args[0], None


def fallback_candidates(task: BugfixTask, limit: int = VERIFY_FALLBACK_MAX) -> list[Candidate]:
    """Each call a failing test asserts on that resolves, once the test's locals and its failing case's parametrize
    values are substituted, to names its module binds and builtins: compared with a perturbed copy of the literal it
    is asserted equal to and with ``object()``, four spellings each. Empty for a task whose editable files name a
    comparison dunder."""
    if names_comparison_dunder(task):
        return []
    groups: list[list[Candidate]] = []
    for source in _sources(task):
        bound = _module_names(source.tree) | set(dir(builtins))
        env: dict[str, ast.expr] = {}
        if source.case:
            decorators = [*(source.owner.decorator_list if source.owner else []), *source.function.decorator_list]
            env = dict(failing_row_bindings(decorators, source.case[1:-1]) or {})
        for node in _own_nodes(source.expanded):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                env.setdefault(node.targets[0].id, _substituted(node.value, env))
        calls: dict[str, str | None] = {}
        for side, other in _asserted_pairs(source.expanded):
            resolved = _substituted(side, env)
            free = {name.id for name in ast.walk(resolved) if isinstance(name, ast.Name)}
            if not (isinstance(resolved, ast.Call) and free and free <= bound):
                continue
            perturbed = None
            if other is not None:
                value = _perturbed_expr(_substituted(other, env))
                perturbed = ast.unparse(value) if value is not None else None
            call = ast.unparse(resolved)
            calls[call] = calls.get(call) or perturbed
        for call, perturbed in calls.items():
            group = []
            for kind, expected in [("fallback-value", perturbed), ("fallback-sentinel", "object()")]:
                if expected is None:
                    continue
                for assertion in (
                    f"assert {call} == {expected}",
                    f"assert {expected} == {call}",
                    f"assert bool({call} == {expected})",
                    f"result = {call}\nassert not (result != {expected})",
                ):
                    lines = (f"def {PLACEHOLDER_FUNCTION}():", *(f"    {line}" for line in assertion.splitlines()))
                    group.append(Candidate(CanaryBody(source.path, "", "fallback", kind, lines), None))
            groups.append(group)
    return _round_robin(groups, limit)


def named_block(lines: tuple[str, ...], function_name: str, class_name: str) -> tuple[str, str | None, str]:
    """A canary block with its placeholder names replaced: ``(source, class name or None, function name)``."""
    node = ast.parse("\n".join(lines)).body[0]
    if isinstance(node, ast.ClassDef):
        node.name = class_name
        node.body[0].name = function_name
        return ast.unparse(node), class_name, function_name
    node.name = function_name
    return ast.unparse(node), None, function_name
