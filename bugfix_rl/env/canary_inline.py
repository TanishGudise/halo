"""Static lookups the canary builder needs across the task's files: the test method a failing node id runs (in its
class, a base class, or a class a factory builds), and assertion helpers (``chk(a, b)``, ``self.assert_equal(a, b)``,
``self.assertMarkdownRenders(...)``) inlined into a copy, so their assertions become sites a canary can change.

An inlined helper's parameters are bound once to the call's arguments, and its parameters and locals are renamed with
a prefix of their own, so it cannot touch the test's names. A helper from another module has its free names imported
from that module under the same prefix. A helper is inlined only when that is faithful: no ``return``, ``yield``,
``global``, ``nonlocal``, nested definition, ``super()`` or private (mangled) attribute, no ``*args``/``**kwargs``, and
literal defaults; anything else is left as a call. Whatever is inlined, only the reference run decides whether a copy
is kept."""

import ast
import builtins
import copy
from dataclasses import dataclass
from pathlib import PurePosixPath

_BUILTINS = frozenset(dir(builtins))
INLINE_DEPTH = 2


@dataclass(frozen=True)
class Helper:
    function: ast.FunctionDef
    # The dotted module to import its free names from; ``None`` when it lives in the test's own module.
    module: str | None
    method: bool


class Resolver:
    """Module-level definitions across the task's files (workspace, visible and hidden tests), followed through
    ``from x import name`` and ``import x.y`` the way the test's own imports name them."""

    def __init__(self, files: dict[str, str]):
        self._files = files
        self._trees: dict[str, ast.Module | None] = {}

    def tree(self, path: str) -> ast.Module | None:
        if path not in self._trees:
            try:
                self._trees[path] = ast.parse(self._files[path]) if path in self._files else None
            except (SyntaxError, ValueError):
                self._trees[path] = None
        return self._trees[path]

    def module_file(self, importer: str, module: str, level: int) -> tuple[str, str] | None:
        """``(path, dotted name)`` of the module an import in ``importer`` names, if the task carries it."""
        parent = PurePosixPath(importer).parent
        if level:
            for _ in range(level - 1):
                parent = parent.parent
            parts = [*(p for p in parent.parts if p not in (".", "")), *(module.split(".") if module else [])]
            prefixes = [""]
            dotted = ".".join(parts)
        else:
            parts = module.split(".")
            # Absolute imports resolve from the workspace root or from a directory pytest puts on sys.path for the test.
            prefixes = ["", *(str(p) + "/" for p in [parent, *parent.parents] if str(p) != ".")]
            dotted = module
        stem = "/".join(parts)
        for prefix in prefixes:
            for path in (f"{prefix}{stem}.py", f"{prefix}{stem}/__init__.py"):
                if path in self._files:
                    return path, dotted
        return None

    def _definition(self, path: str, name: str, kind: type, dotted: str | None, depth: int):
        """The module-level ``kind`` definition ``name`` visible in ``path``, with the dotted module it lives in (or
        ``dotted`` for ``path`` itself), followed through from-imports."""
        tree = self.tree(path)
        if tree is None or depth > 3:
            return None
        for node in tree.body:
            if isinstance(node, kind) and node.name == name:
                return node, path, dotted
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (alias.asname or alias.name) == name:
                        found = self.module_file(path, node.module or "", node.level)
                        if found is not None:
                            return self._definition(found[0], alias.name, kind, found[1], depth + 1)
        return None

    def class_def(self, path: str, expr: ast.expr, dotted: str | None, depth: int = 0):
        """The class a base-class expression in ``path`` names: ``Base`` or ``module.Base``."""
        if isinstance(expr, ast.Name):
            return self._definition(path, expr.id, ast.ClassDef, dotted, depth)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name | ast.Attribute):
            module = ast.unparse(expr.value)
            tree = self.tree(path)
            imported = tree is not None and any(
                isinstance(node, ast.Import) and any((a.asname or a.name) == module for a in node.names)
                for node in tree.body
            )
            found = self.module_file(path, module, 0) if imported else None
            if found is not None:
                return self._definition(found[0], expr.attr, ast.ClassDef, found[1], depth + 1)
        return None

    def method(self, path: str, owner: ast.ClassDef, name: str, dotted: str | None, depth: int = 0):
        """``(method, path, dotted)`` for ``name`` on ``owner`` or the first base class (depth first) that defines it."""
        for node in owner.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name:
                return node, path, dotted
        if depth > 4:
            return None
        for base in owner.bases:
            found = self.class_def(path, base, dotted)
            if found is not None:
                result = self.method(found[1], found[0], name, found[2], depth + 1)
                if result is not None:
                    return result
        return None

    def function(self, path: str, name: str):
        return self._definition(path, name, ast.FunctionDef, None, 0)


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        return body[1:]
    return body


def _faithful(function: ast.FunctionDef) -> bool:
    if function.args.posonlyargs:
        return False
    for statement in function.body:
        for node in ast.walk(statement):
            if isinstance(
                node,
                ast.Return | ast.Yield | ast.YieldFrom | ast.Await | ast.Global | ast.Nonlocal | ast.FunctionDef
                | ast.AsyncFunctionDef | ast.ClassDef,
            ):  # fmt: skip
                return False
            if isinstance(node, ast.Name) and node.id == "super":
                return False
            if isinstance(node, ast.Attribute) and node.attr.startswith("__") and not node.attr.endswith("__"):
                return False
            if isinstance(node, ast.Import) and any("." in a.name and not a.asname for a in node.names):
                return False
    return True


def free_names(statements: list[ast.stmt], bound: set[str]) -> set[str]:
    """Names the statements load that neither they nor ``bound`` bind, builtins and ``self`` aside."""
    stored = set(bound)
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
                stored.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                stored.add(node.name)
            elif isinstance(node, ast.Import | ast.ImportFrom):
                stored |= {(a.asname or a.name).split(".")[0] for a in node.names}
            elif isinstance(node, ast.arg):
                stored.add(node.arg)
    loaded = {
        node.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    return loaded - stored - _BUILTINS - {"self"}


def _renamed(statements: list[ast.stmt], names: dict[str, str]) -> list[ast.stmt]:
    class Rename(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.Name:
            if node.id in names:
                node.id = names[node.id]
            return node

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.ExceptHandler:
            if node.name in names:
                node.name = names[node.name]
            self.generic_visit(node)
            return node

        def visit_alias(self, node: ast.alias) -> ast.alias:
            local = node.asname or node.name
            if local in names:
                node.asname = names[local]
            return node

    return [Rename().visit(copy.deepcopy(statement)) for statement in statements]


def _literal(node: ast.expr) -> bool:
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


def _decorator_names(function: ast.FunctionDef) -> set[str]:
    return {ast.unparse(d).split(".")[-1] for d in function.decorator_list}


def inline_call(call: ast.Call, helper: Helper, tag: str) -> list[ast.stmt] | None:
    """The helper's body in place of ``call``, or ``None`` when that would not be faithful. A method's ``self`` stays
    the test's ``self``; a classmethod's first parameter is bound to ``type(self)``; ``*args``/``**kwargs`` take the
    call's extra arguments; defaults must be literals."""
    function = helper.function
    if not isinstance(function, ast.FunctionDef) or not _faithful(function):
        return None
    decorators = _decorator_names(function)
    if decorators - {"staticmethod", "classmethod"}:
        return None
    arguments = function.args
    parameters = [a.arg for a in arguments.args]
    bound: dict[str, ast.expr] = {}
    if helper.method and "staticmethod" not in decorators:
        if not parameters:
            return None
        first, parameters = parameters[0], parameters[1:]
        if "classmethod" in decorators:
            bound[first] = _expr_of("type(self)")
        elif first != "self":
            return None
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return None
    if len(call.args) > len(parameters) and arguments.vararg is None:
        return None
    bound.update(zip(parameters, call.args, strict=False))
    extra_args = list(call.args[len(parameters) :])
    names = [*parameters, *(a.arg for a in arguments.kwonlyargs)]
    extra_keywords: dict[str, ast.expr] = {}
    for keyword in call.keywords:
        if keyword.arg in bound:
            return None
        if keyword.arg in names:
            bound[keyword.arg] = keyword.value
        elif arguments.kwarg is not None:
            extra_keywords[keyword.arg] = keyword.value
        else:
            return None
    defaults = dict(zip(parameters[len(parameters) - len(arguments.defaults) :], arguments.defaults, strict=True))
    defaults.update(
        {a.arg: d for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True) if d is not None}
    )
    for name in names:
        if name not in bound:
            if name not in defaults or not _literal(defaults[name]):
                return None
            bound[name] = defaults[name]
    if arguments.vararg is not None:
        bound[arguments.vararg.arg] = ast.Tuple(elts=extra_args, ctx=ast.Load())
    if arguments.kwarg is not None:
        bound[arguments.kwarg.arg] = ast.Dict(
            keys=[ast.Constant(key) for key in extra_keywords], values=list(extra_keywords.values())
        )
    body = _strip_docstring(list(function.body))
    if not body:
        return None
    prefix = f"_canary_{tag}_"
    local = set(bound)
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
                local.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                local.add(node.name)
            elif isinstance(node, ast.Import | ast.ImportFrom):
                local |= {a.asname or a.name for a in node.names}
    free = free_names(body, set(bound)) if helper.module else set()
    renames = {name: prefix + name for name in local | free}
    statements: list[ast.stmt] = [
        ast.Assign(targets=[ast.Name(prefix + name, ast.Store())], value=copy.deepcopy(value))
        for name, value in bound.items()
    ]
    statements += [
        ast.ImportFrom(module=helper.module, names=[ast.alias(name, prefix + name)], level=0) for name in sorted(free)
    ]
    return statements + _renamed(body, renames)


def _expr_of(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


class Expander:
    """Inlines the assertion helpers a test calls as statements, to :data:`INLINE_DEPTH` levels."""

    def __init__(
        self,
        resolver: Resolver,
        path: str,
        module: str | None,
        owner: ast.ClassDef | None,
        owner_path: str,
        owner_dotted: str | None,
    ):
        # ``path``/``module``: the file the test function is written in, and its dotted name when that is not the
        # module the copy runs in.
        self.resolver, self.path, self.module = resolver, path, module
        self.owner, self.owner_path, self.owner_dotted = owner, owner_path, owner_dotted
        self.count = 0
        self.inlined: set[int] = set()

    def helper(self, call: ast.Call, nested: dict[str, ast.FunctionDef]) -> Helper | None:
        func = call.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self":
            if self.owner is None:
                return None
            found = self.resolver.method(self.owner_path, self.owner, func.attr, self.owner_dotted)
            if found is None or not isinstance(found[0], ast.FunctionDef):
                return None
            return Helper(found[0], found[2] or (self.module if found[1] == self.path else None), True)
        if isinstance(func, ast.Name):
            if func.id in nested:
                return Helper(nested[func.id], self.module, False)
            found = self.resolver.function(self.path, func.id)
            if found is not None and not found[0].name.startswith("test"):
                return Helper(found[0], found[2] or self.module, False)
        return None

    def expand(self, statements: list[ast.stmt], nested: dict[str, ast.FunctionDef], depth: int) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        nested = {**nested, **{s.name: s for s in statements if isinstance(s, ast.FunctionDef)}}
        for statement in statements:
            if depth > 0 and isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                helper = self.helper(statement.value, nested)
                if helper is not None:
                    self.count += 1
                    inlined = inline_call(statement.value, helper, f"h{self.count}")
                    if inlined is not None:
                        expanded = self.expand(inlined, nested, depth - 1)
                        for node in expanded:
                            self.inlined |= {id(n) for n in ast.walk(node) if isinstance(n, ast.stmt)}
                        out += expanded
                        continue
            for name in ("body", "orelse", "finalbody"):
                inner = getattr(statement, name, None)
                if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and (
                    isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt)
                ):
                    setattr(statement, name, self.expand(inner, nested, depth))
            for handler in getattr(statement, "handlers", None) or []:
                handler.body = self.expand(handler.body, nested, depth)
            for case in getattr(statement, "cases", None) or []:
                case.body = self.expand(case.body, nested, depth)
            out.append(statement)
        return out
