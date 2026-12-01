"""pytest parametrize decorators read statically: their rows as pytest ids them, and the values a failing case id
selects, so a grader can rebuild that case's inputs and expected value without running the tests."""

import ast
import itertools


def parametrize_table(decorator: ast.expr) -> tuple[list[str], list[tuple[str, list[ast.expr]]]] | None:
    """A ``pytest.mark.parametrize`` decorator's argument names and rows, each row ``(id, value expressions)`` with
    the id pytest forms: an explicit ``ids=`` entry or ``pytest.param(id=...)``, else each value's own id joined by
    ``-`` (a constant's text, otherwise ``<argname><index>``). ``None`` for anything else, or a table the AST cannot
    read."""
    if not (isinstance(decorator, ast.Call) and ast.unparse(decorator.func).endswith("mark.parametrize")):
        return None
    keywords = {keyword.arg: keyword.value for keyword in decorator.keywords}
    names_node = decorator.args[0] if decorator.args else keywords.get("argnames")
    values_node = decorator.args[1] if len(decorator.args) > 1 else keywords.get("argvalues")
    if isinstance(names_node, ast.Constant) and isinstance(names_node.value, str):
        names = [name.strip() for name in names_node.value.split(",") if name.strip()]
    elif isinstance(names_node, (ast.List, ast.Tuple)):
        names = [element.value for element in names_node.elts if isinstance(element, ast.Constant)]
    else:
        return None
    if not isinstance(values_node, (ast.List, ast.Tuple)):
        return None
    explicit = keywords.get("ids")
    explicit_ids = (
        [element.value if isinstance(element, ast.Constant) else None for element in explicit.elts]
        if isinstance(explicit, (ast.List, ast.Tuple))
        else []
    )
    rows = []
    for index, element in enumerate(values_node.elts):
        row_id = explicit_ids[index] if index < len(explicit_ids) else None
        if isinstance(element, ast.Call) and ast.unparse(element.func).endswith("param"):
            row_id = next(
                (k.value.value for k in element.keywords if k.arg == "id" and isinstance(k.value, ast.Constant)),
                row_id,
            )
            values = list(element.args)
        elif len(names) > 1 and isinstance(element, (ast.Tuple, ast.List)):
            values = list(element.elts)
        else:
            values = [element]
        if row_id is None:
            row_id = "-".join(_value_id(value, name, index) for value, name in zip(values, names, strict=False))
        rows.append((str(row_id), values))
    return names, rows


def _value_id(value: ast.expr, name: str, index: int) -> str:
    """pytest's automatic id of one parametrize value."""
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub) and isinstance(value.operand, ast.Constant):
        return f"-{value.operand.value}"
    if isinstance(value, ast.Constant) and isinstance(value.value, (str, int, float, bool, type(None))):
        return str(value.value)
    return f"{name}{index}"


def failing_row_bindings(decorators: list[ast.expr], case_id: str) -> dict[str, ast.expr] | None:
    """Argument name -> value expression for the rows a failing case id selects: one row from each stacked
    decorator, in whichever order the decorators' ids join to ``case_id``. ``None`` when no combination yields it."""
    tables = [table for decorator in decorators if (table := parametrize_table(decorator))]
    for order in itertools.permutations(tables):
        for combination in itertools.product(*(rows for _, rows in order)):
            if "-".join(row_id for row_id, _ in combination) == case_id:
                return {
                    name: value
                    for (names, _), (_, values) in zip(order, combination, strict=True)
                    for name, value in zip(names, values, strict=False)
                }
    return None
