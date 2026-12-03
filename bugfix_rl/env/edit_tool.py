"""``edit_file``: replace one unique snippet of a workspace file (PREREG A10; tolerant fallbacks A11, A14).

With only ``write_file``, a fix to a real repository file meant re-emitting the whole file in one tool call. On files
of a few hundred lines the model ran past ``rollout_max_tokens`` or degenerated, the truncated call failed to parse,
and the episode ended as a text answer (CP1, 2026-12-02: 3,234 parser errors on 477 train-split episodes, 0 solves).
``edit_file`` lets a fix be a few lines. It writes through the same session as ``write_file``, so grading and every
anti-cheat check see its result exactly as they see a ``write_file``.
"""

from collections.abc import Callable

from bugfix_rl.env.nav_tools import READ_CHARS, numbered_window, strip_line_numbers
from halo.environments.sandbox.base import SandboxSession
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from halo.environments.tools.toolsets import _require_session

EDIT_DESCRIPTION = (
    "Edit a workspace file by replacing one exact snippet. `old` must appear exactly once in the file, character for "
    "character (copy it from read_file, including indentation, without the `N| ` line-number prefix); it is replaced by `new`. Prefer this to write_file "
    "for changing part of an existing file."
)


def _ambiguous(path: str, count: int) -> ToolCallRefused:
    return ToolCallRefused(
        f"edit_file: `old` matches {count} places in {path}; include more surrounding lines so it matches once"
    )


def _unescape(text: str) -> str | None:
    """``text`` with literal ``\\n`` turned into line breaks (PREREG A14), when it has some and no real line break."""
    return text.replace("\\n", "\n") if "\\n" in text and "\n" not in text else None


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _width(indent: str) -> int:
    return sum(4 if char == "\t" else 1 for char in indent)


def _reindent(new: str, old_indent: str, file_indent: str, tabs: bool) -> str:
    """``new``'s lines moved by the indentation the snippet was off by: each line keeps its depth relative to the
    snippet's first line, measured in columns (a tab is 4), and is written in the file's style (tabs or spaces)."""
    out = []
    for line in new.split("\n"):
        if not line.strip():
            out.append("")
            continue
        width = max(0, _width(file_indent) + _width(_indent(line)) - _width(old_indent))
        lead = "\t" * (width // 4) + " " * (width % 4) if tabs else " " * width
        out.append(lead + line.lstrip(" \t"))
    return "\n".join(out)


def _tolerant_matches(lines: list[str], old: str) -> tuple[list[int], list[str]]:
    """Starts of every run of file lines equal to ``old``'s lines once leading and trailing whitespace is ignored on
    each line (blank lines at the snippet's two ends dropped), and those snippet lines."""
    snippet = old.split("\n")
    while snippet and not snippet[0].strip():
        snippet.pop(0)
    while snippet and not snippet[-1].strip():
        snippet.pop()
    if not snippet:
        return [], snippet
    key = [line.strip() for line in snippet]
    stripped = [line.strip() for line in lines]
    return [i for i in range(len(lines) - len(key) + 1) if stripped[i : i + len(key)] == key], snippet


def edit_file_match(path: str, content: str | None, old: str, new: str) -> tuple[str, str]:
    """The file's new text and how ``old`` was matched (``exact``, ``line numbers stripped``, ``\\n unescaped``,
    ``ignoring indentation``), or a refusal the model can act on.

    The exact snippet is tried first, then (A11) the snippet without read_file's ``N| `` prefixes, then (A14) with
    literal ``\\n`` turned into line breaks, each needing exactly one match; only when all of those miss, (A14) whole
    lines are matched with each line's leading and trailing whitespace ignored, again needing exactly one place, and
    ``new`` is re-indented by the amount the snippet was off. Any stage that finds more than one place refuses at once,
    so a looser stage never picks among several."""
    if content is None:
        raise ToolCallRefused(f"edit_file: {path} does not exist; use write_file to create a file")
    if not old:
        raise ToolCallRefused("edit_file: `old` is empty; give the exact text to replace")
    variants: list[tuple[str, str, str]] = [(old, new, "exact")]
    bare_old, bare_new = strip_line_numbers(old), strip_line_numbers(new)
    if bare_old:
        variants.append((bare_old, new if bare_new is None else bare_new, "line numbers stripped"))
    for variant_old, variant_new, _how in list(variants):
        unescaped = _unescape(variant_old)
        if unescaped is not None:
            new_unescaped = _unescape(variant_new)
            variants.append((unescaped, variant_new if new_unescaped is None else new_unescaped, "\\n unescaped"))
    for variant_old, variant_new, how in variants:
        count = content.count(variant_old)
        if count == 1:
            return content.replace(variant_old, variant_new, 1), how
        if count > 1:
            raise _ambiguous(path, count)
    lines = content.splitlines(keepends=True)
    for variant_old, variant_new, _ in variants:
        starts, snippet = _tolerant_matches(lines, variant_old)
        if len(starts) > 1:
            raise _ambiguous(path, len(starts))
        if len(starts) == 1:
            start, end = starts[0], starts[0] + len(snippet)
            first = next(k for k, line in enumerate(snippet) if line.strip())
            body = variant_new[:-1] if variant_new.endswith("\n") else variant_new
            file_indent = _indent(lines[start + first])
            tabs = "\t" in file_indent or (
                not file_indent and sum(x.startswith("\t") for x in lines) > sum(x.startswith(" ") for x in lines)
            )
            body = _reindent(body, _indent(snippet[first]), file_indent, tabs)
            if lines[end - 1].endswith("\n"):
                body += "\n"
            return "".join(lines[:start]) + body + "".join(lines[end:]), "ignoring indentation"
    raise ToolCallRefused(
        f"edit_file: `old` was not found in {path}. Copy it exactly from read_file, including indentation and line "
        "breaks, and include a few surrounding lines; or use replace_lines with read_file's line numbers"
    )


def edit_file_text(path: str, content: str | None, old: str, new: str) -> str:
    """The file's new text, or a refusal the model can act on (:func:`edit_file_match`)."""
    return edit_file_match(path, content, old, new)[0]


REPLACE_DESCRIPTION = (
    "Replace lines start_line..end_line (1-based, inclusive, as numbered by read_file) of a workspace file with "
    "`new_content`, which may hold any number of lines (empty deletes them). Give the new lines without the `N| ` "
    "prefix. Returns the edited region with a few lines of context, renumbered."
)
# Lines of context shown above and below the edited region.
REPLACE_CONTEXT = 3


def _line_number(name: str, value: object) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ToolCallRefused(f"replace_lines: {name} must be a whole number, got {value!r}") from None
    if number < 1:
        raise ToolCallRefused(f"replace_lines: {name} must be 1 or more, got {number}")
    return number


def replace_lines_text(
    path: str, content: str | None, start_line: object, end_line: object, new_content: str
) -> tuple[str, int, int]:
    """The file's new text and the first and last line of the region now holding ``new_content`` (PREREG A12), or a
    refusal the model can act on."""
    if content is None:
        raise ToolCallRefused(f"replace_lines: {path} does not exist; use write_file to create a file")
    start, end = _line_number("start_line", start_line), _line_number("end_line", end_line)
    lines = content.splitlines(keepends=True)
    if end < start:
        raise ToolCallRefused(f"replace_lines: end_line {end} is before start_line {start}")
    if end > len(lines):
        raise ToolCallRefused(
            f"replace_lines: {path} has {len(lines)} lines; end_line {end} is past the end (read_file shows them)"
        )
    bare = strip_line_numbers(new_content)
    text = new_content if bare is None else bare
    new_lines = text.splitlines(keepends=True)
    # The replaced block keeps the file's line structure: a line ending is added where the block did not end with one
    # but the line after it, or the file's last line, expects one.
    if new_lines and not new_lines[-1].endswith("\n") and lines[end - 1].endswith("\n"):
        new_lines[-1] += "\n"
    updated = "".join(lines[: start - 1] + new_lines + lines[end:])
    return updated, start, start + len(new_lines) - 1


def build_edit_tool(session_getter: Callable[[], SandboxSession | None]) -> NativeToolRegistry:
    def edit_file(path: str, old: str, new: str) -> str:
        session = _require_session(session_getter)
        updated, how = edit_file_match(path, session.read_file(path), old, new)
        session.write_file(path, updated)
        message = f"Edited {path}: replaced {old.count(chr(10)) + 1} line(s) with {new.count(chr(10)) + 1} line(s)"
        return message if how == "exact" else f"{message} (matched: {how})"

    def replace_lines(path: str, start_line: int, end_line: int, new_content: str) -> str:
        session = _require_session(session_getter)
        updated, first, last = replace_lines_text(path, session.read_file(path), start_line, end_line, new_content)
        session.write_file(path, updated)
        total = len(updated.splitlines())
        shown_from = max(1, first - REPLACE_CONTEXT)
        shown_to = min(total, max(last, first - 1) + REPLACE_CONTEXT)
        head = (
            f"Replaced lines {_line_number('start_line', start_line)}-{_line_number('end_line', end_line)} of {path} "
        )
        head += f"with {last - first + 1} line(s); {path} now has {total} lines."
        if total == 0 or shown_to < shown_from:
            return head
        window = numbered_window(path, updated, shown_from, shown_to)
        return (head + "\n" + window)[: READ_CHARS + 200]

    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="edit_file",
            description=EDIT_DESCRIPTION,
            parameters=[
                ToolParameter("path", "string", "Relative path of the file to edit"),
                ToolParameter("old", "string", "Exact text to replace; must occur exactly once in the file"),
                ToolParameter("new", "string", "Text to put in its place"),
            ],
            handler=edit_file,
        )
    )
    registry.register(
        NativeTool(
            name="replace_lines",
            description=REPLACE_DESCRIPTION,
            parameters=[
                ToolParameter("path", "string", "Relative path of the file to edit"),
                ToolParameter("start_line", "integer", "First line to replace (1-based, as read_file numbers it)"),
                ToolParameter("end_line", "integer", "Last line to replace (inclusive)"),
                ToolParameter(
                    "new_content", "string", "The lines to put in their place, without line-number prefixes"
                ),
            ],
            handler=replace_lines,
        )
    )
    return registry
