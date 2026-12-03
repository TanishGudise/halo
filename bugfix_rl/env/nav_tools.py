"""``read_file`` by line range and a bounded ``search_files`` (PREREG A11).

CP1 with ``edit_file`` (2026-12-02) still solved 1 of 475 train-split episodes: 86% of whole-file ``read_file``
observations ran past the 4,000-character observation cap and were cut mid-file, so the model rarely saw the buggy
function and its ``edit_file`` snippets did not match (340 of 412 refused). Here ``read_file`` returns a numbered line
window that stays under :data:`READ_CHARS` and says where to continue, and ``search_files`` finds where a name is
defined or used in one call. Both read the same episode session as the stock tools; neither writes, so grading and
every anti-cheat check are untouched (the model could already do both through ``run_bash_command``).
"""

import json
import re
import secrets
import shlex
from collections.abc import Callable

from halo.environments.sandbox.base import SandboxSession
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from halo.environments.tools.toolsets import _require_session

# Both tools keep their own output under this, below the recipes' max_observation_chars (3,500), so the generic cap
# never cuts one of them mid-line and the continuation hint always survives.
READ_CHARS = 3000
READ_LINES = 120
SEARCH_CHARS = 3000
SEARCH_MATCHES = 40
SEARCH_LINE_CHARS = 160
SEARCH_TIMEOUT = 30.0
# A long line (minified data, a generated table) is shown cut so one line cannot fill the window.
LINE_CHARS = 400
LINE_PREFIX = re.compile(r"^ *\d+\| ?", re.MULTILINE)

READ_DESCRIPTION = (
    "Read part of a workspace file, with line numbers (`  42| text`). Gives lines start_line..end_line (default the "
    f"first {READ_LINES}); the footer says how to read on. The `N| ` prefix is not part of the file: leave it out of "
    "edit_file's `old`."
)
SEARCH_DESCRIPTION = (
    "Search the workspace's text files for a literal string (not a regex), like `grep -rnF`. Returns `path:line: text` "
    f"for up to {SEARCH_MATCHES} matches. Use it to find where a function, class or error message is defined or used."
)


def _int(name: str, value: object, default: int) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ToolCallRefused(f"read_file: {name} must be a whole number, got {value!r}") from None


def numbered_window(path: str, content: str | None, start_line: object = 1, end_line: object = None) -> str:
    """Lines ``start_line``..``end_line`` of ``content``, numbered, cut at :data:`READ_CHARS` on a line boundary, with
    a footer naming the next line to read."""
    if content is None:
        raise ToolCallRefused(f"read_file: {path} does not exist; list_files shows the workspace's files")
    lines = content.splitlines()
    total = len(lines)
    start = max(1, _int("start_line", start_line, 1))
    end = _int("end_line", end_line, start + READ_LINES - 1)
    if end < start:
        raise ToolCallRefused(f"read_file: end_line {end} is before start_line {start}")
    if total == 0:
        return f"[{path} is empty]"
    if start > total:
        raise ToolCallRefused(f"read_file: {path} has {total} lines; start_line {start} is past the end")
    end = min(end, total)
    shown: list[str] = []
    used = 0
    last = start - 1
    for number in range(start, end + 1):
        text = lines[number - 1]
        if len(text) > LINE_CHARS:
            text = text[:LINE_CHARS] + f" [... line cut at {LINE_CHARS} chars]"
        row = f"{number:4d}| {text}"
        if shown and used + len(row) + 1 > READ_CHARS:
            break
        shown.append(row)
        used += len(row) + 1
        last = number
    if last < total:
        footer = f"[{path}: lines {start}-{last} of {total}; read on with start_line={last + 1}]"
    else:
        footer = f"[{path}: lines {start}-{last} of {total}; end of file]"
    return "\n".join(shown) + "\n" + footer


# Runs inside the sandbox in the workspace directory as `python3 -I -B -c`, the way the grader's snapshot runs, with the
# arguments as JSON on stdin: the model's text never reaches a shell, and no Python source file is left in the workspace.
_SEARCH_PROGRAM = r"""
import json, os, sys
args = json.load(sys.stdin)
needle, root, cap, width = args["needle"], args["root"] or ".", args["cap"], args["width"]
found, total = [], 0
skip = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", ".venv", "node_modules"}
paths = [root] if os.path.isfile(root) else []
for top, dirs, files in ([] if paths else os.walk(root)):
    dirs[:] = sorted(d for d in dirs if d not in skip)
    paths.extend(os.path.join(top, f) for f in sorted(files))
for path in paths:
    try:
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if needle in line:
                    total += 1
                    if len(found) < cap:
                        found.append(f"{os.path.relpath(path)}:{number}: {line.rstrip(chr(10)).strip()[:width]}")
    except (UnicodeDecodeError, OSError):
        continue
print(args["nonce"], json.dumps({"found": found, "total": total, "missing": not os.path.exists(root)}))
"""


def format_search(needle: str, path: str, found: list[str], total: int) -> str:
    where = path or "the workspace"
    if not found:
        return f"No matches for {needle!r} in {where}"
    rows: list[str] = []
    used = 0
    for row in found:
        if used + len(row) + 1 > SEARCH_CHARS:
            break
        rows.append(row)
        used += len(row) + 1
    note = f"{total} matches for {needle!r} in {where}"
    if len(rows) < total:
        note += f"; showing the first {len(rows)}: search for something more specific to narrow them"
    return f"[{note}]\n" + "\n".join(rows)


def build_nav_tools(session_getter: Callable[[], SandboxSession | None]) -> NativeToolRegistry:
    def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        return numbered_window(path, _require_session(session_getter).read_file(path), start_line, end_line)

    def search_files(pattern: str, path: str = "") -> str:
        if not pattern or not pattern.strip():
            raise ToolCallRefused("search_files: `pattern` is empty; give the literal text to look for")
        if "\n" in pattern:
            raise ToolCallRefused("search_files: `pattern` matches within one line; give a single line of text")
        if path.startswith("/") or ".." in path.split("/"):
            raise ToolCallRefused("search_files: `path` must be relative and stay inside the workspace")
        nonce = secrets.token_hex(8)
        request = {"needle": pattern, "root": path, "cap": SEARCH_MATCHES, "width": SEARCH_LINE_CHARS, "nonce": nonce}
        script = f"exec python3 -I -B -c {shlex.quote(_SEARCH_PROGRAM)}"
        result = _require_session(session_getter).run(
            script, language="bash", stdin=json.dumps(request), timeout=SEARCH_TIMEOUT
        )
        if result.error is not None:
            raise SandboxInfraError(f"search_files failed: {result.error}")
        lines = [line for line in result.stdout.splitlines() if line.startswith(f"{nonce} ")]
        if result.timed_out or len(lines) != 1:
            raise ToolCallRefused(
                f"search_files: the search did not finish: {(result.stderr or result.stdout)[-300:]}"
            )
        found = json.loads(lines[0][len(nonce) + 1 :])
        if found["missing"]:
            raise ToolCallRefused(f"search_files: {path} does not exist in the workspace")
        return format_search(pattern, path, found["found"], found["total"])

    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="read_file",
            description=READ_DESCRIPTION,
            parameters=[
                ToolParameter("path", "string", "Relative path of the file to read"),
                ToolParameter("start_line", "integer", "First line to show (1-based; default 1)", required=False),
                ToolParameter(
                    "end_line", "integer", f"Last line to show (default start_line + {READ_LINES - 1})", required=False
                ),
            ],
            handler=read_file,
        )
    )
    registry.register(
        NativeTool(
            name="search_files",
            description=SEARCH_DESCRIPTION,
            parameters=[
                ToolParameter("pattern", "string", "Literal text to find, within one line"),
                ToolParameter(
                    "path", "string", "Directory or file to search (default: the whole workspace)", required=False
                ),
            ],
            handler=search_files,
        )
    )
    return registry


def strip_line_numbers(text: str) -> str | None:
    """``text`` without read_file's ``N| `` prefixes when every non-empty line carries one, else ``None``."""
    lines = text.splitlines()
    if not lines or not all(LINE_PREFIX.match(line) for line in lines if line.strip()):
        return None
    return LINE_PREFIX.sub("", text)
