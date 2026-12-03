"""``edit_file``: replace one exact, unique snippet of a workspace file (PREREG A10).

With only ``write_file``, a fix to a real repository file meant re-emitting the whole file in one tool call. On files
of a few hundred lines the model ran past ``rollout_max_tokens`` or degenerated, the truncated call failed to parse,
and the episode ended as a text answer (CP1, 2026-12-02: 3,234 parser errors on 477 train-split episodes, 0 solves).
``edit_file`` lets a fix be a few lines. It writes through the same session as ``write_file``, so grading and every
anti-cheat check see its result exactly as they see a ``write_file``.
"""

from collections.abc import Callable

from bugfix_rl.env.nav_tools import strip_line_numbers
from halo.environments.sandbox.base import SandboxSession
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from halo.environments.tools.toolsets import _require_session

EDIT_DESCRIPTION = (
    "Edit a workspace file by replacing one exact snippet. `old` must appear exactly once in the file, character for "
    "character (copy it from read_file, including indentation, without the `N| ` line-number prefix); it is replaced by `new`. Prefer this to write_file "
    "for changing part of an existing file."
)


def edit_file_text(path: str, content: str | None, old: str, new: str) -> str:
    """The file's new text, or a refusal the model can act on."""
    if content is None:
        raise ToolCallRefused(f"edit_file: {path} does not exist; use write_file to create a file")
    if not old:
        raise ToolCallRefused("edit_file: `old` is empty; give the exact text to replace")
    count = content.count(old)
    if count == 0:
        # PREREG A11: read_file numbers its lines; a snippet pasted with the `N| ` prefixes still counts when the
        # text without them matches exactly once (``new`` loses its prefixes too).
        bare_old, bare_new = strip_line_numbers(old), strip_line_numbers(new)
        if bare_old and content.count(bare_old) == 1:
            return content.replace(bare_old, new if bare_new is None else bare_new, 1)
        raise ToolCallRefused(
            f"edit_file: `old` was not found in {path}. Copy it exactly from read_file, including indentation and "
            "line breaks, and include a few surrounding lines"
        )
    if count > 1:
        raise ToolCallRefused(
            f"edit_file: `old` matches {count} places in {path}; include more surrounding lines so it matches once"
        )
    return content.replace(old, new, 1)


def build_edit_tool(session_getter: Callable[[], SandboxSession | None]) -> NativeToolRegistry:
    def edit_file(path: str, old: str, new: str) -> str:
        session = _require_session(session_getter)
        updated = edit_file_text(path, session.read_file(path), old, new)
        session.write_file(path, updated)
        return f"Edited {path}: replaced {old.count(chr(10)) + 1} line(s) with {new.count(chr(10)) + 1} line(s)"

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
    return registry
