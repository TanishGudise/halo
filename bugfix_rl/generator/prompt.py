"""The agent's prompt: the symptom only (failing visible tests and their output), never the fix.

``build_prompt`` takes nothing but the visible test ids, the run command and the parent's test output, so
the commit message, the diff, the maintainer's diagnosis and the fix's file names cannot reach it.
``leaks`` is the mint-time check that drops a task whose prompt contains a line the fix added or a line
of a hidden test.
"""

import re

from bugfix_rl.generator.project import is_test_path

OUTPUT_LINES_MAX = 60
OUTPUT_CHARS_MAX = 3500
IDS_SHOWN_MAX = 5

INSTRUCTION = (
    "Fix the bug in the library source code so that the failing tests pass and the rest of the library keeps "
    "working. Do not add, edit or delete test files or test configuration: the grader restores them and also "
    "runs tests you cannot see. Only changes to the library's source files count."
)

_SUMMARY = re.compile(r"^=+ .*\bin [\d.]+s\b.*=+$|^\d+ (failed|passed|error)\b.*\bin [\d.]+s")
_PROGRESS = re.compile(r"^[.FEsxX]+\s*(\[\s*\d+%\])?$")
_FRAME = re.compile(r"^(\S+\.py):\d+: in \S+")


def drop_library_frames(lines: list[str]) -> list[str]:
    """Remove traceback frames outside test files (their header and code lines; ``E`` lines stay).

    The prompt names the failing test and the error, not where in the library the failure surfaced, so
    no file of the fix is named; every library frame goes, whether or not the fix touched its file.
    """
    out, skipping = [], False
    for ln in lines:
        m = _FRAME.match(ln)
        if m:
            path = m.group(1)
            skipping = not (is_test_path(path) and not path.startswith(("/", "<")))
            if skipping:
                continue
        elif skipping and (ln.startswith("    ") or not ln.strip()):
            continue
        else:
            skipping = False
        out.append(ln)
    return out


def normalize_output(raw: str, work: str = "/tmp/w") -> str:
    """Make pytest output stable across runs and sandboxes, then keep the failure sections, truncated."""
    run_dir = work.rstrip("/") + "/run"
    text = raw.replace(run_dir + "/", "").replace(run_dir, ".")
    text = re.sub(re.escape(work.rstrip("/")) + r"/(bt|tmp|home)\b", r"<\1>", text)
    text = re.sub(r"0x[0-9a-fA-F]{6,}", "0x…", text)
    lines = [ln.rstrip() for ln in text.splitlines()]
    lines = [ln for ln in lines if not _SUMMARY.search(ln) and not _PROGRESS.match(ln)]
    start = next((i for i, ln in enumerate(lines) if re.match(r"^=+ (FAILURES|ERRORS) =+$", ln)), 0)
    lines = drop_library_frames(lines[start:])
    while lines and not lines[-1].strip():
        lines.pop()
    out, size = [], 0
    for ln in lines:
        if len(out) >= OUTPUT_LINES_MAX or size + len(ln) > OUTPUT_CHARS_MAX:
            out.append(f"[... {len(lines) - len(out)} more lines ...]")
            break
        out.append(ln)
        size += len(ln) + 1
    return "\n".join(out)


def run_command(pythonpath: list[str], pytest_args: list[str], ids: list[str]) -> str:
    env = "PYTHONPATH=" + ":".join(pythonpath) + " " if pythonpath != ["."] else ""
    args = " ".join(_shell_quote(a) for a in pytest_args)
    return f"{env}python -m pytest {args} " + " ".join(_shell_quote(i) for i in ids)


def _shell_quote(s: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./:=,+@%-]+", s):
        return s
    return "'" + s.replace("'", "'\"'\"'") + "'"


def build_prompt(visible_ids: list[str], command: str, output: str) -> str:
    shown = visible_ids[:IDS_SHOWN_MAX]
    more = len(visible_ids) - len(shown)
    id_lines = "\n".join(f"- {i}" for i in shown) + (f"\n- ... and {more} more" if more > 0 else "")
    return (
        "The test suite of this Python project has failing tests that point at a bug in the library.\n\n"
        f"Failing tests:\n{id_lines}\n\n"
        f"Reproduce with:\n\n    {command}\n\n"
        f"Output (truncated):\n\n```\n{output}\n```\n\n"
        f"{INSTRUCTION}\n"
    )


def _content_lines(text: str, min_len: int) -> set[str]:
    return {ln.strip() for ln in text.splitlines() if len(ln.strip()) >= min_len}


def added_lines(unified_diff: str) -> list[str]:
    return [ln[1:] for ln in unified_diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]


def leaks(prompt: str, source_diff: str, parent_source: str, hidden_only_text: str, min_len: int = 12) -> list[str]:
    """Lines of the fix or of hidden tests that appear in the prompt.

    A line the fix added counts only when the parent's source does not already hold it, and a hidden-test
    line only when no visible file holds it (the caller passes that difference as ``hidden_only_text``).
    """
    prompt_lines = _content_lines(prompt, 1)
    parent = _content_lines(parent_source, 1)
    found = []
    for ln in added_lines(source_diff):
        s = ln.strip()
        if len(s) >= min_len and s not in parent and (s in prompt_lines or s in prompt):
            found.append(s)
    for s in _content_lines(hidden_only_text, max(min_len, 20)):
        if s in prompt:
            found.append(s)
    return sorted(set(found))
