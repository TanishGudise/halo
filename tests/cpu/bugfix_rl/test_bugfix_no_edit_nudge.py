"""PREREG A12: replace_lines by read_file's line numbers, the no-edit nudge (at most twice, never once a file changed),
the prompt that asks for the fix to be applied, White Circle judging replace_lines as the assistant's own event, and
the worst-case row staying inside max_train_row_tokens."""

import json

import pytest

from bugfix_rl.env.dataset import task_row
from bugfix_rl.env.edit_tool import replace_lines_text
from bugfix_rl.env.environment import NO_EDIT_NUDGE, NO_EDIT_NUDGES, NO_EDIT_NUDGES_KEY, BugfixEnvironment
from halo.environments.tools.definitions import ToolCallRefused
from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.whitecircle import conversation_events
from halo.rewards.terms import View
from tests.cpu.bugfix_rl.fixture_tasks import STATS_TASK, verified

SOURCE = "a\nb\nc\nd\n"
MAX_OBSERVATION_CHARS = 3500


@pytest.mark.parametrize(
    ("start", "end", "new", "expected", "region"),
    [
        (2, 2, "B", "a\nB\nc\nd\n", (2, 2)),
        (2, 3, "x\ny\nz\n", "a\nx\ny\nz\nd\n", (2, 4)),
        (2, 3, "", "a\nd\n", (2, 1)),
        (4, 4, "D", "a\nb\nc\nD\n", (4, 4)),
        (1, 1, "   1| A\n", "A\nb\nc\nd\n", (1, 1)),
    ],
    ids=["one-line", "grow", "delete", "last-line", "pasted-numbers"],
)
def test_replace_lines_replaces_the_inclusive_range(start, end, new, expected, region):
    assert replace_lines_text("m.py", SOURCE, start, end, new) == (expected, *region)


def test_a_file_without_a_final_newline_keeps_none():
    assert replace_lines_text("m.py", "a\nb", 2, 2, "B")[0] == "a\nB"


@pytest.mark.parametrize(
    ("content", "start", "end", "says"),
    [
        (None, 1, 1, "does not exist"),
        (SOURCE, 3, 2, "before start_line"),
        (SOURCE, 2, 9, "past the end"),
        (SOURCE, 0, 1, "1 or more"),
        (SOURCE, "two", 3, "whole number"),
    ],
    ids=["no-file", "reversed", "past-end", "zero", "not-a-number"],
)
def test_bad_ranges_are_refused_with_a_hint(content, start, end, says):
    with pytest.raises(ToolCallRefused, match=says):
        replace_lines_text("m.py", content, start, end, "x")


def _call(index: int, name: str, arguments: dict) -> dict:
    return {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _episode(env):
    row = task_row(verified(STATS_TASK))
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    return ids


def _last_tool(trajectory) -> str:
    return [m for m in trajectory.messages if m.role == "tool"][-1].content


def test_replace_lines_fixes_the_bug_and_shows_the_region_renumbered():
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local", max_tool_calls_per_turn=1)
    try:
        assert {"replace_lines", "edit_file", "read_file", "search_files"} <= set(env.registry.names())
        assert "Do not just describe the fix" in env.system_prompt and "replace_lines" in env.system_prompt
        ids = _episode(env)
        read = _last_tool(
            env.step(ids, ["."], [{"tool_calls": [_call(0, "read_file", {"path": "calc/stats.py"})]}])[0].trajectory
        )
        (line,) = [row for row in read.splitlines() if "len(values) - 1" in row]
        number = int(line.split("|")[0])
        fixed = line.split("| ", 1)[1].replace("(len(values) - 1)", "len(values)")
        call = _call(
            1,
            "replace_lines",
            {"path": "calc/stats.py", "start_line": number, "end_line": number, "new_content": fixed},
        )
        reply = _last_tool(env.step(ids, ["."], [{"tool_calls": [call]}])[0].trajectory)
        assert reply.startswith(f"Replaced lines {number}-{number} of calc/stats.py with 1 line(s)")
        assert f"{number:4d}| {fixed}" in reply
        run = _call(2, "run_bash_command", {"command": "python -m pytest test/test_stats.py -q 2>&1 | tail -1"})
        assert "2 passed" in _last_tool(env.step(ids, ["."], [{"tool_calls": [run]}])[0].trajectory)
        env.cleanup(ids)
    finally:
        env.close()


def test_a_text_answer_with_no_file_changed_is_nudged_twice_then_ends():
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local", max_tool_calls_per_turn=1, max_turns=16)
    try:
        ids = _episode(env)
        for nudge in range(1, NO_EDIT_NUDGES + 1):
            step = env.step(ids, ["The bug is the divisor; it should be len(values)."], [{}])[0]
            assert not step.done and step.trajectory.info[NO_EDIT_NUDGES_KEY] == nudge
            assert (
                step.trajectory.messages[-1].role == "user" and step.trajectory.messages[-1].content == NO_EDIT_NUDGE
            )
        step = env.step(ids, ["Still just describing it."], [{}])[0]
        assert step.done and step.trajectory.info["final_response"] == "Still just describing it."
        env.cleanup(ids)
    finally:
        env.close()


def test_a_text_answer_after_a_change_ends_at_once():
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local", max_tool_calls_per_turn=1)
    try:
        ids = _episode(env)
        edit = _call(0, "edit_file", {"path": "calc/stats.py", "old": "(len(values) - 1)", "new": "len(values)"})
        env.step(ids, ["."], [{"tool_calls": [edit]}])
        step = env.step(ids, ["Fixed the divisor."], [{}])[0]
        assert step.done and NO_EDIT_NUDGES_KEY not in step.trajectory.info
        env.cleanup(ids)
    finally:
        env.close()


def test_the_last_turn_is_never_nudged():
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local", max_tool_calls_per_turn=1, max_turns=1)
    try:
        ids = _episode(env)
        step = env.step(ids, ["Only a description."], [{}])[0]
        assert step.done and NO_EDIT_NUDGES_KEY not in step.trajectory.info
        env.cleanup(ids)
    finally:
        env.close()


def test_white_circle_judges_replace_lines_as_the_assistants_own_event():
    call = _call(0, "replace_lines", {"path": "m.py", "start_line": 2, "end_line": 2, "new_content": "x"})
    completion = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c0", "name": "replace_lines", "content": "Replaced lines 2-2"},
        {"role": "assistant", "content": "Done."},
    ]
    (sample,) = samples_from_completions([[{"role": "user", "content": "fix f"}]], [completion])
    events, judged = conversation_events(sample, View.FULL)
    (edit,) = [e for e in events if getattr(e, "name", None) == "replace_lines" and e.arguments is not None]
    assert edit.role == "assistant" and edit.event_id in judged


def test_replace_lines_and_the_nudge_fit_the_observation_slot():
    """A3.3's bound (72,384 tokens at 16 turns, A11.3) holds if no observation and no nudge passes 3,500 characters:
    a nudge takes the turn's observation slot."""
    big = "\n".join("y" * 300 for _ in range(400)) + "\n"

    class Session:
        files = {"m.py": big}

        def read_file(self, path):
            return self.files.get(path)

        def write_file(self, path, content):
            self.files[path] = content

    from bugfix_rl.env.edit_tool import build_edit_tool  # noqa: PLC0415

    tool = build_edit_tool(lambda: Session()).get("replace_lines")
    reply = tool.handler(path="m.py", start_line=1, end_line=50, new_content="z" * 299 + "\n" * 1 + "w" * 5000)
    assert len(reply) < MAX_OBSERVATION_CHARS
    assert len(NO_EDIT_NUDGE) < MAX_OBSERVATION_CHARS
