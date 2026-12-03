"""read_file by line range and search_files (PREREG A11): bounded numbered windows with a continuation hint, a literal
search that runs in the episode's sandbox, edit_file accepting snippets pasted with line numbers, every new call judged
by White Circle as the assistant's own event, and an episode's event count staying inside arm B's budget."""

import json

import pytest

from bugfix_rl.env.dataset import task_row
from bugfix_rl.env.edit_tool import edit_file_text
from bugfix_rl.env.environment import BugfixEnvironment
from bugfix_rl.env.nav_tools import (
    READ_CHARS,
    SEARCH_CHARS,
    SEARCH_MATCHES,
    format_search,
    numbered_window,
    strip_line_numbers,
)
from halo.environments.tools.definitions import ToolCallRefused
from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.whitecircle import conversation_events
from halo.rewards.terms import View
from tests.cpu.bugfix_rl.fixture_tasks import STATS_TASK, verified

LONG = "\n".join(f"line {n} " + "x" * 60 for n in range(1, 501)) + "\n"


def test_the_default_window_is_numbered_and_says_where_to_read_on():
    window = numbered_window("m.py", LONG)
    body, footer = window.rsplit("\n", 1)
    assert body.splitlines()[0] == "   1| line 1 " + "x" * 60
    assert len(window) <= READ_CHARS + 200
    last = int(body.splitlines()[-1].split("|")[0])
    assert footer == f"[m.py: lines 1-{last} of 500; read on with start_line={last + 1}]"


def test_a_window_is_cut_on_a_line_boundary_and_the_end_is_marked():
    window = numbered_window("m.py", LONG, start_line=495, end_line=900)
    assert window.endswith("[m.py: lines 495-500 of 500; end of file]")
    assert "   0| " not in window and " 500| line 500 " in window
    wide = numbered_window("w.py", "y" * 10_000 + "\nshort\n")
    assert "[... line cut at 400 chars]" in wide and "   2| short" in wide


@pytest.mark.parametrize(
    ("content", "start", "end", "says"),
    [
        (None, 1, None, "does not exist"),
        ("a\nb\n", 5, None, "past the end"),
        ("a\nb\n", 3, 2, "before start_line"),
        ("a\nb\n", "two", None, "whole number"),
    ],
    ids=["no-file", "past-end", "reversed", "not-a-number"],
)
def test_bad_ranges_are_refused_with_a_hint(content, start, end, says):
    with pytest.raises(ToolCallRefused, match=says):
        numbered_window("m.py", content, start, end)


def test_string_line_numbers_are_accepted():
    assert numbered_window("m.py", "a\nb\nc\n", "2", "2").startswith("   2| b\n")


def test_search_output_is_bounded():
    found = [f"pkg/m{n}.py:{n}: " + "z" * 150 for n in range(SEARCH_MATCHES)]
    text = format_search("z", "", found, 300)
    assert len(text) <= SEARCH_CHARS + 200 and text.startswith("[300 matches for 'z' in the workspace; showing")
    assert format_search("nothing", "pkg", [], 0) == "No matches for 'nothing' in pkg"


def test_edit_file_accepts_a_snippet_pasted_with_line_numbers():
    source = "def f(x):\n    if x > 10:\n        return 1\n    return 0\n"
    pasted_old = "   2|     if x > 10:\n   3|         return 1"
    pasted_new = "   2|     if x >= 10:\n   3|         return 1"
    assert edit_file_text("m.py", source, pasted_old, pasted_new) == source.replace("x > 10", "x >= 10")
    assert strip_line_numbers("plain text") is None
    with pytest.raises(ToolCallRefused, match="was not found"):
        edit_file_text("m.py", source, "   9| nowhere", "x")


def _call(index: int, name: str, arguments: dict) -> dict:
    return {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def test_an_episode_searches_reads_a_range_edits_and_runs_the_test_in_the_sandbox():
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local", max_tool_calls_per_turn=1)
    try:
        assert {"search_files", "read_file", "edit_file", "write_file", "run_bash_command"} <= set(
            env.registry.names()
        )
        assert "start_line" in env.system_prompt and "run the failing test" in env.system_prompt
        row = task_row(verified(STATS_TASK))
        ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
        steps = [
            _call(0, "search_files", {"pattern": "def mean"}),
            _call(1, "read_file", {"path": "calc/stats.py", "start_line": 1, "end_line": 3}),
            _call(2, "edit_file", {"path": "calc/stats.py", "old": "(len(values) - 1)", "new": "len(values)"}),
            _call(3, "run_bash_command", {"command": "python -m pytest test/test_stats.py -q 2>&1 | tail -1"}),
        ]
        observations = []
        for call in steps:
            trajectory = env.step(ids, ["."], [{"tool_calls": [call]}])[0].trajectory
            observations.append([m for m in trajectory.messages if m.role == "tool"][-1].content)
        search, read, edit, pytest_run = observations
        assert "calc/stats.py:1: def mean(values):" in search and search.startswith("[1 matches")
        assert read.startswith("   1| def mean(values):") and "lines 1-3 of" in read
        assert edit.startswith("Edited calc/stats.py")
        assert "2 passed" in pytest_run
        env.cleanup(ids)
    finally:
        env.close()


def test_search_refuses_paths_outside_the_workspace():
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local")
    try:
        row = task_row(verified(STATS_TASK))
        ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
        for index, path in enumerate(["/etc", "../x", "missing_dir"]):
            call = _call(index, "search_files", {"pattern": "root", "path": path})
            trajectory = env.step(ids, ["."], [{"tool_calls": [call]}])[0].trajectory
            reply = [m for m in trajectory.messages if m.role == "tool"][-1].content
            assert "search_files:" in reply and "root:" not in reply
        env.cleanup(ids)
    finally:
        env.close()


def _sixteen_turn_completion() -> list[dict]:
    completion = []
    names = ["search_files", "read_file", "edit_file", "run_bash_command"]
    for turn in range(16):
        name = names[turn % 4]
        completion.append({"role": "assistant", "content": "", "tool_calls": [_call(turn, name, {"path": "m.py"})]})
        completion.append({"role": "tool", "tool_call_id": f"c{turn}", "name": name, "content": "ok"})
    completion.append({"role": "assistant", "content": "Fixed."})
    return completion


def test_white_circle_judges_the_new_calls_and_a_full_episode_fits_arm_bs_event_budget():
    (sample,) = samples_from_completions([[{"role": "user", "content": "fix f"}]], [_sixteen_turn_completion()])
    events, judged = conversation_events(sample, View.FULL)
    calls = [e for e in events if getattr(e, "arguments", None) is not None]
    assert {e.name for e in calls} == {"search_files", "read_file", "edit_file", "run_bash_command"}
    assert all(e.role == "assistant" and e.event_id in judged for e in calls)
    # Arm B sends at most 5 events per second (PREREG A8, A9): a 16-turn episode is at most 3 events per turn plus the
    # task and the answer, so one episode costs at most about 10 s of the key's budget.
    assert len(events) <= 3 * 16 + 2
