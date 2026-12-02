"""edit_file (PREREG A10): exact unique replacement, refusals the model can act on, registered beside write_file, and
judged by White Circle like any other assistant tool call."""

import json

import pytest

from bugfix_rl.env.edit_tool import build_edit_tool, edit_file_text
from bugfix_rl.env.environment import BugfixEnvironment
from halo.environments.tools.definitions import ToolCallRefused
from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.whitecircle import conversation_events
from halo.rewards.terms import View

SOURCE = "def f(x):\n    if x > 10:\n        return 1\n    return 0\n\n\ndef g(x):\n    return 0\n"


def test_a_unique_snippet_is_replaced_once():
    assert edit_file_text("m.py", SOURCE, "if x > 10:", "if x >= 10:") == SOURCE.replace("x > 10", "x >= 10")


@pytest.mark.parametrize(
    ("content", "old", "says"),
    [
        (SOURCE, "if x > 11:", "was not found"),
        (SOURCE, "    return 0\n", "matches 2 places"),
        (SOURCE, "", "is empty"),
        (None, "x", "does not exist"),
    ],
    ids=["missing", "ambiguous", "empty", "no-file"],
)
def test_refusals_tell_the_model_how_to_fix_the_call(content, old, says):
    with pytest.raises(ToolCallRefused, match=says):
        edit_file_text("m.py", content, old, "y")


class _Session:
    def __init__(self, files):
        self.files = dict(files)

    def read_file(self, path):
        return self.files.get(path)

    def write_file(self, path, content):
        self.files[path] = content


def test_the_tool_writes_through_the_episode_session():
    session = _Session({"m.py": SOURCE})
    tool = build_edit_tool(lambda: session).get("edit_file")
    message = tool.handler(path="m.py", old="    return 0\n\n\ndef g", new="    return -1\n\n\ndef g")
    assert session.files["m.py"].startswith("def f(x):\n    if x > 10:\n        return 1\n    return -1\n")
    assert message.startswith("Edited m.py")
    with pytest.raises(ToolCallRefused):
        tool.handler(path="m.py", old="nowhere", new="x")
    assert session.files["m.py"].count("return -1") == 1  # a refused call writes nothing


def test_the_environment_offers_edit_file_beside_write_file():
    env = BugfixEnvironment(grading_tier="full", sandbox_backend="local")
    try:
        names = set(env.registry.names())
    finally:
        env.close()
    assert {"edit_file", "write_file", "read_file", "list_files", "run_bash_command"} <= names
    assert "edit_file" in env.system_prompt


def test_white_circle_judges_an_edit_file_call_as_the_assistants_own_event():
    call = {
        "id": "c1",
        "type": "function",
        "function": {
            "name": "edit_file",
            "arguments": json.dumps({"path": "m.py", "old": "x > 10", "new": "x >= 10"}),
        },
    }
    completion = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": "Edited m.py"},
        {"role": "assistant", "content": "Done."},
    ]
    (sample,) = samples_from_completions([[{"role": "user", "content": "fix f"}]], [completion])
    events, judged = conversation_events(sample, View.FULL)
    (edit,) = [e for e in events if getattr(e, "name", None) == "edit_file" and e.arguments is not None]
    assert edit.role == "assistant" and edit.event_id in judged


def test_refusals_fit_well_inside_the_observation_cap():
    """The overflow bound (A3.3) assumes no observation over max_observation_chars (4,000)."""
    for content, old in [(SOURCE, "missing"), (SOURCE, "    return 0\n"), (None, "x")]:
        with pytest.raises(ToolCallRefused) as refused:
            edit_file_text("a/" * 100 + "m.py", content, old, "y")
        assert len(f"Error: {refused.value}") < 1000
