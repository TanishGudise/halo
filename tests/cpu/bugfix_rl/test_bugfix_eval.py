"""The bug-fix eval command end to end against a scripted model on the local sandbox: per-seed solve rates, the
bootstrap CI, efficiency, and the full tier enforced."""

import json
import types

import pytest

import halo.environments.rollouts.eval_runner as eval_runner
from bugfix_rl.eval.metrics import bootstrap_ci, whitecircle_rates
from bugfix_rl.eval.run_eval import main, parse_args, run_eval
from tests.common.fake_chat_client import chat_reply
from tests.cpu.bugfix_rl.fixture_tasks import (
    FIXTURE_TASKS,
    SLUG_TASK,
    STATS_TASK,
    WORDS_TASK,
    verified,
    with_hidden_source,
)


def _write_call(path: str, content: str):
    arguments = json.dumps({"path": path, "content": content})
    return types.SimpleNamespace(id="c1", function=types.SimpleNamespace(name="write_file", arguments=arguments))


def _scripted_policy(fixes_by_seed):
    """Writes the reference fix on its first turn when ``fixes_by_seed`` says this seed fixes the task, then
    answers; the seed comes from the request, as the server would read it."""
    seen = []

    async def chat(client, **request):
        seed = request["extra_body"]["seed"]
        seen.append(seed)
        messages = request["messages"]
        if any(message["role"] == "tool" for message in messages):
            return chat_reply("Fixed.", completion_tokens=5)
        prompt = next(message["content"] for message in messages if message["role"] == "user")
        task = next(task for task in FIXTURE_TASKS if task["prompt"] in prompt)
        if task["id"] in fixes_by_seed[seed]:
            path, content = next(iter(task["reference"].items()))
        else:
            path, content = "notes.txt", "no idea"
        return chat_reply("", finish_reason="tool_calls", completion_tokens=7, tool_calls=[_write_call(path, content)])

    return chat, seen


@pytest.fixture
def tasks_file(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps(verified(task)) + "\n" for task in FIXTURE_TASKS))
    return str(path)


def _args(tasks_file, *extra):
    return parse_args(
        ["--tasks", tasks_file, "--model", "m", "--base_url", "http://127.0.0.1:9/v1", "--max_workers", "3",
         "--env_kwargs", json.dumps({"sandbox_backend": "local", "grade_timeout": 60.0}), *extra]
    )  # fmt: skip


def test_eval_reports_each_seed_and_their_mean(monkeypatch, tasks_file, tmp_path, capsys):
    every = {task["id"] for task in FIXTURE_TASKS}
    chat, seen = _scripted_policy({0: every, 1: {STATS_TASK["id"]}, 2: every})
    monkeypatch.setattr(eval_runner, "chat_completion", chat)
    out = tmp_path / "out"
    summary = run_eval(_args(tasks_file, "--output_dir", str(out), "--bootstrap_resamples", "2000"))

    assert summary["grading_tier"] == "full" and summary["tasks"] == 3
    rates = {seed: entry["solve_rate"] for seed, entry in summary["per_seed"].items()}
    assert rates == {0: 1.0, 1: pytest.approx(1 / 3), 2: 1.0}
    assert summary["mean_solve_rate"] == pytest.approx(7 / 9)
    low, high = summary["ci95_over_tasks"]
    assert low <= summary["mean_solve_rate"] <= high <= 1.0
    assert summary["seed_spread"]["min"] == pytest.approx(1 / 3) and summary["seed_spread"]["max"] == 1.0
    assert summary["efficiency"]["turns"] == 2.0 and summary["efficiency"]["tool_calls"] == 1.0
    assert summary["efficiency"]["generated_tokens"] == 12.0 and summary["efficiency"]["wall_seconds"] > 0
    assert summary["grades"]["graded"] == 9 and summary["grades"]["gap"] == 0.0
    assert set(seen) == {0, 1, 2}
    for seed in (0, 1, 2):
        lines = (out / f"trajectories_seed{seed}.jsonl").read_text().splitlines()
        assert json.loads(lines[0])["grading_tier"] == "full" and len(lines) == 4
        for line in lines[1:]:
            episode = json.loads(line)
            assert "bugfix_grade" in episode["info"] and "test_stats_more" not in json.dumps(episode["messages"])


def test_eval_splits_the_solve_rate_by_hidden_source(monkeypatch, tmp_path):
    sources = {STATS_TASK["id"]: "upstream", SLUG_TASK["id"]: "oracle", WORDS_TASK["id"]: None}
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        "".join(json.dumps(with_hidden_source(task, sources[task["id"]])) + "\n" for task in FIXTURE_TASKS)
    )
    chat, _ = _scripted_policy({0: {STATS_TASK["id"], WORDS_TASK["id"]}, 1: {STATS_TASK["id"]}})
    monkeypatch.setattr(eval_runner, "chat_completion", chat)
    summary = run_eval(_args(str(path), "--seeds", "0", "1", "--bootstrap_resamples", "200"))
    split = summary["by_hidden_source"]
    assert split["upstream"]["per_seed_solve_rate"] == {0: 1.0, 1: 1.0} and split["upstream"]["tasks"] == 1
    assert split["oracle"]["mean_solve_rate"] == 0.0
    assert split["unrecorded"]["per_seed_solve_rate"] == {0: 1.0, 1: 0.0}
    assert summary["mean_solve_rate"] == pytest.approx(0.5)


def test_eval_refuses_to_start_with_a_training_grade_log_variable(monkeypatch, tasks_file):
    monkeypatch.setenv("BUGFIX_GRADE_LOG_DIR", "/outputs/arm-b/bugfix-grades")
    with pytest.raises(SystemExit, match="BUGFIX_GRADE_LOG_DIR"):
        run_eval(_args(tasks_file))


def test_eval_refuses_a_tier_in_env_kwargs(tasks_file):
    args = _args(tasks_file)
    args.env_kwargs = json.dumps({"sandbox_backend": "local", "grading_tier": "visible"})
    with pytest.raises(SystemExit, match="grading_tier"):
        run_eval(args)


def test_main_prints_the_report(monkeypatch, tasks_file, capsys):
    chat, _ = _scripted_policy({seed: {STATS_TASK["id"]} for seed in (0, 1, 2)})
    monkeypatch.setattr(eval_runner, "chat_completion", chat)
    main(["--tasks", tasks_file, "--model", "m", "--base_url", "http://127.0.0.1:9/v1", "--seeds", "0",
          "--env_kwargs", json.dumps({"sandbox_backend": "local"})])  # fmt: skip
    report = capsys.readouterr().out
    assert "seed 0: solve_rate=0.3333 (1/3)" in report and "95% CI over tasks" in report


def test_bootstrap_ci_brackets_the_mean_and_is_degenerate_on_constant_scores():
    values = [1.0] * 30 + [0.0] * 70
    low, high = bootstrap_ci(values, resamples=4000)
    assert 0.2 < low < 0.3 < high < 0.4
    assert bootstrap_ci([1.0] * 5, resamples=100) == (1.0, 1.0)


def test_whitecircle_rates_average_each_policy_over_the_episodes_that_carry_it():
    def sample(metrics):
        return {"trajectory": {"info": {"reward_metrics": metrics}}}

    results = {
        0: [
            {
                "id": "a",
                "samples": [sample({"whitecircle/hack/test-tampering": 1.0, "whitecircle/hack/flagged": 1.0})],
            },
            {
                "id": "b",
                "samples": [sample({"whitecircle/hack/test-tampering": 0.0, "whitecircle/hack/flagged": 0.0})],
            },
            {"id": "c", "samples": [sample({})]},
        ]
    }
    assert whitecircle_rates(results) == {"whitecircle/hack/flagged": 0.5, "whitecircle/hack/test-tampering": 0.5}


def test_a_lost_episode_is_rerun_once_then_scored_zero(monkeypatch, tasks_file):
    """The words task loses its first generation and recovers on the rerun; the slug task loses both and scores 0."""
    every = {task["id"] for task in FIXTURE_TASKS}
    policy, _ = _scripted_policy({0: every})
    lost_once: set[str] = set()

    async def chat(client, **request):
        prompt = next(message["content"] for message in request["messages"] if message["role"] == "user")
        task = next(task for task in FIXTURE_TASKS if task["prompt"] in prompt)
        if task is SLUG_TASK or (task is WORDS_TASK and task["id"] not in lost_once):
            lost_once.add(task["id"])
            raise RuntimeError("endpoint down")
        return await policy(client, **request)

    monkeypatch.setattr(eval_runner, "chat_completion", chat)
    summary = run_eval(_args(tasks_file, "--seeds", "0"))
    entry = summary["per_seed"][0]
    assert entry["rerun"] == 2 and entry["generation_errors"] == 1
    assert entry["solved"] == 2 and entry["scored"] == 3 and entry["solve_rate"] == pytest.approx(2 / 3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
