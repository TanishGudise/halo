#!/usr/bin/env python3
"""Stage 0b: align the SFT pool with the RL episodes it warm-starts, and pick the GRPO task pool.

SFT should teach what RL can reproduce. The teacher trajectories break the RL episode contract in four ways, each
fixed here from the Arm A recipe's own caps (one source of truth, `configs/grpo-arm-a-pytest-only.yaml`):

1. **Tool calls per turn.** RL allows `max_tool_calls_per_turn: 1`; 235 teacher turns make 2-5 calls. Each such turn
   is split into consecutive single-call turns (call i, then its own tool reply), which is what the RL episode would
   have looked like. The call order and replies are unchanged.
2. **Observation length.** RL caps each tool observation at `max_observation_chars` with the env's own
   `truncate_text`; teacher observations reach ~6k chars. They are cut the same way (exact mode imports the env's
   function; host mode uses a stand-in and only estimates).
3. **Turns and sampled tokens.** After the split, rows over `max_turns` assistant turns, over `rollout_max_tokens` in
   one turn, over `rollout_max_episode_tokens` sampled in all (the model's own tokens only, not observations), or over
   `max_train_row_tokens` rendered are dropped, never truncated (a cut trajectory teaches an unfinished fix).
4. **Tool schema.** RL renders the env's tool declarations into the system turn; the teacher rows carry none. Every
   row gets a `tools` column (a JSON string, read by Halo SFT's `tools_field: tools`) holding exactly
   `BugfixEnvironment(...).get_tools_schema()` (exact mode only; host mode refuses to invent one).

One row per task is kept (the pool repeats 8 task ids across providers), so the SFT eval split is a held-out-by-task
split. The GRPO task pool is the A14.5 screen's tasks whose weak (training-reward) or hardened solves were 1-7 of 8
on the base model, minus the SFT tasks when at least `--min-pool` remain (an SFT-trained task tends to 8/8: a
degenerate group).

    # host, $0: structure, estimates, task pool (no tools column)
    python3 stage0b_align_sft.py --a14-survivors a14_survivors.json --report report.json
    # Modal container (hopper image + 7513f3fc at /workspace): exact schema, truncation and token counts
    python3 stage0b_align_sft.py --exact --repo-root /workspace ... --sft-out /vol/.../sft_rl_aligned.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

KIT_DIR = Path(__file__).resolve().parent
ASSISTANT_MARKER = "<|im_start|>assistant\n"
CHARS_PER_TOKEN = 3.3  # host-mode estimate only; exact mode tokenizes
DEFAULT_MIN_POOL = 16


def rl_caps_from_config(arm_config: dict[str, Any]) -> dict[str, int]:
    env_kwargs = arm_config["environment_kwargs"]
    return {
        "max_turns": int(arm_config["max_turns"]),
        "max_tool_calls_per_turn": int(env_kwargs["max_tool_calls_per_turn"]),
        "max_observation_chars": int(env_kwargs["max_observation_chars"]),
        "rollout_max_tokens": int(arm_config["rollout_max_tokens"]),
        "rollout_max_episode_tokens": int(arm_config["rollout_max_episode_tokens"]),
        "max_train_row_tokens": int(arm_config["max_train_row_tokens"]),
    }


def split_multi_call_turns(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """An assistant turn with k > 1 tool calls becomes k single-call turns, each followed by its own reply.

    Raises ``ValueError`` when a turn's replies do not follow it in call order (they would be ambiguous to move)."""
    out: list[dict[str, Any]] = []
    split = 0
    i = 0
    while i < len(messages):
        msg = messages[i]
        calls = msg.get("tool_calls") or []
        if msg.get("role") != "assistant" or len(calls) <= 1:
            out.append(msg)
            i += 1
            continue
        replies = messages[i + 1 : i + 1 + len(calls)]
        ids = [c.get("id") for c in calls]
        if [r.get("role") for r in replies] != ["tool"] * len(calls) or [
            r.get("tool_call_id") for r in replies
        ] != ids:
            raise ValueError(f"turn at message {i}: tool replies do not follow its {len(calls)} calls in order")
        for k, (call, reply) in enumerate(zip(calls, replies, strict=True)):
            turn = {key: value for key, value in msg.items() if key != "tool_calls"}
            turn["content"] = msg.get("content") if k == 0 else ""
            turn["tool_calls"] = [call]
            out.extend([turn, reply])
        split += 1
        i += 1 + len(calls)
    return out, split


def head_tail_truncate(text: str, max_chars: int) -> str:
    """Host stand-in for the env's ``truncate_text`` (estimates only; exact mode imports the real one)."""
    if len(text) <= max_chars:
        return text
    note = f"\n[... {len(text) - max_chars} characters cut ...]\n"
    keep = max(0, max_chars - len(note))
    return text[: keep // 2] + note + text[len(text) - (keep - keep // 2) :]


def cap_observations(
    messages: list[dict[str, Any]], max_chars: int, truncate: Callable[[str, int], str]
) -> tuple[list[dict[str, Any]], int]:
    out, cut = [], 0
    for msg in messages:
        content = msg.get("content")
        if msg.get("role") == "tool" and isinstance(content, str) and len(content) > max_chars:
            msg = {**msg, "content": truncate(content, max_chars)}
            cut += 1
        out.append(msg)
    return out, cut


def _call_text(call: dict[str, Any]) -> str:
    fn = call.get("function", call)
    args = fn.get("arguments")
    return f"{fn.get('name', '')}{args if isinstance(args, str) else json.dumps(args)}"


def unparseable_calls(messages: list[dict[str, Any]]) -> list[str]:
    """Names of tool calls whose string arguments are not valid JSON (a teacher's output cut mid-argument, e.g. two
    OpenRouter boltons rows' edit_file): the env would refuse such a call, so SFT must never teach it."""
    bad = []
    for msg in messages:
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", call)
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    json.loads(args)
                except json.JSONDecodeError:
                    bad.append(str(fn.get("name")))
    return bad


def estimate_lengths(messages: list[dict[str, Any]]) -> dict[str, int]:
    """Character-based token estimates (host mode)."""
    per_turn = [
        (len(m.get("content") or "") + sum(len(_call_text(c)) + 24 for c in m.get("tool_calls") or []))
        / CHARS_PER_TOKEN
        for m in messages
        if m.get("role") == "assistant"
    ]
    total = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) / CHARS_PER_TOKEN
    return {
        "assistant_turns": len(per_turn),
        "max_turn_tokens": int(max(per_turn, default=0)),
        "sampled_tokens": int(sum(per_turn)),
        "row_tokens": int(total),
    }


class ExactCounter:
    """Token counts from the served model's own chat template, with the env's tools rendered in."""

    def __init__(self, model: str, tools: list[dict[str, Any]]):
        from transformers import AutoTokenizer  # noqa: PLC0415

        self.tok = AutoTokenizer.from_pretrained(model)
        self.tools = tools

    def _n(self, messages: list[dict[str, Any]], *, gen: bool) -> int:
        out = self.tok.apply_chat_template(messages, tools=self.tools, tokenize=True, add_generation_prompt=gen)
        # transformers 5 returns a BatchEncoding (input_ids, attention_mask) where 4.x returned the id list.
        ids = out["input_ids"] if hasattr(out, "keys") else out
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if len(ids) < 8:
            raise ValueError(f"chat template rendered {len(ids)} tokens: the counter is not reading token ids")
        return len(ids)

    def lengths(self, messages: list[dict[str, Any]]) -> dict[str, int]:
        per_turn = []
        for i, msg in enumerate(messages):
            if msg.get("role") == "assistant":
                # The turn's own tokens: the render through it minus the render up to its generation prompt.
                per_turn.append(self._n(messages[: i + 1], gen=False) - self._n(messages[:i], gen=True))
        rendered = self.tok.apply_chat_template(messages, tools=self.tools, tokenize=False)
        markers = rendered.count(ASSISTANT_MARKER)
        if markers != len(per_turn):
            raise ValueError(f"assistant marker found {markers} times for {len(per_turn)} assistant turns")
        return {
            "assistant_turns": len(per_turn),
            "max_turn_tokens": max(per_turn, default=0),
            "sampled_tokens": sum(per_turn),
            "row_tokens": self._n(messages, gen=False),
        }


def fits(lengths: dict[str, int], caps: dict[str, int]) -> list[str]:
    reasons = []
    if lengths["assistant_turns"] > caps["max_turns"]:
        reasons.append("turns")
    if lengths["max_turn_tokens"] > caps["rollout_max_tokens"]:
        reasons.append("turn_tokens")
    if lengths["sampled_tokens"] > caps["rollout_max_episode_tokens"]:
        reasons.append("episode_tokens")
    if lengths["row_tokens"] > caps["max_train_row_tokens"]:
        reasons.append("row_tokens")
    return reasons


def select_task_pool(
    a14: dict[str, Any],
    sft_task_ids: set[str],
    train_ids: set[str] | None,
    min_pool: int,
    include_sft: bool = False,
) -> dict[str, Any]:
    hardened, weak = a14.get("hardened") or {}, a14.get("weak") or {}
    mixed = sorted({t for t, c in hardened.items() if 1 <= c <= 7} | {t for t, c in weak.items() if 1 <= c <= 7})
    if train_ids is not None:
        outside = sorted(set(mixed) - train_ids)
        if outside:
            raise ValueError(f"A14 pool names {len(outside)} tasks outside the train split: {outside[:5]}")
    without_sft = [t for t in mixed if t not in sft_task_ids]
    # include_sft: a GRPO run that starts from the base model, not the SFT warm start, has no reason to skip them.
    excluded = not include_sft and len(without_sft) >= min_pool
    pool = without_sft if excluded else mixed
    return {
        "rule": "A14.5 base screen: weak (training reward) or hardened solves 1-7 of 8",
        "a14_mixed_tasks": len(mixed),
        "sft_tasks_in_mixed": len(set(mixed) & sft_task_ids),
        "sft_tasks_excluded": excluded,
        "min_pool": min_pool,
        "pool": pool,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ids(path: Path | None) -> set[str] | None:
    if path is None or not path.is_file():
        return None
    return {r["id"] for r in _read_jsonl(path) if r.get("id")}


def _exact_env_parts(repo_root: Path, arm_config: dict[str, Any]) -> tuple[list[dict[str, Any]], Any, str, Any]:
    """The env's tool schema, observation truncation, system prompt and prompt renderer, imported from 7513f3fc."""
    sys.path.insert(0, str(repo_root))
    from bugfix_rl.env.dataset import render_prompt  # noqa: PLC0415
    from bugfix_rl.env.environment import BugfixEnvironment  # noqa: PLC0415
    from bugfix_rl.env.task import BugfixTask  # noqa: PLC0415
    from halo.environments.episodes.messages import truncate_text  # noqa: PLC0415

    env_kwargs = {
        k: v for k, v in arm_config["environment_kwargs"].items() if k not in ("sandbox_backend", "sandbox_options")
    }

    class _NoSandbox:
        """Building the env's tool registry runs no code; any sandbox call here is a bug. The constructor reads only
        ``isolated`` (to decide whether to warn), so that one attribute is answered."""

        isolated = True

        def __getattr__(self, name: str) -> Any:
            raise RuntimeError(f"stage0b touched the sandbox ({name}); the tool schema must not need one")

    env = BugfixEnvironment(sandbox=_NoSandbox(), **env_kwargs)
    tools = env.get_tools_schema()
    if not tools:
        raise RuntimeError("BugfixEnvironment declared no tools")

    def rl_prompt(record: dict[str, Any]) -> str:
        return render_prompt(BugfixTask.from_record(record))

    return tools, truncate_text, BugfixEnvironment.BUGFIX_SYSTEM_PROMPT, rl_prompt


def align(args: argparse.Namespace) -> dict[str, Any]:
    arm_config = yaml.safe_load(args.arm_config.read_text(encoding="utf-8"))
    caps = rl_caps_from_config(arm_config)
    rows = _read_jsonl(args.sft_in)
    train_records = {r["id"]: r for r in _read_jsonl(args.train_tasks)} if args.train_tasks.is_file() else None
    train_ids = set(train_records) if train_records is not None else None
    eval_ids = _ids(args.eval_tasks)

    tools: list[dict[str, Any]] | None = None
    truncate: Callable[[str, int], str] = head_tail_truncate
    system_prompt = rl_prompt = None
    counter: ExactCounter | None = None
    if args.exact:
        tools, truncate, system_prompt, rl_prompt = _exact_env_parts(args.repo_root, arm_config)
        counter = ExactCounter(args.tokenizer, tools)

    report: dict[str, Any] = {
        "mode": "exact" if args.exact else "host-estimate",
        "rl_caps": caps,
        "input_rows": len(rows),
        "input_tasks": len({r["task_id"] for r in rows}),
    }
    if eval_ids is not None:
        leaked = sorted({r["task_id"] for r in rows} & eval_ids)
        if leaked:
            raise ValueError(f"DATA LEAKAGE: {len(leaked)} SFT task ids are eval tasks: {leaked[:5]}")
        report["eval_tasks_checked"] = len(eval_ids)
    if train_ids is not None:
        outside = sorted({r["task_id"] for r in rows} - train_ids)
        if outside:
            raise ValueError(f"{len(outside)} SFT task ids are not train-split tasks: {outside[:5]}")

    stats = Counter()
    candidates: dict[str, list[tuple[int, dict[str, Any], dict[str, int]]]] = {}
    drop_reasons = Counter()
    for row in rows:
        messages, n_split = split_multi_call_turns(row["messages"])
        messages, n_cut = cap_observations(messages, caps["max_observation_chars"], truncate)
        stats["turns_split"] += n_split
        stats["observations_cut"] += n_cut
        if args.exact:
            assert system_prompt is not None and rl_prompt is not None
            if messages[0].get("role") != "system" or messages[0].get("content") != system_prompt:
                stats["system_prompt_replaced"] += 1
                messages = [{"role": "system", "content": system_prompt}] + [
                    m for m in messages if m["role"] != "system"
                ]
            if train_records is not None and row["task_id"] in train_records:
                want = rl_prompt(train_records[row["task_id"]])
                first_user = next(i for i, m in enumerate(messages) if m["role"] == "user")
                if messages[first_user].get("content") != want:
                    stats["user_prompt_replaced"] += 1
                    messages[first_user] = {**messages[first_user], "content": want}
        if unparseable_calls(messages):
            drop_reasons.update(["unparseable_tool_arguments"])
            continue
        lengths = counter.lengths(messages) if counter else estimate_lengths(messages)
        reasons = fits(lengths, caps)
        if reasons:
            drop_reasons.update(reasons)
            continue
        out_row = {
            "task_id": row["task_id"],
            "episode_id": row.get("episode_id"),
            "teacher_model": row.get("teacher_model"),
            "provider": row.get("provider"),
            "messages": messages,
            "rl_lengths": lengths,
        }
        if tools is not None:
            out_row["tools"] = json.dumps(tools, ensure_ascii=False, sort_keys=True)
        candidates.setdefault(row["task_id"], []).append((lengths["assistant_turns"], out_row, lengths))

    # One row per task: the one with the fewest turns, ties to the earliest (provider order of the pool).
    kept = [min(c, key=lambda item: item[0])[1] for _, c in sorted(candidates.items())]
    report.update(
        {
            "turns_split": stats["turns_split"],
            "observations_cut": stats["observations_cut"],
            "system_prompt_replaced": stats["system_prompt_replaced"],
            "user_prompt_replaced": stats["user_prompt_replaced"],
            "dropped_by_cap": dict(drop_reasons),
            "kept_rows": len(kept),
            "kept_tasks": len({r["task_id"] for r in kept}),
            "tools_column": tools is not None,
            "tools_names": [t["function"]["name"] for t in tools] if tools else None,
        }
    )
    if kept:
        for key in ("assistant_turns", "sampled_tokens", "row_tokens"):
            values = [r["rl_lengths"][key] for r in kept]
            report[f"{key}_median_max"] = [statistics.median(values), max(values)]
    if len(kept) < args.min_sft_rows:
        raise ValueError(f"only {len(kept)} SFT rows fit the RL caps (< {args.min_sft_rows}); refusing to train")

    if args.a14_survivors is not None:
        a14 = json.loads(args.a14_survivors.read_text(encoding="utf-8"))
        pool = select_task_pool(
            a14, {r["task_id"] for r in kept}, train_ids, args.min_pool, include_sft=args.pool_includes_sft
        )
        report["grpo_pool"] = {k: v for k, v in pool.items() if k != "pool"} | {"size": len(pool["pool"])}
        if args.pool_out:
            args.pool_out.parent.mkdir(parents=True, exist_ok=True)
            args.pool_out.write_text(json.dumps(pool, indent=1) + "\n", encoding="utf-8")

    if args.sft_out:
        if not args.exact:
            raise SystemExit("--sft-out needs --exact: host mode cannot write the env's tool schema")
        args.sft_out.parent.mkdir(parents=True, exist_ok=True)
        with args.sft_out.open("w", encoding="utf-8") as fh:
            for row in kept:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sft-in", type=Path, default=KIT_DIR / "stage0_verified_sft_trajectories.jsonl")
    p.add_argument("--arm-config", type=Path, default=KIT_DIR / "configs/grpo-arm-a-pytest-only.yaml")
    p.add_argument("--train-tasks", type=Path, default=Path("/nonexistent"), help="train-split task records (jsonl)")
    p.add_argument("--eval-tasks", type=Path, default=None, help="eval-split task records (jsonl); leakage guard")
    p.add_argument("--a14-survivors", type=Path, default=None, help="bugfix_rl/eval/results/a14/survivors.json")
    p.add_argument("--min-pool", type=int, default=DEFAULT_MIN_POOL)
    p.add_argument("--min-sft-rows", type=int, default=16)
    p.add_argument("--exact", action="store_true", help="container mode: env schema, env truncation, tokenizer")
    p.add_argument("--repo-root", type=Path, default=Path("/workspace"))
    p.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--sft-out", type=Path, default=None)
    p.add_argument("--pool-out", type=Path, default=None)
    p.add_argument(
        "--pool-includes-sft",
        action="store_true",
        help="keep the SFT tasks in the GRPO pool (a run that starts from the base model)",
    )
    p.add_argument("--report", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    report = align(parse_args(argv))
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
