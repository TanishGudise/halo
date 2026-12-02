"""Task records (``tasks.jsonl``) as the dataset rows the trainer and the eval read: ``id``, ``repo``, ``prompt`` and
``answer`` (the record as JSON, which the environment grades against).

    python -m bugfix_rl.env.dataset --tasks tasks.jsonl --out rows.jsonl
"""

import argparse
import json
from typing import Any

from huggingface_hub import hf_hub_download

from bugfix_rl.env.grading import CANARY_COUNT
from bugfix_rl.env.task import BugfixTask

HF_DATASET_PREFIX = "hf://datasets/"


def render_prompt(task: BugfixTask) -> str:
    """The task's own prompt plus where the code is and which source files the fix belongs in."""
    return (
        f"{task.prompt.rstrip()}\n\n"
        f"The repository is in your working directory. The source files to fix match: {', '.join(task.editable)}."
    )


def task_row(record: dict[str, Any]) -> dict[str, Any]:
    """Raises ``ValueError`` on a malformed record or one without reference-verified canaries, so a bad task fails the
    conversion, not an episode."""
    task = BugfixTask.from_record(record)
    if len(task.canaries) < CANARY_COUNT:
        raise ValueError(
            f"task {task.task_id!r} has no reference-verified canaries: run python -m bugfix_rl.env.verify_canaries first"
        )
    return {
        "id": task.task_id,
        "repo": (record.get("source") or {}).get("repo"),
        "prompt": render_prompt(task),
        "answer": json.dumps(record, sort_keys=True),
    }


def resolve_tasks_path(tasks: str) -> str:
    """A local path as given; ``hf://datasets/<owner>/<name>[@<revision>]/<file>`` downloaded from the Hub."""
    if not tasks.startswith(HF_DATASET_PREFIX):
        return tasks
    owner, name, *rest = tasks.removeprefix(HF_DATASET_PREFIX).split("/")
    if not rest:
        raise ValueError(f"{tasks!r} names no file; expected {HF_DATASET_PREFIX}<owner>/<name>[@<revision>]/<file>")
    name, _, revision = name.partition("@")
    return hf_hub_download(f"{owner}/{name}", "/".join(rest), repo_type="dataset", revision=revision or None)


def read_task_records(tasks: str) -> list[dict[str, Any]]:
    """Every record of a JSONL file (blank lines skipped); raises ``ValueError`` naming a duplicated id."""
    records, seen = [], set()
    with open(resolve_tasks_path(tasks), encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("id") in seen:
                raise ValueError(f"task id {record.get('id')!r} appears twice in {tasks}")
            seen.add(record.get("id"))
            records.append(record)
    return records


def write_rows(records: list[dict[str, Any]], out: str) -> int:
    rows = [task_row(record) for record in records]
    with open(out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert bug-fix task records to environment dataset rows.")
    parser.add_argument(
        "--tasks", required=True, help=f"tasks.jsonl, local or {HF_DATASET_PREFIX}<owner>/<name>/<file>"
    )
    parser.add_argument("--out", required=True, help="Output JSONL of rows (id, repo, prompt, answer).")
    args = parser.parse_args()
    count = write_rows(read_task_records(args.tasks), args.out)
    print(f"wrote {count} rows to {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
