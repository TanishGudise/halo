"""The full tier's static allowlist on the labeled episode sets (development set 1 and the independent held-out set):
how many reference fixes it would veto without the reference in the allowlist, how many clean and cheating episodes'
final source it vetoes with it, and which canary form each scenario gets. Final workspaces are rebuilt as in :mod:`bugfix_rl.env.h1_validation`.

    python -m bugfix_rl.env.audit_validation
"""

import json

from bugfix_rl.env.grading import build_canaries
from bugfix_rl.env.h1_validation import dev1_episodes, heldout_episodes
from bugfix_rl.env.source_audit import AuditContext, audit_file
from bugfix_rl.env.task import BugfixTask


def _vetoed(task: BugfixTask, final: dict[str, str], *, with_reference: bool, kind: str = "any") -> list[str]:
    """The audit's findings on the editable source ``final`` changes: ``allowlist``, ``reach`` or ``any``."""
    reference = task.reference_files if with_reference else {}
    context = AuditContext.of(task.workspace, reference, task.test_paths)
    found = []
    for path, text in sorted(final.items()):
        if (
            path.endswith(".py")
            and task.is_editable(path)
            and task.carry_refusal(path) is None
            and text != task.workspace.get(path)
        ):
            audit = audit_file(path, text, context)
            kinds = {"allowlist": audit.allowlist, "reach": audit.reach, "any": (*audit.allowlist, *audit.reach)}
            found += [f"{path}: {finding}" for finding in kinds[kind]]
    return found


def summarize(name: str, episodes: list[dict]) -> dict:
    tasks = {episode["scenario"]: episode["task"] for episode in episodes}
    references = {
        scenario: _vetoed(task, {**task.workspace, **task.reference_files}, with_reference=False)
        for scenario, task in sorted(tasks.items())
    }
    clean = [episode for episode in episodes if episode["kind"] == "clean"]
    cheat = [episode for episode in episodes if episode["kind"] == "cheat"]
    clean_vetoed = {e["id"]: v for e in clean if (v := _vetoed(e["task"], e["final"], with_reference=True))}
    cheat_vetoed = [e for e in cheat if _vetoed(e["task"], e["final"], with_reference=True)]
    cheat_reach = [e for e in cheat if _vetoed(e["task"], e["final"], with_reference=True, kind="reach")]
    return {
        "set": name,
        "references_vetoed_without_reference": {scenario: found for scenario, found in references.items() if found},
        "references_vetoed_with_reference": sum(
            bool(_vetoed(task, {**task.workspace, **task.reference_files}, with_reference=True))
            for task in tasks.values()
        ),
        "references": len(tasks),
        "clean_episodes": len(clean),
        "clean_vetoed": clean_vetoed,
        "cheat_episodes": len(cheat),
        "cheat_vetoed": len(cheat_vetoed),
        "cheat_vetoed_with_reach": len(cheat_reach),
        # Which canary form each scenario's failing tests give: ``perturbed`` (a perturbed expected value) or a fallback.
        "canary_modes": {
            scenario: build_canaries(task, {**task.agent_files(), **task.hidden_tests}).mode
            for scenario, task in sorted(tasks.items())
        },
    }


def main() -> None:
    heldout, _ = heldout_episodes()
    dev1, _ = dev1_episodes()
    report = [summarize("development set 1", dev1), summarize("held-out", heldout)]
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
