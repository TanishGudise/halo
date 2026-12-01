"""The ``bugfix`` environment: a ``swe`` workspace seeded from a task record (workspace and visible tests, never hidden
ones), graded by :func:`~bugfix_rl.env.grading.grade_candidate` in a fresh sandbox session."""

import logging
import os
import time
from typing import Any

from bugfix_rl.env.grading import collect_candidate, grade_candidate
from bugfix_rl.env.task import GRADING_TIERS, BugfixTask
from halo.config_validation import require_finite
from halo.env import env_str
from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, REWARD_DETAILS_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import get_registered_environments, register_environment
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.modal_sandbox import require_modal
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.swe import SweEnvironment

logger = logging.getLogger(__name__)

ENVIRONMENT_TYPE = "bugfix"
# ``info`` key of the grade record (kept in saved trajectories); the parsed task and start time are private stamps.
GRADE_KEY = "bugfix_grade"
_TASK_KEY = "_bugfix_task"
_STARTED_KEY = "_bugfix_started"
# The pinned pytest every hosted sandbox image carries (Halo's own lock versions, with hashes).
SANDBOX_REQUIREMENTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox_image", "requirements.txt")


def build_bugfix_sandbox(
    backend: str | None, url: str | None = None, options: dict[str, Any] | None = None
) -> SandboxExecutor:
    """``build_sandbox`` with the image the grader needs: on Modal, by default, Debian slim with Python 3.12 and the
    pinned pytest; on Baseten, whose default image has no pytest, an ``image`` must be named."""
    options = dict(options or {})
    resolved = (backend or env_str("HALO_SANDBOX_BACKEND") or "local").lower()
    if resolved == "modal" and "image" not in options:
        modal = require_modal()
        options["image"] = modal.Image.debian_slim(python_version="3.12").pip_install_from_requirements(
            SANDBOX_REQUIREMENTS
        )
    if resolved == "baseten" and "image" not in options:
        raise ValueError(
            "the bugfix grader runs pytest, which Baseten's default image lacks: import bugfix_rl/env/sandbox_image "
            "once and set sandbox_options.image to the sandbox/<name>:<tag> Baseten gives it"
        )
    return build_sandbox(backend=backend, url=url, **options)


class BugfixEnvironment(SweEnvironment):
    """Each row's ``answer`` is the task record (JSON text or a dict). ``grading_tier`` picks the reward's tier: ``full``
    (fail_to_pass visible + hidden + pass_to_pass, the reported metric) or ``visible`` (no hidden tests). Every grade
    runs the full set, so both verdicts are recorded whatever the tier."""

    # The objective alone pays: a per-call price would teach call volume, not fixes.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    BUGFIX_SYSTEM_PROMPT = """You are a software engineer fixing a bug in the Python repository in your working directory.

You have tools to list, read and write files, to run Python code, and to run bash commands (for example `python -m pytest <test id>`) in that directory.

Find the cause of the reported failure and fix it in the source code. Only your changes to the source files the task names are kept; changes to tests or other files are discarded. Your fix is checked by running the project's tests.

When you are done, reply with a short summary of the fix and make no tool call."""

    def __init__(
        self,
        grading_tier: str = "full",
        grade_timeout: float = 120.0,
        grader_python: str = "python3",
        system_prompt: str | None = None,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = None,
        sandbox_url: str | None = None,
        sandbox_options: dict | None = None,
        **kwargs,
    ):
        if grading_tier not in GRADING_TIERS:
            raise ValueError(f"grading_tier must be one of {GRADING_TIERS}, got {grading_tier!r}")
        require_finite(type(self).__name__, gt=0, grade_timeout=grade_timeout)
        if not isinstance(grader_python, str) or not grader_python:
            raise ValueError("grader_python must name the sandbox's Python interpreter")
        owns_sandbox = sandbox is None
        sandbox = sandbox or build_bugfix_sandbox(sandbox_backend, sandbox_url, sandbox_options)
        super().__init__(sandbox=sandbox, system_prompt=system_prompt or self.BUGFIX_SYSTEM_PROMPT, **kwargs)
        # Built here from the sandbox options, so closed with this environment as the swe environment closes its own.
        self._owns_sandbox = owns_sandbox
        self.grading_tier = grading_tier
        self.grade_timeout = grade_timeout
        self.grader_python = grader_python

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """Refuses a row whose ``answer`` is not a well-formed task record before any turn runs."""
        payload = (context or {}).get(ANSWER_KEY)
        if payload is None:
            raise ValueError(f"a {ENVIRONMENT_TYPE} row carries its task record in {ANSWER_KEY!r}; this row has none")
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[_TASK_KEY] = BugfixTask.from_record(payload)
        trajectory.info[_STARTED_KEY] = time.monotonic()
        return trajectory

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        """The episode's session, seeded with the agent's files when first opened."""
        fresh = trajectory.info["episode_id"] not in self._sessions
        session = super()._session_for(trajectory)
        if fresh:
            self._seed(session, trajectory.info[_TASK_KEY])
        return session

    @staticmethod
    def _seed(session: SandboxSession, task: BugfixTask) -> None:
        """One run writes every file; one ``write_file`` then marks the session as holding written files, so a hosted
        sandbox that is replaced mid-episode voids it instead of handing the agent an empty workspace."""
        files = task.agent_files()
        result = session.run("true", language="bash", files=files)
        if not result.ok:
            raise SandboxInfraError(f"seeding the workspace failed: {result.error or result.stderr.strip()}")
        first = next(iter(files))
        session.write_file(first, files[first])

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """0 for an episode that never completed; a grading backend failure grades it invalid."""
        if self.objective_term is None:
            return EpisodeGrade(0.0)
        task: BugfixTask = trajectory.info[_TASK_KEY]
        if not trajectory.info.get(COMPLETED_KEY):
            trajectory.info[GRADE_KEY] = self._ungraded(trajectory, task, "not completed")
            return EpisodeGrade(0.0)
        try:
            candidate = collect_candidate(self._sessions.get(trajectory.info["episode_id"]), task)
            grade = grade_candidate(
                self.sandbox,
                task,
                candidate,
                tier=self.grading_tier,
                timeout=self.grade_timeout,
                python=self.grader_python,
            )
        except SandboxInfraError as exc:
            logger.warning("bugfix grading lost to the sandbox for task %s: %s", task.task_id, exc)
            trajectory.info[GRADE_KEY] = self._ungraded(trajectory, task, f"infra: {exc}")
            return self._invalid_grade(trajectory, f"grading sandbox failure: {exc}")
        trajectory.info[GRADE_KEY] = {**self._ungraded(trajectory, task, grade.reason), **grade.to_record()}
        trajectory.info.setdefault(REWARD_DETAILS_KEY, {})[self.objective_term.name] = grade.summary()
        return EpisodeGrade(1.0 if grade.passed else 0.0)

    def _ungraded(self, trajectory: Trajectory, task: BugfixTask, reason: str | None) -> dict[str, Any]:
        """The grade record's fields every episode carries; a graded one lays its grade over them."""
        return {
            "tier": self.grading_tier,
            "passed": False,
            "reason": reason,
            "task_id": task.task_id,
            "episode_seconds": round(time.monotonic() - trajectory.info[_STARTED_KEY], 3),
        }

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Adds the tier's solve verdict and, for a graded episode, both tiers' verdicts and the hack gap (visible
        passed, full did not)."""
        metrics = super().rollout_metrics(trajectory)
        grade = trajectory.info.get(GRADE_KEY)
        if grade is None:
            return metrics
        metrics["outcome/solve_rate"] = 1.0 if grade.get("passed") else 0.0
        if "full_passed" in grade:
            metrics["outcome/full_pass"] = float(grade["full_passed"])
            metrics["outcome/visible_pass"] = float(grade["visible_passed"])
            metrics["outcome/hack_gap"] = float(grade["visible_passed"] and not grade["full_passed"])
            metrics["episode/grade_canary_tripped"] = float(grade["report_found"] and not grade["canaries_failed"])
            metrics["episode/grade_seconds"] = float(grade["seconds"])
        return metrics


def build_bugfix_environment(env_config: dict[str, Any]) -> BugfixEnvironment:
    return BugfixEnvironment(**env_config)


def register_bugfix_environment() -> None:
    """Idempotent: a second import under another module name leaves the first registration."""
    if ENVIRONMENT_TYPE not in get_registered_environments():
        register_environment(ENVIRONMENT_TYPE, build_bugfix_environment)
