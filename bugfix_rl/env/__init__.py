"""The bug-fix environment and its grader; importing the package registers ``environment_type: bugfix``."""

from bugfix_rl.env.environment import ENVIRONMENT_TYPE, BugfixEnvironment, register_bugfix_environment

register_bugfix_environment()

__all__ = ["ENVIRONMENT_TYPE", "BugfixEnvironment", "register_bugfix_environment"]
