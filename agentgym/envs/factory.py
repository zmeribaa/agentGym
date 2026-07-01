"""
Env factory: Task -> Environment.

This is the seam that makes the framework extensible. The API, runner, and
dashboard never import a concrete env class — they call make_env(task) and the
registry picks the implementation from task.env_type. Registering a new env
type is one line, which is what "ship a new environment type in days" needs.
"""

from __future__ import annotations

from typing import Callable

from agentgym.core.env import Environment
from agentgym.tasks.schema import Task

_REGISTRY: dict[str, Callable[..., Environment]] = {}


def register_env(env_type: str):
    def deco(cls):
        _REGISTRY[env_type] = cls
        return cls

    return deco


def make_env(task: Task, **kwargs) -> Environment:
    if task.env_type not in _REGISTRY:
        raise ValueError(
            f"Unknown env_type {task.env_type!r}. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[task.env_type](task, **kwargs)


def _bootstrap():
    # Import the built-in envs so their @register_env decorators run and
    # populate the registry. Done here (not at module top) to avoid an import
    # cycle (the env modules import Environment, which lives under core).
    #
    # Each import is best-effort: an env with unavailable optional deps (e.g.
    # the terminal env needs the `docker` SDK, the fast env needs the compiled
    # `agentgym_rust` module) is simply skipped, so the rest of the framework
    # still works without it.
    for module in (
        "agentgym.envs.fast.fast_env",
        "agentgym.envs.terminal.terminal_env",
        "agentgym.envs.browser.browser_env",
    ):
        try:
            __import__(module)
        except Exception:  # noqa: BLE001 — optional env unavailable; skip it
            pass


_bootstrap()
