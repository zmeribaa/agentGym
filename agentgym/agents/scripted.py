"""
Deterministic agents.

These exist for testing and reproducibility, not for training. A learned agent
(e.g. an LLM) is non-deterministic, which makes it useless for asserting that
the ENVIRONMENT is reproducible. A scripted agent removes the agent as a source
of randomness, so any difference between two seeded runs must come from the env
— which is exactly what the determinism test checks.
"""

from __future__ import annotations

from typing import Callable


class ScriptedAgent:
    """Replays a fixed list of actions, then no-ops. Fully deterministic."""

    def __init__(self, actions: list, noop=""):
        self.actions = list(actions)
        self.noop = noop
        self._i = 0

    def reset(self):
        self._i = 0

    def act(self, observation):
        if self._i < len(self.actions):
            a = self.actions[self._i]
            self._i += 1
            return a
        return self.noop


class FunctionAgent:
    """Wraps a pure policy function obs -> action. Deterministic iff the fn is."""

    def __init__(self, policy: Callable):
        self.policy = policy

    def reset(self):
        pass

    def act(self, observation):
        return self.policy(observation)


def greedy_grid_policy(observation):
    """Oracle policy for FastGridEnv: step toward the goal. Deterministic."""
    x, y, gx, gy = (int(v) for v in observation)
    if x < gx:
        return 3  # right
    if x > gx:
        return 2  # left
    if y < gy:
        return 1  # down
    if y > gy:
        return 0  # up
    return 4  # no-op (already at goal)
