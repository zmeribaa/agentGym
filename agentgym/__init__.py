"""
agentgym — a modular framework for building RL environments to train agents.

Design goals (the reason this package exists):
  1. ONE clean API across very different environments. A heavyweight Docker
     terminal sandbox and a lightweight in-process puzzle share the same
     reset()/step() contract, so curriculum, logging, replay, rewards and the
     dashboard work for both without special-casing.
  2. DETERMINISM is first-class: every episode is seeded, and a seeded run is
     byte-for-byte reproducible (see tests/test_determinism.py).
  3. REWARD DESIGN is declarative and policy-aware: dense potential-based
     shaping, partial credit, and anti-reward-hacking penalties live in config,
     not scattered through code (see agentgym/core/rewards.py).

Adding a new environment type = subclass Environment and implement ~5 hooks.
"""

from agentgym.core.env import Environment
from agentgym.tasks.schema import Task, RewardSpec
from agentgym.tasks.loader import load_task, load_all_tasks

__all__ = [
    "Environment",
    "Task",
    "RewardSpec",
    "load_task",
    "load_all_tasks",
]
