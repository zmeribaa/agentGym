"""
Task loader.

Reads YAML task files into validated `Task` objects. Handles two things that
were silently broken in the original repo:

  1. Difficulty is INFERRED from the folder (tasks/easy/..., tasks/medium/...)
     when not stated, so a task can never end up with difficulty "unknown" and
     get dropped by the curriculum.
  2. The legacy flat format (`grader:`, `success_reward:`, `step_penalty:`) is
     auto-migrated to the new structured schema, so old task files keep working.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from agentgym.tasks.schema import RewardSpec, Task

TASKS_ROOT = Path("tasks")
_KNOWN_DIFFICULTIES = {"easy", "medium", "hard"}


def _infer_difficulty(raw: dict, path: Path | None) -> str:
    if raw.get("difficulty") in _KNOWN_DIFFICULTIES:
        return raw["difficulty"]
    if path is not None:
        for part in path.parts:
            if part in _KNOWN_DIFFICULTIES:
                return part
    return "easy"


def _migrate_legacy(raw: dict) -> dict:
    """Turn the old flat format into the structured schema (idempotent)."""
    if "reward" in raw and "grader" not in raw:
        return raw  # already new-style

    reward = dict(raw.get("reward", {}))
    if "success_reward" in raw:
        reward.setdefault("success_reward", float(raw["success_reward"]))
    if "step_penalty" in raw:
        reward.setdefault("step_penalty", float(raw["step_penalty"]))
    # legacy had no shaping, so potential-based shaping is a no-op there
    reward.setdefault("potential_based", bool(raw.get("reward", {}).get("shaping")))

    goals = list(raw.get("goals", []))
    if raw.get("grader") and not goals:
        goals = [raw["grader"]]

    migrated = dict(raw)
    migrated["reward"] = reward
    migrated["goals"] = goals
    migrated.pop("grader", None)
    migrated.pop("success_reward", None)
    migrated.pop("step_penalty", None)
    return migrated


def load_task_from_dict(raw: dict, path: Path | None = None) -> Task:
    raw = _migrate_legacy(dict(raw))
    raw["difficulty"] = _infer_difficulty(raw, path)
    return Task(**raw)


def load_task(name: str, root: Path | str = TASKS_ROOT) -> Task:
    """Load a single task by name, searching all difficulty folders."""
    root = Path(root)
    for path in sorted(root.rglob(f"{name}.yaml")):
        with open(path) as f:
            return load_task_from_dict(yaml.safe_load(f), path)
    raise FileNotFoundError(f"Task not found: {name}")


def load_all_tasks(root: Path | str = TASKS_ROOT) -> list[Task]:
    """Load every task under `root`, sorted by (difficulty, name)."""
    root = Path(root)
    tasks: list[Task] = []
    for path in sorted(root.rglob("*.yaml")):
        with open(path) as f:
            tasks.append(load_task_from_dict(yaml.safe_load(f), path))
    order = {"easy": 0, "medium": 1, "hard": 2}
    tasks.sort(key=lambda t: (order.get(t.difficulty, 9), t.name))
    return tasks
