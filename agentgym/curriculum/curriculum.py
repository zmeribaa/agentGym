"""
Curriculum — automatic difficulty progression.

Sparse-reward agents learn far faster when tasks are ordered easy->hard: early
wins on easy tasks give the gradient something to work with before the agent
faces problems it would almost never solve by chance. This is a simple,
transparent curriculum:

    easy   unlocked from the start
    medium unlocks after N solves at easy
    hard   unlocks after N solves at medium

It operates on validated Task objects (so difficulty is always known — the
original keyed off a YAML lookup that returned "easy" on failure and silently
mis-scheduled tasks). State persists to JSON so progress survives restarts.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentgym.tasks.schema import Task

DIFFICULTY_ORDER = ["easy", "medium", "hard"]


class Curriculum:
    PROMOTION_THRESHOLD = 3  # solves at a tier needed to unlock the next

    def __init__(self, state_path: str = "logs/curriculum_state.json"):
        self.state_path = Path(state_path)
        self.state = self._load()

    def _load(self) -> dict:
        if self.state_path.exists():
            with open(self.state_path) as f:
                return json.load(f)
        return {"task_stats": {}, "unlocked_difficulties": ["easy"]}

    def _save(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_path, "w") as f:
            json.dump(self.state, f, indent=2)

    def record_episode(self, task: Task, success: bool):
        stats = self.state["task_stats"].setdefault(
            task.name, {"attempts": 0, "solves": 0, "difficulty": task.difficulty}
        )
        stats["attempts"] += 1
        stats["difficulty"] = task.difficulty
        if success:
            stats["solves"] += 1
        self._maybe_unlock(task.difficulty)
        self._save()

    def _maybe_unlock(self, difficulty: str):
        unlocked = self.state["unlocked_difficulties"]
        # Count DISTINCT tasks solved at this tier, not total solves — otherwise
        # re-solving one easy task N times would unlock the next tier without
        # demonstrating breadth.
        distinct_solved = sum(
            1
            for s in self.state["task_stats"].values()
            if s.get("difficulty") == difficulty and s.get("solves", 0) > 0
        )
        if distinct_solved >= self.PROMOTION_THRESHOLD:
            idx = DIFFICULTY_ORDER.index(difficulty)
            if idx + 1 < len(DIFFICULTY_ORDER):
                nxt = DIFFICULTY_ORDER[idx + 1]
                if nxt not in unlocked:
                    unlocked.append(nxt)

    def get_next_task(self, all_tasks: list[Task]) -> Task | None:
        unlocked = self.state["unlocked_difficulties"]
        stats = self.state["task_stats"]
        available = [t for t in all_tasks if t.difficulty in unlocked]
        if not available:
            return all_tasks[0] if all_tasks else None
        # Prefer the hardest unlocked tier, and unsolved tasks within it.
        for difficulty in reversed(DIFFICULTY_ORDER):
            if difficulty not in unlocked:
                continue
            tier = [t for t in available if t.difficulty == difficulty]
            unsolved = [t for t in tier if stats.get(t.name, {}).get("solves", 0) == 0]
            if unsolved:
                return unsolved[0]
        return available[-1]

    def get_stats(self) -> dict:
        return {
            "task_stats": self.state["task_stats"],
            "unlocked_difficulties": self.state["unlocked_difficulties"],
        }
