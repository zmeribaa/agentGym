"""
Metrics aggregation over logged trajectories.

Turns the raw .jsonl logs into the numbers you actually monitor during training:
success rate, mean reward, mean episode length — per task and overall. This is
the read side of observability (the logger is the write side) and feeds both the
CLI summary and the dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path


def _read_episode(path: Path) -> dict | None:
    start = end = None
    n_steps = 0
    with open(path) as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev["event"] == "episode_start":
                start = ev
            elif ev["event"] == "step":
                n_steps += 1
            elif ev["event"] == "episode_end":
                end = ev
    if end is None:
        return None  # crashed / incomplete episode
    return {
        "task": end.get("task_name") or (start or {}).get("task_name"),
        "episode_id": end.get("episode_id"),
        "success": bool(end.get("success")),
        "total_reward": float(end.get("total_reward", 0.0)),
        "total_steps": int(end.get("total_steps", n_steps)),
        "env_type": (start or {}).get("env_type"),
    }


def aggregate_metrics(log_dir: str = "logs") -> dict:
    episodes = []
    for path in sorted(Path(log_dir).rglob("*.jsonl")):
        ep = _read_episode(path)
        if ep:
            episodes.append(ep)

    def summarize(eps: list[dict]) -> dict:
        n = len(eps)
        if n == 0:
            return {"episodes": 0, "success_rate": 0.0, "mean_reward": 0.0, "mean_steps": 0.0}
        return {
            "episodes": n,
            "success_rate": round(sum(e["success"] for e in eps) / n, 4),
            "mean_reward": round(sum(e["total_reward"] for e in eps) / n, 4),
            "mean_steps": round(sum(e["total_steps"] for e in eps) / n, 2),
        }

    by_task: dict[str, list[dict]] = {}
    for e in episodes:
        # Guard against partial/old logs missing a task name — bucket them under
        # a real string key rather than a null JSON key that breaks the UI.
        by_task.setdefault(e["task"] or "unknown", []).append(e)

    return {
        "overall": summarize(episodes),
        "by_task": {task: summarize(eps) for task, eps in sorted(by_task.items())},
    }


if __name__ == "__main__":
    import sys

    out = aggregate_metrics(sys.argv[1] if len(sys.argv) > 1 else "logs")
    print(json.dumps(out, indent=2))
