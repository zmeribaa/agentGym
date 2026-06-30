"""
TrajectoryLogger — append-only structured capture of every episode.

Format: one JSON object per line (.jsonl). Chosen because it is:
  * streamable  — written as the episode runs, not buffered to the end;
  * crash-safe  — flushed each line, so a crash still leaves a valid prefix;
  * replayable  — read back in order to reconstruct the exact run;
  * greppable    — each line stands alone for ad-hoc analysis.

Files: logs/{task_name}/{episode_id}.jsonl

Every step records the FULL reward breakdown (from info["reward_breakdown"]),
the seed, and env type, so a logged run is auditable end to end — which is the
"observability / auditable runs" requirement.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path


class TrajectoryLogger:
    def __init__(self, log_dir: str = "logs", *, record_time: bool = True):
        # record_time=False produces timing-free logs, used by the determinism
        # test so two seeded runs are byte-identical (timestamps would differ).
        self.log_dir = Path(log_dir)
        self.record_time = record_time
        self.log_file = None
        self.episode_id = None
        self.task_name = None
        self._start = None

    def start_episode(self, episode_id, task_name, task_description, seed=None, env_type=None):
        self.episode_id = episode_id
        self.task_name = task_name
        self._start = time.time()

        task_dir = self.log_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        log_path = task_dir / f"{episode_id}.jsonl"
        self.log_file = open(log_path, "w")

        record = {
            "event": "episode_start",
            "episode_id": episode_id,
            "task_name": task_name,
            "task_description": task_description,
            "seed": seed,
            "env_type": env_type,
        }
        if self.record_time:
            record["timestamp"] = self._now()
        self._write(record)
        return log_path

    def log_step(self, step, action, observation, reward, terminated, truncated, info):
        record = {
            "event": "step",
            "episode_id": self.episode_id,
            "step": step,
            "action": self._jsonable(action),
            "observation": self._jsonable(observation),
            "reward": round(float(reward), 6),
            "terminated": terminated,
            "truncated": truncated,
            "reward_breakdown": info.get("reward_breakdown"),
            "signals": info.get("signals"),
            "info": {k: self._jsonable(v) for k, v in info.items()
                     if k not in ("reward_breakdown", "signals")},
        }
        if self.record_time:
            record["elapsed_seconds"] = round(time.time() - self._start, 3)
            record["timestamp"] = self._now()
        self._write(record)

    def end_episode(self, total_reward, success, total_steps):
        record = {
            "event": "episode_end",
            "episode_id": self.episode_id,
            "task_name": self.task_name,
            "total_reward": round(float(total_reward), 6),
            "success": success,
            "total_steps": total_steps,
        }
        if self.record_time:
            record["duration_seconds"] = round(time.time() - self._start, 3)
            record["timestamp"] = self._now()
        self._write(record)
        if self.log_file:
            self.log_file.close()
            self.log_file = None

    def _write(self, data: dict):
        if self.log_file:
            self.log_file.write(json.dumps(data) + "\n")
            self.log_file.flush()

    @staticmethod
    def _jsonable(v):
        # numpy arrays / scalars -> lists / python scalars
        if hasattr(v, "tolist"):
            return v.tolist()
        return v

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
