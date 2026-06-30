"""
Replay a logged episode from its .jsonl file — step by step, exactly as it ran.

Because logs are append-only and complete, replay needs no live environment:
it reconstructs the run purely from the recorded trajectory. This is what makes
runs auditable after the fact ("why did the agent get this reward?").
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def replay(log_path: str) -> None:
    path = Path(log_path)
    if not path.exists():
        print(f"Log file not found: {log_path}")
        return

    print("=" * 60)
    print(f"REPLAY: {path}")
    print("=" * 60)

    with open(path) as f:
        for line in f:
            ev = json.loads(line)
            kind = ev["event"]
            if kind == "episode_start":
                print(f"\nTask: {ev.get('task_description', '').strip()}")
                print(f"Episode: {ev['episode_id']} | env={ev.get('env_type')} | seed={ev.get('seed')}\n")
            elif kind == "step":
                rb = ev.get("reward_breakdown") or {}
                print(f"Step {ev['step']}  > {ev['action']}")
                obs = str(ev["observation"]).strip().replace("\n", "\n      ")
                print(f"  obs: {obs}")
                print(
                    f"  reward={ev['reward']:+.4f} "
                    f"(shape={rb.get('shaping', 0):+.4f} success={rb.get('success', 0):+.2f}) "
                    f"term={ev['terminated']}\n"
                )
            elif kind == "episode_end":
                status = "SUCCESS" if ev["success"] else "FAILED"
                print(f"[{status}] total_reward={ev['total_reward']:.4f} steps={ev['total_steps']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        logs = sorted(Path("logs").rglob("*.jsonl"))
        if not logs:
            print("No logs found.")
            sys.exit(1)
        replay(str(logs[-1]))
    else:
        replay(sys.argv[1])
