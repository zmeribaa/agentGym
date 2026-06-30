"""
Episode runner — the one loop that drives any (env, agent) pair.

Used by the CLI (run_agent.py) and the tests, so they step environments
identically. The API uses its own loop because it interleaves SSE yields and
`await asyncio.to_thread(...)` per step, but it follows the same reset/step/
record-curriculum shape.
"""

from __future__ import annotations


def run_episode(env, agent, seed: int | None = None, max_steps: int | None = None) -> dict:
    obs, info = env.reset(seed=seed)
    agent.reset()

    limit = max_steps or env.max_steps
    total_reward = 0.0
    terminated = truncated = False
    trajectory = []

    for _ in range(limit):
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        trajectory.append(
            {
                "step": info["step"],
                "action": action,
                "reward": round(float(reward), 6),
                "terminated": terminated,
                "truncated": truncated,
            }
        )
        if terminated or truncated:
            break

    return {
        "episode_id": info.get("episode_id"),
        "task": env.task.name,
        "env_type": env.env_type,
        "seed": seed,
        "success": bool(terminated),
        "total_reward": round(total_reward, 6),
        "steps": len(trajectory),
        "trajectory": trajectory,
    }
