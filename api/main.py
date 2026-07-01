"""
FastAPI backend for the agentgym dashboard.

Drives BOTH environment types through the same framework seam (make_env): the
terminal env is driven by Claude, the fast grid env by a built-in policy (so the
dashboard works with no API key). Every run streams over SSE, is logged to disk,
and is recorded in the curriculum.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentgym.config import load_env

load_env()  # pull ANTHROPIC_API_KEY (etc.) from .env before anything reads it

from agentgym.agents.scripted import FunctionAgent, greedy_grid_policy
from agentgym.curriculum import Curriculum
from agentgym.envs.factory import make_env
from agentgym.obs.logger import TrajectoryLogger
from agentgym.obs.metrics import aggregate_metrics
from agentgym.tasks.loader import load_all_tasks, load_task

app = FastAPI(title="agentgym")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

curriculum = Curriculum()


def _task_summary(t) -> dict:
    return {
        "name": t.name,
        "difficulty": t.difficulty,
        "env_type": t.env_type,
        "description": t.description.strip(),
    }


def _make_agent(task):
    if task.env_type == "fast":
        return FunctionAgent(greedy_grid_policy)
    # terminal + browser are both text-action LLM tasks; pick the matching prompt.
    from agentgym.agents.claude_agent import ClaudeAgent, system_prompt_for  # lazy (needs SDK/key)

    return ClaudeAgent(system=system_prompt_for(task.env_type))


@app.get("/tasks")
def list_tasks():
    return {"tasks": [_task_summary(t) for t in load_all_tasks()]}


@app.get("/metrics")
def metrics():
    return aggregate_metrics()


@app.get("/curriculum/stats")
def curriculum_stats():
    return curriculum.get_stats()


@app.get("/curriculum/next")
def curriculum_next():
    nxt = curriculum.get_next_task(load_all_tasks())
    return {"next_task": _task_summary(nxt) if nxt else None}


@app.get("/logs")
def list_logs():
    logs = []
    for f in sorted(Path("logs").rglob("*.jsonl"), reverse=True):
        logs.append({"task": f.parent.name, "episode_id": f.stem, "path": str(f)})
    return {"logs": logs}


@app.get("/logs/{task_name}/{episode_id}")
def get_log(task_name: str, episode_id: str):
    path = Path("logs") / task_name / f"{episode_id}.jsonl"
    if not path.exists():
        return {"error": "Log not found"}
    with open(path) as f:
        return {"events": [json.loads(line) for line in f]}


def _jsonable(v):
    return v.tolist() if hasattr(v, "tolist") else v


@app.get("/run/{task_name}")
async def run_task(task_name: str):
    async def event_stream():
        task = load_task(task_name)
        if task.env_type == "terminal" and not os.environ.get("ANTHROPIC_API_KEY"):
            yield {"event": "run_error", "data": json.dumps(
                {"message": "ANTHROPIC_API_KEY not set — needed for terminal tasks. "
                            "Set it and restart the API, or pick the fast 'grid_nav' task."})}
            return

        env = make_env(task, logger=TrajectoryLogger())
        agent = _make_agent(task)

        total_reward = 0.0
        success = False
        step = 0
        try:
            obs, info = env.reset(seed=None)
            agent.reset()
            yield {"event": "episode_start", "data": json.dumps({
                "episode_id": info["episode_id"], "task_name": task_name,
                "task_description": task.description.strip(),
                "difficulty": task.difficulty, "env_type": task.env_type})}

            for step in range(task.max_steps):
                action = await asyncio.to_thread(agent.act, obs)
                obs, reward, terminated, truncated, sinfo = await asyncio.to_thread(env.step, action)
                total_reward += reward
                success = terminated
                yield {"event": "step", "data": json.dumps({
                    "step": step + 1,
                    "action": _jsonable(action),
                    "observation": (obs.strip() if isinstance(obs, str) else _jsonable(obs)),
                    "reward": round(float(reward), 4),
                    "reward_breakdown": sinfo.get("reward_breakdown"),
                    "total_reward": round(total_reward, 4),
                    "terminated": terminated, "truncated": truncated})}
                await asyncio.sleep(0.25)
                if terminated or truncated:
                    break

            curriculum.record_episode(task, success)
            yield {"event": "episode_end", "data": json.dumps({
                "success": success, "total_reward": round(total_reward, 4),
                "total_steps": step + 1})}
        except Exception as e:  # noqa: BLE001 — surface to the client, don't hang the stream
            yield {"event": "run_error", "data": json.dumps({"message": f"{type(e).__name__}: {e}"})}
        finally:
            # Always release the sandbox container, even on error/disconnect.
            env.close()

    return EventSourceResponse(event_stream())
