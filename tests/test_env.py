"""
Smoke tests for both environment types via the framework.

The fast-env tests always run (no external deps). The terminal-env test needs a
Docker daemon + the agent-gym image, so it skips cleanly when those are absent —
CI without Docker still gets the rest of the suite.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentgym.agents.scripted import FunctionAgent, ScriptedAgent, greedy_grid_policy
from agentgym.envs.fast.fast_env import FastGridEnv
from agentgym.runner import run_episode
from agentgym.tasks.loader import load_task
from agentgym.tasks.schema import RewardSpec, Task


def _grid_task() -> Task:
    return Task(name="grid_nav", env_type="fast", max_steps=50, params={"size": 8},
                reward=RewardSpec(success_reward=1.0, step_penalty=-0.01))


def test_fast_env_oracle_solves():
    result = run_episode(FastGridEnv(_grid_task()), FunctionAgent(greedy_grid_policy), seed=3)
    assert result["success"] is True
    assert result["total_reward"] > 0


def test_fast_env_gym_api_shapes():
    env = FastGridEnv(_grid_task())
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, reward, term, trunc, info = env.step(env.action_space.sample())
    assert isinstance(reward, float)
    assert isinstance(term, bool) and isinstance(trunc, bool)


def _docker_available() -> bool:
    try:
        import docker

        client = docker.from_env()
        client.ping()
        client.images.get("agent-gym:latest")
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _docker_available(), reason="Docker or agent-gym image unavailable")
def test_terminal_env_hello_world():
    from agentgym.envs.terminal.terminal_env import TerminalEnv

    task = load_task("hello_world")
    agent = ScriptedAgent(['echo "Hello, World!" > output.txt'])
    result = run_episode(TerminalEnv(task), agent, seed=1)
    assert result["success"] is True
