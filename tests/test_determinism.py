"""
Determinism / reproducibility tests — the proof behind "deterministic rollouts".

Strategy: remove the agent as a source of randomness (use a deterministic
scripted/oracle policy), then assert that two runs with the SAME seed produce
the identical trajectory, and that different seeds produce different ones.

The strongest check writes timing-free logs for two seeded runs and asserts the
log files are BYTE-FOR-BYTE identical. That is the operational definition of a
reproducible rollout: same seed in => same bytes out.

These use the fast in-process env: it is fully deterministic and needs no
Docker, so the determinism suite runs in milliseconds in CI.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentgym.agents.scripted import FunctionAgent, greedy_grid_policy
from agentgym.envs.fast.fast_env import FastGridEnv
from agentgym.obs.logger import TrajectoryLogger
from agentgym.runner import run_episode
from agentgym.tasks.schema import RewardSpec, Task


def _task() -> Task:
    return Task(
        name="grid_nav",
        env_type="fast",
        max_steps=50,
        params={"size": 8},
        reward=RewardSpec(success_reward=1.0, step_penalty=-0.01, gamma=0.99),
    )


def test_same_seed_identical_trajectory():
    a = run_episode(FastGridEnv(_task()), FunctionAgent(greedy_grid_policy), seed=42)
    b = run_episode(FastGridEnv(_task()), FunctionAgent(greedy_grid_policy), seed=42)
    assert a == b, "same seed must give an identical trajectory"


def test_different_seed_differs():
    a = run_episode(FastGridEnv(_task()), FunctionAgent(greedy_grid_policy), seed=1)
    b = run_episode(FastGridEnv(_task()), FunctionAgent(greedy_grid_policy), seed=2)
    # Episode ids are seed-derived, so at minimum those differ; usually the
    # whole trajectory does. (If a fixed seed pair ever collided we'd want to know.)
    assert a["episode_id"] != b["episode_id"]


def test_byte_identical_logs(tmp_path):
    def run_into(dirname: str) -> Path:
        logger = TrajectoryLogger(log_dir=str(tmp_path / dirname), record_time=False)
        env = FastGridEnv(_task(), logger=logger)
        run_episode(env, FunctionAgent(greedy_grid_policy), seed=7)
        files = list((tmp_path / dirname).rglob("*.jsonl"))
        assert len(files) == 1
        return files[0]

    f1 = run_into("run1").read_bytes()
    f2 = run_into("run2").read_bytes()
    assert f1 == f2, "timing-free logs for the same seed must be byte-identical"


if __name__ == "__main__":
    test_same_seed_identical_trajectory()
    test_different_seed_differs()
    import tempfile

    test_byte_identical_logs(Path(tempfile.mkdtemp()))
    print("determinism: all checks passed")
