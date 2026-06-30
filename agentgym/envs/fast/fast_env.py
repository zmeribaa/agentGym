"""
FastGridEnv — a lightweight, in-process environment backed by the Rust core.

This is the "throughput" half of the framework. There is no container and no
subprocess: an action is a single Rust function call, so this env can run far
faster than the Docker terminal env. It exists to prove two JD claims at once:

  * "modular framework" — it reuses the SAME Environment base, RewardEngine,
    logger, curriculum and replay as the heavyweight terminal env. Adding it was
    ~5 hooks.
  * "millions of steps/sec" — its dynamics live in the Rust hot-loop core, and
    the benchmark (benchmarks/bench_throughput.py) drives the vectorized batch
    path to demonstrate the real number.

Task: navigate a grid to a goal cell. Reward = potential-based shaping toward
the goal (computed from the Rust-reported distance, so it exactly matches the
native Rust reward) + a step penalty + a terminal success bonus.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

import agentgym_rust
from agentgym.core.env import Environment
from agentgym.envs.factory import register_env


@register_env("fast")
class FastGridEnv(Environment):
    env_type = "fast"

    # action ids: 0 up, 1 down, 2 left, 3 right, 4 no-op
    N_ACTIONS = 5

    def __init__(self, task, *, logger=None):
        self.size = int(task.params.get("size", 8))
        if self.size < 2:
            # A 1x1 grid has no distinct goal cell; the Rust/Python reset loop
            # that searches for goal != start would spin forever. Guard early.
            raise ValueError("FastGridEnv requires grid size >= 2")
        self.task_max_steps = task.max_steps
        self._world: agentgym_rust.VecGridWorld | None = None
        self._obs = np.zeros(4, dtype=np.int64)
        super().__init__(task, logger=logger)

    def _build_spaces(self):
        obs_space = spaces.Box(
            low=0, high=self.size - 1, shape=(4,), dtype=np.int64
        )  # [x, y, goal_x, goal_y]
        act_space = spaces.Discrete(self.N_ACTIONS)
        return obs_space, act_space

    # ---- framework hooks ----
    def _setup(self, options: dict) -> None:
        # Seed the Rust world from the episode seed for full reproducibility.
        # np_random is seeded by the base class from the reset() seed.
        base_seed = int(self.np_random.integers(0, 2**63 - 1))
        self._world = agentgym_rust.VecGridWorld(
            num_envs=1,
            size=self.size,
            max_steps=self.task_max_steps,
            base_seed=base_seed,
        )
        flat = self._world.reset()
        self._obs = np.array(flat[:4], dtype=np.int64)

    def _apply_action(self, action) -> dict:
        a = int(action)
        flat = self._world.move_([a])  # dynamics only; framework owns reward/term
        self._obs = np.array(flat[:4], dtype=np.int64)
        return {"action_id": a, "distance": self._distance()}

    def _distance(self) -> int:
        x, y, gx, gy = (int(v) for v in self._obs)
        return abs(x - gx) + abs(y - gy)

    def _max_distance(self) -> int:
        return max(2 * (self.size - 1), 1)

    def _potential(self) -> float:
        # Identical formula to the Rust core: Phi = 1 - dist / max_dist.
        return 1.0 - self._distance() / self._max_distance()

    def _evaluate_signals(self) -> dict[str, bool]:
        d = self._distance()
        # Named milestones — useful in logs/observability even though the dense
        # reward here comes from the continuous potential above.
        return {
            "reached_goal": d == 0,
            "within_1": d <= 1,
            "within_3": d <= 3,
        }

    def _goals_met(self) -> bool:
        return self._distance() == 0

    def _observe(self, action_info: dict | None = None):
        return self._obs.copy()
