"""
The Environment base class — the heart of the "modular framework, clean API".

It implements the full episode lifecycle ONCE (seeding, stepping, reward,
termination vs truncation, logging) and delegates the env-specific parts to a
handful of abstract hooks. Adding a brand-new environment type therefore means
implementing ~5 methods, not re-deriving the MDP plumbing.

It is Gymnasium-compatible (subclasses gym.Env, returns the standard 5-tuple),
so anything in the RL ecosystem that speaks Gymnasium can drive our envs.

The MDP contract, made explicit:
    observation : what the agent sees           (_observe)
    action      : what the agent does           (_apply_action)
    reward      : scalar feedback                (RewardEngine, from signals)
    terminated  : episode ended by SUCCESS/goal  (_goals_met)
    truncated   : episode ended by step LIMIT    (handled here)
Keeping terminated and truncated separate is not pedantry: a learner bootstraps
value differently for the two (a truncated episode is not a real terminal
state), so conflating them silently biases training.
"""

from __future__ import annotations

import abc
from typing import Any

import gymnasium as gym


class Environment(gym.Env, abc.ABC):
    metadata = {"render_modes": ["human"]}
    env_type: str = "base"

    def __init__(self, task, *, logger=None):
        super().__init__()
        self.task = task
        self.max_steps = task.max_steps
        self.logger = logger

        # RewardEngine is imported lazily to avoid a cycle at package import.
        from agentgym.core.rewards import RewardEngine

        self.reward_engine = RewardEngine(task.reward)

        self.observation_space, self.action_space = self._build_spaces()

        self.current_step = 0
        self.episode_id: str | None = None
        self.total_reward = 0.0
        self.done = True  # must reset() before step()

    # ------------------------------------------------------------------ #
    # Hooks every environment implements. This short list *is* the API a
    # new environment type must satisfy.
    # ------------------------------------------------------------------ #
    @abc.abstractmethod
    def _build_spaces(self) -> tuple[gym.Space, gym.Space]:
        """Return (observation_space, action_space)."""

    @abc.abstractmethod
    def _setup(self, options: dict) -> None:
        """Build a fresh world for a new episode (deterministic given the seed)."""

    @abc.abstractmethod
    def _apply_action(self, action) -> dict:
        """Apply the action to the world; return raw info (e.g. exit_code/output)."""

    @abc.abstractmethod
    def _evaluate_signals(self) -> dict[str, bool]:
        """Evaluate every named shaping/anti-hacking signal -> bool."""

    @abc.abstractmethod
    def _goals_met(self) -> bool:
        """True iff the task is fully solved (drives `terminated`)."""

    @abc.abstractmethod
    def _observe(self, action_info: dict | None = None) -> Any:
        """Render the observation the agent will see next."""

    def _potential(self) -> float | None:
        """
        Optional continuous potential Phi(s) in [0, 1] for reward shaping.

        Return None (default) to derive the potential from binary signals
        instead. An env with a natural distance-to-goal (e.g. GridWorld)
        overrides this so its dense reward matches its native simulator exactly.
        """
        return None

    def _teardown(self) -> None:
        """Optional: free per-episode resources (e.g. kill a container)."""

    # ------------------------------------------------------------------ #
    # The lifecycle, implemented once for all environments.
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        # super().reset(seed=...) seeds self.np_random — our single source of
        # randomness. Everything stochastic must draw from it, which is what
        # makes a seeded episode reproducible.
        super().reset(seed=seed)
        self._seed = seed
        self.current_step = 0
        self.total_reward = 0.0
        self.done = False
        self.episode_id = self._make_episode_id()

        self._setup(options or {})
        self.reward_engine.reset(self._evaluate_signals(), self._potential())

        obs = self._observe()
        info = {
            "episode_id": self.episode_id,
            "task": self.task.name,
            "env_type": self.env_type,
            "seed": seed,
        }
        if self.logger:
            self.logger.start_episode(
                episode_id=self.episode_id,
                task_name=self.task.name,
                task_description=self.task.description,
                seed=seed,
                env_type=self.env_type,
            )
        return obs, info

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode finished — call reset() before step().")

        self.current_step += 1
        action_info = self._apply_action(action) or {}

        signals = self._evaluate_signals()
        solved = self._goals_met()
        breakdown = self.reward_engine.compute(signals, solved, self._potential())
        reward = breakdown.total
        self.total_reward += reward

        terminated = solved
        truncated = (self.current_step >= self.max_steps) and not terminated
        if terminated or truncated:
            self.done = True

        obs = self._observe(action_info)
        info = {
            "episode_id": self.episode_id,
            "step": self.current_step,
            "action": action,
            "success": solved,
            "signals": signals,
            "reward_breakdown": breakdown.as_dict(),
            **action_info,
        }

        if self.logger:
            self.logger.log_step(
                step=self.current_step,
                action=action,
                observation=obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info,
            )
            if self.done:
                self.logger.end_episode(
                    total_reward=self.total_reward,
                    success=solved,
                    total_steps=self.current_step,
                )

        if self.done:
            self._teardown()

        return obs, reward, terminated, truncated, info

    def close(self):
        self._teardown()

    def render(self):
        print(
            f"[{self.env_type}] episode={self.episode_id} "
            f"step={self.current_step}/{self.max_steps} reward={self.total_reward:.3f}"
        )

    # ------------------------------------------------------------------ #
    def _make_episode_id(self) -> str:
        """
        Deterministic episode id derived from the seeded RNG.

        With a fixed seed this is stable across runs, which is what lets the
        golden-trajectory determinism test compare runs by id.
        """
        n = int(self.np_random.integers(0, 2**31 - 1))
        return f"{n:08x}"
