"""
Validated task schema.

A "task" is a fully-specified RL problem: how to build the world (setup), what
the agent must achieve (goals), how it's rewarded (reward), and the budget
(max_steps). We use pydantic so a malformed task fails LOUDLY at load time
instead of silently producing a broken episode — that is the first line of our
data-quality / QA story.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Difficulty = Literal["easy", "medium", "hard"]
EnvType = Literal["terminal", "fast", "browser"]


class ShapingTerm(BaseModel):
    """
    One dense-reward signal.

    `weight` is this term's share of the potential function (see RewardEngine).
    For a terminal env, `check` is a shell snippet that exits 0 when satisfied.
    For an in-process env, `name` is matched against signals the env emits.
    """

    name: str
    weight: float = 1.0
    check: str | None = None

    @field_validator("weight")
    @classmethod
    def _non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("shaping weight must be >= 0 (negative breaks potential bounds)")
        return v


class AntiHackTerm(BaseModel):
    """
    A guard against reward hacking.

    If `check` is satisfied (exit 0 / signal true), `penalty` (negative) is
    applied. Example: the agent edits the grader or fabricates the expected
    output file without doing the real work.
    """

    name: str
    penalty: float
    check: str | None = None

    @field_validator("penalty")
    @classmethod
    def _must_be_non_positive(cls, v: float) -> float:
        if v > 0:
            raise ValueError("anti_hacking penalty must be <= 0")
        return v


class RewardSpec(BaseModel):
    """
    Declarative reward design.

    total reward per step =
        step_penalty                      (encourages efficiency / fewer steps)
      + shaping reward                    (dense progress signal, see below)
      + success_reward (only when solved) (sparse terminal reward)
      + sum(anti_hacking penalties hit)   (keeps the signal honest)

    Shaping uses POTENTIAL-BASED reward shaping (Ng, Harada & Russell, 1999):
        F(s, s') = gamma * Phi(s') - Phi(s)
    where Phi(s) in [0, 1] is the fraction of shaping weight currently satisfied.
    This is the key idea: potential-based shaping is provably *policy-invariant*
    — it speeds up learning by giving dense feedback without changing which
    policy is optimal. That property is exactly what stops shaping from
    accidentally teaching the agent the wrong behaviour.
    """

    success_reward: float = 1.0
    step_penalty: float = -0.01
    gamma: float = 0.99
    potential_based: bool = True
    shaping: list[ShapingTerm] = Field(default_factory=list)
    anti_hacking: list[AntiHackTerm] = Field(default_factory=list)
    # Secure-by-default: when an anti-hacking signal fires, void the success and
    # shaping reward for that step (keeping only step_penalty + the penalty), so
    # a detected exploit can never net positive reward. An additive penalty
    # alone often fails to dominate the success+shaping it was meant to cancel.
    void_on_hack: bool = True


class Task(BaseModel):
    """A complete, validated RL task definition."""

    name: str
    env_type: EnvType = "terminal"
    difficulty: Difficulty = "easy"
    description: str = ""
    max_steps: int = 20

    # --- terminal-env fields ---
    setup: str = ""              # shell run once to build the world
    goals: list[str] = Field(default_factory=list)  # shell checks; ALL must pass

    # --- reward design ---
    reward: RewardSpec = Field(default_factory=RewardSpec)

    # --- env-specific params (e.g. fast-env grid size / seed range) ---
    params: dict = Field(default_factory=dict)

    @field_validator("max_steps")
    @classmethod
    def _positive_steps(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("max_steps must be positive")
        return v

    @model_validator(mode="after")
    def _check_signal_names(self):
        # Shaping and anti-hacking signals share one namespace at evaluation
        # time (the env emits one signals dict), so a collision would silently
        # corrupt the reward. Reject it at load time instead.
        shaping_names = {t.name for t in self.reward.shaping}
        anti_names = {t.name for t in self.reward.anti_hacking}
        clash = shaping_names & anti_names
        if clash:
            raise ValueError(f"signal name(s) used by both shaping and anti_hacking: {sorted(clash)}")
        if self.env_type == "fast":
            size = self.params.get("size", 8)
            if not isinstance(size, int) or size < 2:
                raise ValueError("fast env requires params.size to be an integer >= 2")
        return self

    @property
    def shaping_checks(self) -> dict[str, str]:
        """name -> shell check, for terms that have one (terminal env)."""
        return {t.name: t.check for t in self.reward.shaping if t.check}

    @property
    def anti_hacking_checks(self) -> dict[str, str]:
        return {t.name: t.check for t in self.reward.anti_hacking if t.check}
