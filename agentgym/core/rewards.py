"""
The reward engine.

This is where the "strong instincts for reward design" live. Three ideas, all
config-driven so reward shape is reviewable as data, not buried in code:

1. SPARSE terminal reward (`success_reward`) — the ground truth: did the agent
   actually solve the task? This is the only signal we ever *fully* trust.

2. DENSE potential-based shaping — sparse rewards are hard to learn from because
   the agent gets zero feedback until it stumbles onto success. We add a dense
   signal Phi(s) in [0, 1] = "fraction of sub-goals satisfied", and reward the
   *change* in potential each step:

        F(s, s') = gamma * Phi(s') - Phi(s)

   Ng, Harada & Russell (1999) proved this form is policy-invariant: it can only
   speed up learning, never change which policy is optimal. So we get the
   sample-efficiency win of dense reward without the classic failure mode where
   shaping teaches the agent to farm the proxy instead of solving the task.

3. ANTI-REWARD-HACKING penalties — explicit negative signals for the cheap
   exploits we can anticipate (deleting the grader, faking the output file).
   This is the data-quality guardrail that keeps the reward aligned.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from agentgym.tasks.schema import RewardSpec


@dataclass
class RewardBreakdown:
    """Per-step decomposition of the reward — logged for full auditability."""

    step_penalty: float
    shaping: float
    success: float
    anti_hacking: float
    total: float
    potential: float  # Phi(s') after this step, in [0, 1]

    def as_dict(self) -> dict:
        return {k: round(v, 6) for k, v in asdict(self).items()}


class RewardEngine:
    """
    Stateless config + a single piece of state: the previous potential.

    Usage:
        engine = RewardEngine(spec)
        engine.reset(initial_signals)              # at env.reset()
        breakdown = engine.compute(signals, solved)  # each env.step()
    """

    def __init__(self, spec: RewardSpec):
        self.spec = spec
        self._total_weight = sum(t.weight for t in spec.shaping) or 1.0
        self._prev_potential = 0.0

    def potential(
        self, signals: dict[str, bool] | None = None, override: float | None = None
    ) -> float:
        """
        Phi(s) in [0, 1].

        Two sources, so the same machinery serves very different envs:
          * `override` — a continuous potential supplied directly by the env
            (e.g. the GridWorld's normalized distance-to-goal, computed in Rust).
          * otherwise — the fraction of shaping weight whose binary `signals`
            are satisfied (e.g. a terminal env's shell checks).
        """
        if override is not None:
            return max(0.0, min(1.0, override))
        if not self.spec.shaping or signals is None:
            return 0.0
        got = sum(t.weight for t in self.spec.shaping if signals.get(t.name, False))
        # Clamp to [0, 1] like the override path — weights are validated >= 0,
        # but clamping keeps the potential-shaping bound robust regardless.
        return max(0.0, min(1.0, got / self._total_weight))

    def reset(
        self,
        initial_signals: dict[str, bool] | None = None,
        initial_potential: float | None = None,
    ) -> None:
        # Anchor the potential to the starting state so the first step's shaping
        # reward measures progress from t=0, not from an arbitrary zero.
        self._prev_potential = (
            self.potential(initial_signals, initial_potential)
            if self.spec.potential_based
            else 0.0
        )

    def compute(
        self,
        signals: dict[str, bool],
        solved: bool,
        potential_override: float | None = None,
    ) -> RewardBreakdown:
        phi = self.potential(signals, potential_override)

        anti = 0.0
        for term in self.spec.anti_hacking:
            if signals.get(term.name, False):
                anti += term.penalty
        voided = anti < 0 and self.spec.void_on_hack

        if self.spec.potential_based and not voided:
            shaping = self.spec.gamma * phi - self._prev_potential
            # Advance the potential ONLY on accounted steps.
            self._prev_potential = phi
        else:
            # Gate: a detected hack voids the rewards it was trying to farm
            # (step is strictly unprofitable). Crucially we do NOT advance
            # _prev_potential here, so the next clean step still telescopes from
            # the pre-hack state — the potential-shaping policy-invariance
            # guarantee holds across the real (non-hack) trajectory.
            shaping = 0.0

        success = 0.0 if voided else (self.spec.success_reward if solved else 0.0)

        total = self.spec.step_penalty + shaping + success + anti
        return RewardBreakdown(
            step_penalty=self.spec.step_penalty,
            shaping=shaping,
            success=success,
            anti_hacking=anti,
            total=total,
            potential=phi,
        )
