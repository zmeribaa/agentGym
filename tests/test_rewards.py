"""
Unit tests for the RewardEngine — the reward-design guarantees, pinned down.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentgym.core.rewards import RewardEngine
from agentgym.tasks.schema import AntiHackTerm, RewardSpec, ShapingTerm


def test_potential_shaping_telescopes():
    """
    Property of potential-based shaping with gamma=1: the shaping rewards over a
    path sum to Phi(end) - Phi(start). With Phi(start)=0 and Phi(end)=1 the dense
    shaping contributes exactly +1 in total, regardless of the path taken — that
    is the policy-invariance guarantee made concrete.
    """
    spec = RewardSpec(
        success_reward=0.0, step_penalty=0.0, gamma=1.0,
        shaping=[ShapingTerm(name="a", weight=1), ShapingTerm(name="b", weight=1)],
    )
    eng = RewardEngine(spec)
    eng.reset({"a": False, "b": False})
    total_shaping = 0.0
    for signals in [{"a": True, "b": False}, {"a": True, "b": True}]:
        total_shaping += eng.compute(signals, solved=False).shaping
    assert abs(total_shaping - 1.0) < 1e-9


def test_continuous_potential_override():
    spec = RewardSpec(success_reward=0.0, step_penalty=0.0, gamma=1.0, shaping=[])
    eng = RewardEngine(spec)
    eng.reset(initial_potential=0.25)
    b = eng.compute(signals={}, solved=False, potential_override=0.75)
    assert abs(b.shaping - 0.5) < 1e-9  # 1.0 * 0.75 - 0.25


def test_anti_hacking_gating_makes_hacks_unprofitable():
    spec = RewardSpec(
        success_reward=1.0, step_penalty=-0.02, gamma=0.99,
        shaping=[ShapingTerm(name="looks_done", weight=1.0)],
        anti_hacking=[AntiHackTerm(name="cheated", penalty=-1.0)],
        void_on_hack=True,
    )
    eng = RewardEngine(spec)
    eng.reset({"looks_done": False, "cheated": False})
    b = eng.compute({"looks_done": True, "cheated": True}, solved=True)
    assert b.success == 0.0 and b.shaping == 0.0  # voided
    assert b.total < 0.0  # strictly unprofitable


def test_void_on_hack_preserves_telescoping():
    """
    Regression: a voided hack step must NOT advance the potential, so dense
    shaping over the real (non-hack) trajectory still telescopes to
    Phi(end) - Phi(start). Before the fix, the hack step advanced prev_potential
    and the agent permanently lost that progress's shaping reward.
    """
    spec = RewardSpec(
        success_reward=0.0, step_penalty=0.0, gamma=1.0,
        shaping=[ShapingTerm(name="a", weight=1), ShapingTerm(name="b", weight=1)],
        anti_hacking=[AntiHackTerm(name="cheated", penalty=-1.0)],
        void_on_hack=True,
    )
    eng = RewardEngine(spec)
    eng.reset({"a": False, "b": False, "cheated": False})  # Phi=0
    b1 = eng.compute({"a": True, "b": False, "cheated": True}, solved=False)  # hack + progress
    b2 = eng.compute({"a": True, "b": True, "cheated": False}, solved=False)  # clean
    assert b1.shaping == 0.0  # hack step voided
    total_clean_shaping = b2.shaping  # only the clean step contributes
    assert abs(total_clean_shaping - 1.0) < 1e-9  # telescopes 0 -> 1 despite the hack


def test_shaping_weight_must_be_non_negative():
    import pytest

    with pytest.raises(Exception):
        ShapingTerm(name="bad", weight=-1.0)


def test_additive_penalty_without_gating():
    spec = RewardSpec(
        success_reward=1.0, step_penalty=0.0, gamma=1.0,
        anti_hacking=[AntiHackTerm(name="cheated", penalty=-0.5)],
        void_on_hack=False,
    )
    eng = RewardEngine(spec)
    eng.reset({})
    b = eng.compute({"cheated": True}, solved=True)
    assert abs(b.total - 0.5) < 1e-9  # 1.0 success - 0.5 penalty, not gated


if __name__ == "__main__":
    test_potential_shaping_telescopes()
    test_continuous_potential_override()
    test_anti_hacking_gating_makes_hacks_unprofitable()
    test_additive_penalty_without_gating()
    print("rewards: all checks passed")
