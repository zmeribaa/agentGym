"""
Task QA / data-quality pipeline.

Bad tasks silently poison training: a task that is already "solved" at step 0
hands out free reward; a setup script that fails produces a broken episode that
still logs as a real run. This validator catches those before they reach an
agent — the "QA pipelines that keep signals aligned and drift-free" requirement.

Two levels:
  * structural (fast, no Docker): the task loads, has goals, shaping/anti-hacking
    are well-formed.
  * deep (--deep, runs envs): the task is NOT already solved at reset, and a
    single no-op step does not solve it. This is the cheap, high-value invariant
    that catches degenerate reward design.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from agentgym.tasks.loader import load_all_tasks
from agentgym.tasks.schema import Task


@dataclass
class TaskReport:
    task: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_structural(task: Task) -> TaskReport:
    rep = TaskReport(task=task.name)
    if task.env_type == "terminal" and not task.goals:
        rep.errors.append("terminal task has no goals — success can never be reached")
    if task.max_steps < 1:
        rep.errors.append("max_steps must be >= 1")
    if task.reward.success_reward <= 0:
        rep.warnings.append("success_reward <= 0 — agent has no incentive to solve")
    for term in task.reward.shaping:
        if task.env_type == "terminal" and term.check is None:
            rep.warnings.append(f"shaping term '{term.name}' has no check on a terminal task")
    names = [t.name for t in task.reward.shaping]
    if len(names) != len(set(names)):
        rep.errors.append("duplicate shaping term names")
    return rep


def check_deep(task: Task, rep: TaskReport) -> None:
    """Run the env briefly to catch degenerate reward design."""
    from agentgym.envs.factory import make_env

    env = None
    try:
        env = make_env(task)
        env.reset(seed=0)
        if env._goals_met():
            rep.errors.append("task is ALREADY SOLVED at reset (free reward / degenerate)")
        else:
            # a no-op / harmless probe step must not flip it to solved
            noop = "true" if task.env_type == "terminal" else 4
            _, _, term, _, _ = env.step(noop)
            if term:
                rep.errors.append("task solved by a single no-op step (degenerate)")
    except Exception as e:  # noqa: BLE001
        rep.errors.append(f"env raised during deep check: {type(e).__name__}: {e}")
    finally:
        if env is not None:
            env.close()


def run_qa(deep: bool = False) -> list[TaskReport]:
    reports = []
    for task in load_all_tasks():
        rep = check_structural(task)
        if deep and rep.ok:
            check_deep(task, rep)
        reports.append(rep)
    return reports


def main():
    deep = "--deep" in sys.argv
    reports = run_qa(deep=deep)
    failed = 0
    for r in reports:
        status = "PASS" if r.ok else "FAIL"
        print(f"[{status}] {r.task}")
        for e in r.errors:
            print(f"    ERROR: {e}")
            failed += 1
        for w in r.warnings:
            print(f"    warn:  {w}")
    print(f"\n{len(reports)} tasks checked, {failed} errors "
          f"({'deep' if deep else 'structural'} mode).")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
