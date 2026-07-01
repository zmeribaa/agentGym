#!/usr/bin/env python3
"""
CLI entry point: run one episode of any task.

    python run_agent.py --list
    python run_agent.py grid_nav --seed 7            # fast env, oracle policy
    python run_agent.py hello_world                  # terminal env, Claude (needs API key)
    python run_agent.py hello_world --agent scripted --cmd 'echo "Hello, World!" > output.txt'

Agent selection defaults sensibly per env type: the fast grid env uses the
deterministic oracle policy (no API key), terminal tasks use Claude.
"""

from __future__ import annotations

import argparse
import os
import sys

from agentgym.config import load_env
from agentgym.agents.scripted import FunctionAgent, ScriptedAgent, greedy_grid_policy
from agentgym.envs.factory import make_env
from agentgym.obs.logger import TrajectoryLogger
from agentgym.runner import run_episode
from agentgym.tasks.loader import load_all_tasks, load_task


def build_agent(task, kind: str, cmds: list[str]):
    if kind == "auto":
        kind = "oracle" if task.env_type == "fast" else "claude"
    if kind == "oracle":
        return FunctionAgent(greedy_grid_policy)
    if kind == "scripted":
        return ScriptedAgent(cmds)
    if kind == "claude":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY not set — required for the Claude agent.")
        from agentgym.agents.claude_agent import ClaudeAgent, system_prompt_for

        return ClaudeAgent(system=system_prompt_for(task.env_type))
    raise SystemExit(f"unknown agent kind: {kind}")


def main():
    load_env()  # read ANTHROPIC_API_KEY (etc.) from .env if present
    p = argparse.ArgumentParser(description="Run one episode of an agentgym task.")
    p.add_argument("task", nargs="?", help="task name (see --list)")
    p.add_argument("--list", action="store_true", help="list available tasks")
    p.add_argument("--agent", default="auto", choices=["auto", "oracle", "scripted", "claude"])
    p.add_argument("--cmd", action="append", default=[], help="scripted command (repeatable)")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.list or not args.task:
        for t in load_all_tasks():
            print(f"  [{t.difficulty:6}] {t.env_type:8} {t.name:18} {t.description.strip()[:50]}")
        return

    task = load_task(args.task)
    env = make_env(task, logger=TrajectoryLogger())
    agent = build_agent(task, args.agent, args.cmd)

    print(f"\nTask: {task.name} ({task.env_type}, {task.difficulty})")
    print(f"  {task.description.strip()}\n")

    result = run_episode(env, agent, seed=args.seed)
    env.close()

    for s in result["trajectory"]:
        flag = " ✅" if s["terminated"] else (" ⛔" if s["truncated"] else "")
        print(f"  step {s['step']:2}: reward={s['reward']:+.4f}{flag}  {str(s['action'])[:50]}")
    status = "SOLVED" if result["success"] else "not solved"
    print(f"\n{status} in {result['steps']} steps — total reward {result['total_reward']:.4f}")


if __name__ == "__main__":
    main()
