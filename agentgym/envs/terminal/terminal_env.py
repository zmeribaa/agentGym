"""
TerminalEnv — an agent acts in a sandboxed Linux shell.

This is the "realistic, sandboxed, tool-using" half of the framework. One
Docker container per episode (see DockerExecutor for the hardening), one shell
command per step. It plugs into the SAME Environment base, RewardEngine,
logger and curriculum as the fast env.

Two correctness/perf fixes over the original implementation:
  * All success/shaping/anti-hacking checks are evaluated in ONE container exec
    per step (`_probe`), instead of running a fresh grader exec for every check.
  * Goals and reward signals come from the same probe, so they can never
    disagree about the world state within a step.
"""

from __future__ import annotations

from gymnasium import spaces

from agentgym.core.env import Environment
from agentgym.envs.factory import register_env
from agentgym.envs.terminal.docker_executor import DockerExecutor


@register_env("terminal")
class TerminalEnv(Environment):
    env_type = "terminal"

    def __init__(self, task, *, logger=None, image: str = "agent-gym:latest", timeout: int = 10):
        self.executor = DockerExecutor(image=image, timeout=timeout)
        self._last_output = ""
        self._last_probe: dict[str, int] = {}
        super().__init__(task, logger=logger)

    def _build_spaces(self):
        return (
            spaces.Text(min_length=0, max_length=8192),
            spaces.Text(min_length=1, max_length=1024),
        )

    # ---- framework hooks ----
    def _setup(self, options: dict) -> None:
        self.executor.stop()  # ensure no leak from a prior episode
        self.executor.start(setup_script=self.task.setup or None)
        self._last_output = ""
        self._refresh_probe()

    def _apply_action(self, action) -> dict:
        exit_code, output = self.executor.exec(str(action))
        self._last_output = output
        self._refresh_probe()
        return {"exit_code": exit_code}

    def _refresh_probe(self) -> None:
        """Evaluate goals + shaping + anti-hacking checks in a single exec."""
        checks: list[tuple[str, str]] = []
        for i, goal in enumerate(self.task.goals):
            checks.append((f"goal_{i}", goal))
        for name, check in self.task.shaping_checks.items():
            checks.append((f"shape_{name}", check))
        for name, check in self.task.anti_hacking_checks.items():
            checks.append((f"anti_{name}", check))

        if not checks:
            self._last_probe = {}
            return

        # Build one script: run each check in a brace group, print "key:exit".
        blocks = []
        for key, check in checks:
            blocks.append(f"{{\n{check}\n}} >/dev/null 2>&1; echo \"{key}:$?\"")
        script = "\n".join(blocks)

        _, out = self.executor.exec(script)
        probe: dict[str, int] = {}
        for line in out.splitlines():
            if ":" in line:
                key, _, code = line.rpartition(":")
                try:
                    probe[key] = int(code.strip())
                except ValueError:
                    continue
        # If we expected checks but parsed none, the probe exec itself failed
        # (Docker hiccup, OOM-kill, timeout race). Silently treating that as
        # "all goals unmet" would log a solved run as a failure and corrupt
        # metrics/curriculum. Fail loudly instead.
        if checks and not probe:
            raise RuntimeError(
                f"grading probe produced no parseable output (likely a sandbox "
                f"execution error); raw output:\n{out[:500]}"
            )
        self._last_probe = probe

    def _evaluate_signals(self) -> dict[str, bool]:
        signals: dict[str, bool] = {}
        for name in self.task.shaping_checks:
            signals[name] = self._last_probe.get(f"shape_{name}", 1) == 0
        for name in self.task.anti_hacking_checks:
            signals[name] = self._last_probe.get(f"anti_{name}", 1) == 0
        return signals

    def _goals_met(self) -> bool:
        if not self.task.goals:
            return False
        return all(
            self._last_probe.get(f"goal_{i}", 1) == 0
            for i in range(len(self.task.goals))
        )

    def _observe(self, action_info: dict | None = None):
        # The FIRST observation (episode start) must state the task, or an LLM
        # agent has no idea what to do. Subsequent steps show command output.
        if self.current_step == 0:
            return f"TASK: {self.task.description.strip()}\n\n$ "
        body = self._last_output.strip() if self._last_output.strip() else "(no output)"
        return f"{body}\n$ "

    def _teardown(self) -> None:
        self.executor.stop()
