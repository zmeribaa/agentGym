"""
DockerExecutor — one hardened container per episode.

Sandboxed, reproducible execution for untrusted agent code. Every choice here
is a containment or reproducibility decision, called out inline — these are the
details that separate "ran it in Docker" from "actually sandboxed it".

Hardening vs. a naive container:
  * read-only root filesystem; the agent can only write to a tmpfs /workspace
    and /tmp, which vanish when the container dies (no host persistence).
  * all Linux capabilities dropped + no-new-privileges (no privilege escalation).
  * pids limit (can't fork-bomb), cpu + memory caps, network disabled.
  * a REAL per-command wall-clock timeout (the original accepted a timeout and
    then ignored it — a hung command would wedge the episode forever).
  * image can be pinned by digest for byte-stable, reproducible execution.
"""

from __future__ import annotations

import docker


class DockerExecutor:
    def __init__(self, image: str = "agent-gym:latest", timeout: int = 10):
        # For full reproducibility, pass a digest-pinned image, e.g.
        #   "agent-gym@sha256:abc123..."  (see ARCHITECTURE.md, Reproducibility).
        self.image = image
        self.timeout = timeout
        self.client = docker.from_env()
        self.container = None
        self.container_id = None

    def start(self, setup_script: str | None = None):
        self.container = self.client.containers.run(
            self.image,
            command="sleep infinity",  # keep alive; we exec into it
            detach=True,
            working_dir="/workspace",
            # --- resource limits ---
            cpu_quota=50000,           # 0.5 CPU core
            mem_limit="256m",
            pids_limit=128,            # no fork bombs
            network_mode="none",       # no exfiltration / no network reward hacks
            # --- filesystem containment ---
            read_only=True,            # root fs is immutable...
            tmpfs={                    # ...except these ephemeral, host-isolated mounts
                "/workspace": "rw,size=64m",
                "/tmp": "rw,size=16m",
            },
            # --- privilege containment ---
            cap_drop=["ALL"],
            security_opt=["no-new-privileges"],
            remove=False,
        )
        self.container_id = self.container.short_id

        if setup_script:
            exit_code, output = self.exec(setup_script)
            if exit_code != 0:
                raise RuntimeError(f"Setup script failed (exit {exit_code}):\n{output}")

    def exec(self, command: str) -> tuple[int, str]:
        """Run a command in the container with an enforced wall-clock timeout."""
        if not self.container:
            raise RuntimeError("Container not started. Call start() first.")
        try:
            # `timeout` (coreutils) kills the command if it runs too long, so a
            # hung agent command can never wedge the episode. 124 = timed out.
            exit_code, output = self.container.exec_run(
                cmd=["timeout", "--signal=KILL", str(self.timeout), "bash", "-c", command],
                workdir="/workspace",
                demux=False,
            )
            text = output.decode("utf-8", errors="replace") if output else ""
            if exit_code == 124 or exit_code == 137:
                text += f"\n[timed out after {self.timeout}s]"
            return exit_code, text
        except Exception as e:  # noqa: BLE001 — surface any docker error as env output
            return -1, f"ERROR: {e}"

    def stop(self):
        if self.container:
            for op in (lambda: self.container.kill(), lambda: self.container.remove(force=True)):
                try:
                    op()
                except Exception:  # noqa: BLE001 — already gone is fine
                    pass
            self.container = None
            self.container_id = None
