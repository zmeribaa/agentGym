#!/usr/bin/env python3
"""Thin CLI wrapper around agentgym.obs.replay. Kept for convenience."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentgym.obs.replay import replay

if __name__ == "__main__":
    if len(sys.argv) < 2:
        logs = sorted(Path("logs").rglob("*.jsonl"))
        if not logs:
            print("No logs found.")
            sys.exit(1)
        replay(str(logs[-1]))
    else:
        replay(sys.argv[1])
