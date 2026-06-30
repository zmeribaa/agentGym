"""
Minimal .env loader (zero dependencies).

Reads KEY=VALUE lines from a `.env` file at the project root into os.environ,
without overriding variables already set in the shell. This is why you only set
ANTHROPIC_API_KEY once (in .env) instead of exporting it before every run.

Call load_env() at process entry points (API, CLI). Real env vars always win,
so CI / production can inject the key the usual way and ignore the file.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env(path: str | Path | None = None) -> None:
    p = Path(path) if path else (PROJECT_ROOT / ".env")
    if not p.exists():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        # strip optional surrounding quotes
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)  # shell env wins over .env
