"""
Throughput benchmark: how many environment steps/sec can we simulate?

We measure three regimes so the story is honest about WHERE the speed comes from:

  1. Pure Python (vectorized)     — the reference. Same algorithm, in Python.
  2. Rust, Python-driven per-step — actions chosen in Python, one FFI call per
                                    BATCH step. Shows real-use throughput.
  3. Rust, internal rollout       — the policy runs inside Rust; we never return
                                    to Python mid-rollout. Pure simulation speed
                                    — this is the "millions of steps/sec" number.

The honest architectural takeaway: throughput comes from (a) a compiled
hot-loop and (b) amortizing the Python<->native boundary by vectorizing over
many envs. Regime 3 >> regime 2 >> regime 1 makes the cost of that boundary
visible.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

import agentgym_rust
from agentgym.envs.fast.py_reference import VecGridWorldPy


def _measure(fn, *args) -> tuple[int, float]:
    start = time.perf_counter()
    total_steps = fn(*args)
    elapsed = time.perf_counter() - start
    return total_steps, elapsed


def bench_python(num_envs: int, batch_steps: int) -> float:
    w = VecGridWorldPy(num_envs=num_envs, size=8, base_seed=1)
    steps, dt = _measure(w.rollout_random, batch_steps)
    return steps / dt


def bench_rust_internal(num_envs: int, batch_steps: int) -> float:
    w = agentgym_rust.VecGridWorld(num_envs=num_envs, size=8, base_seed=1)
    steps, dt = _measure(w.rollout_random, batch_steps)
    return steps / dt


def bench_rust_driven(num_envs: int, batch_steps: int) -> float:
    """Actions chosen in Python, applied via one FFI step() call per batch."""
    w = agentgym_rust.VecGridWorld(num_envs=num_envs, size=8, base_seed=1)
    w.reset()
    rng = __import__("random").Random(0)
    actions = [rng.randrange(4) for _ in range(num_envs)]
    start = time.perf_counter()
    for _ in range(batch_steps):
        w.step(actions)  # reuse action vector to isolate sim+FFI cost
    dt = time.perf_counter() - start
    return (num_envs * batch_steps) / dt


def _fmt(n: float) -> str:
    if n >= 1e6:
        return f"{n/1e6:8.2f} M/s"
    if n >= 1e3:
        return f"{n/1e3:8.2f} K/s"
    return f"{n:8.0f}  /s"


def main():
    print("=" * 72)
    print("agentgym throughput benchmark — GridWorld (8x8)")
    print("=" * 72)
    configs = [
        # (num_envs, batch_steps) chosen so each cell does ~the same total work
        (1, 200_000),
        (64, 20_000),
        (1024, 4_000),
        (4096, 2_000),
    ]
    header = f"{'num_envs':>9} | {'python':>13} | {'rust(driven)':>14} | {'rust(internal)':>15} | {'speedup':>8}"
    print(header)
    print("-" * len(header))
    for num_envs, batch_steps in configs:
        py = bench_python(num_envs, max(batch_steps // 10, 200))  # python is slow; fewer steps
        rd = bench_rust_driven(num_envs, batch_steps)
        ri = bench_rust_internal(num_envs, batch_steps)
        speedup = ri / py if py else float("nan")
        print(
            f"{num_envs:>9} | {_fmt(py)} | {_fmt(rd)} | {_fmt(ri)} | {speedup:7.0f}x"
        )
    print("-" * len(header))
    print("python      = pure-Python vectorized reference")
    print("rust(driven)= Rust core, actions from Python, 1 FFI call / batch step")
    print("rust(internal)= Rust core, policy + rollout entirely in Rust")


if __name__ == "__main__":
    main()
