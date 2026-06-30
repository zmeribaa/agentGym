# agentgym

A modular framework for building RL environments to train agents — from a
**hardened, sandboxed terminal** to a **vectorized in-process simulator running
tens of millions of steps/sec**, behind one clean Gymnasium-compatible API.

It is built around a deliberate tension that every agent-RL platform has to
resolve:

> Training agents needs **realistic, sandboxed** environments (a real shell, real
> tools) — which are *slow* (~1 step/sec, one container per episode). It also
> needs **massive throughput** (millions of steps/sec) — which is only possible
> for *lightweight, in-process* sims. A serious framework has to do **both**, and
> be explicit about which regime each environment lives in.

agentgym ships one environment of each kind on a shared spine:

```
                  ┌─────────────────────────────────────────┐
                  │   Environment base (Gymnasium-compatible) │
                  │   reset / step / reward / terminate       │
                  │   + RewardEngine + logger + curriculum    │
                  └───────────────┬───────────────────────────┘
            ┌─────────────────────┴──────────────────────┐
  ┌─────────▼──────────┐                       ┌──────────▼───────────┐
  │  TerminalEnv        │                       │  FastGridEnv         │
  │  Docker sandbox     │  ← REALISM            │  Rust hot-loop core   │  ← THROUGHPUT
  │  hardened, 1 cmd/step│                      │  ~40M steps/sec       │
  └─────────────────────┘                       └───────────────────────┘
```

Adding a new environment type = subclass `Environment` and implement ~5 hooks.

---

## Quickstart

```bash
make setup          # Python deps
make rust           # build + install the Rust core (needs Rust toolchain)
make image          # build the sandbox Docker image

make test           # full test suite (incl. byte-identical determinism)
make qa             # task data-quality pipeline (deep: runs every env)
make bench          # throughput benchmark — prints steps/sec
make demo-fast      # watch the oracle solve the grid env (no API key)
make demo-terminal  # watch Claude solve a terminal task (needs ANTHROPIC_API_KEY)
make api            # FastAPI backend on :8000
make dashboard      # React dashboard on :5173
```

---

## What's inside

| Capability | Where | What it does |
|---|---|---|
| **Modular framework, clean API** | `agentgym/core/env.py` | One `Environment` base implements the whole MDP lifecycle; new envs = ~5 hooks. Gymnasium-compatible. |
| **Sandboxed execution** | `agentgym/envs/terminal/` | One hardened Docker container per episode — read-only rootfs, dropped caps, no network, pids/cpu/mem caps, enforced per-command timeout. |
| **Millions of steps/sec** | `rust_core/`, `agentgym/envs/fast/` | Vectorized GridWorld in Rust via PyO3. **~40M steps/sec** internal, ~90× over pure Python (`make bench`). |
| **Reward design** | `agentgym/core/rewards.py` | Declarative reward DSL: policy-invariant **potential-based shaping** + partial credit + **anti-reward-hacking** gating. |
| **Deterministic, reproducible rollouts** | `tests/test_determinism.py` | Seeded runs are **byte-identical**; own platform-independent PRNG; digest-pinnable sandbox image. |
| **Observability / trajectory capture** | `agentgym/obs/` | Streamable, crash-safe JSONL logs with full per-step reward breakdown; replay tool; metrics aggregation. |
| **Scenario taxonomy + QA** | `tasks/`, `agentgym/tasks/qa.py` | YAML tasks (easy/medium/hard); validator that rejects degenerate tasks. |
| **Curriculum** | `agentgym/curriculum/` | Auto difficulty progression as the agent succeeds. |
| **Systems language** | `rust_core/src/lib.rs` | Rust hot-loop compiled to a native Python module (maturin/PyO3). |

---

## Throughput benchmark (`make bench`)

GridWorld 8×8, measured on this machine:

| num_envs | pure Python | Rust (Python-driven) | Rust (internal rollout) | speedup |
|---:|---:|---:|---:|---:|
| 1 | 0.20 M/s | 1.19 M/s | 21.2 M/s | 108× |
| 64 | 0.42 M/s | 16.8 M/s | 37.2 M/s | 89× |
| 1024 | 0.45 M/s | 14.4 M/s | 34.1 M/s | 75× |
| 4096 | 0.45 M/s | 14.9 M/s | 40.8 M/s | 91× |

The point isn't just a big number — it's the *shape*: internal ≫ Python-driven ≫
pure Python makes the cost of the Python↔native boundary visible, which is why
the design vectorizes (amortize the boundary over a whole batch) and pushes the
policy into Rust for headless rollouts. See `ARCHITECTURE.md`.

---

## Reproducibility

A seeded rollout is **byte-for-byte reproducible**. `make determinism` runs the
same seed twice with timing-free logging and asserts the trajectory files are
identical. This holds because: all randomness flows from one seeded RNG; the
fast env ships its own platform-independent PRNG (splitmix64, same in Rust and
Python); and the sandbox image can be pinned by digest. (Determinism is asserted
with deterministic policies — an LLM policy is non-deterministic by nature.)

## Sandbox hardening (verified, not just claimed)

| Attempt | Result |
|---|---|
| Write to `/` (root fs) | **blocked** — read-only rootfs |
| Write to `/workspace` | allowed (ephemeral tmpfs) |
| Open a network socket | **blocked** — `network=none` |
| `sudo` / escalate | **blocked** — all caps dropped, no-new-privileges |
| `sleep 30` (10s cap) | **killed** at the timeout |

## QA caught a real bug

`make qa --deep` flagged that the original `extract_emails` task was **already
solved at reset** (its grader read the input file instead of the agent's output)
— a free-reward bug that would have silently corrupted training signal. Fixed,
and the QA invariant now guards against the whole class.

---

## Project layout

```
agentgym/
  core/        Environment base class + RewardEngine
  envs/        terminal/ (Docker) and fast/ (Rust-backed), + factory
  agents/      scripted/oracle (deterministic) + Claude
  obs/         logger, replay, metrics
  curriculum/  difficulty progression
  tasks/       schema + loader + QA validator
rust_core/     PyO3 Rust crate (vectorized GridWorld hot-loop)
benchmarks/    throughput benchmark
tasks/         YAML task definitions (easy/medium/hard + fast)
api/           FastAPI backend (SSE live runs + metrics)
dashboard/     React live dashboard
tests/         determinism, rewards, env smoke tests
```

See **ARCHITECTURE.md** for design rationale, including the realism-vs-throughput
spectrum and the Firecracker scaling path.
