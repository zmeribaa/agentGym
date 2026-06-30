# Architecture & design decisions

This document explains *why* agentgym is built the way it is. It's organized
around the decisions an RL-environments engineer actually has to make.

## 1. The realism ↔ throughput spectrum

Agent RL pulls in two opposite directions:

- **Realism** — to learn to use a terminal/browser/computer, the agent must act
  in a faithful, *untrusted-code-safe* environment. That means a container or
  VM per episode: ~1 step/sec, heavy, but real.
- **Throughput** — RL is sample-hungry. Algorithms want 10⁶–10⁹ environment
  steps. That's only achievable for *lightweight, in-process* simulators with no
  syscalls per step.

No single environment is both. The framework's job is to make both first-class
behind one API, and to be explicit about which regime a given env is in. So
agentgym ships:

- `TerminalEnv` — Docker-sandboxed, realistic, slow.
- `FastGridEnv` — Rust-backed, in-process, ~40M steps/sec.

Same base class, same reward engine, same logger, same curriculum, same
dashboard. That's the whole thesis: **the framework is the part that's shared;
the environment is the part that varies.**

## 2. The Environment base class

`agentgym/core/env.py` implements the MDP lifecycle once — seeding, stepping,
reward via the engine, the terminated/truncated distinction, logging — and
exposes ~5 hooks a concrete env fills in:

```
_build_spaces()       observation/action spaces
_setup(options)       build a fresh world (deterministic given the seed)
_apply_action(a)      mutate the world
_evaluate_signals()   named booleans for shaping/anti-hacking
_goals_met()          success predicate -> terminated
_observe()            render the next observation
_potential()          (optional) continuous Phi(s) for shaping
```

**terminated vs truncated** is kept strictly separate because a value-learning
algorithm bootstraps differently for the two: a truncated episode is *not* a
real terminal state (the world didn't end, we just ran out of budget), so
collapsing them biases the value target. This is a small thing that signals
whether someone has actually thought about training, not just simulation.

## 3. Reward design

`agentgym/core/rewards.py`. Reward is declared as data (`RewardSpec` in the task
YAML), so it's reviewable and diffable rather than buried in env code.

**Sparse terminal reward** is ground truth (did it actually solve the task?).
It's the only signal fully trusted, but it's hard to learn from alone.

**Dense potential-based shaping.** We add a potential `Φ(s) ∈ [0,1]` (fraction
of sub-goals satisfied, or a continuous distance for the grid) and reward the
*change*:

```
F(s, s') = γ·Φ(s') − Φ(s)
```

Ng, Harada & Russell (1999) proved this form is **policy-invariant**: it changes
the speed of learning but never the set of optimal policies. That's the property
that makes shaping safe — it can't accidentally teach the agent to farm the
proxy instead of solving the task. With γ=1 the per-step shaping telescopes to
`Φ(end) − Φ(start)` over any path (asserted in `tests/test_rewards.py`).

**One reward, two evaluators.** The grid env computes the *same* potential
(`1 − dist/max_dist`) in Rust (native, for the throughput path) and in Python
(for the instrumented framework path). They agree by construction, so the fast
benchmark and the logged runs share one reward definition.

**Anti-reward-hacking.** Anticipated exploits get explicit penalties, and by
default a detected hack *voids* the success + shaping reward for that step
(`void_on_hack`), so cheating is strictly unprofitable. We learned the hard way
in testing that a bare additive penalty often doesn't dominate the success it's
meant to cancel — gating does. Subtlety the code gets right (and a test pins): a
voided step does **not** advance the potential, so the shaping over the real,
non-hack trajectory still telescopes — the policy-invariance guarantee survives
the gate.

## 4. Reproducibility

A reproducible rollout = *same seed in ⇒ same bytes out*. Achieved by:

- **Single RNG source.** Everything stochastic draws from the env's seeded
  `np_random` (or the Rust env's seeded PRNG derived from it).
- **Own PRNG.** The Rust core ships splitmix64, reimplemented identically in
  Python, so rollouts don't depend on a platform/stdlib RNG that could vary
  across machines or versions.
- **Deterministic episode ids** derived from the seed, so logs are comparable.
- **Digest-pinnable sandbox image** (see `Dockerfile`) for byte-stable tool
  versions.
- **Timing-free log mode** (`record_time=False`) used by the determinism test so
  two runs produce byte-identical files. `tests/test_determinism.py` asserts it.

LLM policies are non-deterministic, so determinism is asserted with scripted /
oracle policies — the environment is the thing under test, not the agent.

## 5. Sandboxing (and the Firecracker path)

`agentgym/envs/terminal/docker_executor.py`. Per episode, one container with:
read-only rootfs + tmpfs `/workspace`+`/tmp`; `cap_drop=ALL` + `no-new-privileges`;
`network=none`; `pids_limit`, cpu and memory caps; and a real per-command
wall-clock timeout via coreutils `timeout` (the original accepted a timeout
argument and silently ignored it). All five containment properties are verified
in the README table.

**Scaling path.** Docker's ~hundreds-of-ms startup dominates at episode reset.
The roadmap:

1. **Container pooling / checkpointing** — keep warm containers, restore to a
   snapshot instead of cold-starting (cuts reset latency by ~10×).
2. **Firecracker microVMs** — stronger isolation than containers at ~125ms boot,
   with snapshot/restore for instant reset. (Firecracker is itself Rust, which
   pairs with the existing Rust core.)
3. **gVisor** as a middle option (syscall-level isolation, no VM).

The framework already isolates this: only `DockerExecutor` would change; the env
and everything above it are agnostic to the backend.

## 6. Performance: where the steps/sec come from

Two levers, both visible in `make bench`:

1. **Compiled hot-loop.** The per-step dynamics run in Rust, not Python.
2. **Vectorization.** Stepping N envs in one call amortizes the Python↔native
   boundary over the whole batch. The benchmark shows internal-rollout (policy
   in Rust, zero boundary crossings mid-rollout) far exceeding Python-driven
   (one crossing per batch step), which itself far exceeds pure Python.

Next levers if needed: SIMD/struct-of-arrays layout, multi-threaded batches
(`rayon`), and an async rollout worker pool feeding a learner — the standard
actor/learner split.

## 7. Observability

JSONL was chosen over a single JSON blob because it's streamable (write as you
go), crash-safe (a crash leaves a valid prefix), replayable, and greppable. Each
step logs the full reward breakdown, so "why did it get this reward?" is
answerable after the fact. `metrics.py` is the read side (success rate, mean
reward/steps, per task); `replay.py` reconstructs a run with no live env.

## 8. Extending it

Add an env type:

```python
from agentgym.core.env import Environment
from agentgym.envs.factory import register_env

@register_env("browser")
class BrowserEnv(Environment):
    env_type = "browser"
    def _build_spaces(self): ...
    def _setup(self, options): ...
    def _apply_action(self, action): ...
    def _evaluate_signals(self): ...
    def _goals_met(self): ...
    def _observe(self, action_info=None): ...
```

Logging, rewards, curriculum, replay, metrics, the API and the dashboard all work
immediately. That's the "ship a new environment type in days" claim, structurally.

## 9. Honest limitations / roadmap

- TerminalEnv reset is Docker-startup-bound; pooling/Firecracker is the fix (§5).
- One env type is in-process-fast today (grid); a browser/computer-use env and a
  multi-agent env are the natural next builds on the same base.
- Curriculum is a simple threshold scheme; a learning-progress / regret-based
  scheduler would adapt better.
- Throughput numbers are for a trivial env — the honest claim is "the *framework*
  supports millions of steps/sec for lightweight envs," not for the Docker one.
