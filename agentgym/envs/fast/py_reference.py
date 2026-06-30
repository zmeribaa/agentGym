"""
Pure-Python reference implementation of the vectorized GridWorld.

This mirrors the Rust core's logic exactly so the throughput benchmark is a fair
comparison: same algorithm, same batch-step structure, only the language differs.
It is intentionally written in idiomatic, reasonably-optimized Python (lists +
locals), not deliberately slow code — the speedup we report should be honest.
"""

from __future__ import annotations


class _Rng:
    """splitmix64, identical to the Rust PRNG, for matching behaviour."""

    MASK = (1 << 64) - 1

    def __init__(self, seed: int):
        self.state = seed & self.MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return (z ^ (z >> 31)) & self.MASK

    def below(self, n: int) -> int:
        return self.next_u64() % n


class VecGridWorldPy:
    """Same public surface as agentgym_rust.VecGridWorld, in pure Python."""

    def __init__(
        self,
        num_envs: int,
        size: int = 8,
        max_steps: int = 64,
        base_seed: int = 0,
        gamma: float = 0.99,
        step_penalty: float = -0.01,
        success_reward: float = 1.0,
    ):
        self.n = num_envs
        self.size = size
        self.max_steps = max_steps
        self.gamma = gamma
        self.step_penalty = step_penalty
        self.success_reward = success_reward
        self.rngs = [_Rng(base_seed + i * 2_654_435_761) for i in range(num_envs)]
        self.policy_rng = _Rng(base_seed ^ 0xDEADBEEF)
        self.x = [0] * num_envs
        self.y = [0] * num_envs
        self.gx = [0] * num_envs
        self.gy = [0] * num_envs
        self.steps = [0] * num_envs
        self.prev_phi = [0.0] * num_envs
        for i in range(num_envs):
            self._reset_env(i)

    def _max_dist(self) -> float:
        return float(max(2 * (self.size - 1), 1))

    def _reset_env(self, i: int) -> None:
        rng = self.rngs[i]
        self.x[i] = rng.below(self.size)
        self.y[i] = rng.below(self.size)
        while True:
            self.gx[i] = rng.below(self.size)
            self.gy[i] = rng.below(self.size)
            if self.gx[i] != self.x[i] or self.gy[i] != self.y[i]:
                break
        self.steps[i] = 0
        d = abs(self.x[i] - self.gx[i]) + abs(self.y[i] - self.gy[i])
        self.prev_phi[i] = 1.0 - d / self._max_dist()

    def rollout_random(self, num_batch_steps: int) -> int:
        n, size = self.n, self.size
        md = self._max_dist()
        gamma, sp, sr = self.gamma, self.step_penalty, self.success_reward
        x, y, gx, gy, steps, prev_phi = (
            self.x, self.y, self.gx, self.gy, self.steps, self.prev_phi
        )
        prng = self.policy_rng
        total = 0
        for _ in range(num_batch_steps):
            for i in range(n):
                a = prng.below(4)
                if a == 0:
                    y[i] = max(y[i] - 1, 0)
                elif a == 1:
                    y[i] = min(y[i] + 1, size - 1)
                elif a == 2:
                    x[i] = max(x[i] - 1, 0)
                elif a == 3:
                    x[i] = min(x[i] + 1, size - 1)
                steps[i] += 1
                d = abs(x[i] - gx[i]) + abs(y[i] - gy[i])
                phi = 1.0 - d / md
                _reward = sp + (gamma * phi - prev_phi[i]) + (sr if d == 0 else 0.0)
                prev_phi[i] = phi
                if d == 0 or steps[i] >= self.max_steps:
                    self._reset_env(i)
            total += n
        return total
