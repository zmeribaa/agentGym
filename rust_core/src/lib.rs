//! agentgym_rust — the vectorized hot-loop core.
//!
//! This crate implements a batch of GridWorld environments in pure Rust and
//! exposes them to Python via PyO3. The design point that matters:
//!
//!   * `step(actions)` advances ALL environments in one call. Crossing the
//!     Python<->Rust boundary is the expensive part, so we cross it once per
//!     batch step, not once per environment.
//!   * `rollout_random(n)` runs n full batch-steps entirely inside Rust with a
//!     built-in random policy, never returning to Python mid-rollout. This is
//!     the honest measurement of raw simulation throughput (steps/sec) — it is
//!     what the "millions of steps/sec" claim refers to.
//!
//! Determinism: we ship our OWN PRNG (splitmix64) seeded per environment, so
//! rollouts are bit-for-bit reproducible across machines and OSes, independent
//! of any platform RNG. That is a deliberate reproducibility choice.

use pyo3::prelude::*;

/// splitmix64 — tiny, fast, deterministic, platform-independent PRNG.
#[derive(Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// A single GridWorld: the agent moves on a `size x size` grid toward a goal.
/// Reward uses potential-based shaping (matching the Python RewardEngine), so
/// the Rust and Python reward definitions agree.
#[derive(Clone)]
struct GridEnv {
    size: i64,
    x: i64,
    y: i64,
    gx: i64,
    gy: i64,
    steps: i64,
    max_steps: i64,
    done: bool,
    prev_phi: f32,
    rng: Rng,
}

impl GridEnv {
    fn new(size: i64, max_steps: i64, seed: u64) -> Self {
        let mut e = GridEnv {
            size,
            x: 0,
            y: 0,
            gx: 0,
            gy: 0,
            steps: 0,
            max_steps,
            done: false,
            prev_phi: 0.0,
            rng: Rng::new(seed),
        };
        e.reset();
        e
    }

    #[inline]
    fn max_dist(&self) -> f32 {
        (2 * (self.size - 1)).max(1) as f32
    }

    #[inline]
    fn dist(&self) -> i64 {
        (self.x - self.gx).abs() + (self.y - self.gy).abs()
    }

    /// Potential Phi(s) in [0, 1]: how close we are to the goal.
    #[inline]
    fn phi(&self) -> f32 {
        1.0 - (self.dist() as f32) / self.max_dist()
    }

    fn reset(&mut self) {
        self.x = self.rng.below(self.size as u64) as i64;
        self.y = self.rng.below(self.size as u64) as i64;
        loop {
            self.gx = self.rng.below(self.size as u64) as i64;
            self.gy = self.rng.below(self.size as u64) as i64;
            if self.gx != self.x || self.gy != self.y {
                break;
            }
        }
        self.steps = 0;
        self.done = false;
        self.prev_phi = self.phi();
    }

    /// Returns (reward, terminated, truncated).
    fn step(
        &mut self,
        action: u8,
        gamma: f32,
        step_penalty: f32,
        success_reward: f32,
    ) -> (f32, bool, bool) {
        match action {
            0 => self.y = (self.y - 1).max(0),             // up
            1 => self.y = (self.y + 1).min(self.size - 1), // down
            2 => self.x = (self.x - 1).max(0),             // left
            3 => self.x = (self.x + 1).min(self.size - 1), // right
            _ => {}                                        // no-op
        }
        self.steps += 1;

        let phi = self.phi();
        let shaping = gamma * phi - self.prev_phi;
        self.prev_phi = phi;

        let terminated = self.dist() == 0;
        let truncated = !terminated && self.steps >= self.max_steps;
        let success = if terminated { success_reward } else { 0.0 };
        let reward = step_penalty + shaping + success;

        if terminated || truncated {
            self.done = true;
        }
        (reward, terminated, truncated)
    }
}

/// A batch of independent GridWorld environments, exposed to Python.
#[pyclass]
struct VecGridWorld {
    envs: Vec<GridEnv>,
    size: i64,
    max_steps: i64,
    gamma: f32,
    step_penalty: f32,
    success_reward: f32,
    policy_rng: Rng,
}

#[pymethods]
impl VecGridWorld {
    #[new]
    #[pyo3(signature = (num_envs, size=8, max_steps=64, base_seed=0,
                        gamma=0.99, step_penalty=-0.01, success_reward=1.0))]
    fn new(
        num_envs: usize,
        size: i64,
        max_steps: i64,
        base_seed: u64,
        gamma: f32,
        step_penalty: f32,
        success_reward: f32,
    ) -> Self {
        let envs = (0..num_envs)
            // Distinct, deterministic seed per env derived from base_seed.
            .map(|i| GridEnv::new(size, max_steps, base_seed.wrapping_add(i as u64 * 2_654_435_761)))
            .collect();
        VecGridWorld {
            envs,
            size,
            max_steps,
            gamma,
            step_penalty,
            success_reward,
            policy_rng: Rng::new(base_seed ^ 0xDEAD_BEEF),
        }
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Reset every env and return observations as a flat list [x,y,gx,gy, ...].
    fn reset(&mut self) -> Vec<i64> {
        for e in &mut self.envs {
            e.reset();
        }
        self.observations()
    }

    /// Observation per env = [x, y, gx, gy], concatenated. Python reshapes to (n, 4).
    fn observations(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.envs.len() * 4);
        for e in &self.envs {
            out.push(e.x);
            out.push(e.y);
            out.push(e.gx);
            out.push(e.gy);
        }
        out
    }

    /// Advance ALL envs by one step. Auto-resets any env that finished.
    /// Returns (rewards, terminateds, truncateds).
    fn step(&mut self, actions: Vec<u8>) -> (Vec<f32>, Vec<bool>, Vec<bool>) {
        let n = self.envs.len();
        let mut rewards = Vec::with_capacity(n);
        let mut terms = Vec::with_capacity(n);
        let mut truncs = Vec::with_capacity(n);
        for (i, e) in self.envs.iter_mut().enumerate() {
            let a = *actions.get(i).unwrap_or(&4);
            let (r, t, tr) = e.step(a, self.gamma, self.step_penalty, self.success_reward);
            rewards.push(r);
            terms.push(t);
            truncs.push(tr);
            if t || tr {
                e.reset(); // auto-reset for continuous rollouts
            }
        }
        (rewards, terms, truncs)
    }

    /// Apply ONE move per env (dynamics only): no reward, no termination, no
    /// auto-reset. Returns the new observations. Used by the framework's
    /// single-env FastGridEnv wrapper, where reward/termination are owned by
    /// the Python RewardEngine and Environment lifecycle.
    fn move_(&mut self, actions: Vec<u8>) -> Vec<i64> {
        for (i, e) in self.envs.iter_mut().enumerate() {
            let a = *actions.get(i).unwrap_or(&4);
            match a {
                0 => e.y = (e.y - 1).max(0),
                1 => e.y = (e.y + 1).min(e.size - 1),
                2 => e.x = (e.x - 1).max(0),
                3 => e.x = (e.x + 1).min(e.size - 1),
                _ => {}
            }
        }
        self.observations()
    }

    /// Manhattan distance to goal for each env (lets Python compute the
    /// identical potential Phi = 1 - dist/max_dist that Rust uses natively).
    fn distances(&self) -> Vec<i64> {
        self.envs.iter().map(|e| e.dist()).collect()
    }

    #[getter]
    fn size(&self) -> i64 {
        self.size
    }

    /// Run `num_batch_steps` entirely inside Rust with a built-in random policy.
    /// Returns total ENVIRONMENT steps taken (num_batch_steps * num_envs).
    /// This is the pure-throughput benchmark entry point.
    fn rollout_random(&mut self, num_batch_steps: usize) -> u64 {
        let n = self.envs.len();
        let mut total: u64 = 0;
        for _ in 0..num_batch_steps {
            for e in &mut self.envs {
                let a = (self.policy_rng.below(4)) as u8;
                let (_r, t, tr) = e.step(a, self.gamma, self.step_penalty, self.success_reward);
                if t || tr {
                    e.reset();
                }
            }
            total += n as u64;
        }
        total
    }
}

#[pymodule]
fn agentgym_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecGridWorld>()?;
    m.add("__doc__", "Vectorized GridWorld RL core (Rust hot-loop) for agentgym.")?;
    Ok(())
}
