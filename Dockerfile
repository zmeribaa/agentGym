# Sandbox image for the terminal environment.
#
# Pin to a specific tag for build reproducibility. For full byte-stability,
# resolve and pin the digest instead, e.g.:
#   FROM python:3.11-slim@sha256:<digest>
# and reference that same digest in DockerExecutor(image=...).
FROM python:3.11-slim

# Tools an agent might need inside the sandbox. `coreutils` provides `timeout`,
# which DockerExecutor uses to enforce a per-command wall-clock limit.
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash coreutils grep sed gawk findutils git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Containment (network, caps, read-only rootfs, tmpfs workspace, pids/cpu/mem
# limits) is applied at RUN time by DockerExecutor, not baked here, so the same
# image can be launched with different policies.
CMD ["sleep", "infinity"]
