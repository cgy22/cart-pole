"""End-to-end sanity check before spending real wall-clock time.

Checks registration, MDP wiring, one gradient step, and prints a throughput
estimate for the requested device.

    python -m tools.smoke_test
    python -m tools.smoke_test --device xpu
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from src.dqn import DQNAgent
from src.envs import MDP_SPEC, make_env
from src.replay import ReplayBuffer
from src.train_common import env_report, pick_device, set_threads, sync


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "xpu", "auto"])
    p.add_argument("--steps", type=int, default=1500)
    args = p.parse_args()

    set_threads(1)
    device = pick_device(args.device)
    print("device:", device, "| env:", env_report())
    print("MDP:", {k: MDP_SPEC[k]["symbol"] for k in ("state", "action", "transition", "reward")},
          "gamma=", MDP_SPEC["gamma"])

    # 1. environments
    for horizon, expect in ((500, 500), (2000, 2000), (None, None)):
        env = make_env(horizon)
        spec = env.spec
        assert spec.max_episode_steps == expect, (horizon, spec.max_episode_steps)
        obs, info = env.reset(seed=0)
        assert obs.shape == (4,) and obs.dtype == np.float32, obs
        obs, r, term, trunc, _ = env.step(0)
        assert isinstance(r, float) and not term and not trunc
        env.close()
        print(f"  env horizon={horizon!s:<5s} max_episode_steps={spec.max_episode_steps} ok")

    # 2. random-policy baseline (should be ~20-25 steps on CartPole)
    env = make_env(500)
    lengths = []
    for ep in range(5):
        obs, _ = env.reset(seed=ep)
        done, n = False, 0
        while not done:
            obs, r, term, trunc, _ = env.step(env.action_space.sample())
            done, n = term or trunc, n + 1
        lengths.append(n)
    print(f"  random policy lengths: {lengths} (mean {np.mean(lengths):.1f})")

    # 3. one gradient step
    agent = DQNAgent(hidden=128, device=device, batch_size=64, seed=0)
    buffer = ReplayBuffer(4096, seed=0)
    obs, _ = env.reset(seed=1)
    for _ in range(300):
        a = int(np.random.default_rng(0).integers(2))
        nobs, r, term, trunc, _ = env.step(a)
        buffer.add(obs, a, r, nobs, term or trunc)
        obs = nobs if not (term or trunc) else env.reset()[0]
    info = agent.update(buffer.sample(64), stats=True)
    assert np.isfinite(info["loss"]), info
    print(f"  gradient step ok: loss={info['loss']:.4f} grad_norm={info['grad_norm']:.3f} "
          f"params={agent.num_parameters}")

    # 4. throughput estimate on the real loop
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=2)
    for _ in range(20):
        agent.update(buffer.sample(128), stats=False)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        action = agent.act(obs, 0.1, rng)
        nobs, r, term, trunc, _ = env.step(action)
        buffer.add(obs, action, r, nobs, term or trunc)
        agent.update(buffer.sample(128), stats=False)
        obs = nobs if not (term or trunc) else env.reset()[0]
    sync(device)
    dt = time.perf_counter() - t0
    print(f"  loop: {args.steps} steps in {dt:.2f}s -> {args.steps/dt:.0f} steps/s "
          f"({dt/args.steps*1e3:.3f} ms/step)")
    print("smoke test passed")


if __name__ == "__main__":
    main()
