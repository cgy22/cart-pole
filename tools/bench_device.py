"""Measure the real per-training-step cost on CPU vs XPU.

The point is to find where the accelerator actually wins.  A 4-dim MLP with a
128-unit body spends most of its time in kernel *launch*, not arithmetic, so the
naive "GPU is faster" assumption produces wrong conclusions.  This script
replays the exact inner loop used by train.py:

    pick action (host sync) -> env.step -> q_online(obs).gather
    -> q_online(next_obs).argmax -> q_target(next_obs) -> SmoothL1
    -> backward -> clip_grad_norm -> AdamW.step

and reports ms/step per (device, batch, hidden, precision) cell.  Timing is
wrapped in torch.xpu.synchronize() and preceded by a warmup (rules 4 and 5).

Usage:
    python -m tools.bench_device
    python -m tools.bench_device --batches 128 256 512 --hidden 128 256
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import torch

from src.dqn import DQNAgent
from src.envs import make_env
from src.replay import ReplayBuffer
from src.train_common import (
    env_report,
    pick_device,
    set_threads,
    sync,
    xpu_memory_allocated_gib,
)


def measure(device_name: str, batch: int, hidden: int, amp: bool, threads: int,
            steps: int, warmup_steps: int) -> dict:
    set_threads(threads)
    device = pick_device(device_name)
    agent = DQNAgent(hidden=hidden, device=device, batch_size=batch, amp=amp, seed=0)
    buffer = ReplayBuffer(capacity=10_000, seed=0)
    env = make_env(500)
    rng = np.random.default_rng(0)

    obs, _ = env.reset(seed=0)
    # fill the buffer so sample() is realistic
    for _ in range(2000):
        a = int(rng.integers(2))
        nobs, r, term, trunc, _ = env.step(a)
        buffer.add(obs, a, r, nobs, term or trunc)
        obs = nobs if not (term or trunc) else env.reset()[0]

    def one_step():
        a = agent.act(obs, 0.05, rng)
        nobs, r, term, trunc, _ = env.step(a)
        buffer.add(obs, a, r, nobs, term or trunc)
        agent.update(buffer.sample(batch))
        return nobs, term or trunc

    state = {"obs": obs}

    def loop():
        o, done = one_step()
        state["obs"] = o if not done else env.reset()[0]

    for _ in range(warmup_steps):
        loop()
    sync(device)

    t0 = time.perf_counter()
    for _ in range(steps):
        loop()
    sync(device)
    elapsed = time.perf_counter() - t0

    return {
        "device": device_name,
        "device_type": device.type,
        "batch": batch,
        "hidden": hidden,
        "amp": amp,
        "threads": threads,
        "params": agent.num_parameters,
        "ms_per_step": elapsed / steps * 1e3,
        "steps_per_s": steps / elapsed,
        "xpu_mem_gib": xpu_memory_allocated_gib(device),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batches", type=int, nargs="+", default=[128, 256, 512, 1024])
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 256])
    p.add_argument("--amp", type=int, nargs="+", default=[0, 1])
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--devices", nargs="+", default=["cpu", "xpu"])
    args = p.parse_args()

    print("environment:", env_report())
    has_xpu = torch.xpu.is_available()
    rows = []

    for dev, batch, hidden, amp in itertools.product(args.devices, args.batches, args.hidden, args.amp):
        if dev == "xpu" and not has_xpu:
            continue
        thread_opts = args.threads if dev == "cpu" else [args.threads[0]]
        for threads in thread_opts:
            try:
                row = measure(dev, batch, hidden, bool(amp), threads, args.steps, args.warmup)
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL] dev={dev} batch={batch} hidden={hidden} amp={amp} threads={threads}: {exc}")
                continue
            rows.append(row)
            mem = row["xpu_mem_gib"]
            mem_s = f" mem={mem:.2f}GiB" if mem is not None else ""
            print(
                f"dev={row['device']:<4s} batch={batch:<5d} hidden={hidden:<4d} "
                f"amp={int(amp)} threads={threads:<2d} params={row['params']:<7d} "
                f"{row['ms_per_step']:7.3f} ms/step  {row['steps_per_s']:8.1f} steps/s{mem}{mem_s}"
            )

    if not rows:
        return
    print("\n--- fastest per device ---")
    for dev in sorted({r["device"] for r in rows}):
        best = min((r for r in rows if r["device"] == dev), key=lambda r: r["ms_per_step"])
        print(
            f"{dev:<4s} best: batch={best['batch']} hidden={best['hidden']} amp={int(best['amp'])} "
            f"threads={best['threads']} -> {best['ms_per_step']:.3f} ms/step "
            f"({best['steps_per_s']:.0f} steps/s)"
        )


if __name__ == "__main__":
    main()
