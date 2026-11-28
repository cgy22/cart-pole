"""Where does the XPU per-step time actually go?

`update()` contains three explicit device->host synchronisations (loss,
grad_norm, q_mean) plus the implicit one inside ``clip_grad_norm_``.  Each one
flushes the Level Zero queue.  This script measures the same gradient step with
those sync points progressively removed, so we can tell whether the iGPU is
"slow" or merely paying for our instrumentation.

Usage:
    python -m tools.diag_sync
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from src.dqn import DQNAgent
from src.train_common import clip_grad_norm, pick_device, set_threads, sync


def timeit(device, fn, warmup: int = 15, steps: int = 60) -> float:
    for _ in range(warmup):
        fn()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        fn()
    sync(device)
    return (time.perf_counter() - t0) / steps * 1e3


def run(device_name: str, batch: int = 256) -> None:
    set_threads(1)
    device = pick_device(device_name)
    agent = DQNAgent(hidden=128, device=device, batch_size=batch, seed=0)
    q, target, opt = agent.q, agent.target, agent.optimizer
    loss_fn = nn.SmoothL1Loss()

    obs = torch.randn(batch, 4, device=device)
    next_obs = torch.randn(batch, 4, device=device)
    action = torch.randint(0, 2, (batch, 1), device=device)
    reward = torch.ones(batch, device=device)
    done = torch.zeros(batch, device=device)

    def full():
        agent.update(
            {
                "obs": obs.cpu().numpy(),
                "next_obs": next_obs.cpu().numpy(),
                "action": action.squeeze(1).cpu().numpy(),
                "reward": reward.cpu().numpy(),
                "done": done.cpu().numpy(),
            },
            stats=True,
        )

    def no_stats():
        q_sa = q(obs).gather(1, action).squeeze(1)
        with torch.no_grad():
            na = q(next_obs).argmax(dim=1, keepdim=True)
            nq = target(next_obs).gather(1, na).squeeze(1)
            y = reward + 0.99 * (1.0 - done) * nq
        loss = loss_fn(q_sa, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm(q.parameters(), 10.0)
        opt.step()

    def no_stats_no_clip():
        q_sa = q(obs).gather(1, action).squeeze(1)
        with torch.no_grad():
            na = q(next_obs).argmax(dim=1, keepdim=True)
            nq = target(next_obs).gather(1, na).squeeze(1)
            y = reward + 0.99 * (1.0 - done) * nq
        loss = loss_fn(q_sa, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def fwd_bwd():
        q_sa = q(obs).gather(1, action).squeeze(1)
        loss = q_sa.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()

    rows = {
        "full (3 次 .item + clip)": full,
        "no stats (仅 clip 同步)": no_stats,
        "no stats, no clip": no_stats_no_clip,
        "forward+backward only": fwd_bwd,
    }
    print(f"--- {device_name} (batch={batch}) ---")
    for label, fn in rows.items():
        try:
            print(f"  {label:<28s} {timeit(device, fn):7.3f} ms/步")
        except Exception as exc:  # noqa: BLE001
            print(f"  {label:<28s} FAILED: {type(exc).__name__}: {exc}")


def main() -> None:
    for name in ("cpu", "xpu"):
        try:
            run(name)
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: unavailable ({exc})")


if __name__ == "__main__":
    main()
