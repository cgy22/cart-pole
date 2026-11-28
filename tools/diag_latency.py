"""Attribute the per-step cost: update vs policy sync vs environment.

A DQN training step is ~30-40 tiny kernel launches.  On an ArC iGPU each Level
Zero submission costs on the order of 100 us, so a 4-dim MLP (17k params) can be
launch-latency-bound even though its arithmetic is trivial.  This script
separates the three components so the choice of device is an argument, not an
opinion.

Usage:
    python -m tools.diag_latency
"""

from __future__ import annotations

import numpy as np
import torch

from src.dqn import DQNAgent
from src.envs import make_env
from src.train_common import pick_device, set_threads, sync


def timeit(fn, warmup: int = 15, steps: int = 60) -> float:
    for _ in range(warmup):
        fn()
    sync(DEVICE)
    t0 = __import__("time").perf_counter()
    for _ in range(steps):
        fn()
    sync(DEVICE)
    return (__import__("time").perf_counter() - t0) / steps * 1e3


def main() -> None:
    set_threads(1)
    global DEVICE
    env = make_env(500)
    env.reset(seed=0)
    rng = np.random.default_rng(0)

    for name in ("cpu", "xpu"):
        try:
            DEVICE = pick_device(name)
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: unavailable ({exc})")
            continue

        agent = DQNAgent(hidden=128, device=DEVICE, batch_size=256, seed=0)
        obs = np.zeros(4, dtype=np.float32)
        batch = {
            "obs": np.random.randn(256, 4).astype(np.float32),
            "next_obs": np.random.randn(256, 4).astype(np.float32),
            "action": np.random.randint(0, 2, 256).astype(np.int64),
            "reward": np.ones(256, dtype=np.float32),
            "done": np.zeros(256, dtype=np.float32),
        }

        def update():
            agent.update(batch)

        def act_sync():
            agent.act(obs, 0.0, rng)

        def env_step():
            env.step(1)

        def transfer():
            torch.as_tensor(batch["obs"], device=DEVICE)

        t_upd = timeit(update)
        t_act = timeit(act_sync)
        t_env = timeit(env_step)
        t_xfer = timeit(transfer)
        total = t_upd + t_act + t_env

        print(
            f"{name:>4s}: update={t_upd:7.3f}  act(含.item同步)={t_act:7.3f}  "
            f"env={t_env:6.3f}  batch传输={t_xfer:6.3f}  -> 合计≈{total:7.3f} ms/步"
        )

        if torch.__version__ >= "2":
            try:
                compiled = torch.compile(agent.q, dynamic=False)
                x = torch.zeros(256, 4, device=DEVICE)
                target = torch.zeros(256, device=DEVICE)

                def compiled_update():
                    q = compiled(x)
                    loss = (q[:, 0] - target).pow(2).mean()
                    agent.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    agent.optimizer.step()

                try:
                    t_comp = timeit(compiled_update, warmup=20, steps=30)
                    print(f"{name:>4s}: torch.compile 单次 update ≈ {t_comp:7.3f} ms/步")
                except Exception as exc:  # noqa: BLE001
                    print(f"{name:>4s}: torch.compile 运行失败: {type(exc).__name__}: {exc}")
            except Exception as exc:  # noqa: BLE001
                print(f"{name:>4s}: torch.compile 不可用: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
