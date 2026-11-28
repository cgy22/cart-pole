"""Render a greedy rollout to an animated GIF (for the report).

    python -m src.render --ckpt results/phaseB_seed0/ckpt_best.pt \
        --horizon none --out figs/demo.gif --max-frames 600

Frames come from Gymnasium's own ``rgb_array`` renderer (pygame-ce backend), so
the picture is the benchmark's, not a custom drawing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.envs import make_env, normalize_horizon
from src.evaluate import load_agent
from src.train_common import set_threads


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--horizon", default="none")
    p.add_argument("--out", default="figs/demo.gif")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--fps", type=int, default=50)
    p.add_argument("--stride", type=int, default=2, help="keep every k-th frame")
    p.add_argument("--max-frames", type=int, default=600)
    p.add_argument("--device", default="cpu", choices=["cpu", "xpu", "auto"])
    args = p.parse_args()

    set_threads(1)
    agent, _ = load_agent(args.ckpt, args.device)
    h = normalize_horizon(args.horizon)
    env = make_env(h, render_mode="rgb_array")

    rng = np.random.default_rng(args.seed)
    obs, _ = env.reset(seed=args.seed)
    frames, step, done = [], 0, False
    total = 0.0
    while not done and len(frames) < args.max_frames:
        action = agent.act(obs, 0.0, rng)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        done = terminated or truncated
        step += 1
        if step % max(1, args.stride) == 0:
            frame = env.render()
            if frame is not None:
                frames.append(Image.fromarray(frame))
    env.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration = max(20, int(1000 / max(1, args.fps)))
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )
    print(f"steps={step} return={total:.0f} frames={len(frames)} -> {out} "
          f"({out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
