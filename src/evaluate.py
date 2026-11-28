"""Greedy evaluation of a trained checkpoint.

Reports the quantities the assignment cares about: how long the cart balances
(episode length), and how often the agent survives a long horizon.

    python -m src.evaluate --ckpt results/phaseA_seed0/ckpt_best.pt \
        --episodes 100 --horizon 500 --out results/phaseA_seed0/eval_500.json \
        --save-trajectory results/phaseA_seed0/traj_500.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.dqn import DQNAgent
from src.envs import make_env, normalize_horizon
from src.train_common import pick_device, set_threads


def build_env(horizon):
    h = normalize_horizon(horizon)
    if h in (500, 2000, None):
        return make_env(h), None
    return make_env(None), h


def rollout(agent: DQNAgent, env, max_steps: int | None, seed: int, record: bool = False):
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    traj = {"x": [], "theta": [], "action": []} if record else None
    while not done:
        action = agent.act(obs, 0.0, rng)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        steps += 1
        done = terminated or truncated
        if record:
            traj["x"].append(float(obs[0]))
            traj["theta"].append(float(obs[2]))
            traj["action"].append(int(action))
        if max_steps is not None and steps >= max_steps:
            done = True
    return total, steps, traj


def load_agent(ckpt_path: str, device_name: str) -> tuple[DQNAgent, dict]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = state.get("meta", {}) or {}
    hidden = int(meta.get("hidden", 128))
    device = pick_device(device_name)
    agent = DQNAgent(hidden=hidden, device=device, seed=0)
    agent.load_state_dict({"q": state["q"]})
    agent.q.eval()
    return agent, meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--horizon", default="500")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", default="cpu", choices=["cpu", "xpu", "auto"])
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--save-trajectory", default=None)
    args = p.parse_args()

    set_threads(args.num_threads)
    agent, meta = load_agent(args.ckpt, args.device)
    env, cap = build_env(args.horizon)

    returns, lengths = [], []
    for i in range(args.episodes):
        total, steps, _ = rollout(agent, env, cap, seed=args.seed + i)
        returns.append(total)
        lengths.append(steps)

    lengths_arr = np.asarray(lengths, dtype=np.float64)
    returns_arr = np.asarray(returns, dtype=np.float64)
    h = normalize_horizon(args.horizon)
    cap_value = cap if cap is not None else (h if h is not None else 10_000)

    result = {
        "ckpt": str(args.ckpt),
        "horizon": h,
        "cap": cap_value,
        "episodes": args.episodes,
        "return_mean": float(returns_arr.mean()),
        "return_std": float(returns_arr.std()),
        "length_mean": float(lengths_arr.mean()),
        "length_std": float(lengths_arr.std()),
        "length_median": float(np.median(lengths_arr)),
        "length_min": int(lengths_arr.min()),
        "length_max": int(lengths_arr.max()),
        "lengths": [int(x) for x in lengths],
        "hit_cap_rate": float((lengths_arr >= cap_value).mean()),
        "survive_500_rate": float((lengths_arr >= 500).mean()),
        "survive_2000_rate": float((lengths_arr >= 2000).mean()),
        "survive_5000_rate": float((lengths_arr >= 5000).mean()),
        "train_meta": {k: meta.get(k) for k in ("step", "hidden", "gamma", "double") if k in meta},
    }

    print(f"ckpt={args.ckpt} horizon={h} episodes={args.episodes}")
    print(f"  return  mean={result['return_mean']:.1f} ± {result['return_std']:.1f}")
    print(f"  length  mean={result['length_mean']:.1f} ± {result['length_std']:.1f} "
          f"median={result['length_median']:.0f} min={result['length_min']} max={result['length_max']}")
    print(f"  reach cap({cap_value})={result['hit_cap_rate']*100:.1f}%  "
          f">=500 {result['survive_500_rate']*100:.1f}%  "
          f">=2000 {result['survive_2000_rate']*100:.1f}%")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  written: {args.out}")

    if args.save_trajectory:
        _, steps, traj = rollout(agent, env, cap, seed=args.seed, record=True)
        Path(args.save_trajectory).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.save_trajectory,
            x=np.asarray(traj["x"]),
            theta=np.asarray(traj["theta"]),
            action=np.asarray(traj["action"]),
            steps=steps,
        )
        print(f"  trajectory ({steps} steps): {args.save_trajectory}")


if __name__ == "__main__":
    main()
