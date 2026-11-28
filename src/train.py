"""Train a Double DQN agent on CartPole.

Phase A -- standard benchmark (500-step cap), one seed per process:
    python -m src.train --seed 0 --steps 200000 --horizon 500 --tag phaseA

Phase B -- unbounded horizon, warm-started from phase A:
    python -m src.train --seed 0 --steps 150000 --horizon none --tag phaseB \
        --init-from results/phaseA_seed0/ckpt_best.pt --lr 3e-4 \
        --eps-start 0.30 --eps-end 0.02 --eps-decay 20000

XPU reference run (single process, nothing else on the CPU):
    python -m src.train --seed 0 --steps 200000 --horizon 500 --tag phaseA_xpu \
        --device xpu --batch-size 256
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.dqn import DQNAgent
from src.envs import make_env, normalize_horizon
from src.replay import ReplayBuffer
from src.train_common import (
    device_name,
    env_report,
    pick_device,
    set_threads,
    sync,
    xpu_memory_allocated_gib,
)


# --------------------------------------------------------------------------
def cosine_lr(step: int, base: float, floor: float, decay_steps: int) -> float:
    """Cosine annealing from base to floor over decay_steps (then hold)."""
    if decay_steps <= 0 or floor <= 0.0:
        return float(base)
    frac = min(1.0, step / float(decay_steps))
    return float(floor + 0.5 * (base - floor) * (1.0 + __import__('math').cos(3.141592653589793 * frac)))


def linear_epsilon(step: int, start: float, end: float, decay: int) -> float:
    if decay <= 0:
        return float(end)
    frac = min(1.0, step / float(decay))
    return float(start + (end - start) * frac)


def build_eval_env(horizon):
    """Evaluation env plus the step cap it needs (registered ids only cover 500/2000/None)."""
    h = normalize_horizon(horizon)
    if h in (500, 2000, None):
        return make_env(h), h
    return make_env(None), h


def evaluate_policy(agent: DQNAgent, env, episodes: int, seed: int = 12345,
                    max_steps: int | None = None):
    rng = np.random.default_rng(seed)
    was_training = agent.q.training
    agent.q.eval()
    returns, lengths = [], []
    obs, _ = env.reset(seed=seed)
    for _ in range(episodes):
        total, steps, done = 0.0, 0, False
        while not done:
            action = agent.act(obs, 0.0, rng)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            steps += 1
            done = terminated or truncated
            if max_steps is not None and steps >= max_steps:
                break
        returns.append(total)
        lengths.append(steps)
        obs, _ = env.reset()
    if was_training:
        agent.q.train()
    return returns, lengths


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200_000, help="environment steps == gradient steps")
    p.add_argument("--horizon", default="500", help="500 | 2000 | none")
    p.add_argument("--tag", default="run")
    p.add_argument("--out", default=None, help="run directory (default results/<tag>_seed<seed>)")
    p.add_argument("--device", default="cpu", choices=["cpu", "xpu", "auto"])
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=0.0, help="cosine floor; 0 keeps lr constant")
    p.add_argument("--lr-decay-steps", type=int, default=0, help="0 = no decay")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--learning-starts", type=int, default=1_000)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay", type=int, default=15_000)
    p.add_argument("--target-update", type=int, default=500)
    p.add_argument("--target-tau", type=float, default=0.0, help="Polyak factor; >0 enables soft target updates every step")
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--double", dest="double", action="store_true", default=True)
    p.add_argument("--no-double", dest="double", action="store_false")
    p.add_argument("--amp", action="store_true", help="bf16 autocast (no GradScaler needed)")
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--eval-horizon", default=None)
    p.add_argument("--stats-every", type=int, default=100, help="read loss/grad-norm every N steps")
    p.add_argument("--sutton-barto-reward", action="store_true")
    p.add_argument("--init-from", default=None, help="warm start from a checkpoint")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=0.0, help="0 = unlimited")
    return p.parse_args()


# --------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    set_threads(args.num_threads)
    device = pick_device(args.device)

    horizon = normalize_horizon(args.horizon)
    eval_horizon = normalize_horizon(args.eval_horizon) if args.eval_horizon else horizon
    if eval_horizon is None:
        eval_horizon = 5000

    out = Path(args.out) if args.out else Path("results") / f"{args.tag}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    env = make_env(horizon, sutton_barto_reward=args.sutton_barto_reward)
    eval_env, eval_cap = build_eval_env(eval_horizon)

    agent = DQNAgent(
        hidden=args.hidden,
        device=device,
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_clip=args.grad_clip,
        double=args.double,
        amp=args.amp,
        seed=args.seed,
    )
    if args.init_from:
        state = torch.load(args.init_from, map_location="cpu", weights_only=False)
        weights = state["q"] if isinstance(state, dict) and "q" in state else state
        missing, unexpected = agent.q.load_state_dict(weights, strict=False)
        if missing or unexpected:
            print(f"[{args.tag}] WARNING warm start mismatch: missing={missing} unexpected={unexpected}")
        agent.sync_target()
        print(f"[{args.tag}] warm start from {args.init_from}")

    buffer = ReplayBuffer(args.buffer_size, seed=args.seed)

    config = vars(args) | {
        "device_resolved": str(device),
        "device_name": device_name(device),
        "horizon_resolved": horizon,
        "eval_horizon_resolved": eval_horizon,
        "num_parameters": agent.num_parameters,
        "env": env_report(),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[{args.tag}] device={device_name(device)} params={agent.num_parameters} "
          f"horizon={horizon} eval_horizon={eval_horizon} out={out}")

    obs, _ = env.reset(seed=args.seed)
    episode_return, episode_length, episode_index = 0.0, 0, 0
    last_stats: dict[str, float] = {}
    best_eval = float("-inf")
    t_start = time.perf_counter()
    t_mark = t_start
    steps_mark = 0

    for step in range(1, args.steps + 1):
        epsilon = linear_epsilon(step, args.eps_start, args.eps_end, args.eps_decay)
        if args.lr_decay_steps > 0:
            lr_now = cosine_lr(step, args.lr, args.lr_min, args.lr_decay_steps)
            for group in agent.optimizer.param_groups:
                group['lr'] = lr_now
        action = agent.act(obs, epsilon, rng)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        buffer.add(obs, action, float(reward), next_obs, done)

        obs = next_obs
        episode_return += float(reward)
        episode_length += 1

        if done:
            episode_index += 1
            append_jsonl(metrics_path, {
                "kind": "episode",
                "step": step,
                "episode": episode_index,
                "return": episode_return,
                "length": episode_length,
                "epsilon": epsilon,
                **last_stats,
            })
            obs, _ = env.reset()
            episode_return, episode_length = 0.0, 0

        if step >= args.learning_starts:
            want_stats = (step % args.stats_every == 0)
            info = agent.update(buffer.sample(args.batch_size), stats=want_stats)
            if info:
                last_stats = info
            if args.target_tau > 0:
                agent.soft_update(args.target_tau)
            elif args.target_update > 0 and step % args.target_update == 0:
                agent.sync_target()

        if args.eval_every > 0 and step % args.eval_every == 0:
            returns, lengths = evaluate_policy(
                agent, eval_env, args.eval_episodes, seed=12345, max_steps=eval_cap
            )
            mean_return = float(np.mean(returns))
            append_jsonl(metrics_path, {
                "kind": "eval",
                "step": step,
                "return_mean": mean_return,
                "return_std": float(np.std(returns)),
                "length_mean": float(np.mean(lengths)),
                "lengths": lengths,
                "epsilon": epsilon,
            })
            elapsed = time.perf_counter() - t_start
            speed = (step - steps_mark) / max(1e-9, time.perf_counter() - t_mark)
            mem = xpu_memory_allocated_gib(device)
            mem_s = f" mem={mem:.2f}GiB" if mem is not None else ""
            print(
                f"[{args.tag}] step={step:>7d} ep={episode_index:>5d} eval={mean_return:6.1f}"
                f"±{np.std(returns):5.1f} eps={epsilon:.3f} elapsed={elapsed:6.1f}s"
                f" speed={speed:6.1f} steps/s{mem_s}"
            )
            t_mark, steps_mark = time.perf_counter(), step

            if mean_return > best_eval:
                best_eval = mean_return
                torch.save(
                    {"q": agent.q.state_dict(), "meta": config | {"step": step, "eval_return": mean_return}},
                    out / "ckpt_best.pt",
                )
            if args.save_every and step % args.save_every == 0:
                torch.save({"q": agent.q.state_dict(), "meta": config | {"step": step}}, out / "ckpt_last.pt")

        if args.max_minutes and (time.perf_counter() - t_start) / 60.0 >= args.max_minutes:
            print(f"[{args.tag}] time budget reached at step {step}")
            break

    sync(device)
    total_time = time.perf_counter() - t_start
    final_returns, final_lengths = evaluate_policy(agent, eval_env, 20, seed=999, max_steps=eval_cap)
    torch.save({"q": agent.q.state_dict(), "meta": config | {"step": args.steps}},
               out / "ckpt_last.pt")
    summary = {
        "tag": args.tag,
        "seed": args.seed,
        "steps": args.steps,
        "device": device_name(device),
        "wall_time_s": total_time,
        "steps_per_s": args.steps / total_time,
        "best_eval_return": best_eval,
        "final_eval_return_mean": float(np.mean(final_returns)),
        "final_eval_length_mean": float(np.mean(final_lengths)),
        "num_parameters": agent.num_parameters,
        "horizon": horizon,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.tag}] done in {total_time:.1f}s "
          f"({summary['steps_per_s']:.1f} steps/s), final eval={summary['final_eval_return_mean']:.1f}")


if __name__ == "__main__":
    main()
