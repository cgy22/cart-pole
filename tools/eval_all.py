"""Batch evaluation: every checkpoint against several horizons.

    python -m tools.eval_all --pattern "results/phaseA_seed*/ckpt_best.pt" --label phaseA

Writes one JSON per (run, horizon) plus an aggregate JSON with mean ± std across
runs, which is what the report tables are generated from.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from src.envs import normalize_horizon
from src.evaluate import build_env, load_agent, rollout
from src.train_common import set_threads


HORIZONS = [(500, None), (2000, None), (None, 5000)]


def evaluate_one(agent, horizon, cap, episodes: int, seed: int, record: bool = False):
    env, extra_cap = build_env(horizon)
    effective_cap = cap if cap is not None else extra_cap
    returns, lengths, first_traj = [], [], None
    for i in range(episodes):
        total, steps, traj = rollout(agent, env, effective_cap, seed=seed + i, record=record)
        returns.append(total)
        lengths.append(steps)
        if record and first_traj is None:
            first_traj = traj
    env.close()
    return returns, lengths, first_traj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pattern", required=True)
    p.add_argument("--label", default="eval")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--long-episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", default="cpu", choices=["cpu", "xpu", "auto"])
    p.add_argument("--out", default="results/eval")
    args = p.parse_args()

    set_threads(1)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(glob.glob(args.pattern))
    if not ckpts:
        raise SystemExit(f"no checkpoints matched {args.pattern}")

    per_run = {}
    for ckpt in ckpts:
        run_name = Path(ckpt).parent.name
        agent, meta = load_agent(ckpt, args.device)
        entry = {"ckpt": ckpt, "train_meta": {k: meta.get(k) for k in ("step", "hidden") if k in meta}}
        for horizon, cap in HORIZONS:
            episodes = args.episodes if horizon == 500 else args.long_episodes
            returns, lengths, traj = evaluate_one(agent, horizon, cap, episodes, args.seed,
                                                  record=(horizon == 500))
            lengths_arr = np.asarray(lengths, dtype=np.float64)
            effective_cap = cap if cap is not None else (normalize_horizon(horizon) or 10_000)
            key = "500" if horizon == 500 else ("2000" if horizon == 2000 else "5000")
            entry[key] = {
                "episodes": episodes,
                "cap": effective_cap,
                "return_mean": float(np.mean(returns)),
                "length_mean": float(lengths_arr.mean()),
                "length_std": float(lengths_arr.std()),
                "length_median": float(np.median(lengths_arr)),
                "length_min": int(lengths_arr.min()),
                "length_max": int(lengths_arr.max()),
                "hit_cap_rate": float((lengths_arr >= effective_cap).mean()),
            }
            if traj is not None:
                np.savez(
                    out_dir / f"{args.label}_{run_name}_traj500.npz",
                    x=np.asarray(traj["x"]), theta=np.asarray(traj["theta"]),
                    action=np.asarray(traj["action"]), steps=len(traj["x"]),
                )
            print(f"{run_name:<18s} horizon={key:<5s} mean={entry[key]['length_mean']:7.1f} "
                  f"± {entry[key]['length_std']:6.1f}  median={entry[key]['length_median']:6.0f} "
                  f"cap_rate={entry[key]['hit_cap_rate']*100:5.1f}%")
        per_run[run_name] = entry
        (out_dir / f"{args.label}_{run_name}.json").write_text(
            json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    aggregate = {"label": args.label, "runs": sorted(per_run), "horizons": {}}
    for key in ("500", "2000", "5000"):
        means = [per_run[r][key]["length_mean"] for r in per_run if key in per_run[r]]
        agg = {
            "length_mean": float(np.mean(means)),
            "length_std": float(np.std(means)),
            "length_min": float(np.min(means)),
            "length_max": float(np.max(means)),
        }
        aggregate["horizons"][key] = agg
        print(f"[{args.label}] horizon={key}: across seeds {agg['length_mean']:.1f} ± {agg['length_std']:.1f} "
              f"(range {agg['length_min']:.0f}-{agg['length_max']:.0f})")
    (out_dir / f"{args.label}_aggregate.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"aggregate -> {out_dir / f'{args.label}_aggregate.json'}")


if __name__ == "__main__":
    main()
