"""Figures for the report.

    python -m src.plot --runs "results/phaseA_seed*" --out figs --title "Phase A (500-step cap)"

Produces, when the inputs are available:
    reward_curve.png : per-seed episode returns + rolling mean, and the greedy
                       evaluation curve as mean ± std across seeds
    loss_curve.png   : rolling Huber loss
    long_horizon.png : mean balance time per horizon (from --evals)
    trajectory.png   : theta(t) / x(t) of one greedy episode (from --trajectory)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]


def load_metrics(run_dir: Path):
    episodes, evals = [], []
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return episodes, evals
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        (evals if row.get("kind") == "eval" else episodes).append(row)
    return episodes, evals


def rolling(values, window: int):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def style(ax):
    ax.grid(alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_curves(run_dirs, out_dir: Path, title: str, cap: int | None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    for i, run_dir in enumerate(run_dirs):
        episodes, _ = load_metrics(run_dir)
        if not episodes:
            continue
        xs = [e["step"] for e in episodes]
        ys = [e["return"] for e in episodes]
        color = COLORS[i % len(COLORS)]
        axes[0].plot(xs, ys, color=color, alpha=0.18, linewidth=0.8)
        if len(ys) >= 20:
            smooth = rolling(ys, 20)
            axes[0].plot(xs[len(xs) - len(smooth):], smooth, color=color, linewidth=1.6,
                         label=run_dir.name)

    axes[0].set_xlabel("environment steps")
    axes[0].set_ylabel("episode return (smoothed)")
    axes[0].set_title(f"{title}: training return per seed")
    if cap:
        axes[0].axhline(cap, color="black", linestyle=":", linewidth=1, label=f"cap = {cap}")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    style(axes[0])

    eval_steps, curves = None, []
    for run_dir in run_dirs:
        _, evals = load_metrics(run_dir)
        if not evals:
            continue
        steps = [e["step"] for e in evals]
        means = [e["return_mean"] for e in evals]
        if eval_steps is None:
            eval_steps = steps
        if steps == eval_steps:
            curves.append(means)

    if curves:
        matrix = np.asarray(curves)
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        axes[1].plot(eval_steps, mean, color="#1f77b4", linewidth=2, label="greedy eval (mean)")
        axes[1].fill_between(eval_steps, mean - std, mean + std, color="#1f77b4", alpha=0.22,
                             label="± 1 std across seeds")
        for row in matrix:
            axes[1].plot(eval_steps, row, color="#1f77b4", alpha=0.25, linewidth=0.8)
        if cap:
            axes[1].axhline(cap, color="black", linestyle=":", linewidth=1)
        axes[1].set_xlabel("environment steps")
        axes[1].set_ylabel("mean greedy return")
        axes[1].set_title("Evaluation return (epsilon = 0)")
        axes[1].legend(fontsize=8, frameon=False, loc="lower right")
        style(axes[1])

    fig.tight_layout()
    fig.savefig(out_dir / "reward_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'reward_curve.png'}")

    # loss
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, run_dir in enumerate(run_dirs):
        episodes, _ = load_metrics(run_dir)
        losses = [(e["step"], e["loss"]) for e in episodes if "loss" in e]
        if len(losses) < 10:
            continue
        xs, ys = zip(*losses)
        smooth = rolling(ys, 25)
        ax.plot(np.asarray(xs[len(xs) - len(smooth):]), smooth,
                color=COLORS[i % len(COLORS)], linewidth=1.4, label=run_dir.name)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("Huber loss (smoothed)")
    ax.set_title(f"{title}: TD loss")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'loss_curve.png'}")


def plot_long_horizon(entries, out_dir: Path) -> None:
    """entries: list of (label, result dict)."""
    labels = [e[0] for e in entries]
    means = [e[1]["length_mean"] for e in entries]
    stds = [e[1]["length_std"] for e in entries]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(labels, means, yerr=stds, capsize=4, color="#1f77b4", alpha=0.85)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.0f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("mean balancing time (steps)")
    ax.set_title("Balance duration by evaluation horizon (greedy policy, 400 steps/s)")
    ax.set_yscale("log")
    style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "long_horizon.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'long_horizon.png'}")


def plot_trajectory(npz_paths, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    for i, path in enumerate(npz_paths):
        data = np.load(path)
        steps = np.arange(len(data["x"])) * 0.02
        color = COLORS[i % len(COLORS)]
        axes[0].plot(steps, np.degrees(data["theta"]), color=color, linewidth=1.0,
                     label=f"{Path(path).stem} ({data['steps']} steps)")
        axes[1].plot(steps, data["x"], color=color, linewidth=1.0)
    for ax, ylabel in zip(axes, ["pole angle (deg)", "cart position (m)"]):
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_ylabel(ylabel)
        style(ax)
    axes[0].axhline(12, color="red", linestyle=":", linewidth=0.9)
    axes[0].axhline(-12, color="red", linestyle=":", linewidth=0.9)
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    axes[1].set_xlabel("time (s)")
    axes[0].set_title("Greedy rollout: the pole oscillates well inside the ±12° failure band")
    fig.tight_layout()
    fig.savefig(out_dir / "trajectory.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'trajectory.png'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=None, help='glob, e.g. "results/phaseA_seed*"')
    p.add_argument("--out", default="figs")
    p.add_argument("--title", default="CartPole Double DQN")
    p.add_argument("--cap", type=int, default=None)
    p.add_argument("--evals", nargs="*", default=None, help="path=label pairs")
    p.add_argument("--trajectory", nargs="*", default=None)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.runs:
        run_dirs = sorted(Path(".").glob(args.runs)) if "*" in args.runs else [Path(args.runs)]
        run_dirs = [d for d in run_dirs if d.is_dir()]
        if run_dirs:
            plot_curves(run_dirs, out_dir, args.title, args.cap)
        else:
            print(f"no run directories matched {args.runs}")

    if args.evals:
        entries = []
        for item in args.evals:
            path, _, label = item.partition("=")
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            entries.append((label or Path(path).stem, data))
        plot_long_horizon(entries, out_dir)

    if args.trajectory:
        plot_trajectory(args.trajectory, out_dir)


if __name__ == "__main__":
    main()
