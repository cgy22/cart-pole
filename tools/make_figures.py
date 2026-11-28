"""Build every figure used in the report.

    python -m tools.make_figures

The long-horizon figure deliberately plots trajectories instead of bars: every
seed reaches every cap, so a bar chart of "mean balance time" would only restate
the cap.  What actually needs evidence is that the pole keeps oscillating inside
the failure band for 400 s without drifting.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.plot import plot_curves, plot_trajectory  # noqa: E402

FIGS = Path("figs")
EVAL = Path("results/eval")
TAU = 0.02  # CartPole integration step, seconds


def long_rollout_figure(npz_path: Path, out: Path) -> None:
    data = np.load(npz_path)
    theta = np.degrees(data["theta"])
    x = data["x"]
    t = np.arange(len(theta)) * TAU

    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1.2, 1.2]})
    axes[0].plot(t, theta, color="#1f77b4", linewidth=0.5)
    axes[0].axhline(12, color="red", linestyle="--", linewidth=0.9, label="failure bound ±12°")
    axes[0].axhline(-12, color="red", linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("pole angle (deg)")
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    axes[0].set_title(
        f"Greedy rollout, {len(theta)} steps = {t[-1]:.0f} s: "
        f"|theta| max = {np.abs(theta).max():.2f}°, |x| max = {np.abs(x).max():.2f} m"
    )

    axes[1].plot(t, x, color="#2ca02c", linewidth=0.5)
    axes[1].axhline(2.4, color="red", linestyle="--", linewidth=0.9)
    axes[1].axhline(-2.4, color="red", linestyle="--", linewidth=0.9)
    axes[1].set_ylabel("cart position (m)")

    # sliding-window envelope: does the oscillation grow?
    window = 1000
    kernel = np.ones(window) / window
    envelope = np.convolve(np.abs(theta), kernel, mode="valid")
    axes[2].plot(t[window - 1:], envelope, color="#9467bd", linewidth=1.0)
    axes[2].set_ylabel("mean |theta| over 20 s (deg)")
    axes[2].set_xlabel("time (s)")

    for ax in axes:
        ax.grid(alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def cap_rate_table():
    runs = sorted(glob.glob(str(EVAL / "*_seed[0-9].json")))
    rows = []
    for path in runs:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows.append((Path(path).stem, {k: data[k]["hit_cap_rate"] for k in ("500", "2000", "5000") if k in data}))
    return rows


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)

    run_dirs = [Path(p) for p in sorted(glob.glob("results/phaseA_seed[0-9]")) if Path(p).is_dir()]
    if run_dirs:
        plot_curves(run_dirs, FIGS, "Phase A: Double DQN, 500-step cap", cap=500)

    trajs = sorted(glob.glob(str(EVAL / "*_traj500.npz")))
    if trajs:
        plot_trajectory(trajs[:1], FIGS)

    long_npz = EVAL / "long20000_seed0.npz"
    if long_npz.exists():
        long_rollout_figure(long_npz, FIGS / "long_horizon.png")

    for name, rates in cap_rate_table():
        print(f"{name}: cap rates {rates}")


if __name__ == "__main__":
    main()
