"""Collect every number the report needs into results/report_data.json.

Nothing is transcribed by hand: the report generator reads this file.

    python -m tools.make_report_data
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path("results")
OUT = ROOT / "report_data.json"


def read_json(path: Path, default=None):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def read_metrics(run_dir: Path):
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return [], []
    episodes, evals = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        (evals if row.get("kind") == "eval" else episodes).append(row)
    return episodes, evals


def summarise_runs(pattern: str) -> dict:
    runs = []
    for run_dir in sorted(Path(".").glob(pattern)):
        if not run_dir.is_dir():
            continue
        summary = read_json(run_dir / "summary.json")
        config = read_json(run_dir / "config.json", {})
        episodes, evals = read_metrics(run_dir)
        if not summary or not evals:
            continue
        best = max(evals, key=lambda e: e["return_mean"])
        runs.append({
            "run": run_dir.name,
            "seed": summary.get("seed"),
            "steps": summary.get("steps"),
            "wall_time_s": summary.get("wall_time_s"),
            "steps_per_s": summary.get("steps_per_s"),
            "best_eval": best["return_mean"],
            "best_step": best["step"],
            "final_eval": evals[-1]["return_mean"],
            "eval_curve": [[e["step"], round(e["return_mean"], 1)] for e in evals],
            "episodes": len(episodes),
            "lr": config.get("lr"),
            "batch": config.get("batch_size"),
            "device": config.get("device_resolved"),
        })
    if not runs:
        return {}
    best = [r["best_eval"] for r in runs]
    wall = [r["wall_time_s"] for r in runs]
    return {
        "runs": runs,
        "n": len(runs),
        "best_mean": float(np.mean(best)),
        "best_std": float(np.std(best)),
        "best_min": float(np.min(best)),
        "wall_mean_s": float(np.mean(wall)),
        "wall_total_min": float(np.sum(wall) / 60.0),
    }


def summarise_eval(label: str) -> dict:
    files = sorted(glob.glob(str(ROOT / "eval" / f"{label}_seed*.json")))
    per_seed = {}
    for path in files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        name = Path(path).stem.replace(f"{label}_", "")
        per_seed[name] = data
    aggregate = read_json(ROOT / "eval" / f"{label}_aggregate.json", {})
    return {"per_seed": per_seed, "aggregate": aggregate}


def main() -> None:
    data = {}
    data["phaseA"] = summarise_runs("results/phaseA_seed*")
    data["phaseB"] = summarise_runs("results/phaseB_seed*")
    data["eval_phaseA"] = summarise_eval("phaseA")
    data["eval_phaseB"] = summarise_eval("phaseB")

    tuning = []
    for run_dir in sorted(Path("results").glob("_cfg*")):
        episodes, evals = read_metrics(run_dir)
        summary = read_json(run_dir / "summary.json", {})
        config = read_json(run_dir / "config.json", {})
        if not evals:
            continue
        tuning.append({
            "tag": run_dir.name.lstrip("_"),
            "lr": config.get("lr"),
            "lr_min": config.get("lr_min"),
            "batch": config.get("batch_size"),
            "target_tau": config.get("target_tau"),
            "grad_clip": config.get("grad_clip"),
            "curve": [[e["step"], round(e["return_mean"], 1)] for e in evals],
            "best": max(e["return_mean"] for e in evals),
            "final": evals[-1]["return_mean"],
            "wall_s": summary.get("wall_time_s"),
        })
    data["tuning"] = tuning

    device = {}
    for tag in ("cmp_cpu", "cmp_xpu"):
        summary = read_json(Path("results") / tag / "summary.json")
        if summary:
            device[tag] = summary
    data["device"] = device

    latency_path = ROOT / "latency.json"
    data["latency"] = read_json(latency_path, {})
    data["env"] = read_json(Path("results") / "phaseA_seed0" / "config.json", {}).get("env", {})

    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    pa = data["phaseA"]
    print(f"phaseA: {pa.get('n')} runs, best eval {pa.get('best_mean'):.1f} ± {pa.get('best_std'):.1f}, "
          f"total {pa.get('wall_total_min'):.1f} min")
    for label, entry in data["eval_phaseA"]["aggregate"].get("horizons", {}).items():
        print(f"  horizon {label:>5s}: {entry['length_mean']:.0f} ± {entry['length_std']:.0f}")
    for tag, summary in device.items():
        print(f"{tag}: {summary['wall_time_s']:.1f}s for {summary['steps']} steps "
              f"({summary['steps_per_s']:.1f} steps/s) on {summary['device']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
