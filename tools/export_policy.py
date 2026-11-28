"""Export the trained policy to JSON for the browser visualiser.

    python -m tools.export_policy --ckpt results/phaseA_seed0/ckpt_best.pt

Writes viz/policy.json containing the MLP weights, the Gymnasium CartPole
constants, and a handful of (observation -> Q values) test vectors so the
JavaScript re-implementation can be verified against PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.dqn import DQNAgent
from src.train_common import pick_device, set_threads

PHYSICS = {
    "gravity": 9.8,
    "masscart": 1.0,
    "masspole": 0.1,
    "length": 0.5,          # half pole length
    "force_mag": 10.0,
    "tau": 0.02,
    "theta_limit": 12 * 2 * math.pi / 360,
    "x_limit": 2.4,
    "max_steps": 500,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="results/phaseA_seed0/ckpt_best.pt")
    p.add_argument("--out", default="viz/policy.json")
    p.add_argument("--digits", type=int, default=6)
    args = p.parse_args()

    set_threads(1)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    meta = state.get("meta", {}) or {}
    hidden = int(meta.get("hidden", 128))

    device = pick_device("cpu")
    agent = DQNAgent(hidden=hidden, device=device, seed=0)
    agent.load_state_dict({"q": state["q"]})
    agent.q.eval()

    sd = agent.q.state_dict()
    layers = [
        {"name": "fc1", "w": sd["features.0.weight"].tolist(), "b": sd["features.0.bias"].tolist()},
        {"name": "fc2", "w": sd["features.2.weight"].tolist(), "b": sd["features.2.bias"].tolist()},
        {"name": "fc3", "w": sd["features.4.weight"].tolist(), "b": sd["features.4.bias"].tolist()},
    ]

    def rnd(x):
        if isinstance(x, list):
            return [rnd(v) for v in x]
        return float(round(x, args.digits))

    layers = [{"name": l["name"], "w": rnd(l["w"]), "b": rnd(l["b"])} for l in layers]

    rng = np.random.default_rng(7)
    obs = rng.uniform(-1.0, 1.0, size=(24, 4)).astype(np.float32)
    obs[:, 2] = rng.uniform(-0.2, 0.2, 24)
    obs[:, 0] = rng.uniform(-2.0, 2.0, 24)
    # round BEFORE evaluating, so the JS side compares against Q values of the
    # exact numbers that end up in the JSON (the network is sensitive: a 1e-7
    # change in the observation moves Q by ~1e-4)
    obs = np.round(obs, 6).astype(np.float32)
    with torch.no_grad():
        q = agent.q(torch.as_tensor(obs)).numpy()
    tests = [
        {"obs": [round(float(v), 6) for v in o], "q": [round(float(v), 6) for v in qq],
         "action": int(np.argmax(qq))}
        for o, qq in zip(obs, q)
    ]

    payload = {
        "meta": {
            "checkpoint": str(args.ckpt),
            "hidden": hidden,
            "parameters": agent.num_parameters,
            "trained_steps": meta.get("step"),
            "gamma": meta.get("gamma"),
            "double": meta.get("double"),
        },
        "physics": PHYSICS,
        "layers": layers,
        "tests": tests,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB, {agent.num_parameters} parameters, "
          f"{len(tests)} test vectors)")


if __name__ == "__main__":
    main()
