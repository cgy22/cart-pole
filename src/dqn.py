"""Double DQN agent.

The two mitigations that keep CartPole from oscillating between "solved" and
"collapsed" are a target network and the double estimator:

    y = r + gamma * (1 - done) * Q_target(s', argmax_a' Q_online(s', a'))

Using the online net to *select* and the target net to *evaluate* removes the
max-operator bias of vanilla DQN.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.networks import QNetwork
from src.train_common import amp_context, clip_grad_norm, make_adamw


class DQNAgent:
    def __init__(
        self,
        obs_dim: int = 4,
        n_actions: int = 2,
        hidden: int = 128,
        device="cpu",
        gamma: float = 0.99,
        lr: float = 1e-3,
        batch_size: int = 128,
        grad_clip: float = 10.0,
        double: bool = True,
        amp: bool = False,
        orthogonal_init: bool = True,
        seed: int = 0,
    ):
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.grad_clip = float(grad_clip)
        self.double = bool(double)
        self.amp = bool(amp)
        self.n_actions = int(n_actions)

        torch.manual_seed(seed)
        self.q = QNetwork(obs_dim, hidden, n_actions, orthogonal_init).to(self.device)
        self.target = QNetwork(obs_dim, hidden, n_actions, orthogonal_init).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.optimizer = make_adamw(self.q.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

    # ------------------------------------------------------------------
    @property
    def num_parameters(self) -> int:
        return self.q.num_parameters

    def sync_target(self) -> None:
        self.target.load_state_dict(self.q.state_dict())

    def soft_update(self, tau: float) -> None:
        """Polyak averaging: target <- (1 - tau) * target + tau * online."""
        with torch.no_grad():
            for target_p, online_p in zip(self.target.parameters(), self.q.parameters()):
                target_p.mul_(1.0 - tau).add_(online_p, alpha=tau)

    @torch.no_grad()
    def q_values(self, obs) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        return self.q(x)

    def act(self, obs: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
        if epsilon > 0.0 and rng.random() < epsilon:
            return int(rng.integers(self.n_actions))
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with amp_context(self.device, self.amp):
                q = self.q(x)
            return int(q.argmax(dim=1).item())

    # ------------------------------------------------------------------
    def update(self, batch: dict[str, np.ndarray], stats: bool = True) -> dict[str, float]:
        """One gradient step.

        ``stats=False`` skips the three ``.item()`` calls that would otherwise
        stall the pipeline on every single step.  On an iGPU each device->host
        sync costs a few hundred microseconds, so training reads the loss only
        every N steps and keeps everything else device-side.
        """
        dev = self.device
        obs = torch.as_tensor(batch["obs"], device=dev)
        next_obs = torch.as_tensor(batch["next_obs"], device=dev)
        action = torch.as_tensor(batch["action"], device=dev).unsqueeze(1)
        reward = torch.as_tensor(batch["reward"], device=dev)
        done = torch.as_tensor(batch["done"], device=dev)

        with amp_context(dev, self.amp):
            q_sa = self.q(obs).gather(1, action).squeeze(1)
            with torch.no_grad():
                if self.double:
                    next_action = self.q(next_obs).argmax(dim=1, keepdim=True)
                    next_q = self.target(next_obs).gather(1, next_action).squeeze(1)
                else:
                    next_q = self.target(next_obs).max(dim=1).values
                target = reward + self.gamma * (1.0 - done) * next_q
            loss = self.loss_fn(q_sa.float(), target.float())

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = clip_grad_norm(self.q.parameters(), self.grad_clip)
        self.optimizer.step()

        if not stats:
            return {}
        return {
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
            "q_mean": float(q_sa.detach().mean()),
        }

    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "q": self.q.state_dict(),
            "target": self.target.state_dict(),
            "meta": {
                "obs_dim": self.q.obs_dim,
                "hidden": self.q.hidden,
                "n_actions": self.n_actions,
                "gamma": self.gamma,
                "double": self.double,
            },
        }

    def load_state_dict(self, state: dict, load_target: bool = True) -> None:
        self.q.load_state_dict(state["q"])
        if load_target and "target" in state:
            self.target.load_state_dict(state["target"])
        else:
            self.sync_target()
