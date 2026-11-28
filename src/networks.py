"""Q network: 4 -> hidden -> hidden -> |A|, ReLU MLP."""

from __future__ import annotations

import math

import torch
from torch import nn


def _orthogonal(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)


class QNetwork(nn.Module):
    """Action-value network.

    Orthogonal initialisation (gain sqrt(2) on hidden layers, 0.01 on the head)
    keeps the initial Q magnitudes small, which matters for DQN because the TD
    target is built from the network's own output.
    """

    def __init__(
        self,
        obs_dim: int = 4,
        hidden: int = 128,
        n_actions: int = 2,
        orthogonal_init: bool = True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.features = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        if orthogonal_init:
            linears = [m for m in self.features if isinstance(m, nn.Linear)]
            for layer in linears[:-1]:
                _orthogonal(layer, math.sqrt(2.0))
            _orthogonal(linears[-1], 0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.features(obs)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def greedy_action(self, obs) -> int:
        """Greedy action for a single observation (numpy array or tensor)."""
        x = torch.as_tensor(obs, dtype=torch.float32, device=next(self.parameters()).device)
        return int(self.forward(x.unsqueeze(0)).argmax(dim=1).item())
