# adaptrack/rl/critic.py
# Value Network V(s_t) — estimates expected future reward

import torch
import torch.nn as nn


class CriticNetwork(nn.Module):
    """
    Value Network: V(s_t) → scalar

    PURPOSE:
        Estimates the expected cumulative reward from state s_t.
        Used to compute the advantage:
            A_t = r_t + γ·V(s_{t+1}) - V(s_t)

    WHY SEPARATE FROM ACTOR:
        Actor decides WHAT to do.
        Critic evaluates HOW GOOD the current state is.
        Separating them allows independent learning rates and
        prevents the value estimate from corrupting the policy.

    ARCHITECTURE:
        s_t ∈ ℝ^516
            │
        Linear(516 → 256) → LayerNorm → ReLU
            │
        Linear(256 → 128) → LayerNorm → ReLU
            │
        Linear(128 → 1)
            │
        V(s_t) ∈ ℝ
    """

    def __init__(self, state_dim: int = 516,
                 hidden_dims: tuple = (256, 128)):
        super().__init__()

        layers = []
        in_dim = state_dim

        for h_dim in hidden_dims:
            layers += [
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU()
            ]
            in_dim = h_dim

        # Final scalar output — NO activation (value is unbounded)
        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.constant_(m.bias, 0.0)
        # Small init for output layer
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)

    def forward(self, s_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s_t : [B, state_dim]
        Returns:
            value : [B, 1] — estimated state value V(s_t)
        """
        return self.net(s_t)