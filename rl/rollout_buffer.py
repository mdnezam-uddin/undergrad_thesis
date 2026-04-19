# adaptrack/rl/rollout_buffer.py
# Stores transitions (s,a,r,s',done) for PPO batch updates

import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Transition:
    """Single timestep transition — everything PPO needs."""
    state:           torch.Tensor   # s_t         [516]
    bbox_action:     torch.Tensor   # a¹_t        [4]
    template_action: torch.Tensor   # a²_t        []  (scalar)
    log_prob:        torch.Tensor   # log π(a|s)  []
    reward:          float          # r_t
    value:           torch.Tensor   # V(s_t)      []
    done:            bool           # episode end flag


class RolloutBuffer:
    """
    Fixed-size rollout buffer for PPO.

    HOW IT WORKS:
        1. Collect T timesteps of experience using current policy
        2. Compute GAE advantages over the full rollout
        3. Sample mini-batches for K PPO update epochs
        4. Clear buffer and repeat

    WHY NOT REPLAY BUFFER (like DQN):
        PPO is ON-POLICY — it can only learn from data collected
        by the CURRENT policy. Old data from a replay buffer would
        cause incorrect gradient estimates.

    GAE (Generalized Advantage Estimation):
        A_t = Σ_{l=0}^{T} (γλ)^l · δ_{t+l}
        where δ_t = r_t + γ·V(s_{t+1}) - V(s_t)

        γ = discount factor (how much future rewards matter)
        λ = GAE lambda    (bias-variance tradeoff)
    """

    def __init__(self,
                 capacity:  int   = 2048,
                 state_dim: int   = 516,
                 gamma:     float = 0.99,
                 gae_lambda: float = 0.95,
                 device:    str   = 'cuda'):

        self.capacity   = capacity
        self.state_dim  = state_dim
        self.gamma      = gamma
        self.gae_lambda = gae_lambda
        self.device     = device

        self.reset()

    def reset(self):
        """Clear all stored transitions."""
        self.states           = []
        self.bbox_actions     = []
        self.template_actions = []
        self.log_probs        = []
        self.rewards          = []
        self.values           = []
        self.dones            = []
        self.ptr              = 0

    def add(self, transition: Transition):
        """Add a single transition to the buffer."""
        self.states.append(transition.state)
        self.bbox_actions.append(transition.bbox_action)
        self.template_actions.append(transition.template_action)
        self.log_probs.append(transition.log_prob)
        self.rewards.append(transition.reward)
        self.values.append(transition.value)
        self.dones.append(transition.done)
        self.ptr += 1

    def is_full(self) -> bool:
        return self.ptr >= self.capacity

    def compute_advantages(self,
                           last_value: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute GAE advantages and discounted returns.

        Args:
            last_value : V(s_{T+1}) — bootstrap value for last state

        Returns:
            advantages : [T]  — GAE advantage estimates
            returns    : [T]  — discounted returns (targets for critic)
        """
        T = len(self.rewards)

        advantages = torch.zeros(T, device=self.device)
        last_gae   = 0.0

        # Convert to tensors
        values = torch.stack(self.values).to(self.device).view(-1)      # [T]
        rewards = torch.tensor(self.rewards, device=self.device)       # [T]
        dones   = torch.tensor(self.dones,   device=self.device).float()

        # Append bootstrap value
        bootstrap = last_value.to(self.device).view(-1)[:1]            # [1]
        values_ext = torch.cat([values, bootstrap], dim=0)             # [T+1]

        # Backward pass through time for GAE
        for t in reversed(range(T)):
            not_done  = 1.0 - dones[t]
            delta     = (rewards[t]
                         + self.gamma * values_ext[t+1] * not_done
                         - values_ext[t])
            last_gae  = delta + self.gamma * self.gae_lambda * not_done * last_gae
            advantages[t] = last_gae

        # Normalize advantages (reduces variance, stabilizes training)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Returns = advantages + values (used as critic targets)
        returns = advantages + values

        return advantages, returns

    def get_batches(self,
                    advantages: torch.Tensor,
                    returns:    torch.Tensor,
                    batch_size: int = 256
                    ):
        """
        Yields mini-batches for PPO update epochs.
        Randomly shuffles data each epoch.

        Yields:
            (states, bbox_actions, template_actions,
             old_log_probs, advantages_batch, returns_batch)
        """
        T = self.ptr
        indices = torch.randperm(T, device=self.device)

        # Stack all stored tensors
        states           = torch.stack(self.states).to(self.device)
        bbox_actions     = torch.stack(self.bbox_actions).to(self.device)
        template_actions = torch.stack(self.template_actions).to(self.device)
        old_log_probs    = torch.stack(self.log_probs).to(self.device)

        for start in range(0, T, batch_size):
            idx = indices[start : start + batch_size]
            yield (
                states[idx],
                bbox_actions[idx],
                template_actions[idx],
                old_log_probs[idx],
                advantages[idx],
                returns[idx]
            )