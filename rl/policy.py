# adaptrack/rl/policy.py
# Unified Policy — wraps Actor + Critic into one clean interface
# This is what the training loop calls every frame

import torch
import torch.nn as nn
from typing import Tuple, Dict

from .actor          import DualHeadActor
from .critic         import CriticNetwork
from .rollout_buffer import RolloutBuffer, Transition
from .ppo            import PPOEngine, PPOConfig


class AdapTrackPolicy(nn.Module):
    """
    Unified Actor-Critic Policy for AdapTrack-RL

    This is the TOP-LEVEL RL module. It:
        1. Receives state s_t from StateComposer
        2. Selects actions (bbox refinement + template control)
        3. Stores transitions in rollout buffer
        4. Triggers PPO updates when buffer is full

    USAGE IN TRAINING LOOP:
        policy = AdapTrackPolicy()

        # Per frame:
        bbox_delta, template_cmd, log_prob = policy.act(s_t)

        # After applying actions + getting reward:
        policy.store_transition(s_t, bbox_delta, template_cmd,
                                log_prob, reward, done)

        # PPO update (auto-triggered when buffer full):
        if policy.buffer.is_full():
            stats = policy.update(next_s_t)
    """

    def __init__(self,
                 state_dim:   int   = 516,
                 max_delta:   float = 0.2,
                 temperature: float = 1.0,
                 config:      PPOConfig = None,
                 rollout_capacity: int = 2048,
                 device:      str   = 'cuda'):
        super().__init__()

        self.device = device
        self.config = config or PPOConfig()

        # ── Build Networks ────────────────────────────────────────
        self.actor  = DualHeadActor(
            state_dim   = state_dim,
            max_delta   = max_delta,
            temperature = temperature
        )
        self.critic = CriticNetwork(state_dim=state_dim)

        # ── PPO Engine ────────────────────────────────────────────
        self.ppo = PPOEngine(
            actor  = self.actor,
            critic = self.critic,
            config = self.config,
            device = device
        )

        # ── Rollout Buffer ────────────────────────────────────────
        self.buffer = RolloutBuffer(
            capacity   = rollout_capacity,
            state_dim  = state_dim,
            gamma      = self.config.gamma,
            gae_lambda = self.config.gae_lambda,
            device     = device
        )

        self.to(device)

    @torch.no_grad()
    def act(self, s_t: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select actions for the current state.
        NO gradient computation — inference only.

        Args:
            s_t : [1, 516] or [516] — current state

        Returns:
            bbox_delta      : [4]   — (Δx, Δy, Δw, Δh)
            template_action : int   — 0/1/2 (KEEP/UPDATE/RESET)
            log_prob        : []    — log π(a|s) for buffer storage
        """
        if s_t.dim() == 1:
            s_t = s_t.unsqueeze(0)   # [1, 516]

        s_t = s_t.to(self.device)

        bbox_act, tmpl_act, log_prob = self.actor.act(s_t)

        return (bbox_act.squeeze(0),    # [4]
                tmpl_act.squeeze(0),    # scalar
                log_prob.squeeze(0))    # scalar

    @torch.no_grad()
    def get_value(self, s_t: torch.Tensor) -> torch.Tensor:
        """
        Estimate V(s_t) — used for GAE bootstrap.

        Args:
            s_t : [1, 516]
        Returns:
            value : [1, 1]
        """
        if s_t.dim() == 1:
            s_t = s_t.unsqueeze(0)
        return self.critic(s_t.to(self.device))

    def store_transition(self,
                         s_t:             torch.Tensor,
                         bbox_action:     torch.Tensor,
                         template_action: torch.Tensor,
                         log_prob:        torch.Tensor,
                         reward:          float,
                         done:            bool):
        """
        Store a transition in the rollout buffer.
        Called AFTER applying actions and receiving reward.
        """
        value = self.get_value(s_t)

        transition = Transition(
            state           = s_t.cpu(),
            bbox_action     = bbox_action.cpu(),
            template_action = template_action.cpu(),
            log_prob        = log_prob.cpu(),
            reward          = reward,
            value           = value.cpu(),
            done            = done
        )
        self.buffer.add(transition)

    def update(self, next_s_t: torch.Tensor) -> Dict[str, float]:
        """
        Trigger PPO update using the filled rollout buffer.

        Args:
            next_s_t : s_{T+1} — state AFTER last stored transition
                       Used to bootstrap V(s_{T+1}) for GAE

        Returns:
            stats : training metrics dict
        """
        last_value = self.get_value(next_s_t)
        stats      = self.ppo.update(self.buffer, last_value)
        return stats

    def save(self, path: str):
        self.ppo.save(path)

    def load(self, path: str):
        self.ppo.load(path)