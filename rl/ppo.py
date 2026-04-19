# adaptrack/rl/ppo.py
# PPO optimizer/engine used by AdapTrackPolicy

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F


@dataclass
class PPOConfig:
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    entropy_coef: float = 0.01
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    max_grad_norm: float = 0.5
    n_epochs: int = 10
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95


class PPOEngine:
    """Runs PPO updates over a filled rollout buffer."""

    def __init__(self, actor, critic, config: PPOConfig, device: str = "cuda"):
        self.actor = actor
        self.critic = critic
        self.config = config
        self.device = device

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.lr_critic)

    def update(self, buffer, last_value: torch.Tensor) -> Dict[str, float]:
        """Apply multiple PPO epochs and then clear rollout buffer."""
        advantages, returns = buffer.compute_advantages(last_value)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        n_batches = 0

        for _ in range(self.config.n_epochs):
            for batch in buffer.get_batches(
                advantages=advantages,
                returns=returns,
                batch_size=self.config.batch_size,
            ):
                (
                    states,
                    bbox_actions,
                    template_actions,
                    old_log_probs,
                    adv_batch,
                    ret_batch,
                ) = batch

                new_log_probs, entropy = self.actor.evaluate_actions(
                    states,
                    bbox_actions,
                    template_actions.long(),
                )
                values = self.critic(states).squeeze(-1)

                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * adv_batch
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_eps,
                    1.0 + self.config.clip_eps,
                ) * adv_batch

                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values, ret_batch)
                entropy_bonus = entropy.mean()

                loss = (
                    actor_loss
                    + self.config.vf_coef * critic_loss
                    - self.config.entropy_coef * entropy_bonus
                )

                self.actor_opt.zero_grad()
                self.critic_opt.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.max_grad_norm
                )
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.config.max_grad_norm
                )

                self.actor_opt.step()
                self.critic_opt.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy_bonus.item()
                n_batches += 1

        buffer.reset()

        if n_batches == 0:
            return {
                "actor_loss": 0.0,
                "critic_loss": 0.0,
                "entropy": 0.0,
                "n_batches": 0.0,
            }

        return {
            "actor_loss": total_actor_loss / n_batches,
            "critic_loss": total_critic_loss / n_batches,
            "entropy": total_entropy / n_batches,
            "n_batches": float(n_batches),
        }

    def save(self, path: str):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
            },
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "actor_opt" in ckpt:
            try:
                self.actor_opt.load_state_dict(ckpt["actor_opt"])
            except ValueError as e:
                print(f"[PPO] Skipping actor optimizer state load: {e}")
        if "critic_opt" in ckpt:
            try:
                self.critic_opt.load_state_dict(ckpt["critic_opt"])
            except ValueError as e:
                print(f"[PPO] Skipping critic optimizer state load: {e}")