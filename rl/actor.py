# adaptrack/rl/actor.py
# Dual-Head Actor Network
#   Head 1 → Continuous BBox Refinement  a¹_t ∈ ℝ⁴
#   Head 2 → Discrete Template Control   a²_t ∈ {KEEP, UPDATE, RESET}

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
from typing import Tuple, Optional


# ── Action Space Constants ─────────────────────────────────────────────────
ACTION_KEEP   = 0   # Keep current template bank unchanged
ACTION_UPDATE = 1   # Add current frame as new template
ACTION_RESET  = 2   # Revert to initial anchor template z0
N_TEMPLATE_ACTIONS = 3


class SharedTrunk(nn.Module):
    """
    Shared MLP backbone: 516 → 512 → 256

    WHY SHARED:
        Both action heads (bbox refine + template control) need to
        understand the SAME scene state. Sharing parameters forces
        joint representation learning and reduces total parameters.

    ARCHITECTURE:
        Linear(state_dim → 512) → LayerNorm → ReLU
        Linear(512 → 256)       → LayerNorm → ReLU
    """

    def __init__(self, state_dim: int = 516, hidden_dim: int = 512,
                 out_dim: int = 256):
        super().__init__()

        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),

            # Layer 2
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )

        # Weight initialization — orthogonal for stable RL training
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, s_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s_t : [B, state_dim] — RL state vector
        Returns:
            h   : [B, out_dim]   — shared representation
        """
        return self.net(s_t)


class BBoxRefinementHead(nn.Module):
    """
    Actor Head 1 — Continuous BBox Refinement

    OUTPUT:
        a¹_t = (Δx, Δy, Δw, Δh) — additive correction to OSTrack's bbox

    DISTRIBUTION:
        Gaussian policy: π(a¹|s) = N(μ(s), σ(s))
        - μ(s) : predicted mean correction  [B, 4]
        - σ(s) : state-dependent std dev    [B, 4]  (log-space for stability)

    WHY GAUSSIAN:
        Bounding box corrections are real-valued and continuous.
        Gaussian policy naturally handles small/large corrections
        and provides a clean log_prob for PPO loss computation.

    ACTION BOUNDS:
        Corrections clipped to [-max_delta, +max_delta] to prevent
        the agent from making wild jumps that destabilize tracking.
    """

    def __init__(self, in_dim: int = 256, max_delta: float = 0.2):
        super().__init__()
        self.max_delta = max_delta

        # Mean head
        self.mu_head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 4),    # (Δx, Δy, Δw, Δh)
            nn.Tanh()             # Squash to [-1, 1], then scale
        )

        # Log-std head (state-dependent variance)
        self.log_std_head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 4)     # One log_std per bbox dimension
        )

        # Log-std clipping bounds for numerical stability.
        # Keep exploration moderate to avoid immediate action saturation.
        self.LOG_STD_MIN = -3.0
        self.LOG_STD_MAX = -0.5

        self._init_weights()

    def _init_weights(self):
        # Small init for output layer — start with small actions
        for layer in [self.mu_head[-2], self.log_std_head[-1]]:
            nn.init.orthogonal_(layer.weight, gain=0.01)
            nn.init.constant_(layer.bias, 0.0)

    def forward(self, h: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            h : [B, in_dim] — shared trunk output

        Returns:
            action   : [B, 4] — sampled bbox correction (training)
                                or mean (inference)
            log_prob : [B]    — log probability of action (for PPO loss)
            entropy  : [B]    — distribution entropy (for exploration bonus)
        """
        # Parameterize a Normal in the pre-squash space, then squash with tanh
        # to keep actions strictly in [-max_delta, max_delta] without hard clipping.
        mu      = self.mu_head(h)                          # [B, 4], in [-1, 1]
        log_std = self.log_std_head(h).clamp(
                      self.LOG_STD_MIN, self.LOG_STD_MAX)  # [B, 4]
        std     = log_std.exp()                            # [B, 4]

        dist = Normal(mu, std)
        pre_tanh = dist.rsample()                          # [B, 4]
        tanh_action = torch.tanh(pre_tanh)
        action = tanh_action * self.max_delta              # [B, 4]

        # Change-of-variables correction for tanh squashing.
        log_prob = dist.log_prob(pre_tanh) - torch.log(
            1.0 - tanh_action.pow(2) + 1e-6
        )
        log_prob = log_prob.sum(dim=-1)                    # [B]

        # Entropy (sum over 4 dimensions)
        entropy  = dist.entropy().sum(dim=-1)              # [B]

        return action, log_prob, entropy

    def get_log_prob(self, h: torch.Tensor,
                     action: torch.Tensor) -> torch.Tensor:
        """
        Recompute log_prob for a GIVEN action.
        Used during PPO update (old actions from rollout buffer).

        Args:
            h      : [B, in_dim]
            action : [B, 4]
        Returns:
            log_prob : [B]
        """
        mu      = self.mu_head(h)
        log_std = self.log_std_head(h).clamp(
                      self.LOG_STD_MIN, self.LOG_STD_MAX)
        std     = log_std.exp()
        dist    = Normal(mu, std)

        # Invert bounded action back to pre-tanh domain.
        u = (action / self.max_delta).clamp(-0.999999, 0.999999)
        pre_tanh = 0.5 * (torch.log1p(u) - torch.log1p(-u))

        log_prob = dist.log_prob(pre_tanh) - torch.log(1.0 - u.pow(2) + 1e-6)
        return log_prob.sum(dim=-1)


class TemplateControlHead(nn.Module):
    """
    Actor Head 2 — Discrete Template Control

    ACTIONS:
        0 = KEEP   → No change to template bank
        1 = UPDATE → Add current frame as new template z_n
        2 = RESET  → Revert to initial template z_0

    DISTRIBUTION:
        Categorical policy: π(a²|s) = Categorical(logits(s))

    WHY CATEGORICAL:
        Template decision is a 3-way classification.
        Categorical distribution gives clean log_prob and entropy.

    TEMPERATURE SCALING:
        Logits divided by temperature τ to control exploration:
        - High τ → uniform distribution → more exploration
        - Low τ  → peaked distribution → more exploitation
    """

    def __init__(self, in_dim: int = 256,
                 n_actions: int = N_TEMPLATE_ACTIONS,
                 temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

        self.logit_head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)   # Raw logits for KEEP/UPDATE/RESET
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.orthogonal_(self.logit_head[-1].weight, gain=0.01)
        # Favor KEEP at initialization to avoid premature template churn.
        with torch.no_grad():
            self.logit_head[-1].bias.copy_(torch.tensor([1.0, -0.5, -0.5]))

    def forward(self, h: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            h : [B, in_dim]

        Returns:
            action   : [B]    — sampled action (0/1/2)
            log_prob : [B]    — log probability of action
            entropy  : [B]    — distribution entropy
        """
        logits = self.logit_head(h) / self.temperature   # [B, 3]
        dist   = Categorical(logits=logits)

        action   = dist.sample()                          # [B]
        log_prob = dist.log_prob(action)                  # [B]
        entropy  = dist.entropy()                         # [B]

        return action, log_prob, entropy

    def get_log_prob(self, h: torch.Tensor,
                     action: torch.Tensor) -> torch.Tensor:
        """
        Recompute log_prob for a GIVEN discrete action.
        Used during PPO update.
        """
        logits = self.logit_head(h) / self.temperature
        dist   = Categorical(logits=logits)
        return dist.log_prob(action)

    def get_probs(self, h: torch.Tensor) -> torch.Tensor:
        """
        Returns action probabilities — useful for logging/debugging.
        Returns: [B, 3] — P(KEEP), P(UPDATE), P(RESET)
        """
        logits = self.logit_head(h) / self.temperature
        return F.softmax(logits, dim=-1)


class DualHeadActor(nn.Module):
    """
    Full Dual-Head Actor Network

    ARCHITECTURE:
        s_t ∈ ℝ^516
            │
        SharedTrunk (516 → 512 → 256)
            │
        ┌───┴───────────────────────┐
        │                           │
    BBoxRefinementHead      TemplateControlHead
    (Gaussian, 4D)          (Categorical, 3-way)
        │                           │
    a¹_t ∈ ℝ⁴              a²_t ∈ {0,1,2}

    COMBINED OUTPUT:
        action = (a¹_t, a²_t)
        log_prob = log π(a¹|s) + log π(a²|s)   ← joint log prob
        entropy  = H(a¹) + H(a²)                ← joint entropy
    """

    def __init__(self,
                 state_dim:   int   = 516,
                 max_delta:   float = 0.2,
                 temperature: float = 1.0):
        super().__init__()

        self.trunk         = SharedTrunk(state_dim)
        self.bbox_head     = BBoxRefinementHead(max_delta=max_delta)
        self.template_head = TemplateControlHead(temperature=temperature)

    def forward(self, s_t: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor,
                           torch.Tensor, torch.Tensor]:
        """
        Args:
            s_t : [B, 516]

        Returns:
            bbox_action      : [B, 4]  — Δ(x,y,w,h)
            template_action  : [B]     — 0/1/2
            log_prob         : [B]     — joint log prob
            entropy          : [B]     — joint entropy
        """
        h = self.trunk(s_t)

        bbox_act,     bbox_lp,     bbox_ent     = self.bbox_head(h)
        template_act, template_lp, template_ent = self.template_head(h)

        # Joint log prob and entropy (independent heads → sum)
        log_prob = bbox_lp + template_lp       # [B]
        entropy  = bbox_ent + template_ent     # [B]

        return bbox_act, template_act, log_prob, entropy

    def evaluate_actions(self,
                         s_t:             torch.Tensor,
                         bbox_actions:    torch.Tensor,
                         template_actions: torch.Tensor
                         ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Recompute log_probs for stored actions during PPO update.
        This is the KEY function called in the PPO loss computation.

        Args:
            s_t              : [B, 516]
            bbox_actions     : [B, 4]   — stored from rollout
            template_actions : [B]      — stored from rollout

        Returns:
            log_prob : [B]   — new log probs under current policy
            entropy  : [B]   — current policy entropy
        """
        h = self.trunk(s_t)

        bbox_lp     = self.bbox_head.get_log_prob(h, bbox_actions)
        template_lp = self.template_head.get_log_prob(h, template_actions)

        # Entropy for exploration bonus
        _, _, bbox_ent     = self.bbox_head(h)
        _, _, template_ent = self.template_head(h)

        log_prob = bbox_lp + template_lp
        entropy  = bbox_ent + template_ent

        return log_prob, entropy

    @torch.no_grad()
    def act(self, s_t: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inference-time action selection (no gradient).
        Used during rollout collection.

        Returns:
            bbox_action     : [B, 4]
            template_action : [B]
            log_prob        : [B]
        """
        bbox_act, template_act, log_prob, _ = self.forward(s_t)
        return bbox_act, template_act, log_prob