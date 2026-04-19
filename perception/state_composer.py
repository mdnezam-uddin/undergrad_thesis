# adaptrack/perception/state_composer.py
# Assembles the full RL state vector s_t ∈ ℝ^516

import torch


class StateComposer:
    """
    Assembles the RL state vector from all perception outputs.

    STATE VECTOR:
        s_t = [f_t (512) | c_t (1) | Δm_t (2) | τ_t (1)] ∈ ℝ^516

    COMPONENTS:
        f_t   : Attended visual features from cross-attention  [512]
        c_t   : Confidence score from bbox head                [1]
        Δm_t  : Motion velocity from BBoxMotionEstimator       [2]
        τ_t   : Normalized template age from TemplateBank      [1]
    """

    def __init__(self, feat_dim: int = 512):
        self.feat_dim   = feat_dim
        self.state_dim  = feat_dim + 1 + 2 + 1   # = 516

    def compose(self,
                f_t: torch.Tensor,      # [B, 512]
                c_t: torch.Tensor,      # [B, 1]
                delta_m: torch.Tensor,  # [2]
                tau: torch.Tensor       # [1]
                ) -> torch.Tensor:
        """
        Concatenates all components into the state vector.

        Returns:
            s_t : [B, 516]
        """
        B = f_t.shape[0]

        # Broadcast scalar features to batch dimension
        delta_m_b = delta_m.unsqueeze(0).expand(B, -1)  # [B, 2]
        tau_b     = tau.unsqueeze(0).expand(B, -1)       # [B, 1]

        # Concatenate along feature dimension
        s_t = torch.cat([f_t, c_t, delta_m_b, tau_b], dim=-1)  # [B, 516]
        return s_t

    @property
    def dim(self) -> int:
        """State vector dimension — used by RL policy network input layer."""
        return self.state_dim
