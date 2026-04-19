# adaptrack/perception/bbox_head.py
# Predicts bbox + confidence score c_t from attended features

import torch
import torch.nn as nn


class BBoxConfidenceHead(nn.Module):
    """
    Predicts bounding box and confidence score from attended features.

    OUTPUTS:
        bbox : [B, 4]  — (x, y, w, h) normalized to [0,1]
        conf : [B, 1]  — confidence score c_t ∈ [0,1]

    WHY SEPARATE HEAD:
        OSTrack's original head predicts bbox but not a clean scalar
        confidence. We add a lightweight confidence branch that feeds
        directly into the RL state vector as c_t.
    """

    def __init__(self, feat_dim: int = 512, hidden_dim: int = 256):
        super().__init__()

        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # BBox branch → (x, y, w, h) ∈ [0, 1]
        self.bbox_head = nn.Sequential(
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid()
        )

        # Confidence branch → scalar ∈ [0, 1]
        self.conf_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, feat: torch.Tensor):
        """
        Args:
            feat : [B, feat_dim]
        Returns:
            bbox : [B, 4]  — predicted box
            conf : [B, 1]  — confidence c_t (goes into RL state)
        """
        h    = self.trunk(feat)
        bbox = self.bbox_head(h)   # [B, 4]
        conf = self.conf_head(h)   # [B, 1]
        return bbox, conf
