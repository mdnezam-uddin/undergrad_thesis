# adaptrack/perception/vit_encoder.py
# Wraps OSTrack's frozen ViT backbone — extracts f_t from search region

import torch
import torch.nn as nn
from typing import Optional


class FrozenViTEncoder(nn.Module):
    """
    Wraps OSTrack's pre-trained ViT backbone.
    ALL weights are FROZEN — we only train the RL head on top.

    WHY FROZEN:
        OSTrack's ViT is already excellent at feature extraction.
        Fine-tuning it would require massive compute + risk catastrophic
        forgetting. We only need to learn WHEN to update templates.

    OUTPUT:
        f_t ∈ ℝ^512 — flattened CLS token from ViT
    """

    def __init__(self, ostrack_model, feat_dim: int = 512):
        super().__init__()
        self.backbone = ostrack_model.backbone   # OSTrack's ViT
        self.feat_dim = feat_dim

        # ── Freeze ALL backbone weights ───────────────────────
        for param in self.backbone.parameters():
            param.requires_grad = False

        # ── Projection head (trainable) ───────────────────────
        # Maps raw ViT output → fixed feat_dim for RL state
        self.proj = nn.Sequential(
            nn.Linear(self.backbone.embed_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU()
        )

    def forward(self,
                template: torch.Tensor,
                search: torch.Tensor) -> torch.Tensor:
        """
        Args:
            template : [B, 3, 128, 128] — template patch (z)
            search   : [B, 3, 255, 255] — search region (x)

        Returns:
            f_t : [B, feat_dim] — search region features
        """
        # OSTrack backbone expects both template and search
        feat = self.backbone(template, search)   # [B, N, embed_dim] or (feat, aux)
        if isinstance(feat, (tuple, list)):
            feat = feat[0]
        if feat.device != template.device:
            feat = feat.to(template.device)

        # Use CLS token (index 0) as global feature
        cls_token = feat[:, 0, :]                # [B, embed_dim]

        # Project to fixed dimension
        f_t = self.proj(cls_token)               # [B, feat_dim]
        return f_t

    def extract_template_feat(self, template: torch.Tensor) -> torch.Tensor:
        """
        Extract features from a template image alone.
        Used during initialize() to build z0.

        Args:
            template : [B, 3, 128, 128]
        Returns:
            [B, feat_dim]
        """
        with torch.no_grad():
            feat = self.backbone.patch_embed(template)
            feat = self.backbone.pos_drop(feat + self.backbone.pos_embed)
            for blk in self.backbone.blocks:
                feat = blk(feat)
            feat = self.backbone.norm(feat)
        if feat.device != template.device:
            feat = feat.to(template.device)
        cls_token = feat[:, 0, :]
        return self.proj(cls_token)
