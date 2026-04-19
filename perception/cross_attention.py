# adaptrack/perception/cross_attention.py
# Template ↔ Search cross-attention — lets search region "query" templates

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TemplateCrossAttention(nn.Module):
    """
    Cross-attention between search features and template bank.

    WHY THIS EXISTS:
        With multiple templates in the bank, we need a way to
        "ask" each template: how similar is the search region to you?
        Cross-attention does this differentiably.

    MATH:
        Q = search features   [B, 1, D]
        K = template bank     [B, N, D]
        V = template bank     [B, N, D]

        Attention = softmax(QK^T / √D) · V   → [B, 1, D]

    OUTPUT:
        Attended feature f̃_t ∈ ℝ^D — search conditioned on best template
    """

    def __init__(self, feat_dim: int = 512, num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.feat_dim  = feat_dim
        self.num_heads = num_heads
        self.head_dim  = feat_dim // num_heads
        assert feat_dim % num_heads == 0

        # Projections
        self.q_proj = nn.Linear(feat_dim, feat_dim)
        self.k_proj = nn.Linear(feat_dim, feat_dim)
        self.v_proj = nn.Linear(feat_dim, feat_dim)
        self.out_proj = nn.Linear(feat_dim, feat_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale   = math.sqrt(self.head_dim)

        # Residual norm
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self,
                search_feat: torch.Tensor,
                template_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            search_feat    : [B, D]    — current search features
            template_feats : [B, N, D] — N templates from bank

        Returns:
            attended_feat : [B, D] — search attended over templates
        """
        B, D = search_feat.shape
        N    = template_feats.shape[1]

        # Reshape for multi-head attention
        Q = self.q_proj(search_feat).unsqueeze(1)           # [B, 1, D]
        K = self.k_proj(template_feats)                      # [B, N, D]
        V = self.v_proj(template_feats)                      # [B, N, D]

        # Reshape to [B, heads, seq, head_dim]
        Q = Q.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # [B, h, 1, N]
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Attended output
        out = torch.matmul(attn, V)                          # [B, h, 1, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, 1, D) # [B, 1, D]
        out = self.out_proj(out).squeeze(1)                  # [B, D]

        # Residual connection + norm
        return self.norm(search_feat + out)                  # [B, D]
