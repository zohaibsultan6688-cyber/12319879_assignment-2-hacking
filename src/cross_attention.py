from __future__ import annotations

import torch
from torch import nn


class CrossAttentionFeatureSelectionModule(nn.Module):
    def __init__(
        self,
        in_channels: int = 768,
        embed_dim: int = 512,
        num_queries: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.token_projection = nn.Linear(in_channels, embed_dim)
        self.learnable_queries = nn.Parameter(
            torch.randn(num_queries, embed_dim) * 0.02
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_after_attention = nn.LayerNorm(embed_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm_after_ffn = nn.LayerNorm(embed_dim)
        self.global_projection = nn.Linear(in_channels, embed_dim)

    def forward(self, spatial_features: torch.Tensor) -> torch.Tensor:
        if spatial_features.ndim == 4:
            b, c, _, _ = spatial_features.shape
            tokens = spatial_features.flatten(2).transpose(1, 2)
            g_pool = spatial_features.mean(dim=(2, 3))
        elif spatial_features.ndim == 3:
            b, _, c = spatial_features.shape
            tokens = spatial_features
            g_pool = spatial_features.mean(dim=1)
        else:
            raise ValueError("Expected 3D or 4D tensor.")
        if c != self.in_channels:
            raise ValueError("Channel mismatch.")
        q = self.learnable_queries.unsqueeze(0).expand(b, -1, -1)
        k_v = self.token_projection(tokens)
        att, _ = self.cross_attention(q, k_v, k_v, need_weights=False)
        q = self.norm_after_attention(q + att)
        q = self.norm_after_ffn(q + self.feed_forward(q))
        return torch.cat([self.global_projection(g_pool), q.reshape(b, -1)], dim=-1)
