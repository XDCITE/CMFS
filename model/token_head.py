"""
Token-prediction head g_θ — paper Sec. 3.3, Eq. (5).

h_t [B, C, H_h, W_h]  --1x1 conv-->  logits [B, K, H_h, W_h]  --(bilinear, if needed)-->  ℓ_t [B, K, H_z, W_z]

The softmax over K is taken inside the loss (log-softmax for numerical stability).
Training only: removed at inference.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenHead(nn.Module):
    def __init__(self, in_channels: int = 1024, num_embeddings: int = 1024):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, num_embeddings, kernel_size=1)   # 1024*1024+1024 ≈ 1.05M

    def forward(self, h_t: torch.Tensor, latent_hw: Tuple[int, int]) -> torch.Tensor:
        logits = self.proj(h_t)
        if logits.shape[-2:] != tuple(latent_hw):
            logits = F.interpolate(logits, size=latent_hw, mode="bilinear", align_corners=False)
        return logits
