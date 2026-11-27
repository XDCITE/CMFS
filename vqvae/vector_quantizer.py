"""
EMA vector quantizer (paper Sec. 3.2, Eq. 3; Sec. 4.2: K=1024, d=256, EMA decay 0.9, commitment 0.5).

Besides the usual hard quantization, it exposes `soft_assign` that builds the SIB
reference distribution  q_VQ(c=k | x_0) = Softmax_k( -‖z_e − e_k‖²₂ / τ_q )   (Eq. 6).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN_VectorQuantizer(nn.Module):
    def __init__(self, embedding_dim=256, num_embeddings=1024, commitment_cost=0.5,
                 decay=0.9, epsilon=1e-5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon

        embed = torch.randn(num_embeddings, embedding_dim)
        self.register_buffer("embedding", embed)                 # codebook E = {e_k}, updated by EMA only
        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_w", embed.clone())
        self.frozen = False                                      # set True after VQ-VAE adaptation

    # ------------------------------------------------------------------ #
    def squared_distances(self, z_e: torch.Tensor) -> torch.Tensor:
        """z_e [B,d,H,W] -> ‖z_e^(h,w) − e_k‖² as [B,K,H,W]."""
        B, d, H, W = z_e.shape
        flat = z_e.permute(0, 2, 3, 1).reshape(-1, d)            # [BHW, d]
        dist = (flat.pow(2).sum(1, keepdim=True)
                - 2.0 * flat @ self.embedding.t()
                + self.embedding.pow(2).sum(1)[None])            # [BHW, K]
        return dist.clamp_min_(0).view(B, H, W, -1).permute(0, 3, 1, 2)

    @torch.no_grad()
    def soft_assign(self, z_e: torch.Tensor, tau: float = 0.1):
        """
        Returns
            q_vq    : [B,K,H,W]  soft reference distribution (Eq. 6), stop-gradient
            log_q   : [B,K,H,W]  its log (exact, via log_softmax)
            indices : [B,H,W]    hard token map ĉ = argmin_k ‖z_e − e_k‖ (Eq. 3)
        """
        logits = -self.squared_distances(z_e) / tau
        log_q = F.log_softmax(logits, dim=1)
        return log_q.exp(), log_q, logits.argmax(dim=1)

    # ------------------------------------------------------------------ #
    def forward(self, z_e: torch.Tensor):
        """Hard quantization with straight-through estimator + commitment loss (VQ-VAE training)."""
        dist = self.squared_distances(z_e)
        indices = dist.argmin(dim=1)                             # [B,H,W]
        z_q = F.embedding(indices, self.embedding).permute(0, 3, 1, 2).contiguous()

        if self.training and not self.frozen:
            with torch.no_grad():
                onehot = F.one_hot(indices.reshape(-1), self.num_embeddings).type_as(z_e)   # [BHW,K]
                flat = z_e.permute(0, 2, 3, 1).reshape(-1, self.embedding_dim)
                self.ema_cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                n = self.ema_cluster_size.sum()
                cluster = (self.ema_cluster_size + self.epsilon) / (n + self.num_embeddings * self.epsilon) * n
                self.ema_w.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
                self.embedding.copy_(self.ema_w / cluster.unsqueeze(1))

        commit_loss = self.commitment_cost * F.mse_loss(z_e, z_q.detach())
        z_q = z_e + (z_q - z_e).detach()                         # straight-through
        return z_q, commit_loss, indices
