"""
VQ-VAE used as the frozen discrete structural prior of SIB (paper Sec. 3.2 and 4.2).

    conv encoder -> 1x1 pre-quantization projection -> EMA vector quantizer -> conv decoder
    K = 1024, d = 256, 512x512 image -> 32x32x256 latent, objective = L1 recon + 0.5·commitment, EMA decay 0.9.
    Pretrained on OpenImages, adapted on DIV2K + Flickr2K HR, then frozen.

Image range convention: input/output in [-1, 1].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import CNN_Encoder
from .decoder import CNN_Decoder
from .vector_quantizer import CNN_VectorQuantizer


class VQVAE(nn.Module):
    def __init__(self, num_hiddens=128, num_residual_layers=4, num_residual_hiddens=64,
                 num_embeddings=1024, embedding_dim=256, commitment_cost=0.5,
                 ema_decay=0.9, ema_epsilon=1e-5, num_downsamples=4):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.downsample_factor = 2 ** num_downsamples

        self.encoder = CNN_Encoder(3, num_hiddens, num_residual_layers, num_residual_hiddens, num_downsamples)
        self.pre_vq_conv = nn.Conv2d(num_hiddens, embedding_dim, kernel_size=1)
        self.vq_layer = CNN_VectorQuantizer(embedding_dim, num_embeddings, commitment_cost, ema_decay, ema_epsilon)
        self.decoder = CNN_Decoder(embedding_dim, num_hiddens, num_residual_layers, num_residual_hiddens, num_downsamples)

    @classmethod
    def from_config(cls, vq_cfg):
        return cls(num_hiddens=vq_cfg.num_hiddens, num_residual_layers=vq_cfg.num_residual_layers,
                   num_residual_hiddens=vq_cfg.num_residual_hiddens, num_embeddings=vq_cfg.num_embeddings,
                   embedding_dim=vq_cfg.embedding_dim, commitment_cost=vq_cfg.commitment_cost,
                   ema_decay=vq_cfg.ema_decay, ema_epsilon=vq_cfg.ema_epsilon,
                   num_downsamples=vq_cfg.num_downsamples)

    # ------------------------------------------------------------------ #
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """z_e = E_VQ(x)  (Eq. 2), [B, d, H/16, W/16]."""
        return self.pre_vq_conv(self.encoder(x))

    def forward(self, x: torch.Tensor):
        """VQ-VAE training step (Stage 0): returns loss dict and reconstruction."""
        z_e = self.encode(x)
        z_q, commit_loss, indices = self.vq_layer(z_e)
        x_rec = self.decoder(z_q)
        rec_loss = F.l1_loss(x_rec, x)
        return {"loss": rec_loss + commit_loss, "rec": rec_loss, "commit": commit_loss}, x_rec, indices

    @torch.no_grad()
    def soft_targets(self, x: torch.Tensor, tau: float = 0.1):
        """SIB reference: (q_VQ, log q_VQ, hard indices) for a clean HR image in [-1,1]."""
        return self.vq_layer.soft_assign(self.encode(x), tau)

    # ------------------------------------------------------------------ #
    def freeze(self):
        """After adaptation all reference parameters and EMA updates are frozen (Sec. 4.2)."""
        self.vq_layer.frozen = True
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        return self

    @classmethod
    def load_frozen(cls, vq_cfg, path=None, map_location="cpu"):
        model = cls.from_config(vq_cfg)
        if path is not None:
            state = torch.load(path, map_location=map_location)
            state = state.get("model", state)
            model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
        return model.freeze()
