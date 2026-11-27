"""
Diffusion U-Net backbone of SIB (paper Fig. 3, Sec. 3.3 / 3.4).

Topology (512x512 HR, 4x SR):

    input  = concat(x_t, x_c↑)                       [B,   6, 512, 512]
    stem   : ConvBlock( 6 ->   64)          -> z_0   [B,  64, 512, 512]
    down1  : MaxPool2x2 + ConvBlock( 64->128) -> x̄_1, z_1 = x̄_1 + α1·G1(f1)  [B, 128, 256, 256]
    down2  : MaxPool2x2 + ConvBlock(128->256) -> x̄_2, z_2 = x̄_2 + α2·G2(f2)  [B, 256, 128, 128]
    down3  : MaxPool2x2 + ConvBlock(256->512) -> x̄_3, z_3 = x̄_3 + α3·G3(f3)  [B, 512,  64,  64]
    bottle : MaxPool2x2 + ConvBlock(512->1024)             -> h_t        [B,1024,  32,  32]
    up1    : Up2x(h_t) ⊕ z_3   (1024+512) -> 512
    up2    : Up2x      ⊕ z_2   ( 512+256) -> 256
    up3    : Up2x      ⊕ z_1   ( 256+128) -> 128
    up4    : Up2x      ⊕ z_0   ( 128+ 64) ->  64
    out    : Conv1x1(64 -> 3)                         -> ε_θ  [B, 3, 512, 512]

* Eq.(11)(12): the MSIB fusion is applied right after DownBlock 1..3; the fused
  feature z_s is also what goes into the skip connection and into L_feat.
* h_t (bottleneck, continuous) is returned for the token head g_θ (Eq. 5).
  With 512 inputs its grid is 32x32 = the VQ latent grid, so no resize is needed.
* Dropout 0.1 / 0.2 / 0.3 follows the legend of Fig. 3 (levels 256 / 512 / 1024 ch).

NOTE: the main text does not list per-layer details of the backbone (they are in
Supplementary Tables S5/S6, which are not part of the PDF we have). The default
configuration below reproduces the Fig. 3 topology/channel widths and lands close to
the reported 17.40M backbone parameters; see `scripts/check_model.py`.
"""
import math
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- #
# building blocks
# ----------------------------------------------------------------------------- #
def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding of the discrete diffusion step t ∈ {0,…,T-1}."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class TimeEmbedding(nn.Module):
    """t -> sinusoid(base_dim) -> Linear -> SiLU -> Linear  (“Diffusion Time” in Fig. 3)."""

    def __init__(self, base_dim: int, emb_dim: int):
        super().__init__()
        self.base_dim = base_dim
        self.mlp = nn.Sequential(nn.Linear(base_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(timestep_embedding(t, self.base_dim))


class ConvBlock(nn.Module):
    """
    [Conv3x3 -> GN -> SiLU] x n_convs, with the time embedding added after the first conv
    and optional dropout before the last conv (if n_convs > 1) / at the end (if n_convs == 1).
    """

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, n_convs: int = 2,
                 dropout: float = 0.0, groups: int = 32):
        super().__init__()
        assert n_convs >= 1
        self.n_convs = n_convs
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n_convs):
            self.convs.append(nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1))
            self.norms.append(nn.GroupNorm(min(groups, out_ch), out_ch))
        self.act = nn.SiLU()
        self.temb_proj = nn.Linear(emb_dim, out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norms[0](self.convs[0](x)))
        h = h + self.temb_proj(emb)[:, :, None, None]
        for i in range(1, self.n_convs):
            if i == self.n_convs - 1:
                h = self.dropout(h)
            h = self.act(self.norms[i](self.convs[i](h)))
        if self.n_convs == 1:
            h = self.dropout(h)
        return h


class DownBlock(nn.Module):
    """MaxPool 2x2 + ConvBlock (Eq. 11: x̄^(s) = DownBlock(z_{s-1}))."""

    def __init__(self, in_ch, out_ch, emb_dim, n_convs, dropout):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ConvBlock(in_ch, out_ch, emb_dim, n_convs, dropout)

    def forward(self, x, emb):
        return self.block(self.pool(x), emb)


class UpBlock(nn.Module):
    """UpSampling 2x2 + concat(skip) + ConvBlock."""

    def __init__(self, in_ch, skip_ch, out_ch, emb_dim, n_convs, dropout):
        super().__init__()
        self.block = ConvBlock(in_ch + skip_ch, out_ch, emb_dim, n_convs, dropout)

    def forward(self, x, skip, emb):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1), emb)


# ----------------------------------------------------------------------------- #
# U-Net
# ----------------------------------------------------------------------------- #
class SIBUNet(nn.Module):
    """
    ε_θ(x_t, x_c, t) with MSIB guidance injection.

    forward(...) returns a dict:
        eps     : predicted noise                          [B, 3, H, W]
        h_t     : bottleneck feature (for token head)     [B, 1024, H/16, W/16]
        fused   : [z_1, z_2, z_3] fused encoder features   (for L_feat)
    """

    def __init__(
        self,
        in_channels: int = 6,                       # x_t (3) ⊕ bicubic-upsampled LR x_c (3)
        out_channels: int = 3,
        channels: Sequence[int] = (64, 128, 256, 512, 1024),
        enc_convs: Sequence[int] = (2, 2, 2, 1, 1),  # convs per ConvBlock: stem, down1..3, bottleneck
        # (double conv on the cheap high-res levels, single conv on the 512/1024 levels → ≈17.4M)
        dec_convs: Sequence[int] = (1, 1, 2, 2),     # convs per ConvBlock: up1..up4 (symmetric to encoder)
        dropouts: Sequence[float] = (0.0, 0.0, 0.1, 0.2, 0.3),  # per encoder level (Fig. 3 legend)
        time_base_dim: int = 64,
        time_emb_dim: int = 256,
        guide_channels: Sequence[int] = (64, 128, 256),  # VGG relu1_2 / relu2_2 / relu3_3 channels
    ):
        super().__init__()
        assert len(channels) == 5 and len(enc_convs) == 5 and len(dec_convs) == 4
        c0, c1, c2, c3, c4 = channels
        self.channels = tuple(channels)
        self.time_embed = TimeEmbedding(time_base_dim, time_emb_dim)

        # encoder
        self.stem = ConvBlock(in_channels, c0, time_emb_dim, enc_convs[0], dropouts[0])
        self.down1 = DownBlock(c0, c1, time_emb_dim, enc_convs[1], dropouts[1])
        self.down2 = DownBlock(c1, c2, time_emb_dim, enc_convs[2], dropouts[2])
        self.down3 = DownBlock(c2, c3, time_emb_dim, enc_convs[3], dropouts[3])
        self.bottleneck = DownBlock(c3, c4, time_emb_dim, enc_convs[4], dropouts[4])

        # decoder
        self.up1 = UpBlock(c4, c3, c3, time_emb_dim, dec_convs[0], dropouts[3])
        self.up2 = UpBlock(c3, c2, c2, time_emb_dim, dec_convs[1], dropouts[2])
        self.up3 = UpBlock(c2, c1, c1, time_emb_dim, dec_convs[2], dropouts[1])
        self.up4 = UpBlock(c1, c0, c0, time_emb_dim, dec_convs[3], dropouts[0])
        self.out = nn.Conv2d(c0, out_channels, 1)

        # ---- MSIB fusion path (Eq. 12): G^(s) 1x1 conv + zero-init scalar α^(s) ----
        fused_ch = (c1, c2, c3)
        self.guide_proj = nn.ModuleList(
            [nn.Conv2d(gc, fc, kernel_size=1) for gc, fc in zip(guide_channels, fused_ch)]
        )  # nonzero random init (PyTorch default), Supp. Sec. 1.2
        # α^(s): learnable scalars, zero-init, no sigmoid/softmax constraint
        self.alpha = nn.Parameter(torch.zeros(len(fused_ch)))

    # ------------------------------------------------------------------ #
    @property
    def bottleneck_channels(self) -> int:
        return self.channels[-1]

    @property
    def fused_channels(self) -> List[int]:
        return list(self.channels[1:4])

    def _fuse(self, s: int, x_bar: torch.Tensor, guides: List[torch.Tensor]) -> torch.Tensor:
        """z_s = x̄^(s) + α^(s) · G^(s)(resize(f_guide^(s)))."""
        g = guides[s]
        if g.shape[-2:] != x_bar.shape[-2:]:
            g = F.interpolate(g, size=x_bar.shape[-2:], mode="bilinear", align_corners=False)
        return x_bar + self.alpha[s] * self.guide_proj[s](g)

    def forward(self, x_t: torch.Tensor, x_c: torch.Tensor, t: torch.Tensor,
                guides: List[torch.Tensor]) -> dict:
        """
        x_t    : noisy HR state in [-1,1]-space          [B,3,H,W]
        x_c    : bicubic-upsampled LR in [-1,1]-space      [B,3,H,W]
        t      : integer timesteps                         [B]
        guides : LR-VGG features [f1, f2, f3] (relu1_2/2_2/3_3 of x_c↑)
        """
        emb = self.time_embed(t)
        z0 = self.stem(torch.cat([x_t, x_c], dim=1), emb)
        z1 = self._fuse(0, self.down1(z0, emb), guides)
        z2 = self._fuse(1, self.down2(z1, emb), guides)
        z3 = self._fuse(2, self.down3(z2, emb), guides)
        h_t = self.bottleneck(z3, emb)

        d = self.up1(h_t, z3, emb)
        d = self.up2(d, z2, emb)
        d = self.up3(d, z1, emb)
        d = self.up4(d, z0, emb)
        eps = self.out(d)
        return {"eps": eps, "h_t": h_t, "fused": [z1, z2, z3]}
