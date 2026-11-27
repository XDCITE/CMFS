"""
SIB: Structured Information Bottleneck for diffusion-based SR.

`SIBDiffusion` wraps all modules and implements
  * training  : forward(hr, lr_up) -> dict of losses   (Sec. 3.1 – 3.5, Eq. 1 – 15)
  * inference : sample(lr_up)      -> SR image in [0,1] (20-step DDIM, η=0; Sec. 4.2)

Value ranges
  hr, lr_up (API)        : [0, 1]
  diffusion space x_0,x_c: [-1, 1]
  VQ-VAE input           : [-1, 1]
  VGG-19 input           : [0, 1] then ImageNet normalization (inside the extractor)

Module roles (Full SIB only)
  trainable : unet (incl. G^(s), α^(s)), token_head g_θ, msib_align P^(s)
  frozen    : vqvae (reference codebook), vgg (LR guidance + HR targets)
  inference : unet + vgg(LR) only — build with `with_training_branches=False`, which drops the
              VQ reference, token head g_θ and alignment projections P^(s) (Supp. Table S1)
"""
from typing import List, Optional

import torch
import torch.nn as nn

from config import SIBConfig
from losses import diffusion_loss, symmetric_kl_token_loss, token_weight
from model.msib import MSIBAlignment, VGG19FeatureExtractor
from model.token_head import TokenHead
from model.unet import SIBUNet
from vqvae.vqvae import VQVAE


def to_pm1(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2.0 - 1.0


def to_01(xpm1: torch.Tensor) -> torch.Tensor:
    return (xpm1 + 1.0) * 0.5


class SIBDiffusion(nn.Module):
    def __init__(self, cfg: SIBConfig, with_training_branches: bool = True,
                 vqvae_ckpt: Optional[str] = None, load_vq: bool = True):
        """
        with_training_branches : True  → training graph (all branches, 18.80M trainable in the paper)
                                 False → inference graph (U-Net + LR-VGG, 19.31M in the paper)
        vqvae_ckpt / load_vq   : frozen VQ-VAE weights (load_vq=False → random codebook, shape checks only)
        """
        super().__init__()
        self.cfg = cfg
        self.with_training_branches = with_training_branches
        dcfg, ucfg = cfg.diffusion, cfg.unet

        # ---------------- denoiser + MSIB fusion path (G^(s), α^(s)) ----------------
        self.unet = SIBUNet(
            in_channels=ucfg.in_channels, out_channels=ucfg.out_channels, channels=ucfg.channels,
            enc_convs=ucfg.enc_convs, dec_convs=ucfg.dec_convs, dropouts=ucfg.dropouts,
            time_base_dim=ucfg.time_base_dim, time_emb_dim=ucfg.time_emb_dim,
            guide_channels=cfg.msib.vgg_channels,
        )
        # ---------------- frozen VGG-19 (LR guidance; HR targets during training) ----------------
        self.vgg = VGG19FeatureExtractor(cfg.msib.vgg_layers, cfg.msib.vgg_weights)

        # ---------------- training-only branches ----------------
        if with_training_branches:
            self.msib_align = MSIBAlignment(self.unet.fused_channels, cfg.msib.vgg_channels)      # P^(s)
            path = vqvae_ckpt if vqvae_ckpt is not None else (cfg.vq.ckpt_path if load_vq else None)
            self.vqvae = VQVAE.load_frozen(cfg.vq, path)                                         # q_VQ
            self.token_head = TokenHead(self.unet.bottleneck_channels, cfg.vq.num_embeddings)    # g_θ
        else:
            self.msib_align, self.vqvae, self.token_head = None, None, None

        # ---------------- noise schedule (Eq. 1): γ_t = ᾱ_t ----------------
        betas = torch.linspace(dcfg.beta_start, dcfg.beta_end, dcfg.num_train_timesteps, dtype=torch.float64)
        alphas_bar = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("betas", betas.float(), persistent=False)
        self.register_buffer("gammas", alphas_bar.float(), persistent=False)   # γ_t, t = 0..T-1
        self.T = dcfg.num_train_timesteps

    # ------------------------------------------------------------------ #
    def trainable_parameters(self):
        mods = [self.unet, self.token_head, self.msib_align]
        return [p for m in mods if m is not None for p in m.parameters() if p.requires_grad]

    def inference_modules(self):
        """Modules active at inference (for param counting): U-Net (incl. G, α) + LR-VGG prefix."""
        return [self.unet, self.vgg]

    @staticmethod
    def _bcast(v: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return v.view(-1, *([1] * (ref.dim() - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        """x_t = sqrt(γ_t) x_0 + sqrt(1-γ_t) ε   (Eq. 1)."""
        g = self._bcast(self.gammas[t], x0)
        return g.sqrt() * x0 + (1.0 - g).sqrt() * noise

    @torch.no_grad()
    def lr_guidance(self, lr_up01: torch.Tensor) -> List[torch.Tensor]:
        """f_guide^(s) = Φ_VGG(x_c↑)  (Eq. 9). Computed once per image; cached across DDIM steps."""
        return self.vgg(lr_up01)

    # ------------------------------------------------------------------ #
    # training
    # ------------------------------------------------------------------ #
    def forward(self, hr01: torch.Tensor, lr_up01: torch.Tensor, t: Optional[torch.Tensor] = None) -> dict:
        """
        hr01    : clean HR x_0 in [0,1]                    [B,3,512,512]
        lr_up01 : bicubic-upsampled LR x_c↑ in [0,1]        [B,3,512,512]
        returns : {'loss', 'diff', 'align', 'feat'}
        """
        if not self.with_training_branches:
            raise RuntimeError("built for inference (with_training_branches=False); use sample()")
        B = hr01.shape[0]
        x0, xc = to_pm1(hr01), to_pm1(lr_up01)
        if t is None:
            t = torch.randint(0, self.T, (B,), device=hr01.device)      # independent uniform t per sample
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)

        out = self.unet(x_t, xc, t, self.lr_guidance(lr_up01))

        # ---- L_diff (Eq. 14) ----
        l_diff = diffusion_loss(out["eps"], noise)

        # ---- L_align: structural-token distribution alignment (Sec. 3.3, Eq. 5–8) ----
        # distances, logits, log-probs and KL in FP32 with stable log-softmax (Supp. Sec. 1.1)
        with torch.autocast(device_type=x0.device.type, enabled=False):
            with torch.no_grad():
                _, log_q, _ = self.vqvae.soft_targets(x0.float(), tau=self.cfg.token.tau_q)   # [B,K,32,32]
            logits = self.token_head(out["h_t"].float(), log_q.shape[-2:])
            lam_t = token_weight(self.gammas[t], self.cfg.token.lam)
            l_align = symmetric_kl_token_loss(logits, log_q, lam_t)

        # ---- L_feat: MSIB feature alignment (Sec. 3.4, Eq. 10 & 13) ----
        with torch.no_grad():
            hr_targets = self.vgg(hr01)                                         # y^(s) = Φ_VGG(x_0)
        l_feat = self.msib_align(out["fused"], hr_targets)

        loss = l_diff + l_align + self.cfg.msib.eta * l_feat                   # Eq. 15
        return {"loss": loss, "diff": l_diff.detach(), "align": l_align.detach(), "feat": l_feat.detach()}

    # ------------------------------------------------------------------ #
    # inference: deterministic DDIM, 20 steps, η=0, no CFG
    # ------------------------------------------------------------------ #
    def ddim_timesteps(self, num_steps: Optional[int] = None) -> List[int]:
        """[999, 949, …, 49] for T=1000 and 20 steps (zero-based, Supp. Sec. 1)."""
        n = num_steps or self.cfg.diffusion.num_sample_steps
        stride = self.T // n
        return list(range(self.T - 1, -1, -stride))[:n]

    @torch.no_grad()
    def sample(self, lr_up01: torch.Tensor, num_steps: Optional[int] = None,
               x_T: Optional[torch.Tensor] = None, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        lr_up01 : bicubic-upsampled LR in [0,1]  — the only image input at inference.
        x_T     : optional initial noise (paper: image i uses seed 42+i).
        returns : SR image mapped and clipped to [0,1].
        No intermediate-sample clipping, no dynamic thresholding, no CFG (Supp. Table S1).
        """
        xc = to_pm1(lr_up01)
        guides = self.lr_guidance(lr_up01)                      # cached once
        x = x_T if x_T is not None else torch.randn(xc.shape, generator=generator, device=xc.device)
        ts = self.ddim_timesteps(num_steps)
        eta = self.cfg.diffusion.ddim_eta
        for i, t in enumerate(ts):
            tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            eps = self.unet(x, xc, tt, guides)["eps"]
            g_t = self.gammas[t]
            g_prev = self.gammas[ts[i + 1]] if i + 1 < len(ts) else torch.ones_like(g_t)   # final → clean endpoint
            x0_pred = (x - (1 - g_t).sqrt() * eps) / g_t.sqrt()
            sigma = eta * ((1 - g_prev) / (1 - g_t) * (1 - g_t / g_prev)).sqrt()
            dir_xt = (1 - g_prev - sigma ** 2).clamp_min(0).sqrt() * eps
            x = g_prev.sqrt() * x0_pred + dir_xt
            if eta > 0 and i + 1 < len(ts):
                x = x + sigma * torch.randn(x.shape, generator=generator, device=x.device)
        return to_01(x).clamp(0.0, 1.0)
