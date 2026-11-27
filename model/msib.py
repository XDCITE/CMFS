"""
Multi-Scale Information Bottleneck (MSIB) module — paper Sec. 3.4, Fig. 3, Eqs. (9)–(13).

Two VGG-19 feature sets with different roles:
  * LR branch  f_guide^(s) = Φ_VGG(x_c↑)  → guidance, injected into the U-Net (train + inference)
  * HR branch  y^(s)       = Φ_VGG(x_0)   → targets of L_feat (training only, stop-gradient)

The fusion  z_s = x̄^(s) + α^(s)·G^(s)(f_guide^(s))  lives inside the U-Net (model/unet.py);
this file provides the frozen extractor and the training-only alignment projections P^(s).
"""
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# index of each ReLU inside torchvision vgg19().features
_VGG19_RELU_IDX = {
    "relu1_1": 1, "relu1_2": 3,
    "relu2_1": 6, "relu2_2": 8,
    "relu3_1": 11, "relu3_2": 13, "relu3_3": 15, "relu3_4": 17,
    "relu4_1": 20, "relu4_2": 22, "relu4_3": 24, "relu4_4": 26,
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VGG19FeatureExtractor(nn.Module):
    """
    Frozen ImageNet VGG-19 prefix up to the deepest requested layer
    (relu3_3 → features[:16], 1.74M params, matching Supp. Table S6).

    Input: RGB in [0, 1] (bicubic-upsampled LR, or HR). Normalized with ImageNet statistics.
    Output: list of feature maps, e.g. [B,64,H,W], [B,128,H/2,W/2], [B,256,H/4,W/4].
    """

    def __init__(self, layers: Sequence[str] = ("relu1_2", "relu2_2", "relu3_3"),
                 weights: Optional[str] = "IMAGENET1K_V1"):
        super().__init__()
        from torchvision.models import vgg19

        if weights is None:
            vgg = vgg19(weights=None)                    # debug / shape checking only
        elif weights.endswith((".pth", ".pt")):
            vgg = vgg19(weights=None)
            vgg.load_state_dict(torch.load(weights, map_location="cpu"))
        else:
            from torchvision.models import VGG19_Weights
            vgg = vgg19(weights=getattr(VGG19_Weights, weights))

        self.tap_idx = [_VGG19_RELU_IDX[l] for l in layers]
        self.features = vgg.features[: max(self.tap_idx) + 1]
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        # always stay in eval mode (frozen)
        return super().train(False)

    @torch.no_grad()
    def forward(self, x01: torch.Tensor) -> List[torch.Tensor]:
        x = (x01 - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.tap_idx:
                feats.append(x)
        return feats


class MSIBAlignment(nn.Module):
    """
    Training-only projections P^(s) (1x1 conv) and the feature-alignment loss, Eq. (13):

        L_feat = Σ_s (1/N_s) ‖ P^(s)(z_s) − ỹ^(s) ‖²₂

    ỹ^(s) = y^(s) bilinearly resized to the spatial size of z_s; N_s = C·H·W of one sample
    (i.e. element-wise MSE per scale), summed over scales. Weighted by η outside.
    """

    def __init__(self, fused_channels: Sequence[int] = (128, 256, 512),
                 vgg_channels: Sequence[int] = (64, 128, 256)):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(fc, vc, 1) for fc, vc in zip(fused_channels, vgg_channels)])

    def forward(self, fused: List[torch.Tensor], hr_targets: List[torch.Tensor]) -> torch.Tensor:
        loss = fused[0].new_zeros(())
        for P, z, y in zip(self.proj, fused, hr_targets):
            y = y.detach()                                   # stop-gradient on targets
            if y.shape[-2:] != z.shape[-2:]:
                y = F.interpolate(y, size=z.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss + F.mse_loss(P(z), y, reduction="mean")   # mean over B·C·H·W == batch-mean of per-sample 1/N_s
        return loss
