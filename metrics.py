"""
Evaluation metrics — paper Sec. 4.2 "Metrics" + Supp. Sec. 1 / 8.2 / 9.1:
  * main paired benchmarks : PSNR / SSIM on the BT.601 limited-range Y channel, LPIPS on RGB
  * 125K validation comparisons, self-collected, DIV2K/DTD : RGB PSNR / RGB SSIM / LPIPS
  * no additional border crop; SSIM 11x11 Gaussian σ=1.5, K1=0.01, K2=0.03, population covariance,
    valid-window averaging, channel-wise averaging for RGB
  * LPIPS: calibrated AlexNet v0.1, inputs in [-1,1]
  No-reference metrics (MUSIQ / MANIQA / LIQE / CLIP-IQA) can be computed with `pyiqa`.
All inputs: tensors [B,3,H,W] in [0,1].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rgb_to_y(img01: torch.Tensor) -> torch.Tensor:
    """Y in [0,255]-scale / 255, same as BasicSR `rgb2ycbcr(..., y_only=True)`."""
    w = img01.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return ((img01 * w).sum(1, keepdim=True) + 16.0) / 255.0


def _crop(x, border):
    return x[..., border:-border, border:-border] if border > 0 else x


def psnr_y(sr: torch.Tensor, hr: torch.Tensor, crop_border: int = 0) -> torch.Tensor:
    """Per-image PSNR on Y, 8-bit quantized as in standard SR evaluation. Returns [B]."""
    sr = _crop(rgb_to_y((sr * 255).round() / 255), crop_border) * 255
    hr = _crop(rgb_to_y((hr * 255).round() / 255), crop_border) * 255
    mse = ((sr - hr) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return 10 * torch.log10(255.0 ** 2 / mse)


def _gaussian_window(size=11, sigma=1.5, device="cpu"):
    g = torch.arange(size, dtype=torch.float64, device=device) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, size, size)


def _ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x, y in [0,255], [B,C,H,W]; per-channel SSIM maps averaged over valid windows and channels -> [B]."""
    x, y = x.double(), y.double()
    C = x.shape[1]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    w = _gaussian_window(device=x.device).expand(C, 1, 11, 11).contiguous()
    conv = lambda a: F.conv2d(a, w, groups=C)
    mu_x, mu_y = conv(x), conv(y)
    sxx = conv(x * x) - mu_x ** 2
    syy = conv(y * y) - mu_y ** 2
    sxy = conv(x * y) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return ssim_map.mean(dim=(1, 2, 3)).float()


def _q8(img01):
    return (img01.clamp(0, 1) * 255).round() / 255


def ssim_y(sr: torch.Tensor, hr: torch.Tensor, crop_border: int = 0) -> torch.Tensor:
    """Per-image SSIM on Y. Returns [B]."""
    return _ssim(_crop(rgb_to_y(_q8(sr)), crop_border) * 255, _crop(rgb_to_y(_q8(hr)), crop_border) * 255)


def psnr_rgb(sr: torch.Tensor, hr: torch.Tensor, crop_border: int = 0) -> torch.Tensor:
    sr, hr = _crop(_q8(sr), crop_border) * 255, _crop(_q8(hr), crop_border) * 255
    mse = ((sr - hr) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return 10 * torch.log10(255.0 ** 2 / mse)


def ssim_rgb(sr: torch.Tensor, hr: torch.Tensor, crop_border: int = 0) -> torch.Tensor:
    return _ssim(_crop(_q8(sr), crop_border) * 255, _crop(_q8(hr), crop_border) * 255)


class LPIPSMetric(nn.Module):
    """LPIPS on RGB (pip install lpips): calibrated AlexNet v0.1 (Supp. Sec. 8.2 / 9.1 / 11)."""

    def __init__(self, net: str = "alex"):
        super().__init__()
        import lpips
        self.fn = lpips.LPIPS(net=net, version="0.1", verbose=False).eval()
        for p in self.fn.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, sr, hr):
        return self.fn(sr * 2 - 1, hr * 2 - 1).view(-1)


class MetricTracker:
    """Accumulates per-image PSNR / SSIM (Y or RGB) and RGB LPIPS; reports image means."""

    def __init__(self, device, use_lpips: bool = True, color: str = "y"):
        assert color in ("y", "rgb")
        self.color = color
        self.lpips = None
        if use_lpips:
            try:
                self.lpips = LPIPSMetric().to(device)
            except ImportError:
                print("[metrics] `lpips` not installed — LPIPS skipped (pip install lpips)")
        self.reset()

    def reset(self):
        c = self.color
        self.vals = {f"psnr_{c}": [], f"ssim_{c}": [], "lpips": []}

    @torch.no_grad()
    def update(self, sr, hr):
        c = self.color
        p, q = (psnr_y, ssim_y) if c == "y" else (psnr_rgb, ssim_rgb)
        self.vals[f"psnr_{c}"] += p(sr, hr).tolist()
        self.vals[f"ssim_{c}"] += q(sr, hr).tolist()
        if self.lpips is not None:
            self.vals["lpips"] += self.lpips(sr, hr).tolist()

    def summary(self):
        return {k: (sum(v) / len(v) if v else float("nan")) for k, v in self.vals.items()}
