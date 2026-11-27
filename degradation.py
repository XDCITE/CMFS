"""
Real-ESRGAN second-order degradation (paper Sec. 4.1: "LR–HR training pairs are synthesized
using the Real-ESRGAN degradation pipeline [10]").

Mirrors BasicSR's RealESRGANDataset (kernel sampling, CPU, per sample) +
RealESRGANModel.feed_data (degradation, GPU, per batch), with the official default options
(options/train_realesrgan_x4plus.yml).  Requires `pip install basicsr`.

    sampler  = RealESRGANKernelSampler()            # inside Dataset.__getitem__
    degrader = RealESRGANDegrader(scale=4).cuda()   # in the training loop
    lr = degrader(hr, k1, k2, sinc)                 # hr [B,3,512,512] in [0,1] -> lr [B,3,128,128]
"""
import math
import random
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RealESRGANOptions:
    # ---- first degradation ----
    blur_kernel_size: int = 21
    kernel_list: List[str] = field(default_factory=lambda: ["iso", "aniso", "generalized_iso", "generalized_aniso", "plateau_iso", "plateau_aniso"])
    kernel_prob: List[float] = field(default_factory=lambda: [0.45, 0.25, 0.12, 0.03, 0.12, 0.03])
    sinc_prob: float = 0.1
    blur_sigma: List[float] = field(default_factory=lambda: [0.2, 3.0])
    betag_range: List[float] = field(default_factory=lambda: [0.5, 4.0])
    betap_range: List[float] = field(default_factory=lambda: [1.0, 2.0])
    resize_prob: List[float] = field(default_factory=lambda: [0.2, 0.7, 0.1])   # up, down, keep
    resize_range: List[float] = field(default_factory=lambda: [0.15, 1.5])
    gaussian_noise_prob: float = 0.5
    noise_range: List[float] = field(default_factory=lambda: [1.0, 30.0])
    poisson_scale_range: List[float] = field(default_factory=lambda: [0.05, 3.0])
    gray_noise_prob: float = 0.4
    jpeg_range: List[float] = field(default_factory=lambda: [30.0, 95.0])
    # ---- second degradation ----
    second_blur_prob: float = 0.8
    blur_kernel_size2: int = 21
    kernel_list2: List[str] = field(default_factory=lambda: ["iso", "aniso", "generalized_iso", "generalized_aniso", "plateau_iso", "plateau_aniso"])
    kernel_prob2: List[float] = field(default_factory=lambda: [0.45, 0.25, 0.12, 0.03, 0.12, 0.03])
    sinc_prob2: float = 0.1
    blur_sigma2: List[float] = field(default_factory=lambda: [0.2, 1.5])
    betag_range2: List[float] = field(default_factory=lambda: [0.5, 4.0])
    betap_range2: List[float] = field(default_factory=lambda: [1.0, 2.0])
    resize_prob2: List[float] = field(default_factory=lambda: [0.3, 0.4, 0.3])
    resize_range2: List[float] = field(default_factory=lambda: [0.3, 1.2])
    gaussian_noise_prob2: float = 0.5
    noise_range2: List[float] = field(default_factory=lambda: [1.0, 25.0])
    poisson_scale_range2: List[float] = field(default_factory=lambda: [0.05, 2.5])
    gray_noise_prob2: float = 0.4
    jpeg_range2: List[float] = field(default_factory=lambda: [30.0, 95.0])
    final_sinc_prob: float = 0.8


class RealESRGANKernelSampler:
    """Per-sample blur / sinc kernels (CPU). Returns (kernel1, kernel2, sinc_kernel) as float tensors [21,21]."""

    def __init__(self, opt: RealESRGANOptions = RealESRGANOptions()):
        self.opt = opt
        self.kernel_range = [2 * v + 1 for v in range(3, 11)]       # 7 … 21
        pulse = torch.zeros(21, 21).float()
        pulse[10, 10] = 1
        self.pulse = pulse

    def _kernel(self, size, sinc_prob, klist, kprob, sigma, betag, betap):
        from basicsr.data.degradations import circular_lowpass_kernel, random_mixed_kernels
        k = random.choice(self.kernel_range)
        if np.random.uniform() < sinc_prob:
            omega_c = np.random.uniform(np.pi / 3, np.pi) if k < 13 else np.random.uniform(np.pi / 5, np.pi)
            kernel = circular_lowpass_kernel(omega_c, k, pad_to=False)
        else:
            kernel = random_mixed_kernels(klist, kprob, k, sigma, sigma, [-math.pi, math.pi], betag, betap, noise_range=None)
        pad = (size - k) // 2
        return torch.FloatTensor(np.pad(kernel, ((pad, pad), (pad, pad))))

    def __call__(self):
        from basicsr.data.degradations import circular_lowpass_kernel
        o = self.opt
        k1 = self._kernel(o.blur_kernel_size, o.sinc_prob, o.kernel_list, o.kernel_prob,
                          o.blur_sigma, o.betag_range, o.betap_range)
        k2 = self._kernel(o.blur_kernel_size2, o.sinc_prob2, o.kernel_list2, o.kernel_prob2,
                          o.blur_sigma2, o.betag_range2, o.betap_range2)
        if np.random.uniform() < o.final_sinc_prob:
            k = random.choice(self.kernel_range)
            sinc = torch.FloatTensor(circular_lowpass_kernel(np.random.uniform(np.pi / 3, np.pi), k, pad_to=21))
        else:
            sinc = self.pulse.clone()
        return k1, k2, sinc


class RealESRGANDegrader(nn.Module):
    """
    Batch GPU degradation: HR [B,3,H,W] in [0,1] -> LR [B,3,H/scale,W/scale] in [0,1] (8-bit quantized).
    As in Real-ESRGAN x4plus, the LR is synthesized from the unsharp-masked HR; the caller keeps the
    original HR as the training target (Supp. Sec. 9.1: "unsharp masking only during LR synthesis").
    """

    def __init__(self, scale: int = 4, opt: RealESRGANOptions = RealESRGANOptions(), usm: bool = True):
        super().__init__()
        from basicsr.utils import DiffJPEG
        from basicsr.utils.img_process_util import USMSharp
        self.scale, self.opt = scale, opt
        self.jpeger = DiffJPEG(differentiable=False)
        self.usm = USMSharp() if usm else None

    def _resize(self, x, prob, rng):
        mode = random.choices(["up", "down", "keep"], prob)[0]
        s = np.random.uniform(1, rng[1]) if mode == "up" else (np.random.uniform(rng[0], 1) if mode == "down" else 1)
        return F.interpolate(x, scale_factor=s, mode=random.choice(["area", "bilinear", "bicubic"]))

    def _noise(self, x, g_prob, n_rng, p_rng, gray_prob):
        from basicsr.data.degradations import random_add_gaussian_noise_pt, random_add_poisson_noise_pt
        if np.random.uniform() < g_prob:
            return random_add_gaussian_noise_pt(x, sigma_range=n_rng, clip=True, rounds=False, gray_prob=gray_prob)
        return random_add_poisson_noise_pt(x, scale_range=p_rng, gray_prob=gray_prob, clip=True, rounds=False)

    def _jpeg(self, x, rng):
        q = x.new_zeros(x.size(0)).uniform_(*rng)
        return self.jpeger(torch.clamp(x, 0, 1), quality=q)

    @torch.no_grad()
    def forward(self, hr, k1, k2, sinc):
        from basicsr.utils.img_process_util import filter2D
        o = self.opt
        H, W = hr.shape[-2:]
        src = self.usm(hr) if self.usm is not None else hr     # USM only for LR synthesis
        # ---- first order ----
        x = filter2D(src, k1)
        x = self._resize(x, o.resize_prob, o.resize_range)
        x = self._noise(x, o.gaussian_noise_prob, o.noise_range, o.poisson_scale_range, o.gray_noise_prob)
        x = self._jpeg(x, o.jpeg_range)
        # ---- second order ----
        if np.random.uniform() < o.second_blur_prob:
            x = filter2D(x, k2)
        mode = random.choices(["up", "down", "keep"], o.resize_prob2)[0]
        s = np.random.uniform(1, o.resize_range2[1]) if mode == "up" else (
            np.random.uniform(o.resize_range2[0], 1) if mode == "down" else 1)
        x = F.interpolate(x, size=(int(H / self.scale * s), int(W / self.scale * s)),
                          mode=random.choice(["area", "bilinear", "bicubic"]))
        x = self._noise(x, o.gaussian_noise_prob2, o.noise_range2, o.poisson_scale_range2, o.gray_noise_prob2)
        # ---- final: [resize back + sinc] and JPEG in random order ----
        size = (H // self.scale, W // self.scale)
        if np.random.uniform() < 0.5:
            x = F.interpolate(x, size=size, mode=random.choice(["area", "bilinear", "bicubic"]))
            x = filter2D(x, sinc)
            x = self._jpeg(x, o.jpeg_range2)
        else:
            x = self._jpeg(x, o.jpeg_range2)
            x = F.interpolate(x, size=size, mode=random.choice(["area", "bilinear", "bicubic"]))
            x = filter2D(x, sinc)
        return (torch.clamp(x * 255.0, 0, 255).round() / 255.0).contiguous()
