"""
Datasets — paper Sec. 4.1 / 4.2.

Training : HR 512x512 crops from the training collection; LR 128x128 synthesized with the
           Real-ESRGAN pipeline. Two modes:
             (a) online  : dataset returns HR + Real-ESRGAN kernels, LR is made on GPU (degradation.py)
             (b) offline : pre-synthesized LR images with identical file names (aligned crops)
Evaluation (DRealSR / RealSR / val split): 128x128 LR center crop -> 512x512 HR center crop.

Every sample is a dict with tensors in [0,1].  The bicubic 4x upsampling of the LR (x_c↑) is
done on GPU in the trainer (`upsample_lr`).
"""
import os
import random
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def list_images(root: str) -> List[str]:
    out = []
    for dp, _, fns in os.walk(root):
        out += [os.path.join(dp, f) for f in fns if f.lower().endswith(IMG_EXT)]
    return sorted(out)


def load_rgb(path: str) -> torch.Tensor:
    return TF.to_tensor(Image.open(path).convert("RGB"))     # [3,H,W] in [0,1]


def augment(*imgs: torch.Tensor):
    """Random horizontal flip + rot90 (applied identically to every tensor)."""
    hflip, rot = random.random() < 0.5, random.randint(0, 3)
    out = []
    for x in imgs:
        if hflip:
            x = torch.flip(x, dims=[2])
        if rot:
            x = torch.rot90(x, rot, dims=[1, 2])
        out.append(x.contiguous())
    return out


def upsample_lr(lr: torch.Tensor, size) -> torch.Tensor:
    """x_c↑ : bicubic interpolation to the target resolution, clipped to [0,1] (Sec. 3.1)."""
    return F.interpolate(lr, size=size, mode="bicubic", align_corners=False).clamp(0.0, 1.0)


# ----------------------------------------------------------------------------- #
class SRTrainDataset(Dataset):
    def __init__(self, hr_dirs: Sequence[str], lr_dirs: Sequence[str] = (), hr_size: int = 512, scale: int = 4,
                 online_degradation: bool = True):
        self.hr_size, self.scale = hr_size, scale
        self.lr_size = hr_size // scale
        self.hr_paths = [p for d in hr_dirs for p in list_images(d)]
        self.lr_paths: Optional[List[str]] = None
        if lr_dirs:
            self.lr_paths = [p for d in lr_dirs for p in list_images(d)]
            assert len(self.lr_paths) == len(self.hr_paths), "offline LR/HR lists must align 1:1"
        self.online = online_degradation and self.lr_paths is None
        if self.online:
            from degradation import RealESRGANKernelSampler
            self.kernels = RealESRGANKernelSampler()

    def __len__(self):
        return len(self.hr_paths)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        hr = load_rgb(self.hr_paths[idx])
        if self.lr_paths is None:
            # pad tiny images, random 512 crop
            _, H, W = hr.shape
            if H < self.hr_size or W < self.hr_size:
                hr = F.pad(hr[None], (0, max(0, self.hr_size - W), 0, max(0, self.hr_size - H)), mode="reflect")[0]
            _, H, W = hr.shape
            top, left = random.randint(0, H - self.hr_size), random.randint(0, W - self.hr_size)
            hr = augment(hr[:, top:top + self.hr_size, left:left + self.hr_size])[0]
            sample = {"hr": hr}
            if self.online:
                k1, k2, sinc = self.kernels()
                sample.update(kernel1=k1, kernel2=k2, sinc_kernel=sinc)
            return sample
        # offline pair: aligned random crop
        lr = load_rgb(self.lr_paths[idx])
        _, h, w = lr.shape
        top, left = random.randint(0, h - self.lr_size), random.randint(0, w - self.lr_size)
        lr = lr[:, top:top + self.lr_size, left:left + self.lr_size]
        s = self.scale
        hr = hr[:, top * s:(top + self.lr_size) * s, left * s:(left + self.lr_size) * s]
        lr, hr = augment(lr, hr)
        return {"lr": lr, "hr": hr}


class SRPairedEvalDataset(Dataset):
    """Paired benchmarks (DRealSR, RealSR, RealSR val split): 128x128 LR center crop -> 512x512."""

    def __init__(self, lr_dir: str, hr_dir: str, lr_size: Optional[int] = 128, scale: int = 4):
        self.lr_paths, self.hr_paths = list_images(lr_dir), list_images(hr_dir)
        assert len(self.lr_paths) == len(self.hr_paths)
        self.lr_size, self.scale = lr_size, scale

    def __len__(self):
        return len(self.lr_paths)

    def __getitem__(self, idx):
        lr, hr = load_rgb(self.lr_paths[idx]), load_rgb(self.hr_paths[idx])
        if self.lr_size is not None:
            lr = TF.center_crop(lr, [self.lr_size, self.lr_size])
            hr = TF.center_crop(hr, [self.lr_size * self.scale, self.lr_size * self.scale])
        return {"lr": lr, "hr": hr, "name": os.path.basename(self.lr_paths[idx]), "index": idx}


class SRUnpairedDataset(Dataset):
    """RealLR200 / RealLQ250: full LR image, no crop, no HR."""

    def __init__(self, lr_dir: str):
        self.lr_paths = list_images(lr_dir)

    def __len__(self):
        return len(self.lr_paths)

    def __getitem__(self, idx):
        return {"lr": load_rgb(self.lr_paths[idx]), "name": os.path.basename(self.lr_paths[idx]), "index": idx}
