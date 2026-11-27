"""
Entry point.

  # check shapes / parameter counts (no data, no weights)
  python main.py params

  # Stage 1 training (Full SIB; seeds 42 / 123 / 3407)
  torchrun --nproc_per_node 8 main.py train --seed 42 \
      --hr_dirs /data/DIV2K_HR /data/Flickr2K_HR ... --val_lr /data/RealSR_val/LR --val_hr /data/RealSR_val/HR

  # inference: LR folder -> SR folder (4x, 20 DDIM steps, image i uses noise seed 42+i)
  python main.py infer --ckpt experiments/sib/ckpt/last.pt --input LR_dir --output SR_dir [--center_crop 128]

  # paired evaluation (Y-PSNR / Y-SSIM / RGB-LPIPS)
  python main.py test --ckpt ... --lr_dir ... --hr_dir ...
"""
import argparse
import os

import torch

from config import get_config


def _build_for_inference(ckpt, device):
    from diffusion import SIBDiffusion
    from utils import load_checkpoint
    cfg = get_config()
    model = SIBDiffusion(cfg, with_training_branches=False).to(device)   # U-Net + LR-VGG only
    load_checkpoint(ckpt, model, map_location=device)
    return model.eval()


def cmd_params(_):
    import subprocess
    import sys
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "scripts", "check_model.py")])


def cmd_train(a):
    from train import SIBTrainer
    cfg = get_config()
    cfg.train.seed = a.seed
    if a.iters:
        cfg.train.total_iters = a.iters
    cfg.train.out_dir = a.out or f"experiments/sib_seed{a.seed}"
    cfg.data.train_hr_dirs = tuple(a.hr_dirs)
    cfg.data.train_lr_dirs = tuple(a.lr_dirs or ())
    cfg.data.val_lr_dir, cfg.data.val_hr_dir = a.val_lr or "", a.val_hr or ""
    if a.vq_ckpt:
        cfg.vq.ckpt_path = a.vq_ckpt
    SIBTrainer(cfg, resume=a.resume).train()


@torch.no_grad()
def cmd_infer(a):
    import torchvision.transforms.functional as TF
    from data import SRUnpairedDataset, upsample_lr
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_for_inference(a.ckpt, dev)
    ds = SRUnpairedDataset(a.input)
    os.makedirs(a.output, exist_ok=True)
    for i in range(len(ds)):
        s = ds[i]
        lr = s["lr"]
        if a.center_crop:
            lr = TF.center_crop(lr, [a.center_crop, a.center_crop])
        lr = lr[None].to(dev)
        lr_up = upsample_lr(lr, (lr.shape[-2] * 4, lr.shape[-1] * 4))
        g = torch.Generator(device=dev).manual_seed(42 + i)
        sr = model.sample(lr_up, generator=g)
        TF.to_pil_image(sr[0].cpu()).save(os.path.join(a.output, os.path.splitext(s["name"])[0] + ".png"))
        print(f"[{i + 1}/{len(ds)}] {s['name']}")


@torch.no_grad()
def cmd_test(a):
    from data import SRPairedEvalDataset, upsample_lr
    from metrics import MetricTracker
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_for_inference(a.ckpt, dev)
    ds = SRPairedEvalDataset(a.lr_dir, a.hr_dir, lr_size=a.center_crop)
    tracker = MetricTracker(dev, color=a.color)
    for i in range(len(ds)):
        s = ds[i]
        hr = s["hr"][None].to(dev)
        lr_up = upsample_lr(s["lr"][None].to(dev), hr.shape[-2:])
        g = torch.Generator(device=dev).manual_seed(42 + i)
        tracker.update(model.sample(lr_up, generator=g), hr)
    print(tracker.summary())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("params")

    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--iters", type=int, default=None)
    t.add_argument("--out", default=None)
    t.add_argument("--hr_dirs", nargs="+", required=True)
    t.add_argument("--lr_dirs", nargs="*", default=None)
    t.add_argument("--val_lr", default=None)
    t.add_argument("--val_hr", default=None)
    t.add_argument("--vq_ckpt", default=None)
    t.add_argument("--resume", default=None)

    f = sub.add_parser("infer")
    f.add_argument("--ckpt", required=True)
    f.add_argument("--input", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--center_crop", type=int, default=None, help="128 for DRealSR/RealSR; none for RealLR200/RealLQ250")

    e = sub.add_parser("test")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--lr_dir", required=True)
    e.add_argument("--hr_dir", required=True)
    e.add_argument("--center_crop", type=int, default=128)
    e.add_argument("--color", default="y", choices=["y", "rgb"], help="y: main benchmarks; rgb: validation/self-collected")

    a = ap.parse_args()
    {"params": cmd_params, "train": cmd_train, "infer": cmd_infer, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
