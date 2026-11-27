"""
Stage 0: VQ-VAE reference prior (paper Sec. 3.2 / 4.2; Supp. Sec. 1, 1.1, 8).

Given by the paper:
  * 0-a  pretrain on OpenImages (clean natural images)
  * 0-b  adapt on clean HR images of the DIV2K + Flickr2K *training* subsets
  * objective: L1 reconstruction + 0.5 · commitment; EMA codebook, decay 0.9; K=1024, d=256, f=16
  * RGB inputs mapped from [0,1] to [-1,1]
  * afterwards all parameters AND EMA states are frozen (`VQVAE.freeze()`)

Not reported (see config.VQTrainConfig): optimizer / LR / batch / crop / iterations.
We mirror the paper's only optimizer (Adam 1e-4, (0.9,0.999), eps 1e-8, no weight decay, constant LR)
and train on 512x512 crops, the resolution at which the prior is queried (32x32 grid).

    python train_vqvae.py --stage pretrain --data /data/OpenImages --out checkpoints/vq_pretrain.pth
    python train_vqvae.py --stage adapt --data /data/DIV2K_train_HR /data/Flickr2K_HR \
                          --init checkpoints/vq_pretrain.pth --out checkpoints/vqvae_k1024_d256.pth
"""
import argparse
import os
import random

import torch
from torch.utils.data import DataLoader, Dataset

from config import VQConfig, VQTrainConfig
from data import augment, list_images, load_rgb
from vqvae.vqvae import VQVAE


class HRCropDataset(Dataset):
    def __init__(self, roots, crop):
        self.paths = [p for r in roots for p in list_images(r)]
        self.crop = crop

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = load_rgb(self.paths[i])
        _, H, W = x.shape
        if min(H, W) < self.crop:
            x = torch.nn.functional.interpolate(x[None], size=(max(H, self.crop), max(W, self.crop)), mode="bicubic")[0].clamp(0, 1)
            _, H, W = x.shape
        t, l = random.randint(0, H - self.crop), random.randint(0, W - self.crop)
        return augment(x[:, t:t + self.crop, l:l + self.crop])[0] * 2 - 1      # VQ-VAE works in [-1,1]


def main():
    tcfg = VQTrainConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "adapt"], required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--init", default=None, help="stage-0a checkpoint (required for --stage adapt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--batch", type=int, default=tcfg.batch_size)
    ap.add_argument("--crop", type=int, default=tcfg.crop_size)
    args = ap.parse_args()
    if args.stage == "adapt" and args.init is None:
        ap.error("--stage adapt needs --init (the OpenImages-pretrained VQ-VAE)")
    iters = args.iters or (tcfg.pretrain_iters if args.stage == "pretrain" else tcfg.adapt_iters)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = VQConfig()
    model = VQVAE.from_config(cfg).to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev))   # weights + codebook + EMA states
    # codebook is an EMA buffer (decay 0.9), not optimized by Adam
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr, betas=tcfg.betas, eps=tcfg.adam_eps,
                           weight_decay=tcfg.weight_decay)
    loader = DataLoader(HRCropDataset(args.data, args.crop), batch_size=args.batch, shuffle=True,
                        num_workers=8, drop_last=True)

    it = 0
    model.train()
    while it < iters:
        for x in loader:
            losses, _, idx = model(x.to(dev))          # L1 + 0.5 · commitment
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            if tcfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()
            it += 1
            if it % 500 == 0:
                used = idx.unique().numel()
                print(f"[{args.stage} {it}/{iters}] loss={losses['loss'].item():.4f} rec={losses['rec'].item():.4f} "
                      f"commit={losses['commit'].item():.4f} codes_in_batch={used}/{cfg.num_embeddings}")
            if it >= iters:
                break
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(model.state_dict(), args.out)


if __name__ == "__main__":
    main()
