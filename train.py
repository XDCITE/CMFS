"""
Stage 1: SIB diffusion training (paper Sec. 4.2 "Training Configuration").

  * 500,000 optimization updates, iteration-based
  * total batch 64 = 8 GPUs x 8 (torchrun DDP)
  * Adam, lr 1e-4, betas (0.9, 0.999), eps 1e-8, no weight decay, no AMSGrad (Supp. Table S1)
  * constant learning rate, no warm-up (no schedule is listed in Supp. Table S1)
  * global L2 gradient clipping after backward, before the optimizer step (Supp. Sec. 10.2; threshold = ours)
  * no EMA of the denoiser; the final-update checkpoint is the evaluated model
  * uniform independent timestep per sample, plain ε-MSE without SNR weighting (Supp. Table S1)
  * seeds 42 / 123 / 3407
  * only the trainable modules are optimized: U-Net (+G, α), token head g_θ, MSIB projections P

    torchrun --nproc_per_node 8 main.py train --seed 42 --hr_dirs ...
"""
import copy
import os
import time

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import SIBConfig
from data import SRPairedEvalDataset, SRTrainDataset, upsample_lr
from diffusion import SIBDiffusion
from utils import (ema_update, init_distributed, is_main, load_checkpoint, reduce_mean, save_checkpoint,
                   seed_everything, unwrap)


class SIBTrainer:
    def __init__(self, cfg: SIBConfig, resume: str = None):
        self.cfg = cfg
        tc = cfg.train
        self.rank, self.world, local_rank = init_distributed()
        self.device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
        seed_everything(tc.seed, self.rank)

        # ---------------- model ----------------
        model = SIBDiffusion(cfg).to(self.device)
        self.optimizer = torch.optim.Adam(model.trainable_parameters(), lr=tc.lr, betas=tc.betas, eps=tc.adam_eps,
                                          weight_decay=tc.weight_decay, amsgrad=tc.amsgrad)
        if tc.lr_schedule != "constant":
            raise ValueError("the paper uses a constant learning rate (Supp. Table S1)")
        self.scaler = torch.amp.GradScaler("cuda", enabled=tc.mixed_precision and torch.cuda.is_available())
        self.ema = copy.deepcopy(model.unet).eval().requires_grad_(False) if tc.ema_decay else None
        self.model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if self.world > 1 else model
        self.start_iter = load_checkpoint(resume, self.model, self.optimizer, self.device) if resume else 0

        # ---------------- data ----------------
        dc = cfg.data
        assert tc.total_batch_size % self.world == 0
        self.per_gpu_bs = tc.total_batch_size // self.world
        train_set = SRTrainDataset(dc.train_hr_dirs, dc.train_lr_dirs, dc.hr_size, dc.scale)
        self.online_degradation = train_set.online
        if self.online_degradation:
            from degradation import RealESRGANDegrader
            self.degrader = RealESRGANDegrader(dc.scale, usm=dc.usm_before_degradation).to(self.device)
        self.sampler = DistributedSampler(train_set, shuffle=True, drop_last=True) if self.world > 1 else None
        self.loader = DataLoader(train_set, batch_size=self.per_gpu_bs, shuffle=self.sampler is None,
                                 sampler=self.sampler, num_workers=dc.num_workers, pin_memory=True, drop_last=True,
                                 persistent_workers=dc.num_workers > 0)
        self.val_set = SRPairedEvalDataset(dc.val_lr_dir, dc.val_hr_dir, dc.lr_size, dc.scale) if dc.val_lr_dir else None

        self.writer = None
        if is_main(self.rank):
            from torch.utils.tensorboard import SummaryWriter
            os.makedirs(tc.out_dir, exist_ok=True)
            self.writer = SummaryWriter(os.path.join(tc.out_dir, "logs"))

    # ------------------------------------------------------------------ #
    def _infinite_batches(self):
        epoch = 0
        while True:
            if self.sampler is not None:
                self.sampler.set_epoch(epoch)
            for batch in self.loader:
                yield batch
            epoch += 1

    def _prepare(self, batch):
        hr = batch["hr"].to(self.device, non_blocking=True)
        if self.online_degradation:
            lr = self.degrader(hr, batch["kernel1"].to(self.device), batch["kernel2"].to(self.device),
                               batch["sinc_kernel"].to(self.device))
        else:
            lr = batch["lr"].to(self.device, non_blocking=True)
        return hr, upsample_lr(lr, hr.shape[-2:])        # x_0, x_c↑  (both in [0,1])

    # ------------------------------------------------------------------ #
    def train(self):
        tc = self.cfg.train
        self.model.train()
        batches = self._infinite_batches()
        t0 = time.time()
        for it in range(self.start_iter, tc.total_iters):
            hr, lr_up = self._prepare(next(batches))
            with torch.autocast(device_type=self.device.type, enabled=tc.mixed_precision):
                losses = self.model(hr, lr_up)       # token-loss branch forces FP32 internally

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(losses["loss"]).backward()
            if tc.grad_clip:
                self.scaler.unscale_(self.optimizer)
                losses["grad_norm"] = torch.nn.utils.clip_grad_norm_(
                    unwrap(self.model).trainable_parameters(), tc.grad_clip).detach()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.ema is not None:
                ema_update(self.ema, unwrap(self.model).unet, tc.ema_decay)

            if (it + 1) % tc.log_every == 0:
                logs = {k: reduce_mean(v.detach(), self.world).item() for k, v in losses.items()}
                if is_main(self.rank):
                    alpha = [round(a, 4) for a in unwrap(self.model).unet.alpha.detach().tolist()]
                    print(f"[{it + 1:>7d}/{tc.total_iters}] " + " ".join(f"{k}={v:.4f}" for k, v in logs.items())
                          + f" α={alpha} ({time.time() - t0:.0f}s)")
                    for k, v in logs.items():
                        self.writer.add_scalar(f"train/{k}", v, it + 1)

            if is_main(self.rank) and (it + 1) % tc.save_every == 0:
                save_checkpoint(os.path.join(tc.out_dir, "ckpt", f"iter_{it + 1:07d}.pt"), self.model,
                                self.optimizer, it + 1, self.cfg.to_dict(), self.ema)
                save_checkpoint(os.path.join(tc.out_dir, "ckpt", "last.pt"), self.model,
                                self.optimizer, it + 1, self.cfg.to_dict(), self.ema)
                if self.val_set is not None:
                    self.validate(it + 1)

    @torch.no_grad()
    def validate(self, it, max_images: int = 100):
        """
        Held-out RealSR 4x validation split. The 125K validation comparisons use RGB PSNR / RGB SSIM / LPIPS
        without border cropping (Supp. Sec. 1); sampling seed 42+i per image.
        """
        from metrics import MetricTracker
        model = unwrap(self.model)
        model.eval()
        tracker = MetricTracker(self.device, color="rgb")
        for i in range(min(len(self.val_set), max_images)):
            s = self.val_set[i]
            hr = s["hr"][None].to(self.device)
            lr_up = upsample_lr(s["lr"][None].to(self.device), hr.shape[-2:])
            g = torch.Generator(device=self.device).manual_seed(42 + i)
            tracker.update(model.sample(lr_up, generator=g), hr)
        res = tracker.summary()
        print(f"[val @ {it}] " + " ".join(f"{k}={v:.4f}" for k, v in res.items()))
        for k, v in res.items():
            self.writer.add_scalar(f"val/{k}", v, it)
        model.train()
