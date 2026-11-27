"""
Sanity check (no data / no pretrained weights needed):
  * parameter counts vs. paper (Sec. 4.3, Supp. Tables S5/S6)
  * tensor shapes of every SIB branch
  * one training forward/backward + one DDIM sampling pass on a small input

    python scripts/check_model.py            # 128x128 HR (fast, CPU)
    python scripts/check_model.py --size 512 # paper resolution
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config            # noqa: E402
from diffusion import SIBDiffusion       # noqa: E402


def n_params(mods):
    mods = mods if isinstance(mods, (list, tuple)) else [mods]
    return sum(p.numel() for m in mods if m is not None for p in m.parameters()) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()

    cfg = get_config()
    cfg.msib.vgg_weights = None                   # random VGG: shapes only
    m = SIBDiffusion(cfg, load_vq=False)

    unet = m.unet
    guide = sum(p.numel() for p in unet.guide_proj.parameters()) / 1e6 + unet.alpha.numel() / 1e6
    backbone = n_params(unet) - guide
    print("=== parameter counts (M) ===          ours     paper")
    print(f"diffusion backbone                  {backbone:7.3f}   17.40")
    print(f"token head g_θ                      {n_params(m.token_head):7.3f}    1.05")
    print(f"MSIB (G + α + P)                    {guide + n_params(m.msib_align):7.3f}    0.35")
    print(f"  of which LR guidance G + α        {guide:7.3f}    0.17")
    print(f"VGG-19 prefix (frozen)              {n_params(m.vgg):7.3f}    1.74")
    print(f"trainable total                     {sum(p.numel() for p in m.trainable_parameters())/1e6:7.3f}   18.80")
    inf = SIBDiffusion(cfg, with_training_branches=False)
    print(f"inference graph (U-Net + LR-VGG)    {n_params(inf):7.3f}   19.31")
    print(f"VQ-VAE (frozen, training only)      {n_params(m.vqvae):7.3f}      -")

    B, S = 2, args.size
    hr = torch.rand(B, 3, S, S)
    lr_up = torch.nn.functional.interpolate(
        torch.nn.functional.interpolate(hr, scale_factor=0.25, mode="bicubic"), size=(S, S), mode="bicubic").clamp(0, 1)

    print("\n=== shapes ===")
    with torch.no_grad():
        f = m.vgg(lr_up)
        print("LR-VGG guides     ", [tuple(x.shape) for x in f])
        o = m.unet(hr * 2 - 1, lr_up * 2 - 1, torch.tensor([0, 999]), f)
        print("eps               ", tuple(o["eps"].shape))
        print("h_t (bottleneck)  ", tuple(o["h_t"].shape))
        print("fused z1..z3      ", [tuple(z.shape) for z in o["fused"]])
        q, log_q, idx = m.vqvae.soft_targets(hr * 2 - 1, cfg.token.tau_q)
        print("q_VQ / hard idx   ", tuple(q.shape), tuple(idx.shape), "sum_k q =", float(q.sum(1).mean()))
        print("λ_t @ t=0,250,500,750,999", [round(float(0.6 * m.gammas[t].sqrt()), 6) for t in (0, 250, 500, 750, 999)],
              "(Supp. Table S22: 0.599970 0.433258 0.167352 0.034468 0.003812)")
        mu = float((0.6 * m.gammas.sqrt()).mean())
        print("mean λ_t µ        ", round(mu, 7), "µ/mean(γ)", round(mu / float(m.gammas.mean()), 7),
              "(Supp. Sec. 10.1: 0.2345433, 0.8512958)")
        print("DDIM timesteps    ", m.ddim_timesteps())

    m.train()
    losses = m(hr, lr_up)
    losses["loss"].backward()
    print("\n=== losses ===", {k: round(float(v.detach()), 4) for k, v in losses.items()})
    print("grad on α:", unet.alpha.grad, "| grad on token head:", m.token_head.proj.weight.grad.abs().sum().item() > 0)
    assert all(p.grad is None for p in m.vqvae.parameters()), "VQ-VAE must stay frozen"
    assert all(p.grad is None for p in m.vgg.parameters()), "VGG must stay frozen"

    inf.load_state_dict(m.state_dict(), strict=False)
    inf.eval()
    sr = inf.sample(lr_up, num_steps=2)
    print("sample            ", tuple(sr.shape), float(sr.min()), float(sr.max()))
    print("OK")


if __name__ == "__main__":
    main()
