# CMFS

**Codebook-Guided Representation Learning with Multiscale Feature Alignment for Diffusion-Based Image Super-Resolution**

This repository contains an implementation of CMFS for 4× image super-resolution. It combines a conditional diffusion U-Net with a structured VQ-VAE prior and multi-scale VGG feature guidance. The implementation follows the paper's design and settings where available; some details not specified in the paper are implementation choices documented in `config.py`. Full training and evaluation have not yet been completed for this snapshot.

## Method

During training, a frozen VQ-VAE produces soft structural-token targets from the high-resolution (HR) image. A U-Net bottleneck head predicts token distributions and is trained with a timestep-weighted symmetric KL loss. Multi-scale VGG-19 features extracted from the upsampled low-resolution (LR) image guide the U-Net during training and inference; HR features provide an additional training-only alignment target. The overall objective combines diffusion, token-alignment, and feature-alignment losses.

At inference, the training-only VQ-VAE, token head, and HR feature-alignment branches are omitted. The model uses LR guidance and 20 deterministic DDIM steps by default.

## Dataset

The prepared dataset is available on [Google Drive](https://drive.google.com/drive/folders/1wdFYWqMqUk5F2ukpTIlH-90HSm13ZoBV?usp=sharing). It contains 1,100 reference images spanning indoor and outdoor scenes, natural textures, text-rich regions, and low-light scenes, split into sets of 1,000 and 100 images. LR–HR pairs are synthesized with a Real-ESRGAN degradation pipeline; LR images are resized to 128 × 128 and HR images to 512 × 512 pixels.

## Code structure

| Path | Purpose |
| --- | --- |
| `config.py` | Model, data, and training settings |
| `model/` | Diffusion U-Net, VGG feature guidance, and token prediction head |
| `vqvae/` | VQ-VAE encoder, decoder, and EMA vector quantizer |
| `diffusion.py`, `losses.py` | Diffusion training, losses, and DDIM sampling |
| `data.py`, `degradation.py` | Image datasets and Real-ESRGAN degradation |
| `train_vqvae.py`, `train.py` | VQ-VAE and diffusion training |
| `main.py` | Training, inference, evaluation, and parameter-check entry points |
| `metrics.py` | PSNR, SSIM, and LPIPS metrics |
| `scripts/check_model.py` | Model shape, parameter, and forward/backward checks |

## Setup

Install PyTorch, torchvision, Pillow, TensorBoard, and LPIPS in an environment compatible with your hardware. BasicSR is needed for online Real-ESRGAN degradation. The repository does not pin dependency versions. Checkpoints and pretrained weights are not included; configure VGG-19 weights and paths in `config.py` as appropriate for your environment.

```bash
pip install torch torchvision pillow tensorboard lpips basicsr
```

## Usage

Paths below are examples and must be replaced with your own datasets and checkpoints. The default VQ-VAE checkpoint is `checkpoints/vqvae_k1024_d256.pth`.

```bash
# Inspect model shapes and parameter counts using random weights.
python main.py params

# Stage 0: pretrain and adapt the VQ-VAE prior.
python train_vqvae.py --stage pretrain --data /data/OpenImages --out checkpoints/vq_pretrain.pth
python train_vqvae.py --stage adapt --data /data/DIV2K_train_HR /data/Flickr2K_HR \
  --init checkpoints/vq_pretrain.pth --out checkpoints/vqvae_k1024_d256.pth

# Stage 1: train the diffusion model (example: eight GPUs).
torchrun --nproc_per_node 8 main.py train --seed 42 \
  --hr_dirs /data/DIV2K_HR /data/Flickr2K_HR \
  --val_lr /data/RealSR_val/LR --val_hr /data/RealSR_val/HR

# Super-resolve an LR image directory using a trained checkpoint.
python main.py infer --ckpt experiments/sib_seed42/ckpt/last.pt --input LR/ --output SR/

# Evaluate paired images; use --color rgb for RGB metrics.
python main.py test --ckpt experiments/sib_seed42/ckpt/last.pt --lr_dir LR/ --hr_dir HR/
```

The default diffusion training configuration uses 500,000 updates, a total batch size of 64, and Adam with a learning rate of 1e-4. VQ-VAE training durations and other parameters not specified in the paper are configurable assumptions; see `config.py` before training. Datasets, weights, and checkpoints must be supplied separately.

## Background

The diffusion backbone is inspired by [Image Super-Resolution via Iterative Refinement (SR3)](https://arxiv.org/abs/2104.07636).
