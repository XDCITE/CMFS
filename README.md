# SIBSR

**Structured Information Bottleneck for Diffusion-Based Image Super-Resolution**

This repository contains the implementation of SIBSR, a diffusion-based image super-resolution method. It combines an SR3-style conditional diffusion model with multiscale VGG features and a VQ-VAE-based variational network. The supplied data loaders use paired low-resolution (LR) and high-resolution (HR) images at a 4× scale.

## Dataset

The prepared dataset is available on [Google Drive](https://drive.google.com/drive/folders/1wdFYWqMqUk5F2ukpTIlH-90HSm13ZoBV?usp=sharing). It contains 1,100 reference images spanning indoor and outdoor scenes, natural textures, text-rich regions, and low-light scenes, split into sets of 1,000 and 100 images. LR–HR pairs are synthesized with a Real-ESRGAN degradation pipeline; LR images are resized to 128 × 128 and HR images to 512 × 512 pixels.

## Repository guide

| Path | Purpose |
| --- | --- |
| `main.py` | Training and evaluation entry point and settings |
| `train.py` | Training, validation, checkpointing, and sampling |
| `diffusion.py` | Diffusion process and VQ-VAE-based variational network |
| `model/model.py` | Conditional U-Net and building blocks |
| `vqvae/` | VQ-VAE encoder, decoder, and vector quantizer |
| `vgg_guide.py` | Multiscale VGG feature extractor |
| `data.py` | Paired-image datasets and augmentation |
| `metrics.py` | Evaluation metrics |

## Environment and preparation

The code imports PyTorch, torchvision, Pillow, tqdm, scikit-image, and TensorBoard. Install compatible versions for your Python and hardware environment. No pinned dependency versions are provided in this snapshot.

Before running the code:

1. Configure the dataset paths in `data.py` for your LR and HR image directories. Images are paired by sorted filename order.
2. Supply the VGG16-BN and Inception V3 weight files and update their default paths in `vgg_guide.py` and `metrics.py`. Supply `vqvae_model.pth` for the VQ-VAE as referenced in `diffusion.py`.
3. Review the training settings and output paths in `main.py`. The VQ-VAE loader explicitly uses CUDA.

The dataset, pretrained weights, and checkpoints are not included in this repository. This snapshot contains research code and has not been validated as a turnkey training or inference release. In particular, the `-f` single-image inference path calls `setup_and_infer`, which is not defined in the supplied trainer; it requires further implementation before use.

## Background

The diffusion approach builds on the ideas in [Image Super-Resolution via Iterative Refinement (SR3)](https://arxiv.org/abs/2104.07636). Please consult the source code for the exact implementation and experimental settings.
