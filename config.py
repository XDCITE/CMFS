"""
All hyper-parameters of SIB in one place.  Every value is annotated with where it comes
from in the paper (PR-D-26-08094 R1, clean version).  Change values here, not in code.
"""
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple


@dataclass
class DiffusionConfig:
    # Sec. 4.2 "Training Configuration": 1,000-step schedule, β_t linear 1e-4 → 0.02
    num_train_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    # Sec. 4.2 "Hyperparameters and Sampling": 20 deterministic DDIM updates, η_DDIM = 0, no CFG.
    # Timestep indices 999, 949, …, 49, then a final update to the clean endpoint (Response R5).
    num_sample_steps: int = 20
    ddim_eta: float = 0.0


@dataclass
class UNetConfig:
    # Fig. 3: encoder widths 64-128-256-512-1024, bottleneck h_t has 1024 channels.
    # Supp. Table S6: diffusion U-Net = 17.400M (ours: 17.48M, per-layer layout not published).
    # (consistent with the 1.05M-parameter 1x1 token head: 1024*1024 + 1024).
    in_channels: int = 6                    # x_t ⊕ x_c↑
    out_channels: int = 3
    channels: Tuple[int, ...] = (64, 128, 256, 512, 1024)
    enc_convs: Tuple[int, ...] = (2, 2, 2, 1, 1)
    dec_convs: Tuple[int, ...] = (1, 1, 2, 2)
    # Dropout: only source is the Fig. 3 legend (0.1 / 0.2 / 0.3); neither the paper nor the supplement
    # says where. Placed on the three deepest levels (256 / 512 / 1024 ch), same rate on the mirrored
    # decoder level, active in training only (model.eval() at inference).
    dropouts: Tuple[float, ...] = (0.0, 0.0, 0.1, 0.2, 0.3)
    time_base_dim: int = 64
    time_emb_dim: int = 256


@dataclass
class VQConfig:
    # Sec. 4.2 "Structured Prior Setup"
    num_embeddings: int = 1024              # K
    embedding_dim: int = 256                # d
    num_hiddens: int = 128
    num_residual_layers: int = 4
    num_residual_hiddens: int = 64
    num_downsamples: int = 4                # 512x512 → 32x32 latent grid (16x)
    commitment_cost: float = 0.5
    ema_decay: float = 0.9
    ema_epsilon: float = 1e-5
    ckpt_path: str = "checkpoints/vqvae_k1024_d256.pth"


@dataclass
class MSIBConfig:
    # Sec. 3.4 / 4.2: frozen ImageNet VGG-19, relu1_2 / relu2_2 / relu3_3
    vgg_layers: Tuple[str, ...] = ("relu1_2", "relu2_2", "relu3_3")
    vgg_channels: Tuple[int, ...] = (64, 128, 256)
    vgg_weights: Optional[str] = "IMAGENET1K_V1"   # torchvision tag, a local .pth path, or None (random; debug only)
    eta: float = 0.25                              # η, weight of L_feat (Eq. 15)


@dataclass
class TokenConfig:
    # Sec. 3.3 / 4.2
    tau_q: float = 0.1                      # temperature of q_VQ (Eq. 6)
    lam: float = 0.6                        # λ, λ_t = λ·sqrt(γ_t) (Eq. 8)


@dataclass
class DataConfig:
    # Sec. 4.1: LR 128x128, HR 512x512, 4x, Real-ESRGAN degradation pipeline
    scale: int = 4
    lr_size: int = 128
    hr_size: int = 512
    train_hr_dirs: Tuple[str, ...] = ()      # DIV2K, Flickr2K, DIV8K, RealSR(train), FFHQ[:10000], own photos
    train_lr_dirs: Tuple[str, ...] = ()      # optional: pre-synthesized LR (same file names); empty → online degradation
    val_hr_dir: str = ""                     # 100-image RealSR 4x held-out validation split
    val_lr_dir: str = ""
    num_workers: int = 8
    # Real-ESRGAN x4plus pipeline: unsharp masking is applied to the HR only to synthesize the LR;
    # the HR target itself stays unchanged (Supp. Sec. 9.1). JPEG quality ranges 30–95 in both stages.
    usm_before_degradation: bool = True


@dataclass
class TrainConfig:
    # Paper Sec. 4.2 + Supplementary Table S1 "Diffusion training and inference settings"
    total_iters: int = 500_000               # final runs; ablations / hyper-parameter comparisons use 125_000
    total_batch_size: int = 64               # 8x RTX 4090
    # Optimizer (Supp. Table S1): Adam, lr 1e-4, (0.9, 0.999), eps 1e-8, NO weight decay, NO AMSGrad.
    lr: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    amsgrad: bool = False
    # LR schedule: Table S1 lists the optimizer in full and gives a single learning rate with no
    # schedule / warm-up → constant 1e-4 for all updates.
    lr_schedule: str = "constant"
    # Gradient clipping: Supp. Sec. 10.2 states token gradients are recorded "before timestep weighting,
    # gradient clipping, and the optimizer update" → clipping IS part of the training step.
    # The threshold is not reported; global L2-norm clipping at 1.0 is our choice (also the value of the
    # original code base).  Clipped over all trainable parameters.
    grad_clip: Optional[float] = 1.0
    # EMA of the denoiser weights: never mentioned (the only EMA in the paper/supplement is the VQ codebook
    # EMA). Evaluation uses "the final 500K checkpoint" of each run → raw weights, EMA off.
    ema_decay: Optional[float] = None
    # Precision: main inference is FP32 (Supp. Table S2/S7); training precision is not stated → FP32.
    # Token-loss distances / logits / log-probs / KL are always computed in FP32 (Supp. Sec. 1.1).
    mixed_precision: bool = False
    seed: int = 42                           # main runs: 42, 123, 3407
    log_every: int = 100
    save_every: int = 10_000
    out_dir: str = "experiments/sib"


@dataclass
class VQTrainConfig:
    """
    Stage 0 (VQ-VAE reference prior). Given by the paper / supplement (Sec. 4.2, Supp. Sec. 1, 1.1, 8):
      pretrain on OpenImages → adapt on clean HR of DIV2K + Flickr2K train subsets;
      L1 reconstruction + 0.5 · commitment; EMA codebook decay 0.9; inputs [0,1] → [-1,1];
      after adaptation all parameters and EMA states are frozen.
    NOT reported anywhere: optimizer, LR, batch, crop, iteration counts.  We mirror the only optimizer the
    paper specifies (Adam 1e-4, (0.9, 0.999), eps 1e-8, no weight decay, constant LR) and train on the
    512x512 resolution at which the prior is used (32x32 grid).  Iteration counts are placeholders.
    """
    lr: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    batch_size: int = 16
    crop_size: int = 512
    pretrain_iters: int = 300_000            # OpenImages (placeholder)
    adapt_iters: int = 100_000               # DIV2K + Flickr2K HR (placeholder)
    grad_clip: Optional[float] = None


@dataclass
class SIBConfig:
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    vq: VQConfig = field(default_factory=VQConfig)
    msib: MSIBConfig = field(default_factory=MSIBConfig)
    token: TokenConfig = field(default_factory=TokenConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    vq_train: VQTrainConfig = field(default_factory=VQTrainConfig)

    def to_dict(self):
        return asdict(self)


def get_config() -> SIBConfig:
    """Full SIB configuration (the only one this code base implements)."""
    return SIBConfig()
