# Deprecated: the diffusion U-Net now lives in model/unet.py (SIBUNet).
# The previous SR3 WideResNet U-Net is preserved in _backup_20261127/model/model.py.
from .unet import SIBUNet as UNet  # noqa: F401
