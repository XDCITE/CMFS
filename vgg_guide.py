# Deprecated: the VGG feature extractor now lives in model/msib.py (VGG-19, relu1_2/2_2/3_3).
# Kept only so that old imports do not break. The old version (VGG16-BN on HR images inside the
# Dataset) did not match the paper; see _backup_20261127/ for the original file.
from model.msib import VGG19FeatureExtractor as VGGFeatureExtractor  # noqa: F401
