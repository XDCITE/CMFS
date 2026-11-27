# === vgg_guide.py ===
import torch
import torch.nn as nn
from torchvision.models import vgg16_bn


class VGGFeatureExtractor(nn.Module):
    def __init__(self, vgg16_weights_path='/home/dell/data/yq_sr3/sr3_max_mutil/vgg16_bn.pth'):
        super().__init__()
        vgg = vgg16_bn(weights=None)
        # Load weights onto the CPU
        state_dict = torch.load(vgg16_weights_path, map_location='cpu')
        vgg.load_state_dict(state_dict)
        self.stages = nn.ModuleList([
            vgg.features[:13],
            vgg.features[13:23],
            vgg.features[23:33]
        ])
        self.stages = self.stages.cpu()
        # Freeze parameters
        for param in self.parameters():
            param.requires_grad_(False)


    def forward(self, x):
        device = x.device  # Get the input device dynamically
        self.stages.to(device)  # Keep the model on the same device as the input
        x = (x + 1) * 127.5
        x = x - torch.tensor([123.68, 116.78, 103.94], device=device).view(1, 3, 1, 1)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


