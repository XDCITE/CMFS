import torch.nn as nn
import torch.nn.functional as F

from .res import ResidualStack


class CNN_Encoder(nn.Module):
    """
    Convolutional encoder E_VQ (before the 1x1 pre-quantization projection).
    `num_downsamples` stride-2 4x4 convs: 4 → 512x512 image gives a 32x32 grid (paper Sec. 4.2).
    """

    def __init__(self, in_channels=3, num_hiddens=128, num_residual_layers=4,
                 num_residual_hiddens=64, num_downsamples=4):
        super().__init__()
        assert num_downsamples >= 2
        layers = []
        ch = in_channels
        for i in range(num_downsamples):
            out = num_hiddens // 2 if i == 0 else num_hiddens
            layers += [nn.Conv2d(ch, out, 4, 2, 1), nn.ReLU(True)]
            ch = out
        layers += [nn.Conv2d(ch, num_hiddens, 3, 1, 1)]
        self.down = nn.Sequential(*layers)
        self.res = ResidualStack(num_hiddens, num_hiddens, num_residual_layers, num_residual_hiddens)

    def forward(self, x):
        return self.res(self.down(x))
