import torch
import torch.nn as nn

from .res import ResidualStack


class CNN_Decoder(nn.Module):
    """Mirror of CNN_Encoder: 32x32x d  ->  512x512x3, output in [-1, 1] (single tanh)."""

    def __init__(self, in_channels=256, num_hiddens=128, num_residual_layers=4,
                 num_residual_hiddens=64, num_downsamples=4):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, num_hiddens, 3, 1, 1)
        self.res = ResidualStack(num_hiddens, num_hiddens, num_residual_layers, num_residual_hiddens)
        ups = []
        ch = num_hiddens
        for i in range(num_downsamples):
            last = i == num_downsamples - 1
            out = 3 if last else (num_hiddens // 2 if i == num_downsamples - 2 else num_hiddens)
            ups.append(nn.ConvTranspose2d(ch, out, 4, 2, 1))
            if not last:
                ups.append(nn.ReLU(True))
            ch = out
        self.up = nn.Sequential(*ups)

    def forward(self, z_q):
        return torch.tanh(self.up(self.res(self.conv_in(z_q))))
