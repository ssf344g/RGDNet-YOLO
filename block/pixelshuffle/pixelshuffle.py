import torch
import torch.nn as nn
from ultralytics.nn.modules.block import Conv

class PixelShuffleLayer(nn.Module):
    def __init__(self, in_channels, out_channels, upscale_factor=2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * (upscale_factor ** 2), 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)

    def forward(self, x):
        return self.pixel_shuffle(self.conv(x))
    
class UnPixelShuffleDownsample(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        # 先使用1x1卷积调整通道数
        self.conv = nn.Conv2d(in_channels * (scale_factor ** 2), out_channels, kernel_size=1, stride=1, padding=0)
        self.unps = nn.PixelUnshuffle(scale_factor)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.unps(x)
        x = self.conv(x)
        return self.act(x)