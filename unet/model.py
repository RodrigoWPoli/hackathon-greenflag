"""U-Net adapted from the original project's DoubleConv/DownSample/UpSample."""

import torch
from torch import nn


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )


class Up(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(channels, channels // 2, 2, stride=2)
        self.conv = DoubleConv(channels, channels // 2)

    def forward(self, x, skip):
        return self.conv(torch.cat((self.up(x), skip), dim=1))


class UNet(nn.Module):
    """One-channel input and one-channel logits; widths 16, 32, 64, 128, 256."""

    def __init__(self):
        super().__init__()
        self.enc1 = DoubleConv(1, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(128, 256)
        self.up1, self.up2 = Up(256), Up(128)
        self.up3, self.up4 = Up(64), Up(32)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or any(s % 16 for s in x.shape[-2:]):
            raise ValueError("Expected [B, 1, H, W] with H and W divisible by 16")
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        b = self.bottleneck(self.pool(s4))
        return self.out(self.up4(self.up3(self.up2(self.up1(b, s4), s3), s2), s1))
