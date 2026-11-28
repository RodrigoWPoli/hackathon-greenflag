"""Small U-Net whose encoder features are reused as classifier inputs.

base=16, depth=4 -> encoder 16/32/64/128 channels, bottleneck 256 channels (at 1/16 resolution),
~1.9M parameters (the original U-Net has ~31M).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn


def get_device() -> torch.device:
    """CUDA when available, else CPU (team members have different hardware)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch.device("cpu")


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    def __init__(self, in_ch: int = 1, base: int = 16, depth: int = 4) -> None:
        super().__init__()
        chans = [base * 2**i for i in range(depth)]
        self.encoders = nn.ModuleList()
        c_prev = in_ch
        for c in chans:
            self.encoders.append(conv_block(c_prev, c))
            c_prev = c
        self.bottleneck = conv_block(c_prev, c_prev * 2)
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        c_prev *= 2
        for c in reversed(chans):
            self.ups.append(nn.ConvTranspose2d(c_prev, c, 2, stride=2))
            self.decoders.append(conv_block(2 * c, c))
            c_prev = c
        self.head = nn.Conv2d(c_prev, 1, 1)
        self.feature_dims = [*chans, chans[-1] * 2]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return (mask logits, [encoder level maps..., bottleneck map])."""
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        feats = [*skips, x]
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x), feats


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum((1, 2, 3))
    union = prob.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def hard_dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-image Dice of the thresholded prediction (1.0 when both are empty)."""
    pred = (logits > 0).float()
    inter = (pred * target).sum((1, 2, 3))
    union = pred.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return torch.where(union > 0, 2 * inter / union.clamp_min(1), torch.ones_like(union))
