"""Batch augmentation on the training device: random horizontal flip + small rotation.

Image and mask get exactly the same transform (one affine grid per sample), so they stay
aligned. Bilinear for the image, nearest for the mask so it stays binary. Validation and
test batches are never augmented.
"""

import math

import torch
from torch.nn import functional as F


def flip_rotate(image, mask, max_degrees=10.0, generator=None):
    b = image.shape[0]
    angle = (torch.rand(b, generator=generator) * 2 - 1) * math.radians(max_degrees)
    flip = torch.where(torch.rand(b, generator=generator) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = cos * flip
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin * flip
    theta[:, 1, 1] = cos
    grid = F.affine_grid(theta.to(image.device), list(image.shape), align_corners=False)
    image = F.grid_sample(image, grid, mode="bilinear", align_corners=False)
    mask = F.grid_sample(mask, grid, mode="nearest", align_corners=False)
    return image, mask
