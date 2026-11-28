"""Shared helpers: cache loading, batching, joint image/mask augmentation, run folders."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
MODELS = REPO / "models"
CLASS_NAMES = ("meningioma", "glioma", "pituitary")


def load_cache(size: int) -> dict[str, np.ndarray]:
    path = REPO / "data" / f"cache_{size}.npz"
    if not path.is_file():
        raise SystemExit(f"{path} not found: run scripts/prepare.py --size {size}")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def run_name(val_fold: int | None) -> str:
    return "final" if val_fold is None else f"fold{val_fold}"


def to_tensors(
    images: np.ndarray, masks: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(images).to(device).float().div_(255).unsqueeze(1)
    y = torch.from_numpy(masks).to(device).float().unsqueeze(1)
    return x, y


def batches(
    idx: np.ndarray, batch_size: int, rng: np.random.Generator | None = None
) -> Iterator[np.ndarray]:
    order = rng.permutation(idx) if rng is not None else idx
    for start in range(0, len(order), batch_size):
        yield np.sort(order[start : start + batch_size])


def augment(
    x: torch.Tensor, y: torch.Tensor, max_deg: float = 10.0, gen: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same random horizontal flip + rotation for each image and its mask."""
    b = x.shape[0]
    dev = x.device
    angle = (torch.rand(b, generator=gen) * 2 - 1) * math.radians(max_deg)
    flip = torch.where(torch.rand(b, generator=gen) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = cos * flip
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin * flip
    theta[:, 1, 1] = cos
    grid = F.affine_grid(theta.to(dev), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return x, y
