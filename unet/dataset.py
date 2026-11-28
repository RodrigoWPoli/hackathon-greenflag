"""Read the official MATLAB v7.3 files directly, without JPEG conversion."""

from dataclasses import dataclass
from pathlib import Path
import random

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .config import IMAGE_SIZE


@dataclass(frozen=True)
class Record:
    path: Path
    patient_id: str


def patient_id(group) -> str:
    pid = "".join(chr(int(c)) for c in np.asarray(group["PID"]).reshape(-1))
    pid = pid.rstrip("\x00").strip()
    if not pid:
        raise ValueError("Empty patient ID")
    return pid


def discover_records(root: Path) -> list[Record]:
    """Include all four data folders; exclude cvind.mat and other metadata."""
    paths = sorted(root.glob("brainTumorDataPublic_*/*.mat"))
    if not paths:
        raise FileNotFoundError(f"No brainTumorDataPublic_*/*.mat files under {root}")
    records = []
    for path in paths:
        with h5py.File(path, "r") as f:
            if "cjdata" not in f:
                raise ValueError(f"{path}: missing cjdata")
            g = f["cjdata"]
            if g["image"].ndim != 2 or g["image"].shape != g["tumorMask"].shape:
                raise ValueError(f"{path}: image and mask must be matching 2-D arrays")
            records.append(Record(path, patient_id(g)))
    return records


def split_records(records: list[Record], seed: int = 42) -> dict[str, list[Record]]:
    """Fixed approximately 70/15/15 split by PID, never by slice."""
    patients = sorted({r.patient_id for r in records})
    if len(patients) < 3:
        raise ValueError("At least three patients are needed for train/val/test")
    random.Random(seed).shuffle(patients)
    n_holdout = max(1, round(len(patients) * 0.15))
    val = set(patients[:n_holdout])
    test = set(patients[n_holdout : 2 * n_holdout])
    return {
        "train": [r for r in records if r.patient_id not in val | test],
        "val": [r for r in records if r.patient_id in val],
        "test": [r for r in records if r.patient_id in test],
    }


def load_mat(path: Path, require_mask: bool = True):
    with h5py.File(path, "r") as f:
        g = f["cjdata"]
        # MATLAB stores 2-D arrays transposed relative to the displayed orientation.
        image = np.asarray(g["image"], dtype=np.float32).T.copy()
        mask = np.asarray(g["tumorMask"]).T.copy() if require_mask else None
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError(f"{path}: image must be finite and 2-D")
    if mask is not None:
        if mask.shape != image.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError(f"{path}: expected a matching binary mask")
    return image, mask


def preprocess(image: np.ndarray, mask=None, image_size: int = IMAGE_SIZE):
    """Downscale to fit 256, never enlarge; center-pad. Image/mask stay aligned."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all() or min(image.shape) == 0:
        raise ValueError("Expected a finite, nonempty 2-D image")
    lo, hi = float(image.min()), float(image.max())
    image = (image - lo) / (hi - lo) if hi > lo else np.zeros_like(image)
    x = torch.from_numpy(np.ascontiguousarray(image))[None, None]
    y = None
    if mask is not None:
        if mask.shape != image.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("Expected an aligned binary mask")
        y = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None, None]
    h, w = image.shape
    scale = min(1.0, image_size / max(h, w))
    size = (max(1, round(h * scale)), max(1, round(w * scale)))
    if size != (h, w):
        x = F.interpolate(
            x, size=size, mode="bilinear", align_corners=False, antialias=True
        )
        if y is not None:
            y = F.interpolate(y, size=size, mode="nearest")
    dh, dw = image_size - size[0], image_size - size[1]
    padding = (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)
    x = F.pad(x, padding)[0]
    y = F.pad(y, padding)[0] if y is not None else None
    return x, y


class TumorDataset(Dataset):
    """With cache=True, every slice is read and preprocessed once, then served from RAM
    (~0.5 MB per slice). Preprocessing is deterministic, so the samples are identical."""

    def __init__(
        self, records: list[Record], cache: bool = False, image_size: int = IMAGE_SIZE
    ):
        self.records = records
        self.image_size = image_size
        self.items = None
        if cache:
            pairs = [preprocess(*load_mat(r.path), image_size) for r in records]
            self.items = (
                torch.stack([x for x, _ in pairs]),
                torch.stack([y for _, y in pairs]),
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self.items is not None:
            return self.items[0][index], self.items[1][index]
        image, mask = load_mat(self.records[index].path)
        return preprocess(image, mask, self.image_size)
