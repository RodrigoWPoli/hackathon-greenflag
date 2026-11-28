"""Load Cheng et al. brain-tumor slices from MATLAB v7.3 (.mat / HDF5)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

LABEL_NAMES = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary tumor",
}

# Source slices are int16. Most are 512×512; 15 official slices are 256×256.
DEFAULT_SLICE_SHAPE = (512, 512)
IMAGE_DTYPE = np.dtype("<i2")  # int16, little-endian, as stored in the .mat files
MASK_DTYPE = np.dtype("u1")  # uint8 {0, 1}

# Prepared training tensors written by scripts/prepare_slices.py.
PREPARED_SHAPE = (256, 256)
PREPARED_IMAGE_DTYPE = np.dtype("<f4")  # float32, little-endian, already z-scored


def parse_shape(shape: str) -> tuple[int, int]:
    height, width = (int(part) for part in shape.split(","))
    return height, width


def load_raw_image_bin(
    path: Path, shape: tuple[int, int] = DEFAULT_SLICE_SHAPE
) -> np.ndarray:
    """Load one slice from a headerless int16 row-major byte file."""
    data = np.fromfile(path, dtype=IMAGE_DTYPE)
    return data.reshape(shape)


def load_raw_mask_bin(
    path: Path, shape: tuple[int, int] = DEFAULT_SLICE_SHAPE
) -> np.ndarray:
    data = np.fromfile(path, dtype=MASK_DTYPE)
    return data.reshape(shape)


def load_prepared_image(
    path: Path, shape: tuple[int, int] = PREPARED_SHAPE
) -> np.ndarray:
    """Load one z-scored training slice from a headerless float32 byte file."""
    data = np.fromfile(path, dtype=PREPARED_IMAGE_DTYPE)
    return data.reshape(shape)


def load_prepared_mask(
    path: Path, shape: tuple[int, int] = PREPARED_SHAPE
) -> np.ndarray:
    return load_raw_mask_bin(path, shape)


def discover_mat_files(datasets_dir: Path) -> list[tuple[int, Path]]:
    """Return (slice_id, path) for every Cheng slice under brainTumorDataPublic_*."""
    rows: list[tuple[int, Path]] = []
    for folder in sorted(datasets_dir.glob("brainTumorDataPublic_*")):
        for mat_path in folder.glob("*.mat"):
            rows.append((int(mat_path.stem), mat_path))
    rows.sort(key=lambda item: item[0])
    return rows


def load_cjdata(mat_path: Path) -> dict[str, np.ndarray | int | str]:
    with h5py.File(mat_path, "r") as f:
        if "cjdata" not in f:
            raise ValueError(
                f"{mat_path}: missing 'cjdata' group (not a Cheng et al. slice?)"
            )

        g = f["cjdata"]
        # MATLAB v7.3 (HDF5): h5py reads 2-D fields transposed vs MATLAB; tumorBorder is (x, y) in image space.
        image = np.asarray(g["image"][()], dtype=np.int16).T
        mask = np.asarray(g["tumorMask"][()], dtype=np.uint8).T
        label = int(np.asarray(g["label"][()]).squeeze())
        pid_raw = np.asarray(g["PID"][()]).astype(np.uint16).reshape(-1)
        pid = "".join(chr(int(c)) for c in pid_raw)
        border = np.asarray(g["tumorBorder"][()]).reshape(-1)

    if image.shape != mask.shape:
        raise ValueError(
            f"{mat_path}: image shape {image.shape} != mask shape {mask.shape}"
        )

    return {
        "image": image,
        "tumorMask": mask,
        "label": label,
        "PID": pid,
        "tumorBorder": border,
    }


def image_to_uint8(image: np.ndarray) -> np.ndarray:
    """Per-slice min–max scaling to uint8 (same idea as the dataset README MATLAB snippet)."""
    lo, hi = float(image.min()), float(image.max())
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.uint8)
    scaled = (image - lo) / (hi - lo) * 255.0
    return scaled.astype(np.uint8)


def border_to_csv(border: np.ndarray) -> str:
    flat = np.asarray(border).reshape(-1)
    pairs = []
    for i in range(0, flat.size - 1, 2):
        pairs.append(f"{flat[i]:.6f},{flat[i + 1]:.6f}")
    return ";".join(pairs)


def load_cv_folds(cvind_path: Path) -> np.ndarray:
    with h5py.File(cvind_path, "r") as f:
        folds = np.asarray(f["cvind"][()], dtype=np.int64).reshape(-1)
    if folds.size != 3064:
        raise ValueError(f"expected 3064 fold indices, got {folds.size}")
    return folds
