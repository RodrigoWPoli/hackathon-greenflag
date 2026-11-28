#!/usr/bin/env python3
"""Display a single slice from the figshare brain-tumor .mat files (MATLAB v7.3 / HDF5)."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

LABEL_NAMES = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary tumor",
}


def load_cjdata(mat_path: Path) -> dict[str, np.ndarray | int | str]:
    with h5py.File(mat_path, "r") as f:
        if "cjdata" not in f:
            raise ValueError(f"{mat_path}: missing 'cjdata' group (not a Cheng et al. slice?)")

        g = f["cjdata"]
        image = np.asarray(g["image"][()], dtype=np.float64)
        mask = np.asarray(g["tumorMask"][()], dtype=np.uint8)
        label = int(np.asarray(g["label"][()]).squeeze())
        pid_raw = np.asarray(g["PID"][()]).astype(np.uint16).reshape(-1)
        pid = "".join(chr(int(c)) for c in pid_raw)
        border = np.asarray(g["tumorBorder"][()]).reshape(-1)

    return {
        "image": image,
        "tumorMask": mask,
        "label": label,
        "PID": pid,
        "tumorBorder": border,
    }


def normalize_for_display(image: np.ndarray) -> np.ndarray:
    lo, hi = float(image.min()), float(image.max())
    if hi <= lo:
        return np.zeros_like(image, dtype=np.uint8)
    scaled = (image - lo) / (hi - lo) * 255.0
    return scaled.astype(np.uint8)


def plot_slice(
    data: dict[str, np.ndarray | int | str],
    *,
    mat_path: Path,
    show_mask: bool,
    save_path: Path | None,
) -> None:
    display = normalize_for_display(data["image"])  # type: ignore[arg-type]
    label = int(data["label"])
    pid = str(data["PID"])
    label_name = LABEL_NAMES.get(label, f"unknown ({label})")

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    ax.imshow(display, cmap="gray", interpolation="nearest")
    ax.set_title(f"{mat_path.name}  |  PID {pid}  |  {label_name} (label {label})")
    ax.axis("off")

    if show_mask:
        mask = data["tumorMask"]  # type: ignore[assignment]
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[..., 0] = 1.0
        overlay[..., 3] = (mask > 0).astype(np.float32) * 0.35
        ax.imshow(overlay, interpolation="nearest")

        border = data["tumorBorder"]  # type: ignore[assignment]
        if border.size >= 2 and border.size % 2 == 0:
            xs = border[0::2]
            ys = border[1::2]
            ax.plot(xs, ys, "c.", markersize=3, label="tumor border")
            ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved {save_path}")
        plt.close(fig)
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mat_file",
        type=Path,
        help="Path to a .mat slice (e.g. datasets/brainTumorDataPublic_1-766/2.mat)",
    )
    parser.add_argument(
        "--mask",
        action="store_true",
        help="Overlay tumor mask (and border points if present)",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        metavar="PNG",
        help="Write figure to this path instead of only showing interactively",
    )
    args = parser.parse_args()

    mat_path = args.mat_file.expanduser().resolve()
    if not mat_path.is_file():
        raise SystemExit(f"File not found: {mat_path}")

    data = load_cjdata(mat_path)
    plot_slice(data, mat_path=mat_path, show_mask=args.mask, save_path=args.save)


if __name__ == "__main__":
    main()