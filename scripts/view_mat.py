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
        # MATLAB v7.3 (HDF5): h5py reads 2-D fields transposed vs MATLAB; tumorBorder is (x, y) in image space.
        image = np.asarray(g["image"][()], dtype=np.float64).T
        mask = np.asarray(g["tumorMask"][()], dtype=np.uint8).T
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


def border_xy(border: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    flat = np.asarray(border).reshape(-1)
    if flat.size < 2 or flat.size % 2 != 0:
        return None
    xs = flat[0::2].astype(np.float64)
    ys = flat[1::2].astype(np.float64)
    return xs, ys


def draw_mri(ax: plt.Axes, display: np.ndarray, title: str) -> None:
    ax.imshow(display, cmap="gray", interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def draw_mask_overlay(ax: plt.Axes, display: np.ndarray, mask: np.ndarray) -> None:
    ax.imshow(display, cmap="gray", interpolation="nearest")
    tinted = np.zeros((*mask.shape, 4), dtype=np.float32)
    tinted[..., 0] = 1.0
    tinted[..., 1] = 0.2
    tinted[..., 3] = (mask > 0).astype(np.float32) * 0.45
    ax.imshow(tinted, interpolation="nearest")
    ax.contour(mask > 0, levels=[0.5], colors="lime", linewidths=0.8)
    ax.axis("off")


def draw_border_overlay(
    ax: plt.Axes, display: np.ndarray, border: np.ndarray, *, closed: bool = True
) -> None:
    ax.imshow(display, cmap="gray", interpolation="nearest")
    xy = border_xy(border)
    if xy is not None:
        xs, ys = xy
        if closed and xs.size > 1:
            xs = np.append(xs, xs[0])
            ys = np.append(ys, ys[0])
        ax.plot(xs, ys, color="cyan", linewidth=1.5, marker="o", markersize=3, label="tumorBorder")
        ax.legend(loc="lower right", fontsize=8)
    ax.axis("off")


def plot_slice(
    data: dict[str, np.ndarray | int | str],
    *,
    mat_path: Path,
    layout: str,
    mri_only: bool,
    save_path: Path | None,
) -> None:
    display = normalize_for_display(data["image"])  # type: ignore[arg-type]
    mask = np.asarray(data["tumorMask"])  # type: ignore[arg-type]
    border = np.asarray(data["tumorBorder"])
    label = int(data["label"])
    pid = str(data["PID"])
    label_name = LABEL_NAMES.get(label, f"unknown ({label})")
    suptitle = f"{mat_path.name}  |  PID {pid}  |  {label_name} (label {label})"

    if mri_only:
        fig, ax = plt.subplots(1, 1, figsize=(7, 7))
        draw_mri(ax, display, suptitle)
    elif layout == "panels":
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        draw_mri(axes[0], display, "MRI")
        draw_mask_overlay(axes[1], display, mask)
        axes[1].set_title("tumorMask")
        draw_border_overlay(axes[2], display, border)
        axes[2].set_title("tumorBorder")
        fig.suptitle(suptitle, fontsize=11, y=1.02)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(7, 7))
        ax.imshow(display, cmap="gray", interpolation="nearest")
        tinted = np.zeros((*mask.shape, 4), dtype=np.float32)
        tinted[..., 0] = 1.0
        tinted[..., 1] = 0.2
        tinted[..., 3] = (mask > 0).astype(np.float32) * 0.45
        ax.imshow(tinted, interpolation="nearest")
        ax.contour(mask > 0, levels=[0.5], colors="lime", linewidths=0.8)
        xy = border_xy(border)
        if xy is not None:
            xs, ys = xy
            xs = np.append(xs, xs[0])
            ys = np.append(ys, ys[0])
            ax.plot(
                xs,
                ys,
                color="cyan",
                linewidth=1.5,
                marker="o",
                markersize=3,
                label="tumorBorder",
            )
            ax.legend(loc="lower right", fontsize=8)
        ax.set_title(suptitle)
        ax.axis("off")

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
        "--mri-only",
        action="store_true",
        help="Show only the MRI, without tumorMask or tumorBorder",
    )
    parser.add_argument(
        "--layout",
        choices=("combined", "panels"),
        default="combined",
        help="combined: mask + border on one image; panels: MRI | mask | border",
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
    plot_slice(
        data,
        mat_path=mat_path,
        layout=args.layout,
        mri_only=args.mri_only,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()