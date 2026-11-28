#!/usr/bin/env python3
"""Export .mat slices to raw training byte files, visualization PNGs, and metadata CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from skimage.io import imsave

from cjdata import (
    IMAGE_DTYPE,
    LABEL_NAMES,
    MASK_DTYPE,
    border_to_csv,
    image_to_uint8,
    load_cjdata,
    load_cv_folds,
)


def discover_mat_files(datasets_dir: Path) -> list[tuple[int, Path]]:
    rows: list[tuple[int, Path]] = []
    for folder in sorted(datasets_dir.glob("brainTumorDataPublic_*")):
        for mat_path in folder.glob("*.mat"):
            rows.append((int(mat_path.stem), mat_path))
    rows.sort(key=lambda item: item[0])
    return rows


def write_raw_bytes(path: Path, array: np.ndarray) -> None:
    path.write_bytes(array.astype(array.dtype, copy=False).tobytes(order="C"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        type=Path,
        default=Path("datasets"),
        help="Directory containing brainTumorDataPublic_* folders",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data"),
        help="Output root: images/, masks/, visualisation/, slices.csv",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root for relative paths in the CSV",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N slices (for testing)",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    datasets_dir = (repo_root / args.datasets).resolve()
    out_root = (repo_root / args.out).resolve()

    train_images = out_root / "images"
    train_masks = out_root / "masks"
    vis_images = out_root / "visualisation" / "images"
    vis_masks = out_root / "visualisation" / "masks"
    for d in (train_images, train_masks, vis_images, vis_masks):
        d.mkdir(parents=True, exist_ok=True)

    mat_files = discover_mat_files(datasets_dir)
    if not mat_files:
        raise SystemExit(f"No .mat slices found under {datasets_dir}")

    cvind_path = datasets_dir / "cvind.mat"
    folds: dict[int, int] = {}
    if cvind_path.is_file():
        fold_vec = load_cv_folds(cvind_path)
        folds = {slice_id: int(fold_vec[slice_id - 1]) for slice_id in range(1, 3065)}

    if args.limit is not None:
        mat_files = mat_files[: args.limit]

    csv_path = out_root / "slices.csv"
    fieldnames = [
        "slice_id",
        "mat_path",
        "image_path",
        "mask_path",
        "image_dtype",
        "mask_dtype",
        "image_shape",
        "vis_image_path",
        "vis_mask_path",
        "label",
        "label_name",
        "PID",
        "tumor_border",
        "cv_fold",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for i, (slice_id, mat_path) in enumerate(mat_files, start=1):
            data = load_cjdata(mat_path)
            stem = f"{slice_id:05d}"
            image_i16 = np.asarray(data["image"], dtype=IMAGE_DTYPE)
            mask = np.asarray(data["tumorMask"], dtype=np.uint8)
            mask_train = (mask > 0).astype(MASK_DTYPE)
            mask_vis = mask_train * 255
            shape_str = f"{image_i16.shape[0]},{image_i16.shape[1]}"

            paths = {
                "image": args.out / "images" / f"{stem}.bin",
                "mask": args.out / "masks" / f"{stem}.bin",
                "vis_image": args.out / "visualisation" / "images" / f"{stem}.png",
                "vis_mask": args.out / "visualisation" / "masks" / f"{stem}.png",
            }
            abs_paths = {
                "image": train_images / f"{stem}.bin",
                "mask": train_masks / f"{stem}.bin",
                "vis_image": vis_images / f"{stem}.png",
                "vis_mask": vis_masks / f"{stem}.png",
            }

            write_raw_bytes(abs_paths["image"], image_i16)
            write_raw_bytes(abs_paths["mask"], mask_train)

            imsave(abs_paths["vis_image"], image_to_uint8(image_i16), check_contrast=False)
            imsave(abs_paths["vis_mask"], mask_vis, check_contrast=False)

            label = int(data["label"])
            writer.writerow(
                {
                    "slice_id": slice_id,
                    "mat_path": mat_path.relative_to(repo_root).as_posix(),
                    "image_path": paths["image"].as_posix(),
                    "mask_path": paths["mask"].as_posix(),
                    "image_dtype": str(IMAGE_DTYPE),
                    "mask_dtype": str(MASK_DTYPE),
                    "image_shape": shape_str,
                    "vis_image_path": paths["vis_image"].as_posix(),
                    "vis_mask_path": paths["vis_mask"].as_posix(),
                    "label": label,
                    "label_name": LABEL_NAMES.get(label, f"unknown_{label}"),
                    "PID": str(data["PID"]),
                    "tumor_border": border_to_csv(data["tumorBorder"]),  # type: ignore[arg-type]
                    "cv_fold": folds.get(slice_id, ""),
                }
            )

            if i % 250 == 0 or i == len(mat_files):
                print(f"Exported {i}/{len(mat_files)} slices")

    rel_csv = csv_path.relative_to(repo_root)
    print(f"Wrote {rel_csv} ({len(mat_files)} rows)")


if __name__ == "__main__":
    main()