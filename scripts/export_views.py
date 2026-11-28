#!/usr/bin/env python3
"""Write preview PNGs for every Cheng slice.

Images are scaled per slice for display. These files are views only;
training tensors are built by prepare_slices.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from cjdata import discover_mat_files, image_to_uint8, load_cjdata
from skimage.io import imsave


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
        default=Path("visualize"),
        help="Output root: images/ and masks/ PNG previews",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root used to resolve --datasets and --out",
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
    image_dir = out_root / "images"
    mask_dir = out_root / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    mat_files = discover_mat_files(datasets_dir)
    if not mat_files:
        raise SystemExit(f"No .mat slices found under {datasets_dir}")
    if args.limit is not None:
        mat_files = mat_files[: args.limit]

    for i, (slice_id, mat_path) in enumerate(mat_files, start=1):
        data = load_cjdata(mat_path)
        image = np.asarray(data["image"])
        mask = (np.asarray(data["tumorMask"]) > 0).astype(np.uint8) * np.uint8(255)
        stem = f"{slice_id:05d}.png"
        imsave(image_dir / stem, image_to_uint8(image), check_contrast=False)
        imsave(mask_dir / stem, mask, check_contrast=False)
        if i % 250 == 0 or i == len(mat_files):
            print(f"Wrote {i}/{len(mat_files)} previews")

    print(f"Previews in {out_root}")


if __name__ == "__main__":
    main()
