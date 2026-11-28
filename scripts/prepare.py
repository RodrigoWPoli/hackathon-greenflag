#!/usr/bin/env python3
"""Build the preprocessed training cache data/cache_<size>.npz from the exported slices.

Per slice (no statistics shared across images, so no leakage):
  1. clip intensities to the 1st-99th percentile (removes hot pixels / scanner outliers),
  2. rescale to [0, 255] uint8,
  3. resize to <size>x<size> (anti-aliased for the image, nearest-neighbour for the mask).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.transform import resize

from cjdata import load_raw_image_bin, load_raw_mask_bin, parse_shape
from splits import check_no_leakage

REPO = Path(__file__).resolve().parents[1]


def preprocess(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    img = image.astype(np.float32)
    lo, hi = np.percentile(img, [1, 99])
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    if img.shape != (size, size):
        img = resize(img, (size, size), order=1, anti_aliasing=True, preserve_range=True)
        mask = resize(mask, (size, size), order=0, anti_aliasing=False, preserve_range=True)
    return (img * 255).round().astype(np.uint8), mask > 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=REPO / "data" / "slices.csv")
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    df = pd.read_csv(args.csv).sort_values("slice_id").reset_index(drop=True)
    if len(df) != 3064:
        print(f"WARNING: {len(df)} slices in {args.csv} (expected 3064). Re-run export_slices.py?")
    if df["cv_fold"].isna().any():
        raise SystemExit("missing cv_fold values: datasets/cvind.mat was not found at export time")

    # fixed-width unicode, not object dtype: np.load(allow_pickle=False) rejects object arrays
    pids = df["PID"].astype(str).to_numpy(dtype=str)
    labels = df["label"].to_numpy(np.int64)
    folds = df["cv_fold"].to_numpy(np.int64)
    check_no_leakage(pids, folds, labels)

    n = len(df)
    images = np.empty((n, args.size, args.size), np.uint8)
    masks = np.empty((n, args.size, args.size), bool)
    for i, row in enumerate(df.itertuples()):
        shape = parse_shape(row.image_shape)
        img = load_raw_image_bin(REPO / row.image_path, shape)
        msk = load_raw_mask_bin(REPO / row.mask_path, shape)
        images[i], masks[i] = preprocess(img, msk, args.size)
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f"preprocessed {i + 1}/{n}")

    empty = int((masks.reshape(n, -1).sum(1) == 0).sum())
    if empty:
        print(f"WARNING: {empty} slices have an empty mask after resizing")

    out = REPO / "data" / f"cache_{args.size}.npz"
    np.savez_compressed(
        out,
        images=images,
        masks=masks,
        labels=labels,
        pids=pids,
        folds=folds,
        slice_ids=df["slice_id"].to_numpy(np.int64),
    )
    print(f"wrote {out.relative_to(REPO)}: {n} slices, {np.unique(pids).size} patients")
    for fold in np.unique(folds):
        sel = folds == fold
        counts = np.bincount(labels[sel], minlength=4)[1:]
        print(f"  fold {fold}: {sel.sum()} slices, {np.unique(pids[sel]).size} patients, "
              f"labels 1/2/3 = {counts.tolist()}")


if __name__ == "__main__":
    main()
