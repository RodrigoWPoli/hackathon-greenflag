#!/usr/bin/env python3
"""Prepare Cheng slices for a slice-level tumor U-Net.

Decisions encoded here:
- target is the binary tumorMask, plus a presence label (any tumor pixel)
- positive slices only: no synthetic tumor-free images are created
- tumorMask is kept as stored, binarized to {0, 1}
- every slice is kept, including very small tumors
- one global z-score (mean and standard deviation), fit on train patients
- every slice is resized to 256×256; the full slice is kept (no crop)
- 20% of patients are held out as test; the rest get 5 patient-level CV folds
- no augmentation and no reweighting: one row per slice

The z-score uses train patients only, so the held-out patients do not
move the scale applied to the test images.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from cjdata import (
    LABEL_NAMES,
    MASK_DTYPE,
    PREPARED_IMAGE_DTYPE,
    discover_mat_files,
    load_cjdata,
)
from skimage.transform import resize
from sklearn.model_selection import GroupKFold

DEFAULT_SIZE = 256
DEFAULT_TEST_FRACTION = 0.2
DEFAULT_FOLDS = 5
DEFAULT_SEED = 42


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    """Resize one MRI slice to size×size. Native-size slices are not resampled."""
    values = np.asarray(image, dtype=np.float32)
    if values.shape == (size, size):
        return values
    scaled = resize(
        values,
        (size, size),
        order=1,
        preserve_range=True,
        anti_aliasing=True,
    )
    return np.asarray(scaled, dtype=np.float32)


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Binarize a mask and downsample without dropping a tumor pixel.

    Exact integer factors use a block maximum, so a pixel that is 1 stays 1.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.shape == (size, size):
        return binary
    height, width = binary.shape
    if height % size == 0 and width % size == 0:
        factor_h = height // size
        factor_w = width // size
        blocks = np.ascontiguousarray(binary).reshape(size, factor_h, size, factor_w)
        return blocks.max(axis=(1, 3)).astype(np.uint8)
    scaled = resize(
        binary.astype(np.float32),
        (size, size),
        order=0,
        preserve_range=True,
        anti_aliasing=False,
    )
    return (np.asarray(scaled) > 0).astype(np.uint8)


def assign_patient_split(
    patient_ids: list[str],
    *,
    test_fraction: float,
    n_folds: int,
    seed: int,
) -> tuple[list[str], list[str], int]:
    """Split rows by patient.

    Returns a split label (``train`` or ``test``), a CV fold id for each row,
    and how many folds were actually used. Test rows have an empty fold.
    Every slice of a patient shares one split and one fold. Fold ids are the
    GroupKFold validation fold of that patient. A subset with too few train
    patients uses fewer folds than requested.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")

    patients = np.array(sorted(set(patient_ids)))
    shuffled = np.random.default_rng(seed).permutation(patients)
    if shuffled.size == 1:
        return ["train"] * len(patient_ids), ["1"] * len(patient_ids), 1

    n_test = round(shuffled.size * test_fraction)
    n_test = min(max(n_test, 1), shuffled.size - 1)
    n_train = shuffled.size - n_test
    n_folds_used = min(n_folds, n_train)
    test_patients = set(shuffled[:n_test].tolist())

    splits = ["test" if pid in test_patients else "train" for pid in patient_ids]
    folds = [""] * len(patient_ids)
    train_index = [i for i, split in enumerate(splits) if split == "train"]
    if n_folds_used < 2:
        for local in train_index:
            folds[local] = "1"
        return splits, folds, 1

    groups = [patient_ids[i] for i in train_index]
    dummy = np.zeros(len(train_index))
    folder = GroupKFold(n_splits=n_folds_used)
    for fold_id, (_, val_idx) in enumerate(folder.split(dummy, groups=groups), start=1):
        for local in val_idx:
            folds[train_index[int(local)]] = str(fold_id)
    return splits, folds, n_folds_used


def update_moments(
    count: int,
    mean: float,
    m2: float,
    values: np.ndarray,
) -> tuple[int, float, float]:
    """Merge one batch into a running population mean and second moment."""
    batch = np.asarray(values, dtype=np.float64).ravel()
    batch_count = int(batch.size)
    if batch_count == 0:
        return count, mean, m2
    batch_mean = float(batch.mean())
    batch_m2 = float(np.square(batch - batch_mean).sum())
    if count == 0:
        return batch_count, batch_mean, batch_m2
    delta = batch_mean - mean
    total = count + batch_count
    new_mean = mean + delta * batch_count / total
    new_m2 = m2 + batch_m2 + delta * delta * count * batch_count / total
    return total, new_mean, new_m2


def population_std(m2: float, count: int) -> float:
    if count <= 0:
        raise ValueError("count must be positive")
    return float(np.sqrt(m2 / count))


def apply_zscore(image: np.ndarray, mean: float, std: float) -> np.ndarray:
    if std <= 0:
        raise ValueError("std must be positive")
    centered = image.astype(np.float32, copy=False) - np.float32(mean)
    return (centered / np.float32(std)).astype(np.float32, copy=False)


def show_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def write_raw_bytes(path: Path, array: np.ndarray) -> None:
    path.write_bytes(np.ascontiguousarray(array).tobytes())


def read_prepared_image(path: Path, size: int) -> np.ndarray:
    data = np.fromfile(path, dtype=PREPARED_IMAGE_DTYPE)
    return data.reshape(size, size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data"),
        help="Output root: images/, masks/, slices.csv, norm_stats.json",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N slices (for testing). The split is fit on that subset.",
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

    rows: list[dict[str, str]] = []
    for i, (slice_id, mat_path) in enumerate(mat_files, start=1):
        data = load_cjdata(mat_path)
        source = np.asarray(data["image"])
        image = resize_image(source, args.size)
        mask = resize_mask(np.asarray(data["tumorMask"]), args.size)
        stem = f"{slice_id:05d}"
        image_rel = args.out / "images" / f"{stem}.bin"
        mask_rel = args.out / "masks" / f"{stem}.bin"
        write_raw_bytes(
            image_dir / f"{stem}.bin", image.astype(PREPARED_IMAGE_DTYPE, copy=False)
        )
        write_raw_bytes(mask_dir / f"{stem}.bin", mask.astype(MASK_DTYPE, copy=False))

        label = int(data["label"])
        rows.append(
            {
                "slice_id": str(slice_id),
                "mat_path": mat_path.relative_to(repo_root).as_posix(),
                "image_path": image_rel.as_posix(),
                "mask_path": mask_rel.as_posix(),
                "image_dtype": PREPARED_IMAGE_DTYPE.str,
                "mask_dtype": "uint8",
                "image_shape": f"{args.size},{args.size}",
                "source_shape": f"{source.shape[0]},{source.shape[1]}",
                "label": str(label),
                "label_name": LABEL_NAMES.get(label, f"unknown_{label}"),
                "presence": "1" if int(mask.sum()) > 0 else "0",
                "PID": str(data["PID"]),
                "_image_file": str(image_dir / f"{stem}.bin"),
            }
        )
        if i % 250 == 0 or i == len(mat_files):
            print(f"Resized {i}/{len(mat_files)} slices")

    splits, folds, n_folds_used = assign_patient_split(
        [row["PID"] for row in rows],
        test_fraction=args.test_fraction,
        n_folds=args.folds,
        seed=args.seed,
    )
    if n_folds_used != args.folds:
        print(
            f"Using {n_folds_used} CV folds "
            f"({args.folds} requested, not enough train patients in this subset)"
        )
    for row, split, fold in zip(rows, splits, folds, strict=True):
        row["split"] = split
        row["cv_fold"] = fold

    count = 0
    mean = 0.0
    m2 = 0.0
    n_fit = 0
    for row in rows:
        if row["split"] != "train" or row["presence"] != "1":
            continue
        values = read_prepared_image(Path(row["_image_file"]), args.size)
        count, mean, m2 = update_moments(count, mean, m2, values)
        n_fit += 1
    std = population_std(m2, count)

    for row in rows:
        path = Path(row["_image_file"])
        scaled = apply_zscore(read_prepared_image(path, args.size), mean, std)
        write_raw_bytes(path, scaled.astype(PREPARED_IMAGE_DTYPE, copy=False))
        del row["_image_file"]

    fieldnames = [
        "slice_id",
        "mat_path",
        "image_path",
        "mask_path",
        "image_dtype",
        "mask_dtype",
        "image_shape",
        "source_shape",
        "label",
        "label_name",
        "presence",
        "PID",
        "split",
        "cv_fold",
    ]
    csv_path = out_root / "slices.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    train_patients = {row["PID"] for row in rows if row["split"] == "train"}
    test_patients = {row["PID"] for row in rows if row["split"] == "test"}
    stats = {
        "method": "zscore",
        "fit_on": "train_patients_with_presence",
        "mean": mean,
        "std": std,
        "population": True,
        "image_size": args.size,
        "test_fraction_patients": args.test_fraction,
        "seed": args.seed,
        "n_folds": n_folds_used,
        "n_slices": len(rows),
        "n_fit_slices": n_fit,
        "n_pixels": count,
        "n_train_patients": len(train_patients),
        "n_test_patients": len(test_patients),
        "n_presence": sum(row["presence"] == "1" for row in rows),
    }
    stats_path = out_root / "norm_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    overlap = train_patients & test_patients
    if overlap:
        raise SystemExit(
            f"Patient overlap between train and test: {sorted(overlap)[:5]}"
        )

    print(
        f"Wrote {show_path(csv_path, repo_root)} "
        f"({len(rows)} slices, {len(train_patients)} train patients, "
        f"{len(test_patients)} test patients)"
    )
    print(f"Z-score fit on {n_fit} train slices: mean={mean:.6f} std={std:.6f}")
    print(f"Wrote {show_path(stats_path, repo_root)}")


if __name__ == "__main__":
    main()
