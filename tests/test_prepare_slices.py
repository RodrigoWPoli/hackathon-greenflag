"""Checks for the slice preparation decisions that are easy to get wrong."""

import numpy as np
from prepare_slices import (
    apply_zscore,
    assign_patient_split,
    population_std,
    resize_image,
    resize_mask,
    update_moments,
)


def test_resize_mask_keeps_every_tumor_pixel() -> None:
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[1, 1] = 1
    out = resize_mask(mask, 2)
    assert out.shape == (2, 2)
    assert out[0, 0] == 1
    assert int(out.sum()) == 1


def test_resize_mask_native_size_is_binary() -> None:
    mask = np.array([[0, 3], [0, 0]], dtype=np.uint8)
    out = resize_mask(mask, 2)
    assert out.tolist() == [[0, 1], [0, 0]]


def test_resize_image_downscales_to_square() -> None:
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = resize_image(image, 2)
    assert out.shape == (2, 2)
    assert out.dtype == np.float32


def test_patient_split_keeps_a_patient_on_one_side() -> None:
    pids = [f"p{i // 3}" for i in range(30)]
    splits, folds, n_folds_used = assign_patient_split(
        pids, test_fraction=0.2, n_folds=5, seed=42
    )
    assert n_folds_used == 5
    by_patient: dict[str, set[tuple[str, str]]] = {}
    for pid, split, fold in zip(pids, splits, folds, strict=True):
        by_patient.setdefault(pid, set()).add((split, fold))
    assert all(len(assignments) == 1 for assignments in by_patient.values())

    train = {pid for pid, split in zip(pids, splits, strict=True) if split == "train"}
    test = {pid for pid, split in zip(pids, splits, strict=True) if split == "test"}
    assert train.isdisjoint(test)
    assert test
    assert all(
        fold == "" for split, fold in zip(splits, folds, strict=True) if split == "test"
    )
    train_folds = {
        fold for split, fold in zip(splits, folds, strict=True) if split == "train"
    }
    assert train_folds == {"1", "2", "3", "4", "5"}


def test_small_subset_still_separates_patients() -> None:
    pids = ["a", "a", "b", "c"]
    splits, folds, n_folds_used = assign_patient_split(
        pids, test_fraction=0.2, n_folds=5, seed=42
    )
    assert n_folds_used == 2
    by_patient: dict[str, set[tuple[str, str]]] = {}
    for pid, split, fold in zip(pids, splits, folds, strict=True):
        by_patient.setdefault(pid, set()).add((split, fold))
    assert all(len(assignments) == 1 for assignments in by_patient.values())
    train = {pid for pid, split in zip(pids, splits, strict=True) if split == "train"}
    test = {pid for pid, split in zip(pids, splits, strict=True) if split == "test"}
    assert train.isdisjoint(test)
    assert test


def test_zscore_moments_match_a_single_array() -> None:
    values = np.array([[0.0, 10.0], [20.0, 30.0]], dtype=np.float32)
    count, mean, m2 = update_moments(0, 0.0, 0.0, values[:, :1])
    count, mean, m2 = update_moments(count, mean, m2, values[:, 1:])
    assert count == 4
    assert mean == 15.0
    std = population_std(m2, count)
    assert std == float(np.std(values, dtype=np.float64))
    scaled = apply_zscore(values, mean, std)
    assert np.isclose(scaled.mean(), 0.0, atol=1e-6)
    assert np.isclose(scaled.std(), 1.0, atol=1e-6)
