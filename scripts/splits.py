"""Patient-level splits built on the official figshare 5-fold assignment (cvind.mat).

Protocol: fold 5 is the held-out test set (used once, at the very end). Folds 1-4 form the
development set, used for 4-fold cross-validation (model selection).
"""

from __future__ import annotations

import numpy as np

TEST_FOLD = 5
DEV_FOLDS = (1, 2, 3, 4)


def check_no_leakage(pids: np.ndarray, folds: np.ndarray, labels: np.ndarray) -> None:
    """Raise if a patient spans several folds or carries several labels."""
    pids, folds, labels = np.asarray(pids), np.asarray(folds), np.asarray(labels)
    for pid in np.unique(pids):
        sel = pids == pid
        if np.unique(folds[sel]).size != 1:
            raise ValueError(f"patient {pid} appears in folds {np.unique(folds[sel]).tolist()}")
        if np.unique(labels[sel]).size != 1:
            raise ValueError(f"patient {pid} has labels {np.unique(labels[sel]).tolist()}")


def cv_split(folds: np.ndarray, val_fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Train/val indices for one CV round inside the development set."""
    if val_fold not in DEV_FOLDS:
        raise ValueError(f"val_fold must be one of {DEV_FOLDS}, got {val_fold}")
    folds = np.asarray(folds)
    train = np.flatnonzero(np.isin(folds, DEV_FOLDS) & (folds != val_fold))
    val = np.flatnonzero(folds == val_fold)
    return train, val


def dev_test_split(folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Development (folds 1-4) and held-out test (fold 5) indices."""
    folds = np.asarray(folds)
    return np.flatnonzero(np.isin(folds, DEV_FOLDS)), np.flatnonzero(folds == TEST_FOLD)
