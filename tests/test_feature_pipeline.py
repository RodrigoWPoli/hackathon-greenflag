import numpy as np
import pytest
import torch

from extract_features import pooled_features
from pipeline import augment
from splits import DEV_FOLDS, TEST_FOLD, check_no_leakage, cv_split, dev_test_split
from seg_model import SmallUNet, count_params


def toy_split():
    pids = np.repeat([f"p{i}" for i in range(10)], 3)
    folds = np.repeat([1, 1, 2, 2, 3, 3, 4, 4, 5, 5], 3)
    labels = np.repeat([1, 2, 3, 1, 2, 3, 1, 2, 3, 1], 3)
    return pids, folds, labels


def test_cv_split_is_patient_disjoint_and_excludes_test():
    pids, folds, labels = toy_split()
    check_no_leakage(pids, folds, labels)
    _, test = dev_test_split(folds)
    for k in DEV_FOLDS:
        train, val = cv_split(folds, k)
        assert not set(pids[train]) & set(pids[val])
        assert not set(train) & set(test) and not set(val) & set(test)
        assert set(folds[train]) | set(folds[val]) == set(DEV_FOLDS)
    assert set(folds[test]) == {TEST_FOLD}


def test_leakage_detected():
    pids, folds, labels = toy_split()
    folds = folds.copy()
    folds[0] = 2  # patient p0 now spans folds 1 and 2
    with pytest.raises(ValueError, match="folds"):
        check_no_leakage(pids, folds, labels)
    pids, folds, labels = toy_split()
    labels = labels.copy()
    labels[0] = 3
    with pytest.raises(ValueError, match="labels"):
        check_no_leakage(pids, folds, labels)


def test_unet_shapes_and_size():
    model = SmallUNet(base=16).eval()
    with torch.no_grad():
        logits, feats = model(torch.zeros(2, 1, 64, 64))
    assert logits.shape == (2, 1, 64, 64)
    assert [f.shape[1] for f in feats] == [16, 32, 64, 128, 256]
    assert feats[-1].shape[-1] == 4  # 64 / 16
    assert count_params(model) < 3_000_000
    pooled = pooled_features(logits, feats)
    assert pooled["gap"].shape == (2, 256)
    assert pooled["multiscale"].shape == (2, 496)
    assert pooled["masked"].shape == (2, 512)


def test_augment_applies_same_transform_to_image_and_mask():
    x = torch.zeros(4, 1, 32, 32)
    x[:, :, 8:16, 4:12] = 1.0
    y = x.clone()
    xa, ya = augment(x, y, gen=torch.Generator().manual_seed(0))
    assert set(torch.unique(ya).tolist()) <= {0.0, 1.0}  # mask stays binary
    # bright image pixels must coincide with the transformed mask
    assert ((xa > 0.5) == (ya > 0.5)).float().mean() > 0.97
