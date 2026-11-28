from pathlib import Path

import h5py
import numpy as np
import torch

from unet.dataset import (
    Record,
    TumorDataset,
    discover_records,
    preprocess,
    split_records,
)
from unet.metrics import segmentation_loss, segmentation_scores
from unet.model import UNet


def test_matlab_orientation_resize_and_metadata_exclusion(tmp_path):
    folder = tmp_path / "brainTumorDataPublic_1-766"
    folder.mkdir()
    path = folder / "1.mat"
    image = np.zeros((512, 512), dtype=np.float32)
    image[40:100, 200:300] = 1000
    mask = (image > 0).astype(np.uint8)
    with h5py.File(path, "w") as f:
        g = f.create_group("cjdata")
        g["image"], g["tumorMask"] = image.T, mask.T
        g["PID"] = np.array([ord(c) for c in "patient-a"], dtype=np.uint16)[:, None]
    (tmp_path / "cvind.mat").write_bytes(b"not a slice")
    records = discover_records(tmp_path)
    assert len(records) == 1 and records[0].patient_id == "patient-a"
    x, y = TumorDataset(records)[0]
    assert x.shape == y.shape == (1, 256, 256)
    assert set(y.unique().tolist()) == {0.0, 1.0}
    assert y[0, 30, 120] == 1 and y[0, 120, 30] == 0
    assert x[0, 30, 120] > 0.9


def test_small_constant_image_padding():
    x, y = preprocess(
        np.ones((128, 64), dtype=np.float32), np.ones((128, 64), dtype=np.uint8)
    )
    assert x.shape == y.shape == (1, 256, 256)
    assert torch.isfinite(x).all() and x.count_nonzero() == 0
    assert y.sum() == 128 * 64


def test_split_has_no_patient_leakage():
    records = [
        Record(Path(f"{pid}-{slice_}.mat"), str(pid))
        for pid in range(20)
        for slice_ in range(3)
    ]
    splits = split_records(records)
    groups = [{r.patient_id for r in splits[name]} for name in ("train", "val", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(map(len, splits.values())) == len(records)
    assert splits == split_records(records)


def test_forward_backward_and_metrics():
    torch.set_num_threads(2)
    model = UNet()
    optimizer = torch.optim.AdamW(model.parameters())
    image = torch.rand(1, 1, 256, 256)
    target = torch.zeros_like(image)
    target[:, :, 80:150, 90:160] = 1
    logits = model(image)
    assert logits.shape == target.shape
    loss = segmentation_loss(logits, target)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(model.enc1[0].weight.grad).all()
    before = model.enc1[0].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.enc1[0].weight)
    perfect = torch.where(target > 0, 20.0, -20.0)
    dice, iou = segmentation_scores(perfect, target)
    assert dice.item() == iou.item() == 1
    dice, iou = segmentation_scores(
        torch.full_like(target, -20), torch.zeros_like(target)
    )
    assert dice.item() == iou.item() == 1


def test_flip_rotate_keeps_image_and_mask_aligned():
    from unet.augment import flip_rotate

    image = torch.zeros(4, 1, 32, 32)
    image[:, :, 8:16, 4:12] = 1.0
    mask = image.clone()
    image_a, mask_a = flip_rotate(image, mask, generator=torch.Generator().manual_seed(0))
    assert set(torch.unique(mask_a).tolist()) <= {0.0, 1.0}
    assert ((image_a > 0.5) == (mask_a > 0.5)).float().mean() > 0.97
