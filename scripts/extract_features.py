#!/usr/bin/env python3
"""Extract frozen U-Net features for every slice -> runs/<name>/feats.npz.

The U-Net for run <name> was trained only on that run's training patients, so features of its
validation/test patients are computed by a model that never saw their masks.

Feature variants (all spatially pooled, so one vector per slice):
  gap        : global average pool of the bottleneck                       (256-d)
  multiscale : global average pool of every encoder level + bottleneck     (496-d)
  masked     : bottleneck averaged inside the *predicted* tumour mask, + gap (512-d)
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from pipeline import MODELS, RUNS, batches, load_cache, run_name, to_tensors
from seg_model import SmallUNet, get_device, hard_dice


def load_model(name: str, device: torch.device) -> tuple[SmallUNet, int]:
    ckpt = torch.load(MODELS / f"unet_{name}.pt", map_location=device)
    model = SmallUNet(base=ckpt["base"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["size"]


@torch.no_grad()
def pooled_features(logits: torch.Tensor, feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    bottleneck = feats[-1]
    gap = bottleneck.mean((2, 3))
    multiscale = torch.cat([f.mean((2, 3)) for f in feats], dim=1)
    weight = F.adaptive_avg_pool2d(torch.sigmoid(logits), bottleneck.shape[-2:])
    masked = (bottleneck * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1e-6)
    return {"gap": gap, "multiscale": multiscale, "masked": torch.cat([masked, gap], dim=1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--val-fold", type=int)
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = get_device()
    name = run_name(None if args.final else args.val_fold)
    model, size = load_model(name, device)
    data = load_cache(size)
    images, masks = data["images"], data["masks"]
    n = len(images)

    out: dict[str, list[np.ndarray]] = {"gap": [], "multiscale": [], "masked": [], "dice": []}
    pred_area = []
    t0 = time.perf_counter()
    for b in batches(np.arange(n), args.batch_size):
        x, y = to_tensors(images[b], masks[b], device)
        logits, feats = model(x)
        for key, value in pooled_features(logits, feats).items():
            out[key].append(value.cpu().numpy().astype(np.float32))
        out["dice"].append(hard_dice(logits, y).cpu().numpy())
        pred_area.append((logits > 0).float().mean((1, 2, 3)).cpu().numpy())
    elapsed = time.perf_counter() - t0

    arrays = {k: np.concatenate(v) for k, v in out.items()}
    np.savez(
        RUNS / name / "feats.npz",
        **arrays,
        pred_area=np.concatenate(pred_area),
        labels=data["labels"],
        folds=data["folds"],
        pids=data["pids"],
        slice_ids=data["slice_ids"],
    )
    info = {"n_slices": n, "time_s": elapsed, "ms_per_slice": 1000 * elapsed / n}
    (RUNS / name / "extract_metrics.json").write_text(json.dumps(info, indent=2))
    dims = {k: v.shape[1] for k, v in arrays.items() if v.ndim == 2}
    print(f"[{name}] features {dims} for {n} slices in {elapsed:.1f}s "
          f"({info['ms_per_slice']:.1f} ms/slice); mean Dice (all slices) {arrays['dice'].mean():.3f}")


if __name__ == "__main__":
    main()
