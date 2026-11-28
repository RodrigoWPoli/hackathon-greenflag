#!/usr/bin/env python3
"""Train the small U-Net on tumour segmentation (BCE + Dice), patient-level split.

  --val-fold k : train on dev folds != k, early-stop on fold k      -> models/unet_fold{k}.pt
  --final      : train on all dev folds (1-4) for a fixed epoch count -> models/unet_final.pt
                 (default: median best epoch from the CV runs). The test fold is never seen.
Compute cost (params, wall time, energy via codecarbon) goes to runs/<name>/train_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from pipeline import MODELS, RUNS, augment, batches, load_cache, run_name, to_tensors
from splits import cv_split, dev_test_split
from seg_model import SmallUNet, count_params, dice_loss, get_device, hard_dice


def start_tracker(name: str):
    try:
        from codecarbon import OfflineEmissionsTracker

        tracker = OfflineEmissionsTracker(
            country_iso_code="FRA", project_name=name, log_level="error", save_to_file=False
        )
        tracker.start()
        return tracker
    except Exception as exc:  # codecarbon is optional: never block training on it
        print(f"codecarbon unavailable ({exc}); energy will not be logged")
        return None


def stop_tracker(tracker) -> dict[str, float | None]:
    if tracker is None:
        return {"energy_kwh": None, "co2_kg": None}
    co2 = tracker.stop()
    data = tracker.final_emissions_data
    return {"energy_kwh": float(data.energy_consumed), "co2_kg": float(co2 or 0.0)}


@torch.no_grad()
def evaluate(model, images, masks, idx, device, batch_size) -> float:
    model.eval()
    scores = []
    for b in batches(idx, batch_size):
        x, y = to_tensors(images[b], masks[b], device)
        logits, _ = model(x)
        scores.append(hard_dice(logits, y).cpu())
    return float(torch.cat(scores).mean())


def default_final_epochs() -> int | None:
    best = []
    for k in (1, 2, 3, 4):
        path = RUNS / f"fold{k}" / "train_metrics.json"
        if path.is_file():
            best.append(json.loads(path.read_text())["best_epoch"])
    return int(np.median(best)) if best else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--val-fold", type=int)
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=None, help="max epochs (CV) / epochs (final)")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=None, help="subsample train set (smoke test)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = get_device()
    name = run_name(None if args.final else args.val_fold)

    data = load_cache(args.size)
    images, masks, folds = data["images"], data["masks"], data["folds"]
    if args.final:
        train_idx, _ = dev_test_split(folds)
        val_idx = None
        epochs = args.epochs or default_final_epochs() or 20
    else:
        train_idx, val_idx = cv_split(folds, args.val_fold)
        epochs = args.epochs or 30
    if args.limit:
        train_idx = np.sort(rng.choice(train_idx, min(args.limit, len(train_idx)), replace=False))
        if val_idx is not None:
            val_idx = np.sort(rng.choice(val_idx, min(args.limit // 4, len(val_idx)), replace=False))

    model = SmallUNet(base=args.base).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_params = count_params(model)
    print(f"[{name}] device={device} params={n_params:,} train={len(train_idx)} "
          f"val={0 if val_idx is None else len(val_idx)} epochs<={epochs}")

    MODELS.mkdir(exist_ok=True)
    (RUNS / name).mkdir(parents=True, exist_ok=True)
    ckpt = MODELS / f"unet_{name}.pt"

    tracker = start_tracker(name)
    t0 = time.perf_counter()
    history, best_dice, best_epoch, stale = [], -1.0, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for b in batches(train_idx, args.batch_size, rng):
            x, y = to_tensors(images[b], masks[b], device)
            x, y = augment(x, y, gen=gen)
            logits, _ = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()

        entry = {"epoch": epoch, "loss": float(np.mean(losses)), "time_s": time.perf_counter() - t0}
        if val_idx is not None:
            entry["val_dice"] = evaluate(model, images, masks, val_idx, device, args.batch_size)
        history.append(entry)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in entry.items()}))

        score = entry.get("val_dice", -entry["loss"])
        if val_idx is None or score > best_dice:
            best_dice, best_epoch, stale = score, epoch, 0
            torch.save({"state_dict": model.state_dict(), "base": args.base, "size": args.size}, ckpt)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop: no val Dice gain for {args.patience} epochs")
                break

    metrics = {
        "run": name,
        "device": str(device),
        "params": n_params,
        "size": args.size,
        "base": args.base,
        "n_train": int(len(train_idx)),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_dice": None if val_idx is None else best_dice,
        "train_time_s": time.perf_counter() - t0,
        **stop_tracker(tracker),
        "history": history,
    }
    (RUNS / name / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {ckpt.name}; best epoch {best_epoch}; "
          f"time {metrics['train_time_s']:.0f}s; energy {metrics['energy_kwh']} kWh")


if __name__ == "__main__":
    main()
