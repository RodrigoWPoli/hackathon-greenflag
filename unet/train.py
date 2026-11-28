"""Run from the hackathon root: python -m unet.train."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .augment import flip_rotate
from .dataset import TumorDataset, discover_records, split_records
from .metrics import segmentation_loss, segmentation_scores
from .model import UNet


def select_device(name: str):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_initial_weights(model, path):
    """Load model weights only; optimizer and epoch counter start afresh."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            "Expected a U-Net training checkpoint containing model_state_dict"
        )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return checkpoint.get("epoch")


def save_checkpoint(path, model, epoch, val_dice, settings):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "val_dice": val_dice,
            "config": settings,
        },
        path,
    )


def run_epoch(model, loader, device, optimizer=None, augment_generator=None):
    """augment_generator: a torch.Generator enables flip/rotate augmentation (training only)."""
    training = optimizer is not None
    model.train(training)
    total_loss = total_dice = total_iou = count = 0
    with torch.set_grad_enabled(training):
        for image, mask in loader:
            image, mask = image.to(device), mask.to(device)
            if training and augment_generator is not None:
                image, mask = flip_rotate(image, mask, generator=augment_generator)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(image)
            loss = segmentation_loss(logits, mask)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; inspect the inputs and model")
            if training:
                loss.backward()
                optimizer.step()
            dice, iou = segmentation_scores(logits.detach(), mask)
            n = image.shape[0]
            count += n
            total_loss += loss.item() * n
            total_dice += dice.sum().item()
            total_iou += iou.sum().item()
    if not count:
        raise ValueError("Empty data loader")
    return {
        "loss": total_loss / count,
        "dice": total_dice / count,
        "iou": total_iou / count,
    }


def parser():
    p = argparse.ArgumentParser(
        description="Train a 16–256 channel U-Net for binary segmentation"
    )
    p.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    p.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    p.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Initialize weights from a saved best.pt; start a new optimizer and epoch count",
    )
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument(
        "--image-size",
        type=int,
        default=config.IMAGE_SIZE,
        help="Square input size (multiple of 16); smaller is cheaper, e.g. 128",
    )
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=4, help="CPU compute threads")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument(
        "--cache",
        action="store_true",
        help="Preprocess every slice once and keep it in RAM (~1.6 GB); use with --workers 0",
    )
    p.add_argument(
        "--cosine",
        action="store_true",
        help="Cosine learning-rate decay from --lr to 0 over --epochs",
    )
    p.add_argument(
        "--augment",
        action="store_true",
        help="Random horizontal flip + up to 10 degree rotation on training batches",
    )
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Let cuDNN/MIOpen autotune convolution kernels (fixed input size, so it pays off)",
    )
    p.add_argument(
        "--patience", type=int, default=10, help="Early stopping; 0 disables it"
    )
    p.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate best checkpoint once on held-out test patients",
    )
    return p


def main():
    p = parser()
    args = p.parse_args()
    if (
        min(args.epochs, args.batch_size, args.threads) < 1
        or args.workers < 0
        or args.lr <= 0
        or args.patience < 0
        or args.image_size < 16
        or args.image_size % 16
    ):
        p.error(
            "Invalid epochs, batch size, threads, workers, learning rate, patience or image size"
        )
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error("Output directory is not empty; choose a new --output-dir")
    torch.manual_seed(args.seed)
    model = UNet()
    initial_epoch = None
    if args.init_checkpoint is not None:
        args.init_checkpoint = args.init_checkpoint.expanduser().resolve()
        try:
            initial_epoch = load_initial_weights(model, args.init_checkpoint)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            p.error(f"Cannot initialize from {args.init_checkpoint}: {exc}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    args.data_root = args.data_root.expanduser().resolve()
    device = select_device(args.device)
    splits = split_records(discover_records(args.data_root), args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(
        initialized_from_epoch=initial_epoch,
        image_size=args.image_size,
        channels=[16, 32, 64, 128, 256],
        augmentation="flip+rotate10" if args.augment else False,
        device_used=str(device),
        torch_version=str(torch.__version__),
    )
    (args.output_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    manifest = {
        name: [
            {
                "path": str(r.path.relative_to(args.data_root)),
                "patient_id": r.patient_id,
            }
            for r in records
        ]
        for name, records in splits.items()
    }
    (args.output_dir / "splits.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, records in splits.items():
        print(
            f"{name}: {len(records)} images / {len({r.patient_id for r in records})} patients",
            flush=True,
        )
    torch.backends.cudnn.benchmark = args.benchmark
    generator = torch.Generator().manual_seed(args.seed)
    start = time.perf_counter()
    datasets = {
        name: TumorDataset(records, cache=args.cache, image_size=args.image_size)
        for name, records in splits.items()
    }
    if args.cache:
        n_cached = sum(map(len, datasets.values()))
        print(f"Cached {n_cached} slices in {time.perf_counter() - start:.0f}s", flush=True)
    loaders = {
        name: DataLoader(
            datasets[name],
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=args.workers,
            generator=generator if name == "train" else None,
            pin_memory=device.type == "cuda",
        )
        for name, records in splits.items()
    }
    augment_generator = (
        torch.Generator().manual_seed(args.seed + 1) if args.augment else None
    )
    model = model.to(device)
    print(
        f"Device: {device}; trainable parameters: {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.cosine
        else None
    )
    best_dice, stale, history = -1.0, 0, []
    if args.init_checkpoint is not None:
        print(
            f"Loaded weights from {args.init_checkpoint} (source epoch: {initial_epoch}); "
            "starting a new optimizer and epoch count",
            flush=True,
        )
        initial_validation = run_epoch(model, loaders["val"], device)
        best_dice = initial_validation["dice"]
        (args.output_dir / "initial_validation.json").write_text(
            json.dumps(initial_validation, indent=2) + "\n"
        )
        save_checkpoint(args.output_dir / "best.pt", model, 0, best_dice, settings)
        print("Initial validation:", initial_validation, flush=True)
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        training = run_epoch(
            model, loaders["train"], device, optimizer, augment_generator
        )
        validation = run_epoch(model, loaders["val"], device)
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row = {
            "epoch": epoch,
            "train": training,
            "val": validation,
            "seconds": time.perf_counter() - start,
            "lr": lr,
            "peak_cuda_memory_mib": torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None,
        }
        history.append(row)
        (args.output_dir / "history.json").write_text(
            json.dumps(history, indent=2) + "\n"
        )
        print(json.dumps(row), flush=True)
        if validation["dice"] > best_dice:
            best_dice, stale = validation["dice"], 0
            save_checkpoint(
                args.output_dir / "best.pt", model, epoch, best_dice, settings
            )
        else:
            stale += 1
        if args.patience and stale >= args.patience:
            print("Early stopping", flush=True)
            break
    if args.evaluate_test:
        checkpoint = torch.load(
            args.output_dir / "best.pt", map_location=device, weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        result = run_epoch(model, loaders["test"], device)
        (args.output_dir / "test_metrics.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print("Held-out test:", result, flush=True)


if __name__ == "__main__":
    main()
