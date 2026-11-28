"""Save a prediction and overlay at the preprocessed 256x256 resolution."""

import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from .dataset import load_mat, preprocess
from .model import UNet
from .train import select_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mat_file", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("unet/predictions"))
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if not 0 < args.threshold < 1 or args.threads < 1:
        p.error("Threshold must be between 0 and 1; threads must be positive")
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    model = UNet().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    image, _ = load_mat(args.mat_file, require_mask=False)
    x, _ = preprocess(image)
    batch = x.unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        probability = model(batch).sigmoid()[0, 0].cpu().numpy()
    elapsed = time.perf_counter() - start
    mask = probability >= args.threshold
    gray = (x[0].numpy() * 255).round().astype(np.uint8)
    overlay = np.repeat(gray[..., None], 3, axis=2)
    overlay[mask] = (0.6 * overlay[mask] + 0.4 * np.array([255, 0, 0])).astype(np.uint8)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.mat_file.stem
    for suffix, array in [
        ("image", gray),
        ("mask", mask.astype(np.uint8) * 255),
        ("overlay", overlay),
    ]:
        Image.fromarray(array).save(args.output_dir / f"{stem}_{suffix}.png")
    np.save(args.output_dir / f"{stem}_probabilities.npy", probability)
    print(
        f"Saved 256x256 predictions to {args.output_dir}; forward + transfer: {elapsed:.3f}s (single run)"
    )


if __name__ == "__main__":
    main()
