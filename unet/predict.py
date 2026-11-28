"""Save a prediction and overlay at the preprocessed 256x256 resolution."""

import argparse
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image, ImageDraw
import torch

from .dataset import load_mat, preprocess
from .model import UNet
from .train import select_device


def make_overlay(gray, mask, color):
    overlay = np.repeat(gray[..., None], 3, axis=2)
    overlay[mask] = (0.6 * overlay[mask] + 0.4 * np.array(color)).astype(np.uint8)
    return overlay


def save_comparison(gray, original_mask, prediction_overlay, path):
    original_overlay = make_overlay(gray, original_mask, [0, 255, 0])
    panels = [
        ("Imagem", np.repeat(gray[..., None], 3, axis=2)),
        ("Mascara original (verde)", original_overlay),
        ("Predicao (vermelho)", prediction_overlay),
    ]
    height, width = gray.shape
    header = 30
    comparison = Image.new("RGB", (3 * width, height + header), "white")
    draw = ImageDraw.Draw(comparison)
    for i, (title, array) in enumerate(panels):
        comparison.paste(Image.fromarray(array), (i * width, header))
        draw.text((i * width + 8, 8), title, fill="black")
    comparison.save(path)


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
    # Reference annotations are used only for visualization, never as model inputs.
    with h5py.File(args.mat_file, "r") as f:
        has_reference = "tumorMask" in f["cjdata"]
    image, original_mask = load_mat(args.mat_file, require_mask=has_reference)
    # Use the input size the checkpoint was trained with (older checkpoints: 256).
    image_size = checkpoint.get("config", {}).get("image_size", 256)
    x, original_mask = preprocess(image, original_mask, image_size)
    batch = x.unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        probability = model(batch).sigmoid()[0, 0].cpu().numpy()
    elapsed = time.perf_counter() - start
    mask = probability >= args.threshold
    gray = (x[0].numpy() * 255).round().astype(np.uint8)
    overlay = make_overlay(gray, mask, [255, 0, 0])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.mat_file.stem
    for suffix, array in [
        ("image", gray),
        ("mask", mask.astype(np.uint8) * 255),
        ("overlay", overlay),
    ]:
        Image.fromarray(array).save(args.output_dir / f"{stem}_{suffix}.png")
    np.save(args.output_dir / f"{stem}_probabilities.npy", probability)
    if original_mask is not None:
        comparison_path = args.output_dir / f"{stem}_comparison.png"
        save_comparison(gray, original_mask[0].numpy() > 0.5, overlay, comparison_path)
        print(f"Saved original/predicted mask comparison to {comparison_path}")
    else:
        print("No tumorMask in input .mat; reference comparison skipped")
    print(
        f"Saved {image_size}x{image_size} predictions to {args.output_dir}; forward + transfer: {elapsed:.3f}s (single run)"
    )


if __name__ == "__main__":
    main()
