#!/usr/bin/env python3
"""Presentation figures from the final run -> runs/final/figures/.

  overlays.png     : test slices with ground-truth (green) vs predicted (red) tumour contour,
                     true/predicted class in the title (correct and misclassified examples)
  confusion.png    : test confusion matrix
  dice_by_class.png: segmentation Dice per tumour type on the test fold
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from extract_features import load_model
from pipeline import CLASS_NAMES, RUNS, load_cache, to_tensors
from seg_model import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12, help="number of overlay examples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    final = RUNS / "final"
    figs = final / "figures"
    figs.mkdir(exist_ok=True)
    preds = pd.read_csv(final / "test_preds.csv")
    report = json.loads((final / "test_report.json").read_text())

    device = get_device()
    model, size = load_model("final", device)
    data = load_cache(size)
    pos = {sid: i for i, sid in enumerate(data["slice_ids"])}

    # Show about two-thirds correct and one-third misclassified examples.
    wrong = preds[preds.y_true != preds.y_pred]
    right = preds[preds.y_true == preds.y_pred]
    n_wrong = min(len(wrong), args.n // 3)
    n_right = min(len(right), args.n - n_wrong)
    pick = pd.concat([
        right.sample(n_right, random_state=args.seed),
        wrong.sample(n_wrong, random_state=args.seed),
    ])

    idx = np.array([pos[s] for s in pick.slice_id])
    with torch.no_grad():
        x, _ = to_tensors(data["images"][idx], data["masks"][idx], device)
        pred_masks = (model(x)[0] > 0).squeeze(1).cpu().numpy()

    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    for ax, (_, r), i, pm in zip(axes.flat, pick.iterrows(), idx, pred_masks, strict=False):
        ax.imshow(data["images"][i], cmap="gray")
        ax.contour(data["masks"][i], levels=[0.5], colors="lime", linewidths=1)
        if pm.any():
            ax.contour(pm, levels=[0.5], colors="red", linewidths=1)
        ok = r.y_true == r.y_pred
        ax.set_title(f"true {CLASS_NAMES[r.y_true - 1]}\npred {CLASS_NAMES[r.y_pred - 1]}"
                     f"  Dice {r.dice:.2f}", fontsize=8, color="black" if ok else "crimson")
        ax.axis("off")
    for ax in list(axes.flat)[len(pick):]:
        ax.axis("off")
    fig.suptitle("Test fold: ground truth (green) vs U-Net prediction (red)")
    fig.tight_layout()
    fig.savefig(figs / "overlays.png", dpi=130)
    plt.close(fig)

    cm = np.array(report["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks(range(3), CLASS_NAMES, rotation=20)
    ax.set_yticks(range(3), CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test macro-F1 {report['macro_f1']:.3f}")
    fig.tight_layout()
    fig.savefig(figs / "confusion.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    groups = [preds.dice[preds.y_true == c].to_numpy() for c in (1, 2, 3)]
    ax.boxplot(groups, tick_labels=CLASS_NAMES)
    ax.set_ylabel("Dice")
    ax.set_title("Segmentation quality per tumour type (test)")
    fig.tight_layout()
    fig.savefig(figs / "dice_by_class.png", dpi=130)
    plt.close(fig)
    print(f"wrote figures to {figs.relative_to(RUNS.parent)}")


if __name__ == "__main__":
    main()
