#!/usr/bin/env python3
"""Live presentation demo: U-Net tumour mask + tumour-type prediction, slice by slice.

Final model (see docs/results.md):
  * U-Net        weights/augment_finetune/best.pt   (segmentation, trained on masks only)
  * classifier   masked bottleneck features -> top-128 by F-score -> linear SVM
                 fitted on the U-Net's *train* patients only

By default only slices of the held-out **test patients** are shown: neither the U-Net nor the
classifier ever saw them. --split val shows the validation patients instead (never trained on,
but used for U-Net early stopping and for reporting the classifier's val score).

  python scripts/demo.py --fit      # build weights/augment_finetune/classifier.joblib (once)
  python scripts/demo.py            # interactive window: -> / space = next, <- = previous, q = quit
  python scripts/demo.py --save DIR # write PNGs instead (backup if the projector has no display)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import warnings

import h5py
import joblib
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from classify_unet import build, extract, forward_with_features, pool  # noqa: E402
from seg_model import get_device  # noqa: E402

from unet.dataset import load_mat, preprocess  # noqa: E402
from unet.model import UNet  # noqa: E402

WEIGHTS = REPO / "weights" / "augment_finetune"
CLASSIFIER = WEIGHTS / "classifier.joblib"
CLASSES = ("meningioma", "glioma", "pituitary")
# final config chosen by the pre-set "frugal" rule on train-patient CV (docs/results.md, 6b)
VARIANT, K, KIND = "masked", 128, "linsvm"


def fit_classifier() -> None:
    feats = REPO / "runs" / f"unet_{WEIGHTS.name}" / "feats.npz"
    if not feats.is_file():
        print(f"{feats.relative_to(REPO)} missing: extracting U-Net features (1-2 min)...")
        extract(WEIGHTS, feats, batch_size=16)
    with np.load(feats) as z:
        x, y, part = z[VARIANT], z["labels"], z["part"]
    train = part == "train"
    # a few features are constant on train slices; F-test warns, SelectKBest just ranks them last
    warnings.filterwarnings("ignore", message="Features .* are constant")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.perf_counter()
    clf = build(KIND, K, x.shape[1]).fit(x[train], y[train])
    joblib.dump(
        {"pipeline": clf, "variant": VARIANT, "k": K, "classifier": KIND,
         "n_train_slices": int(train.sum()), "weights": str(WEIGHTS.relative_to(REPO))},
        CLASSIFIER,
    )
    print(f"fitted {KIND} on {train.sum()} train slices in {time.perf_counter() - t0:.2f}s "
          f"-> {CLASSIFIER.relative_to(REPO)}")


def split_slices(n: int, seed: int, split: str = "test") -> list[Path]:
    """n slices of the given split's patients, alternating tumour types so every class appears
    (pituitary first: the clearest case to open the demo with)."""
    records = json.loads((WEIGHTS / "splits.json").read_text())[split]
    by_class: dict[int, list[Path]] = {1: [], 2: [], 3: []}
    for r in records:
        path = REPO / "datasets" / r["path"]
        with h5py.File(path, "r") as f:
            by_class[int(np.asarray(f["cjdata/label"]).squeeze())].append(path)
    rng = random.Random(seed)
    for paths in by_class.values():
        rng.shuffle(paths)
    picked = []
    while len(picked) < n and any(by_class.values()):
        for c in (3, 2, 1):
            if by_class[c] and len(picked) < n:
                picked.append(by_class[c].pop())
    return picked


class Demo:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.unet = UNet().to(device).eval()
        ckpt = torch.load(WEIGHTS / "best.pt", map_location=device, weights_only=True)
        self.unet.load_state_dict(ckpt["model_state_dict"])
        bundle = joblib.load(CLASSIFIER)
        self.clf, self.variant = bundle["pipeline"], bundle["variant"]
        with torch.no_grad():  # warm-up so the first slice on stage is not slow
            forward_with_features(self.unet, torch.zeros(1, 1, 256, 256, device=device))

    @torch.no_grad()
    def predict(self, path: Path) -> dict:
        image, true_mask = load_mat(path)
        with h5py.File(path, "r") as f:
            label = int(np.asarray(f["cjdata/label"]).squeeze())
            pid = "".join(chr(int(c)) for c in np.asarray(f["cjdata/PID"]).reshape(-1)).strip("\x00 ")
        x, y = preprocess(image, true_mask)
        t0 = time.perf_counter()
        logits, feats = forward_with_features(self.unet, x[None].to(self.device))
        feature = pool(logits, feats)[self.variant].cpu().numpy()
        scores = self.clf.decision_function(feature)[0]
        pred = int(self.clf.predict(feature)[0])
        ms = 1000 * (time.perf_counter() - t0)
        pred_mask = (logits[0, 0] > 0).cpu().numpy()
        true_mask = y[0].numpy() > 0.5
        inter = (pred_mask & true_mask).sum()
        total = pred_mask.sum() + true_mask.sum()
        conf = np.exp(scores - scores.max())
        return {
            "image": x[0].numpy(), "pred_mask": pred_mask, "true_mask": true_mask,
            "label": label, "pred": pred, "confidence": conf / conf.sum(), "ms": ms,
            "dice": 2 * inter / total if total else 1.0, "pid": pid, "name": path.name,
        }


def draw(fig, r: dict, index: int, total: int, split: str = "test") -> None:
    fig.clear()
    ax_img, ax_mask, ax_bar = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 0.8]})
    ax_img.imshow(r["image"], cmap="gray")
    ax_img.set_title("MRI slice (input)")
    ax_mask.imshow(r["image"], cmap="gray")
    tint = np.zeros((*r["pred_mask"].shape, 4))
    tint[r["pred_mask"]] = (1.0, 0.15, 0.15, 0.45)
    ax_mask.imshow(tint)
    if r["true_mask"].any():
        ax_mask.contour(r["true_mask"], levels=[0.5], colors="lime", linewidths=1.5)
    ax_mask.set_title(f"U-Net mask (red) vs expert (green)\nDice {r['dice']:.2f}")
    for ax in (ax_img, ax_mask):
        ax.axis("off")

    ok = r["pred"] == r["label"]
    colors = ["#d62728" if i + 1 == r["pred"] else "#bbbbbb" for i in range(3)]
    if ok:
        colors[r["pred"] - 1] = "#2ca02c"
    ax_bar.barh(CLASSES, r["confidence"], color=colors)
    ax_bar.set_xlim(0, 1)
    ax_bar.invert_yaxis()
    ax_bar.set_title("Tumour type")
    for i, v in enumerate(r["confidence"]):
        ax_bar.text(min(v + 0.02, 0.85), i, f"{v:.2f}", va="center")

    verdict = "CORRECT" if ok else "WRONG"
    fig.suptitle(
        f"Predicted: {CLASSES[r['pred'] - 1].upper()}   |   true: {CLASSES[r['label'] - 1]}   "
        f"[{verdict}]\n"
        f"{split} patient {r['pid']}, slice {r['name']}  ({index + 1}/{total})  -  "
        f"inference {r['ms']:.0f} ms",
        fontsize=13, color="#2ca02c" if ok else "#d62728",
    )
    ax_bar.set_xlabel("classifier score (softmax of SVM margins)\n->/space: next   <-: previous   q: quit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="store_true", help="(re)build the classifier and exit")
    parser.add_argument("--n", type=int, default=30, help="number of test slices to cycle through")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("test", "val"), default="test",
                        help="which held-out patients to show")
    parser.add_argument("--slice", type=Path, nargs="+", help="show these .mat files instead")
    parser.add_argument("--save", type=Path, help="write PNGs to this folder, no window")
    args = parser.parse_args()

    if args.fit or not CLASSIFIER.is_file():
        fit_classifier()
        if args.fit:
            return

    import matplotlib

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = get_device()
    demo = Demo(device)
    paths = args.slice or split_slices(args.n, args.seed, args.split)
    print(f"device={device}; {len(paths)} {args.split} slices")
    fig = plt.figure(figsize=(15, 6.5), layout="constrained")

    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        right = 0
        for i, p in enumerate(paths):
            r = demo.predict(p)
            right += r["pred"] == r["label"]
            draw(fig, r, i, len(paths), args.split)
            fig.savefig(args.save / f"{i + 1:02d}_{p.stem}.png", dpi=110)
        print(f"wrote {len(paths)} PNGs to {args.save} ({right}/{len(paths)} correct)")
        return

    state = {"i": 0}

    def show() -> None:
        draw(fig, demo.predict(paths[state["i"]]), state["i"], len(paths), args.split)
        fig.canvas.draw_idle()

    def on_key(event) -> None:
        if event.key in ("right", " ", "n"):
            state["i"] = (state["i"] + 1) % len(paths)
        elif event.key in ("left", "p"):
            state["i"] = (state["i"] - 1) % len(paths)
        else:
            return
        show()

    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()


if __name__ == "__main__":
    main()
