#!/usr/bin/env python3
"""Tumour-type classifier on features of an already-trained `unet/` U-Net (no U-Net training).

Protocol (patient-level, follows the U-Net's own split in <weights>/splits.json):
  * model selection : GroupKFold(5) by PID inside the U-Net's *train* patients
  * reported score  : fit on train patients, score on the U-Net's *val* patients
  * --final         : additionally score the U-Net's *test* patients (do this once, at the end)

Feature scoring: before the classifier, each feature gets an ANOVA F-score (how well it separates
the 3 classes) and only the top k are kept (SelectKBest). It sits *inside* the sklearn pipeline,
so it is fit on each fold's training patients only (no leakage). k = 0 means "all features".
--pick frugal (default) keeps the fewest features whose CV macro-F1 is within one std of the best
(the one-standard-error rule); --pick best takes the highest mean.

The U-Net saw train-patient masks (never labels); val/test patients were never trained on.
Features are cached in runs/unet_<weights dir name>/feats.npz, so re-running is cheap.

  python scripts/classify_unet.py --weights weights/augment
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from classify import make_classifier, scores
from seg_model import get_device

from unet.dataset import load_mat, preprocess
from unet.model import UNet

VARIANTS = ("gap", "multiscale", "masked")
CLASSIFIERS = ("logreg", "linsvm")
# which U-Net layer each feature dimension comes from (channels 16/32/64/128/256)
LAYERS = (("enc1", 16), ("enc2", 32), ("enc3", 64), ("enc4", 128), ("bottleneck", 256))
VARIANT_BLOCKS = {
    "gap": (("bottleneck", 256),),
    "multiscale": LAYERS,
    "masked": (("bottleneck_in_tumour", 256), ("bottleneck", 256)),
}


def feature_names(variant: str) -> list[str]:
    return [f"{layer}[{c}]" for layer, n in VARIANT_BLOCKS[variant] for c in range(n)]


def build(kind: str, k: int, n_features: int):
    """scaler -> (optional) top-k F-score selection -> linear classifier."""
    pipe = make_classifier(kind)
    if 0 < k < n_features:
        pipe.steps.insert(1, ("select", SelectKBest(f_classif, k=k)))
    return pipe


@torch.no_grad()
def forward_with_features(
    model: UNet, x: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Same computation as UNet.forward, but also returns encoder + bottleneck activations."""
    s1 = model.enc1(x)
    s2 = model.enc2(model.pool(s1))
    s3 = model.enc3(model.pool(s2))
    s4 = model.enc4(model.pool(s3))
    b = model.bottleneck(model.pool(s4))
    logits = model.out(model.up4(model.up3(model.up2(model.up1(b, s4), s3), s2), s1))
    return logits, [s1, s2, s3, s4, b]


def pool(logits: torch.Tensor, feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    b = feats[-1]
    gap = b.mean((2, 3))
    multiscale = torch.cat([f.mean((2, 3)) for f in feats], dim=1)
    weight = F.adaptive_avg_pool2d(torch.sigmoid(logits), b.shape[-2:])
    masked = (b * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1e-6)
    return {
        "gap": gap,
        "multiscale": multiscale,
        "masked": torch.cat([masked, gap], dim=1),
    }


def extract(weights: Path, out: Path, batch_size: int) -> None:
    splits = json.loads((weights / "splits.json").read_text())
    rows = [
        (r["path"], r["patient_id"], part)
        for part in ("train", "val", "test")
        for r in splits[part]
    ]
    device = get_device()
    model = UNet().to(device).eval()
    ckpt = torch.load(weights / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    acc: dict[str, list[np.ndarray]] = {k: [] for k in (*VARIANTS, "dice")}
    labels = []
    t0 = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        xs, ys = [], []
        for path, _, _ in rows[start : start + batch_size]:
            mat = REPO / "datasets" / path
            x, y = preprocess(*load_mat(mat))  # the U-Net's own preprocessing
            xs.append(x)
            ys.append(y)
            with h5py.File(mat, "r") as f:
                labels.append(int(np.asarray(f["cjdata/label"]).squeeze()))
        x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
        logits, feats = forward_with_features(model, x)
        for k, v in pool(logits, feats).items():
            acc[k].append(v.cpu().numpy().astype(np.float32))
        pred = (logits > 0).float()
        inter = (pred * y).sum((1, 2, 3))
        acc["dice"].append(
            (2 * inter / (pred.sum((1, 2, 3)) + y.sum((1, 2, 3))).clamp_min(1e-6))
            .cpu()
            .numpy()
        )
        print(
            f"\rextracted {min(start + batch_size, len(rows))}/{len(rows)}",
            end="",
            flush=True,
        )
    elapsed = time.perf_counter() - t0
    print(
        f"\n{len(rows)} slices in {elapsed:.1f}s ({1000 * elapsed / len(rows):.1f} ms/slice)"
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        **{k: np.concatenate(v) for k, v in acc.items()},
        labels=np.array(labels),
        paths=np.array([r[0] for r in rows]),
        pids=np.array([r[1] for r in rows]),
        part=np.array([r[2] for r in rows]),
        extract_s=elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=REPO / "weights" / "augment",
        help="dir with best.pt + splits.json from `python -m unet.train`",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[8, 16, 32, 64, 128, 0],
        help="top-k features kept by F-score (0 = all)",
    )
    parser.add_argument("--pick", choices=("frugal", "best"), default="frugal")
    parser.add_argument("--refresh", action="store_true", help="re-extract features")
    parser.add_argument(
        "--final", action="store_true", help="also score the held-out test set"
    )
    args = parser.parse_args()

    run_dir = REPO / "runs" / f"unet_{args.weights.resolve().name}"
    feats_path = run_dir / "feats.npz"
    if args.refresh or not feats_path.is_file():
        extract(args.weights.resolve(), feats_path, args.batch_size)
    with np.load(feats_path) as z:
        f = {k: z[k] for k in z.files}

    part, y, pids = f["part"], f["labels"], f["pids"]
    train, val, test = (np.flatnonzero(part == p) for p in ("train", "val", "test"))
    for a, b in ((train, val), (train, test), (val, test)):
        assert not set(pids[a]) & set(pids[b]), "patient leakage between U-Net splits"
    print(
        f"patients train/val/test = {[np.unique(pids[i]).size for i in (train, val, test)]}, "
        f"U-Net Dice val {f['dice'][val].mean():.3f} test {f['dice'][test].mean():.3f}"
    )

    # 1) model selection: patient-grouped CV inside the train patients only
    rows = []
    for fold, (tr, va) in enumerate(GroupKFold(5).split(train, groups=pids[train])):
        tr, va = train[tr], train[va]
        for variant in VARIANTS:
            n_feat = f[variant].shape[1]
            for k in sorted({min(k, n_feat) if k else n_feat for k in args.k}):
                for kind in CLASSIFIERS:
                    t0 = time.perf_counter()
                    clf = build(kind, k, n_feat).fit(f[variant][tr], y[tr])
                    rows.append(
                        {
                            "fold": fold,
                            "variant": variant,
                            "k": k,
                            "classifier": kind,
                            "fit_s": time.perf_counter() - t0,
                            **scores(y[va], clf.predict(f[variant][va])),
                        }
                    )
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(run_dir / "cv_per_fold.csv", index=False)
    cv = per_fold.drop(columns="fold").groupby(["variant", "k", "classifier"])
    summary = cv.agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.sort_values("macro_f1_mean", ascending=False).reset_index()
    summary.to_csv(run_dir / "cv_summary.csv", index=False)
    print("\nCV on U-Net train patients (5 patient-grouped folds), top 15:")
    cols = ["variant", "k", "classifier", "macro_f1_mean", "macro_f1_std"]
    cols += ["balanced_accuracy_mean", "fit_s_mean"]
    fmt = {"float_format": lambda v: f"{v:.3f}", "index": False}
    print(summary[cols].head(15).to_string(**fmt))
    print("\nmacro-F1 vs k (best classifier per variant and k):")
    curve = summary.groupby(["variant", "k"])["macro_f1_mean"].max().unstack("variant")
    print(curve.to_string(float_format=lambda v: f"{v:.3f}"))

    # 2) pick a config, fit on all train patients, score on val (and test with --final)
    top = summary.iloc[0]
    if args.pick == "frugal":
        ok = summary[
            summary["macro_f1_mean"] >= top["macro_f1_mean"] - top["macro_f1_std"]
        ]
        top = ok.sort_values(["k", "macro_f1_mean"], ascending=[True, False]).iloc[0]
    variant, k, kind = top["variant"], int(top["k"]), top["classifier"]
    n_feat = f[variant].shape[1]
    clf = build(kind, k, n_feat).fit(f[variant][train], y[train])
    report = {
        "weights": str(args.weights),
        "pick": args.pick,
        "variant": variant,
        "classifier": kind,
        "n_features_in": int(n_feat),
        "n_features_used": int(k),
        "cv_macro_f1": [float(top["macro_f1_mean"]), float(top["macro_f1_std"])],
        "extract_s": float(f["extract_s"]),
    }

    # feature ranking: F-scores computed on train patients only
    f_score, p_val = f_classif(f[variant][train], y[train])
    ranking = pd.DataFrame(
        {"feature": feature_names(variant), "f_score": f_score, "p_value": p_val}
    ).sort_values("f_score", ascending=False)
    ranking["kept"] = np.arange(len(ranking)) < k
    ranking.to_csv(run_dir / f"feature_ranking_{variant}.csv", index=False)
    print(f"\ntop features of {variant} by F-score (train patients):")
    print(ranking.head(10).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    kept = ranking[ranking["kept"]]["feature"].str.split("[", regex=False).str[0]
    print("kept features per layer:", kept.value_counts().to_dict())
    for name, idx in (("val", val), ("test", test)) if args.final else (("val", val),):
        pred = clf.predict(f[variant][idx])
        report[name] = {
            "n_slices": int(idx.size),
            "n_patients": int(np.unique(pids[idx]).size),
            **scores(y[idx], pred),
            "confusion_matrix": confusion_matrix(
                y[idx], pred, labels=[1, 2, 3]
            ).tolist(),
        }
    (run_dir / ("final_report.json" if args.final else "val_report.json")).write_text(
        json.dumps(report, indent=2)
    )
    print(f"\npicked ({args.pick}) = {variant}, k={k}/{n_feat}, {kind}")
    print(
        json.dumps({k: v for k, v in report.items() if k in ("val", "test")}, indent=2)
    )


if __name__ == "__main__":
    main()
