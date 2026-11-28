#!/usr/bin/env python3
"""Lightweight classifiers on frozen U-Net features.

  --cv    : for each feature variant x classifier, train on each fold's training patients and
            score on its validation fold; report mean +- std  -> runs/cv_summary.csv
  --final : fit the chosen variant/classifier on all dev patients, evaluate ONCE on the test fold
            -> runs/final/test_report.json, runs/final/test_preds.csv
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from pipeline import CLASS_NAMES, RUNS
from splits import DEV_FOLDS, cv_split, dev_test_split

VARIANTS = ("gap", "multiscale", "masked")


def make_classifier(kind: str):
    if kind == "logreg":
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    elif kind == "linsvm":
        clf = LinearSVC(C=0.1, class_weight="balanced", max_iter=5000)
    else:
        raise ValueError(kind)
    return make_pipeline(StandardScaler(), clf)


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rec = recall_score(y_true, y_pred, labels=[1, 2, 3], average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        **{f"recall_{name}": float(r) for name, r in zip(CLASS_NAMES, rec, strict=True)},
    }


def load_feats(name: str) -> dict[str, np.ndarray]:
    path = RUNS / name / "feats.npz"
    if not path.is_file():
        raise SystemExit(f"{path} not found: run extract_features.py for {name}")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def run_cv(folds_to_use: list[int]) -> pd.DataFrame:
    rows = []
    for k in folds_to_use:
        f = load_feats(f"fold{k}")
        train, val = cv_split(f["folds"], k)
        y = f["labels"]
        for variant in VARIANTS:
            for kind in ("logreg", "linsvm"):
                t0 = time.perf_counter()
                clf = make_classifier(kind).fit(f[variant][train], y[train])
                fit_s = time.perf_counter() - t0
                pred = clf.predict(f[variant][val])
                rows.append({"fold": k, "variant": variant, "classifier": kind,
                             "fit_s": fit_s, **scores(y[val], pred)})
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(RUNS / "cv_per_fold.csv", index=False)
    metrics = [c for c in per_fold.columns if c not in ("fold", "variant", "classifier")]
    summary = per_fold.groupby(["variant", "classifier"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.sort_values("macro_f1_mean", ascending=False).reset_index()
    summary.to_csv(RUNS / "cv_summary.csv", index=False)
    return summary


def best_from_cv() -> tuple[str, str]:
    path = RUNS / "cv_summary.csv"
    if not path.is_file():
        return "masked", "logreg"
    top = pd.read_csv(path).iloc[0]
    return top["variant"], top["classifier"]


def run_final(variant: str | None, kind: str | None) -> dict:
    cv_variant, cv_kind = best_from_cv()
    variant, kind = variant or cv_variant, kind or cv_kind
    f = load_feats("final")
    dev, test = dev_test_split(f["folds"])
    y = f["labels"]
    clf = make_classifier(kind).fit(f[variant][dev], y[dev])
    pred = clf.predict(f[variant][test])
    report = {
        "variant": variant,
        "classifier": kind,
        "n_dev": int(len(dev)),
        "n_test": int(len(test)),
        "n_test_patients": int(np.unique(f["pids"][test]).size),
        **scores(y[test], pred),
        "confusion_matrix": confusion_matrix(y[test], pred, labels=[1, 2, 3]).tolist(),
        "test_mean_dice": float(f["dice"][test].mean()),
    }
    (RUNS / "final" / "test_report.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame({"slice_id": f["slice_ids"][test], "PID": f["pids"][test],
                  "y_true": y[test], "y_pred": pred, "dice": f["dice"][test]}
                 ).to_csv(RUNS / "final" / "test_preds.csv", index=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cv", action="store_true")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--folds", type=int, nargs="+", default=list(DEV_FOLDS))
    parser.add_argument("--variant", choices=VARIANTS, default=None)
    parser.add_argument("--classifier", choices=("logreg", "linsvm"), default=None)
    args = parser.parse_args()

    if args.cv:
        summary = run_cv(args.folds)
        cols = ["variant", "classifier", "macro_f1_mean", "macro_f1_std",
                "balanced_accuracy_mean", "accuracy_mean"]
        print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    else:
        report = run_final(args.variant, args.classifier)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
