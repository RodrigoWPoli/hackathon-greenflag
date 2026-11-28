#!/usr/bin/env python3
"""Run the full cross-validation: for each dev fold, train U-Net -> extract features; then classify.

Extra arguments are forwarded to train_unet.py, e.g.  run_cv.py --folds 1 -- --epochs 5 --size 128
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from pipeline import RUNS
from splits import DEV_FOLDS

HERE = Path(__file__).resolve().parent


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(HERE / script), *args]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="+", default=list(DEV_FOLDS))
    parser.add_argument("train_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    train_args = [a for a in args.train_args if a != "--"]

    for k in args.folds:
        run("train_unet.py", "--val-fold", str(k), *train_args)
        run("extract_features.py", "--val-fold", str(k))
    run("classify.py", "--cv", "--folds", *map(str, args.folds))

    total_s, total_kwh = 0.0, 0.0
    for k in args.folds:
        m = json.loads((RUNS / f"fold{k}" / "train_metrics.json").read_text())
        total_s += m["train_time_s"]
        total_kwh += m["energy_kwh"] or 0.0
        print(f"fold {k}: val Dice {m['best_val_dice']:.3f} (epoch {m['best_epoch']}), "
              f"{m['train_time_s'] / 60:.1f} min, {m['energy_kwh']} kWh")
    print(f"CV U-Net training total: {total_s / 60:.1f} min, {total_kwh:.4f} kWh")


if __name__ == "__main__":
    main()
