# Hackathon GreenFlag 2026: Brain Tumor MRI Classification

Proof of concept for the GreenFlag 2026 hackathon (Humani'TN × Neura'TN, Telecom Nancy). The brief asks how a tumor classification model based on medical imaging could be optimized.

The goal is to build and optimize a classifier for brain tumor MRI images with an **ethical and frugal** approach, and to explain every step to the jury. The full brief (in French) is in [`sujet.pdf`](sujet.pdf).

## Dataset

[Figshare brain tumor dataset](https://doi.org/10.6084/m9.figshare.1512427) by Jun Cheng: 3064 T1-weighted contrast-enhanced MRI slices from 233 patients, stored as `.mat` files.

| Label | Tumor type |
|-------|------------|
| 1 | Meningioma |
| 2 | Glioma |
| 3 | Pituitary tumor |

Each record also includes the patient ID, tumor border coordinates and a binary tumor mask.

> The Hugging Face redistribution of this dataset is unofficial and contains documentation errors. It is used for previewing only, never for training or evaluation.

## Key considerations

- **No patient leakage:** train/test splits are made by patient ID, so a patient never appears in both.
- **Data preparation:** the `.mat` files have to be converted and the data cleaned before training.
- **Frugality:** prefer lightweight models and track compute cost.

## Setup (uv)

Python **3.12+**, dependencies in `pyproject.toml` / `uv.lock`. Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync                 # create .venv and install dependencies
uv sync --group dev     # include ruff + pytest
```

Preview one slice:

```bash
uv run python scripts/view_mat.py datasets/brainTumorDataPublic_1-766/2.mat
```

Two exports, both gitignored:

- **Views** (`visualize/`): original-resolution PNGs for inspection. `images/` is per-slice uint8; `masks/` is 0/255. These files are not the training tensors.
- **Training** (`data/`): 256×256 full slices. `images/*.bin` is float32, already z-scored with the mean and standard deviation of the train patients (`norm_stats.json`). `masks/*.bin` is uint8 {0, 1}. `slices.csv` has the patient ID, tumor type, presence (1 if the mask has any tumor pixel), `split` (`train` or `test`), and `cv_fold` (1–5 on train patients; empty on test).

The test set is 20% of patients (seed 42). No patient is in both splits. The five CV folds cover only the train patients. No augmentation is applied.

```python
import numpy as np

img = np.fromfile("data/images/00002.bin", dtype="<f4").reshape(256, 256)
mask = np.fromfile("data/masks/00002.bin", dtype="uint8").reshape(256, 256)
```

```bash
uv run python scripts/export_views.py
uv run python scripts/prepare_slices.py
uv run python scripts/prepare_slices.py --limit 10   # smoke test; refits the split on those slices
```

## Repository structure

- `scripts/` — utilities (e.g. `view_mat.py` for inspecting `.mat` slices)
- `datasets/` — downloaded figshare data (gitignored)
