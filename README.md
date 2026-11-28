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

Export all slices (`data/` is gitignored):

- **Training:** `data/images/*.bin` (int16 row-major bytes), `data/masks/*.bin` (uint8 0/1). Shape is almost always 512×512; **15 slices are 256×256** (`image_shape` in the CSV).
- **Visualization:** `data/visualisation/images/` (uint8 PNG), `data/visualisation/masks/` (0/255 PNG)
- **Metadata:** `data/slices.csv` (paths, dtypes, shape, labels, PID, border, cv fold)

Load one training slice:

```python
import numpy as np

img = np.fromfile("data/images/00002.bin", dtype="<i2").reshape(512, 512)
mask = np.fromfile("data/masks/00002.bin", dtype="u1").reshape(512, 512)
```

```bash

uv run python scripts/export_slices.py
uv run python scripts/export_slices.py --limit 10   # smoke test
```

## Repository structure

- `scripts/` — utilities (e.g. `view_mat.py` for inspecting `.mat` slices)
- `datasets/` — downloaded figshare data (gitignored)
