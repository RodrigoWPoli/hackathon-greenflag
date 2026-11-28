# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Early stage. `sujet.pdf` is the hackathon brief (in French, scanned with no text layer). `scripts/view_mat.py` previews a single `.mat` slice. The dataset goes in `datasets/` (gitignored).

## Environment

Python 3.12, managed with uv (`pyproject.toml` + `uv.lock`). Runtime dependencies are in `[project]`. ruff and pytest are in the `dev` group.

```bash
uv sync                                   # create/update .venv
uv add <pkg>                              # add a dependency
uv run python scripts/view_mat.py datasets/<dir>/2.mat --mask
uv run ruff check . && uv run ruff format .
uv run pytest                             # single test: uv run pytest path/to/test.py::test_name
```

Team members have different hardware (some have no GPU). Code should pick the device at runtime (e.g. CUDA if available, else CPU) and never hard-code a GPU.

## The task (from `sujet.pdf`)

GreenFlag Hackathon 2026 (Humani'TN × Neura'TN, Telecom Nancy), dated 2026-11-28. The goal is a **proof of concept** that builds and optimizes a **brain tumor classifier on MRI images**, done **ethically and frugally**. Every step must be explainable to a jury. The presentation and process count as much as the model does.

### Dataset

- Official source: figshare, https://doi.org/10.6084/m9.figshare.1512427 (Jun Cheng). **Only this dataset may be used for classification.**
- The Hugging Face copy (`huseyincavus/Brain_Cancer_MRI_Classsification`) is an unofficial conversion with documentation errors. Use it only for quick previews, never for training or evaluation.
- 3064 images from 233 patients, stored as `.mat` files. Each record holds a label (1 = meningioma, 2 = glioma, 3 = pituitary tumor), a patient ID, the image, tumor border coordinates, and a binary tumor mask.
- These `.mat` files are MATLAB v7.3 (HDF5): `scipy.io.loadmat` fails on them, so use `h5py` (the fields are under the `cjdata` group).
- MATLAB or Python are allowed, along with any libraries the team can understand and defend.

### Hard constraints

- **Patient-level data leakage:** a patient must never appear in both train and test splits. Split by patient ID (e.g. `GroupKFold` / `GroupShuffleSplit` on PID), never by image.
- The data needs cleaning and preparation before use (format conversion and more; the brief says its list of issues is non-exhaustive).
- Frugality is graded: prefer lightweight models and preprocessing, measure compute cost, and justify each choice.

### Grading (indicative)

- 30%: innovation, technical quality, and frugality of choices
- 30%: how well the solution fits the problem
- 25%: clarity and quality of the presentation
- 15%: task distribution and organization

Unfinished work still counts, so document the steps taken.
