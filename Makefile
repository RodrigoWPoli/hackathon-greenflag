# Presentation demo. Uses the ROCm venv (AMD laptop GPU) when it exists, otherwise the
# project's uv env (CPU / NVIDIA). Override with: make run PY="uv run python"
ROCM_PY := $(HOME)/venv/312ns3/bin/python
PY ?= $(if $(wildcard $(ROCM_PY)),$(ROCM_PY),uv run python)

CLASSIFIER := weights/augment_finetune/classifier.joblib

.PHONY: run run-val demo-png classifier test

## Interactive demo: MRI, predicted vs expert mask, tumour-type scores (-> next, <- previous, q quit)
run: $(CLASSIFIER)
	$(PY) scripts/demo.py

## Same demo on the validation patients (never trained on; used for early stopping / val scores)
run-val: $(CLASSIFIER)
	$(PY) scripts/demo.py --split val

## Same slides as PNGs in demo_png/ (backup if the projector machine has no display)
demo-png: $(CLASSIFIER)
	$(PY) scripts/demo.py --save demo_png

## Fit the final classifier on the U-Net's train patients
classifier $(CLASSIFIER):
	$(PY) scripts/demo.py --fit

test:
	$(PY) -m pytest -q unet/tests tests
