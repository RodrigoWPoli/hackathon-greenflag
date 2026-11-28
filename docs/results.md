# Classifier results (partial, 2026-11-28)

Tumour-type classifier (meningioma / glioma / pituitary) built on a **frozen, already-trained U-Net**:
the U-Net segments the tumour, we reuse its internal features, and only a small linear classifier is trained.
Script: `scripts/classify_unet.py`. Raw outputs: `runs/unet_<weights>/`.

> **Status:** test scores exist for baseline (frugal), augment_cosine and augment_finetune (both picks); see section 6b.
> The plain `augment` U-Net has not been scored on test.
> **Proposed final model:** augment_finetune U-Net + frugal pick (128 of 512 masked features, linear SVM):
> **test macro-F1 0.914, accuracy 0.931** (val 0.860).

## 1. Pipeline

1. **U-Net (frozen):** `unet/model.py`, about 1.94 M parameters, input 256×256, trained only on tumour masks (never on tumour type).
2. **Features:** each slice is summarised by averaging U-Net activations into one vector:
   - `gap`: deepest layer (bottleneck) averaged over the whole image (256 features)
   - `multiscale`: every encoder layer plus the bottleneck, averaged (496 features)
   - `masked`: bottleneck averaged **inside the predicted tumour**, plus `gap` (512 features)
3. **Feature scoring:** each feature gets an ANOVA F-score (how well it separates the 3 classes), and only the top *k* are kept (`SelectKBest`).
4. **Classifier:** standardisation, then logistic regression or linear SVM (class-balanced).

## 2. Data split (patient-level, no leakage)

The U-Net's own split (`splits.json`, seed 42) is reused, so no patient appears in two parts (checked in code).

| Part | Patients | Slices | Used for |
|---|---|---|---|
| train | 163 (70%) | 2159 | U-Net training; classifier training and model selection (5-fold CV grouped by patient) |
| val | 35 (15%) | 468 | reported score |
| test | 35 (15%) | 437 | held out; scored once with `--final` |

Feature scoring sits *inside* the sklearn pipeline, so in every fold it only sees that fold's training patients.

## 3. Feature set × classifier (augment U-Net, all features, no selection)

5-fold patient-grouped CV on the train patients:

| Features | Classifier | Macro-F1 (mean ± std) | Balanced acc. | Fit time |
|---|---|---|---|---|
| masked | logreg | 0.862 ± 0.041 | 0.871 | 0.23 s |
| masked | linsvm | 0.855 ± 0.030 | 0.866 | 0.91 s |
| multiscale | logreg | 0.852 ± 0.025 | 0.861 | 0.10 s |
| multiscale | linsvm | 0.851 ± 0.023 | 0.861 | 0.36 s |
| gap | linsvm | 0.847 ± 0.030 | 0.855 | 0.18 s |
| gap | logreg | 0.843 ± 0.040 | 0.851 | 0.06 s |

All six land within the fold-to-fold noise; `gap` (256 features) costs about 0.02 macro-F1.

**Validation (35 patients), masked + logreg, all 512 features:** accuracy 0.885, balanced acc. 0.876, **macro-F1 0.868**.

| True \ Predicted | meningioma | glioma | pituitary | Recall |
|---|---|---|---|---|
| meningioma | 76 | 11 | 5 | 0.83 |
| glioma | 23 | 200 | 2 | 0.89 |
| pituitary | 8 | 5 | 138 | 0.91 |

## 4. Feature scoring: macro-F1 against number of features kept (*k*)

Augment U-Net, 5-fold CV on train patients, best classifier for each cell:

| k | gap | masked | multiscale |
|---|---|---|---|
| 8 | 0.714 | 0.738 | 0.713 |
| 16 | 0.759 | 0.765 | 0.770 |
| 32 | 0.816 | 0.828 | 0.811 |
| 64 | 0.821 | 0.833 | 0.847 |
| **128** | 0.850 | **0.865** | 0.858 |
| all | 0.847 (256) | 0.862 (512) | 0.852 (496) |

**Takeaway:** keeping 128 features is as good as keeping all of them (2–4× fewer); the score drops clearly below 64.

**Which features matter** (multiscale, k = 64, F-scores on train patients): kept features come from every layer:
bottleneck 27, enc2 13, enc4 12, enc3 6, enc1 6. Both deep (abstract) and shallow (texture) features help.
Full ranking: `runs/unet_augment/feature_ranking_<variant>.csv`.

## 5. Selection rules and chosen configurations

- **`best`:** highest CV macro-F1.
- **`frugal`** (default): fewest features within one standard deviation of the best (the one-standard-error rule).

| U-Net | Pick | Features used | Classifier | Val macro-F1 | Test macro-F1 |
|---|---|---|---|---|---|
| augment | best | 128 of 512 (masked) | linsvm | 0.873 | not run |
| augment | frugal | 64 of 496 (multiscale) | linsvm | 0.852 | not run |
| baseline | frugal | 64 of 512 (masked) | logreg | 0.772 | **0.841** |

Augment, frugal pick, validation confusion matrix (accuracy 0.872, balanced acc. 0.862):

| True \ Predicted | meningioma | glioma | pituitary | Recall |
|---|---|---|---|---|
| meningioma | 71 | 9 | 12 | 0.77 |
| glioma | 29 | 192 | 4 | 0.85 |
| pituitary | 1 | 5 | 145 | 0.96 |

## 6. Held-out test result (only finished run)

Baseline U-Net (no augmentation), frugal pick: masked features, top 64 of 512, logistic regression, trained on the 163 train patients.

| | Val (35 patients) | **Test (35 patients)** |
|---|---|---|
| Accuracy | 0.801 | **0.870** |
| Balanced accuracy | 0.773 | **0.853** |
| Macro-F1 | 0.772 | **0.841** |
| Recall meningioma | 0.63 | 0.78 |
| Recall glioma | 0.84 | 0.87 |
| Recall pituitary | 0.85 | 0.91 |

Test confusion matrix:

| True \ Predicted | meningioma | glioma | pituitary |
|---|---|---|---|
| meningioma | 58 | 14 | 2 |
| glioma | 21 | 161 | 4 |
| pituitary | 11 | 5 | 161 |

## 6b. Cosine U-Nets: held-out test results

Same protocol (classifier trained on the 163 train patients, scored on val and test). Feature extraction on CPU.

| U-Net (val Dice) | Pick | Features used | Classifier | CV macro-F1 | Val macro-F1 | **Test macro-F1** | Test acc. |
|---|---|---|---|---|---|---|---|
| **augment_finetune** (0.704) | **frugal** | **128 of 512** (masked) | linsvm | 0.876 ± 0.039 | 0.860 | **0.914** | 0.931 |
| augment_finetune (0.704) | best | 512 of 512 (masked) | logreg | 0.885 ± 0.036 | 0.853 | 0.890 | 0.908 |
| augment_cosine (0.672) | best | 512 of 512 (masked) | logreg | 0.861 ± 0.031 | 0.830 | 0.882 | 0.904 |
| augment_cosine (0.672) | frugal | 64 of 496 (multiscale) | linsvm | 0.833 ± 0.019 | 0.821 | 0.844 | 0.870 |
| baseline (0.613) | frugal | 64 of 512 (masked) | logreg | 0.839 ± 0.023 | 0.772 | 0.841 | 0.870 |

`augment_cosine` = trained from scratch with a cosine learning rate (cut at epoch 34 by a reboot).
`augment_finetune` = `augment` checkpoint fine-tuned with cosine LR, lr 1e-4, early-stopped after 12 epochs.

**Final model test confusion matrix** (augment_finetune, frugal):

| True \ Predicted | meningioma | glioma | pituitary | Recall |
|---|---|---|---|---|
| meningioma | 70 | 4 | 0 | 0.95 |
| glioma | 14 | 171 | 1 | 0.92 |
| pituitary | 11 | 0 | 166 | 0.94 |

Kept features: 106 from the bottleneck (whole image) and 22 from the bottleneck inside the predicted tumour.

**Feature-scoring curve** for augment_finetune (5-fold CV on train patients, best classifier per cell):

| k | gap | masked | multiscale |
|---|---|---|---|
| 8 | 0.721 | 0.721 | 0.676 |
| 16 | 0.773 | 0.779 | 0.775 |
| 32 | 0.794 | 0.817 | 0.808 |
| 64 | 0.826 | 0.838 | 0.833 |
| 128 | 0.840 | 0.876 | 0.859 |

**Takeaways:**
- Better segmentation gives better classification: U-Net Dice 0.61 → 0.67 → 0.70 tracks test macro-F1 0.84 → 0.88 → 0.91.
- With the fine-tuned U-Net, 128 features beat all 512 on test (0.914 against 0.890).
- Test is higher than val in every run (by 3–7 points): the 35 test patients are easier. Report about 0.86–0.91.
- The test set has now been scored 5 times. The final model is chosen by *val* U-Net Dice and the pre-set frugal rule, not by test score.

## 7. Compute cost (frugality)

| Step | Cost |
|---|---|
| U-Net training | done separately (augment: 37.7 min, about 53 s/epoch, AMD Radeon 880M integrated GPU) |
| Feature extraction (3064 slices) | 47 s, 15 ms/slice (integrated GPU); about 2 min, 40 ms/slice (CPU) |
| Classifier fit | 0.05–1 s |
| Full CV grid (3 feature sets × 6 k × 2 classifiers × 5 folds) | about 24 s from cached features |

Energy was not measured (codecarbon not installed).

## 8. Caveats to state

- Scores are **per slice**; 35 patients per split means a few hard patients move the score a lot (val vs test differs by about 7 points for baseline). Report roughly 0.80–0.85, not a precise figure.
- The U-Net used the val patients for early stopping (masks only, no tumour-type labels).
- The U-Net segments its training patients slightly better, so the classifier trains on slightly cleaner features than it sees at evaluation. If anything, scores are mildly pessimistic.
- Main error everywhere: **meningioma ↔ glioma** confusion; pituitary is easiest.

## 9. Still to do

- Lock the final model (proposed: augment_finetune + frugal) and stop looking at test results.
- Optionally refit the classifier on train + val (198 patients) before the final test.
- Install codecarbon to log energy.
