# U-Net training log (2026-11-28)

Segmentation U-Net from `unet/` (`unet/model.py`: 16→256 channels, 1,940,817 parameters, no pretrained weights), trained with `python -m unet.train`.

- **Loss:** BCE + Dice.
- **Optimizer:** AdamW, lr 3e-4 unless noted.
- **Split:** fixed patient-level split, seed 42: 163 / 35 / 35 patients = 2159 / 468 / 437 slices (train / val / test).
- **Hardware:** laptop with an AMD Ryzen AI 9 365. Its integrated Radeon 880M GPU (`gfx1150`) runs through ROCm 7.2 with PyTorch `2.12.0.dev+rocm7.2` (venv `~/venv/312ns3`). The CPU has 20 threads.

Checkpoints and histories are in `weights/` (see `weights/README.md`).

## 1. Hardware: can it train on the GPU?

- **The project `.venv`:** PyTorch `2.15.0+cu132`, a CUDA build that supports NVIDIA GPUs only. On this machine it reports `torch.cuda.is_available() = False`.
- **A ROCm build of PyTorch:** the AMD GPU shows up as `cuda`, so `unet.train --device auto` uses it with no code change.

Compute-only benchmark (synthetic batch of 8 at 256×256; forward, backward and optimizer step):

| Device | ms / batch | Train compute / epoch |
|---|---|---|
| Radeon 880M (ROCm) | 143 | ~0.6 min |
| CPU, 20 threads | 495 | ~2.2 min |

The GPU is about **3.5× faster** than the CPU.

## 2. Speeding up an epoch

| Setup | Time / epoch |
|---|---|
| Original command (`--workers 0`, first run, files cold on disk) | 106 s |
| `--workers 4` | **~45–54 s** |
| Pure GPU compute (lower bound) | ~41–44 s |

Data loading alone (800 images; files already in the OS cache):

| `--workers` | 800 images | Per train epoch |
|---|---|---|
| 0 | 3.1 s | ~8 s |
| 4 | 1.1 s | ~3 s |
| 8 | 0.8 s | ~2 s |

Loading is not the bottleneck. The 106 s first epoch came from one-time costs: files read cold from disk and ROCm compiling its kernels on first use.

### Batch size and precision (train compute / epoch)

| Batch | fp32 | bf16 autocast |
|---|---|---|
| 8 | **43 s** | 72 s |
| 16 | 83 s | 79 s |
| 32 | 79 s | 101 s |

Kernel autotuning and memory layout (batch 8):

| Variant | ms / batch | Train compute / epoch |
|---|---|---|
| default | 162 | 44 s |
| `cudnn.benchmark` | 150 | 41 s |
| `channels_last` | 153 | 41 s |
| benchmark + channels_last | 244 | 66 s |

**Conclusion:** batch 8 in fp32 with the default memory layout is the fastest setting on this GPU. Larger batches, bf16 and `channels_last` don't help.

### RAM cache (`--cache`) and autotune (`--benchmark`), 3-epoch test

| Setup | Epoch 1 | Epochs 2–3 | Val Dice @3 |
|---|---|---|---|
| `--workers 4` | 45 s | 48–54 s | 0.357 |
| `--cache --workers 0` | 49 s | 51–52 s | 0.358 |
| `--cache --benchmark` | **163 s** (autotuning) | 47–51 s | 0.358 |

- Filling the cache takes 12 s for all 3064 slices, about 1.6 GB of RAM. The cached samples are bit-identical to the uncached ones.
- Training is GPU-bound, so the cache doesn't make it faster. It does free the CPU and disk.
- `--benchmark` costs about 110 s once and saves about 2 s per epoch, so it only pays off after roughly 50 epochs.

## 3. Training runs (model selection on validation)

| Run | Command flags | Best val Dice | Val IoU | Best epoch | Epochs run | Time | s / epoch |
|---|---|---|---|---|---|---|---|
| baseline | `--workers 4` | 0.613 | 0.515 | 27 | 33 (stopped manually) | 28.8 min | 52 |
| augment | `--augment --cache` | 0.686 | 0.582 | 33 | 43 (early stop) | 37.7 min | 53 |
| augment_cosine | `--augment --cosine --patience 15 --cache` | 0.672 | 0.570 | 29 | 34 (process crashed) | 29.8 min | 53 |
| **augment_finetune** | `--init-checkpoint weights/augment/best.pt --lr 1e-4 --cosine --augment --cache` | **0.704** | **0.605** | 2 | 12 (early stop) | 10.0 min | 50 |

- **`--augment`:** random horizontal flip plus a rotation of up to ±10°. Image and mask get the identical transform (nearest-neighbour for the mask). It is applied to training batches only.
- **`--cosine`:** cosine learning-rate decay from `--lr` down to 0 over `--epochs`.
- **augment_finetune:** before any update, it scored val Dice 0.686, which matches the source checkpoint.

### Overfitting: train vs val Dice

| Run | Train Dice | Val Dice | Gap |
|---|---|---|---|
| baseline (epoch 31) | 0.825 | 0.557 | 0.27 |
| augment (epoch 15) | 0.658 | 0.598 | 0.06 |
| augment (best, epoch 33) | 0.770 | 0.686 | 0.08 |

Without augmentation the model overfits from about epoch 17 onward. Augmentation keeps the gap small.

### augment vs baseline, same epoch (val Dice)

| Epoch | baseline | augment | augment_cosine |
|---|---|---|---|
| 5 | 0.460 | 0.486 | 0.469 |
| 10 | 0.511 (best 0.544) | 0.559 | 0.518 (best 0.539) |
| 15 | 0.550 (best 0.573) | 0.598 (best 0.603) | 0.564 (best 0.606) |
| 20 | 0.585 (best 0.598) | 0.618 | 0.627 (best 0.644) |
| 25 | 0.595 (best 0.598) | 0.664 | 0.634 (best 0.651) |
| 30 | 0.573 (best 0.613) | 0.640 (best 0.676) | 0.657 (best 0.672) |

### augment_cosine: last epochs before the crash

| Epoch | LR | Train Dice | Val Dice |
|---|---|---|---|
| 29 | 1.2e-4 | 0.776 | **0.672** (best) |
| 30 | 1.1e-4 | 0.778 | 0.657 |
| 31 | 1.0e-4 | 0.782 | 0.665 |
| 32 | 9.5e-5 | 0.791 | 0.655 |
| 33 | 8.6e-5 | 0.792 | 0.659 |
| 34 | 7.8e-5 | 0.799 | 0.661 |

## 4. Held-out test (35 patients, 437 slices)

Each model was evaluated **once**, after it had been selected on validation. The test ranking matches the validation ranking.

| Run | Val Dice | Test Dice | Test IoU | Test loss |
|---|---|---|---|---|
| baseline | 0.613 | 0.653 | 0.557 | 0.400 |
| augment | 0.686 | 0.714 | 0.610 | 0.333 |
| augment_cosine | 0.672 | 0.710 | 0.611 | 0.337 |
| **augment_finetune** | **0.704** | **0.738** | **0.640** | **0.303** |

Raw numbers are in `weights/test_metrics.json`.

**Takeaways**

- Augmentation is the main gain: about +0.06 Dice on both validation and test, for the same compute.
- The cosine schedule from scratch did not beat a constant learning rate, although that run crashed with 16 epochs of decay left.
- A short low-learning-rate fine-tune adds about +0.02 for 10 extra minutes. Its best epoch is a single peak (epoch 2), so part of that gain may be noise.
- Since the test set has now been used, any further tuning should be done on validation only, or with patient-level cross-validation.

## 5. Would a Rust rewrite help?

No.

- About 85% of each epoch is GPU convolutions running in MIOpen. A Rust version (`tch-rs` bindings to libtorch, or `burn`) would call the same kernels, or slower ones.
- Data loading is the only part Rust could speed up, and it already costs about 2–3 s per epoch running in parallel, or 0 with `--cache`.
- A rewrite would also be code the team has to defend to the jury. For frugality, lower input resolution (`--image-size 128`, about 4× less compute, not yet run) and fewer epochs are the better levers.

## Reproduce

```bash
source ~/venv/312ns3/bin/activate      # PyTorch +rocm; with NVIDIA, the project env works too
python -m unet.train --epochs 50 --batch-size 8 --cache --workers 0 --augment --output-dir unet/runs/augment
python -m unet.train --init-checkpoint unet/runs/augment/best.pt --epochs 20 --lr 1e-4 --cosine \
  --augment --cache --workers 0 --batch-size 8 --seed 42 --patience 10 --output-dir unet/runs/augment_finetune
```
