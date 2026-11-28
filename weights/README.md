# U-Net weights backup (2026-11-28 14:03)

Checkpoints from `python -m unet.train` (unet/model.py, 1,940,817 params, 256x256 input),
trained on an AMD Radeon 880M (ROCm). Split: seed 42, by patient (see splits.json).

- `weights/baseline/`: no augmentation, stopped at epoch 33; best val Dice 0.613 (IoU 0.515) @ epoch 27.
- `weights/augment/`: `--augment --cache`, early-stopped at epoch 43 (37.7 min, ~53 s/epoch); best val Dice 0.686 (IoU 0.582) @ epoch 33.

Load: `torch.load(path, weights_only=True)["model_state_dict"]` into `unet.model.UNet()`,
or `python -m unet.predict <file.mat> --checkpoint weights/baseline/best.pt`.
