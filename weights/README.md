# U-Net weights backup (2026-11-28 13:32)

Checkpoints from `python -m unet.train` (unet/model.py, 1,940,817 params, 256x256 input),
trained on an AMD Radeon 880M (ROCm). Split: seed 42, by patient (see splits.json).

- `weights/baseline/`: no augmentation, stopped at epoch 33; best val Dice 0.613 (IoU 0.515) @ epoch 27.
- `weights/augment_partial/`: `--augment --cache`, training still in progress at backup time: 11 epochs, best val Dice 0.581 @ 11.

Load: `torch.load(path, weights_only=True)["model_state_dict"]` into `unet.model.UNet()`,
or `python -m unet.predict <file.mat> --checkpoint weights/baseline/best.pt`.
