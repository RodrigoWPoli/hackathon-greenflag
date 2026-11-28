# U-Net weights backup (2026-11-28 15:07)

Checkpoints from `python -m unet.train` (unet/model.py, 1,940,817 params, 256x256 input),
trained on an AMD Radeon 880M (ROCm). Split: seed 42, by patient (see splits.json).

- `weights/baseline/`: no augmentation, stopped at epoch 33; best val Dice 0.613 (IoU 0.515) @ epoch 27.
- `weights/augment/`: `--augment --cache`, early-stopped at epoch 43 (37.7 min, ~53 s/epoch); best val Dice 0.686 (IoU 0.582) @ epoch 33.
- `weights/augment_cosine/`: `--augment --cosine --patience 15`, process crashed at epoch 34/50 (29.8 min); best val Dice 0.672 (IoU 0.570) @ epoch 29.
- `weights/augment_finetune/`: **best model.** `--init-checkpoint weights/augment/best.pt --lr 1e-4 --cosine --augment`, 20 epochs max, early-stopped at 12 (10 min); initial val Dice 0.686, best 0.704 (IoU 0.605) @ epoch 2.

All runs use the same seed-42 patient split, so `splits.json` is identical (stored in baseline/ and augment/).

Load: `torch.load(path, weights_only=True)["model_state_dict"]` into `unet.model.UNet()`,
or `python -m unet.predict <file.mat> --checkpoint weights/baseline/best.pt`.
