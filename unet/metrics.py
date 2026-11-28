import torch
from torch.nn import functional as F


def segmentation_loss(logits, target):
    probability = logits.sigmoid()
    axes = (1, 2, 3)
    intersection = (probability * target).sum(axes)
    dice = (2 * intersection + 1e-6) / (probability.sum(axes) + target.sum(axes) + 1e-6)
    return F.binary_cross_entropy_with_logits(logits, target) + (1 - dice).mean()


@torch.no_grad()
def segmentation_scores(logits, target, threshold=0.5):
    """Per-image Dice and IoU. Empty prediction + empty target scores 1."""
    prediction = logits.sigmoid() >= threshold
    target = target > 0.5
    axes = (1, 2, 3)
    intersection = (prediction & target).sum(axes).float()
    total = prediction.sum(axes) + target.sum(axes)
    union = (prediction | target).sum(axes)
    dice = torch.where(total > 0, 2 * intersection / total.clamp_min(1), 1.0)
    iou = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
    return dice, iou
