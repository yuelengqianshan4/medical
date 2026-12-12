"""Samplewise positive-region Dice, full-batch voxel BCE and organ diagnostics."""

import math

import torch
from torch.nn import functional as F


def region_targets(labels, channels):
    if channels == 1:
        return labels > 0
    if channels == 2:
        return torch.cat((labels >= 1, labels == 2), dim=1)
    raise ValueError(f"Unexpected number of organ regions: {channels}")


def positive_weight(step):
    """Positive-voxel BCE weight at a one-based optimizer step."""
    if step < 1:
        raise ValueError("Organ steps start at 1")
    if step == 1:
        return 20.0
    if step >= 200:
        return 1.0
    return 1.0 + 9.5 * (1.0 + math.cos(math.pi * step / 200.0))


def _sample_terms(logits, targets, pos_weight):
    if logits.shape != targets.shape or logits.ndim < 3:
        raise ValueError("Expected matching (batch, region, spatial...) logits and targets")
    z = logits.float().flatten(2)
    y = targets.float().flatten(2)
    p = z.sigmoid()
    positive_count = y.sum(dim=2)
    intersection = (p * y).sum(dim=2)
    denominator = p.sum(dim=2) + positive_count
    dice_error = 1 - (2 * intersection + 1e-5) / (denominator + 1e-5)
    raw_bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=z.new_tensor(pos_weight), reduction="none")
    return dice_error, positive_count > 0, raw_bce


def segmentation_loss(logits, targets, pos_weight=1.0):
    """Average each region's Dice over positive samples and its BCE over all voxels."""
    dice_error, has_positive, raw_bce = _sample_terms(logits, targets, pos_weight)
    dice = (dice_error * has_positive).sum(dim=0) / has_positive.sum(dim=0).clamp_min(1)
    return (dice + .5 * raw_bce.mean(dim=(0, 2))).mean()


def window_losses(logits, targets):
    """Measure the gate's L8/L16 loss gaps at the final unweighted objective."""
    dice_error, has_positive, raw_bce = _sample_terms(logits, targets, 1.0)
    return (dice_error * has_positive + .5 * raw_bce.mean(dim=2)).mean(dim=1)


@torch.no_grad()
def positive_dice_stats(logits, targets):
    if logits.shape != targets.shape or logits.ndim < 3:
        raise ValueError("Expected matching (batch, region, spatial...) logits and targets")
    pred = (logits > 0).flatten(2)
    y = targets.bool().flatten(2)
    positives = y.sum(-1)
    dice = 2.0 * (pred & y).sum(-1) / (pred.sum(-1) + positives).clamp_min(1)
    return (dice * (positives > 0)).sum(), (positives > 0).sum()


def check_step200(running_dice_sum, running_pos_count):
    count = int(running_pos_count)
    value = float(running_dice_sum) / count if count > 0 else 0.0
    if not math.isfinite(value) or value <= 0.15:
        raise RuntimeError(f"Step-200 gate failed: positive-patch Dice {value:.6f} ({count} positives)")
    return value
