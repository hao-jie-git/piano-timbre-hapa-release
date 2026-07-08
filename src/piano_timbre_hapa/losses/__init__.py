"""Loss functions for piano timbre classification."""

import torch

from piano_timbre_hapa.losses.class_weights import (
    compute_class_weights_from_dataset,
    compute_class_weights_from_train_split,
)
from piano_timbre_hapa.losses.focal_loss import FocalLoss

__all__ = [
    "FocalLoss",
    "compute_class_weights_from_dataset",
    "compute_class_weights_from_train_split",
    "build_loss",
]


def build_loss(
    loss_cfg: dict,
    class_weights: torch.Tensor | None = None,
) -> torch.nn.Module:
    """Build loss module from config. Uses focal OR weighted CE, not both."""
    import torch.nn as nn

    name = str(loss_cfg.get("name", "cross_entropy")).lower()
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))

    if name == "focal":
        alpha = class_weights if loss_cfg.get("use_class_weights", False) else None
        return FocalLoss(
            gamma=float(loss_cfg.get("gamma", 2.0)),
            alpha=alpha,
            reduction=str(loss_cfg.get("reduction", "mean")),
        )

    if name in ("cross_entropy", "ce", "weighted_ce"):
        weight = class_weights if loss_cfg.get("use_class_weights", False) else None
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)

    raise ValueError(f"Unsupported loss name: {name}")
