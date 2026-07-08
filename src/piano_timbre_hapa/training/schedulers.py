"""Learning rate scheduler factory."""

from __future__ import annotations

from typing import Any

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau


def build_scheduler(
    optimizer: Optimizer,
    scheduler_name: str,
    training_cfg: dict[str, Any],
) -> torch.optim.lr_scheduler.LRScheduler | ReduceLROnPlateau:
    """Create scheduler from training config."""
    name = scheduler_name.lower()
    if name in ("reduce_on_plateau", "plateau"):
        return ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(training_cfg.get("scheduler_factor", 0.5)),
            patience=int(training_cfg.get("scheduler_patience", 3)),
            min_lr=float(training_cfg.get("min_lr", 1e-6)),
        )
    if name in ("cosine", "cosine_annealing", "cosineannealinglr"):
        t_max = int(training_cfg.get("epochs", 30))
        return CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=float(training_cfg.get("min_lr", 1e-6)),
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def scheduler_step(
    scheduler: torch.optim.lr_scheduler.LRScheduler | ReduceLROnPlateau,
    metric: float | None = None,
) -> None:
    """Step scheduler; pass metric for ReduceLROnPlateau."""
    if isinstance(scheduler, ReduceLROnPlateau):
        if metric is None:
            raise ValueError("ReduceLROnPlateau requires a validation metric.")
        scheduler.step(metric)
    else:
        scheduler.step()
