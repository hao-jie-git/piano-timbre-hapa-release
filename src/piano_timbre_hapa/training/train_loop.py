"""Training and validation loops for CNN classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        if torch.cuda.is_available():
            try:
                probe = torch.zeros(1, device="cuda")
                _ = probe + 1
                return torch.device("cuda")
            except Exception:
                return torch.device("cpu")
        return torch.device("cpu")
    return torch.device(device_name)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> EpochMetrics:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="train", leave=False)
    for batch_idx, batch in enumerate(progress):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        logits = outputs["logits"]
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)

        if max_batches is not None and batch_idx + 1 >= max_batches:
            break

    return EpochMetrics(loss=total_loss / max(total, 1), accuracy=correct / max(total, 1))


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> EpochMetrics:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="eval", leave=False)
    for batch_idx, batch in enumerate(progress):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        outputs = model(images)
        logits = outputs["logits"]
        loss = criterion(logits, labels)

        total_loss += float(loss.item()) * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)

        if max_batches is not None and batch_idx + 1 >= max_batches:
            break

    return EpochMetrics(loss=total_loss / max(total, 1), accuracy=correct / max(total, 1))


def load_checkpoint(
    path: Path,
    model: nn.Module,
    device: torch.device | None = None,
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Load model (and optional optimizer) weights from checkpoint."""
    map_location = device or "cpu"
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, Any],
    config: dict[str, Any],
    **extra: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "config": config,
    }
    payload.update(extra)
    torch.save(payload, path)


def append_train_log(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def get_device(device_name: str) -> torch.device:
    return _resolve_device(device_name)
