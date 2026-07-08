"""Advanced CNN trainer with extended validation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from piano_timbre_hapa.evaluation.metrics import compute_classification_metrics
from piano_timbre_hapa.training.early_stopping import EarlyStopping
from piano_timbre_hapa.training.schedulers import scheduler_step
from piano_timbre_hapa.training.train_loop import EpochMetrics, save_checkpoint


@dataclass
class ValidationMetrics:
    loss: float
    accuracy: float
    macro_f1: float
    weighted_f1: float
    top3_accuracy: float
    logits: np.ndarray = field(repr=False)
    targets: np.ndarray = field(repr=False)


class Trainer:
    """Train CNN with early stopping, scheduler, and val Macro-F1 monitoring."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
        label_names: list[str],
        scheduler: LRScheduler | ReduceLROnPlateau | None = None,
        early_stopping: EarlyStopping | None = None,
        monitor_metric: str = "val_macro_f1",
        checkpoint_dir: Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.label_names = label_names
        self.scheduler = scheduler
        self.early_stopping = early_stopping
        self.monitor_metric = monitor_metric
        self.checkpoint_dir = checkpoint_dir
        self.config = config or {}
        self.best_monitor_value = float("-inf")
        self.best_epoch = 0

    def train(
        self,
        epochs: int,
        max_batches: int | None = None,
        on_epoch_end: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Run training loop and return per-epoch log rows."""
        log_rows: list[dict[str, Any]] = []

        for epoch in range(1, epochs + 1):
            train_metrics = self._train_one_epoch(max_batches=max_batches)
            val_metrics = self._validate(max_batches=max_batches)

            row = {
                "epoch": epoch,
                "train_loss": train_metrics.loss,
                "train_acc": train_metrics.accuracy,
                "val_loss": val_metrics.loss,
                "val_acc": val_metrics.accuracy,
                "val_macro_f1": val_metrics.macro_f1,
                "val_weighted_f1": val_metrics.weighted_f1,
                "val_top3_acc": val_metrics.top3_accuracy,
                "lr": float(self.optimizer.param_groups[0]["lr"]),
            }
            log_rows.append(row)

            monitor_value = self._get_monitor_value(row)
            is_best = monitor_value >= self.best_monitor_value
            if is_best:
                self.best_monitor_value = monitor_value
                self.best_epoch = epoch
                self._save_checkpoint("best_model.pth", epoch, row)

            self._save_checkpoint("last_model.pth", epoch, row)

            if self.scheduler is not None:
                scheduler_step(self.scheduler, metric=monitor_value)

            if self.early_stopping is not None:
                self.early_stopping.step(monitor_value)
                if self.early_stopping.should_stop:
                    break

            if on_epoch_end is not None:
                on_epoch_end(epoch, row, is_best)

        return log_rows

    def _get_monitor_value(self, row: dict[str, Any]) -> float:
        key = self.monitor_metric
        if key in row:
            return float(row[key])
        # Fallback: try without "val_" prefix, then hardcoded defaults
        bare = key[4:] if key.startswith("val_") else key
        if bare in row:
            return float(row[bare])
        return float(row.get("val_macro_f1", row["val_acc"]))

    def _train_one_epoch(self, max_batches: int | None = None) -> EpochMetrics:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        progress = tqdm(self.train_loader, desc="train", leave=False)
        for batch_idx, batch in enumerate(progress):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(images)
            logits = outputs["logits"]
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += float(loss.item()) * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += labels.size(0)

            if max_batches is not None and batch_idx + 1 >= max_batches:
                break

        return EpochMetrics(loss=total_loss / max(total, 1), accuracy=correct / max(total, 1))

    @torch.no_grad()
    def _validate(self, max_batches: int | None = None) -> ValidationMetrics:
        self.model.eval()
        total_loss = 0.0
        all_logits: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        progress = tqdm(self.val_loader, desc="eval", leave=False)
        for batch_idx, batch in enumerate(progress):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            outputs = self.model(images)
            logits = outputs["logits"]
            loss = self.criterion(logits, labels)

            total_loss += float(loss.item()) * labels.size(0)
            all_logits.append(logits.cpu().numpy())
            all_targets.append(labels.cpu().numpy())

            if max_batches is not None and batch_idx + 1 >= max_batches:
                break

        logits_arr = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, len(self.label_names)))
        targets_arr = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0,), dtype=np.int64)
        metrics = compute_classification_metrics(logits_arr, targets_arr, self.label_names)
        n_samples = max(len(targets_arr), 1)

        return ValidationMetrics(
            loss=total_loss / n_samples,
            accuracy=metrics["accuracy"],
            macro_f1=metrics["macro_f1"],
            weighted_f1=metrics["weighted_f1"],
            top3_accuracy=metrics["top3_accuracy"],
            logits=logits_arr,
            targets=targets_arr,
        )

    def _save_checkpoint(self, filename: str, epoch: int, metrics: dict[str, Any]) -> None:
        if self.checkpoint_dir is None:
            return
        save_checkpoint(
            self.checkpoint_dir / filename,
            self.model,
            self.optimizer,
            epoch,
            metrics,
            self.config,
        )
