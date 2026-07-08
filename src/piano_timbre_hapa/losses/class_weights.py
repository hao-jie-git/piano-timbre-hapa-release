"""Class weight utilities computed from training split only."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset

from piano_timbre_hapa.data.download import load_dataset_split


def compute_class_counts(labels: list[int] | np.ndarray, num_classes: int) -> np.ndarray:
    """Count samples per class id."""
    counter = Counter(int(label) for label in labels)
    counts = np.zeros(num_classes, dtype=np.int64)
    for class_id in range(num_classes):
        counts[class_id] = counter.get(class_id, 0)
    return counts


def counts_to_weights(counts: np.ndarray, mode: str = "inverse") -> np.ndarray:
    """Convert class counts to normalized weights."""
    counts = counts.astype(np.float64)
    if mode == "inverse":
        weights = np.zeros_like(counts)
        nonzero = counts > 0
        weights[nonzero] = 1.0 / counts[nonzero]
    elif mode == "effective":
        beta = 0.999
        effective_num = 1.0 - np.power(beta, counts)
        weights = np.zeros_like(counts)
        nonzero = effective_num > 0
        weights[nonzero] = (1.0 - beta) / effective_num[nonzero]
    else:
        raise ValueError(f"Unsupported weight mode: {mode}")

    total = weights.sum()
    if total <= 0:
        return np.ones_like(weights) / len(weights)
    return weights / total * len(weights)


def compute_class_weights_from_dataset(
    ds: Dataset,
    num_classes: int,
    mode: str = "inverse",
) -> torch.Tensor:
    """Compute class weights tensor from a Hugging Face dataset split."""
    labels = [int(label) for label in ds["label"]]
    counts = compute_class_counts(labels, num_classes)
    weights = counts_to_weights(counts, mode=mode)
    return torch.tensor(weights, dtype=torch.float32)


def compute_class_weights_from_train_split(
    hf_name: str,
    config_name: str,
    train_split: str,
    cache_dir: str | Path,
    num_classes: int,
    mode: str = "inverse",
) -> torch.Tensor:
    """Load train split and compute class weights (never use test/val for this)."""
    ds = load_dataset_split(hf_name, config_name, train_split, cache_dir)
    return compute_class_weights_from_dataset(ds, num_classes=num_classes, mode=mode)
