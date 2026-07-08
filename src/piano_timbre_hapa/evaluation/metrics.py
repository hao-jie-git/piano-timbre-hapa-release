"""Classification metrics for model evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_topk_accuracy(logits: np.ndarray, targets: np.ndarray, k: int = 3) -> float:
    """Compute top-k accuracy from logits and integer targets."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got shape {logits.shape}")
    if targets.ndim != 1:
        raise ValueError(f"targets must be 1D, got shape {targets.shape}")
    topk = np.argsort(logits, axis=1)[:, -k:]
    hits = np.any(topk == targets[:, None], axis=1)
    return float(np.mean(hits))


def compute_classification_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    label_names: list[str],
) -> dict:
    """Compute accuracy, F1 scores, report, and confusion matrix."""
    preds = logits.argmax(axis=1)
    accuracy = float(accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))
    top3_acc = compute_topk_accuracy(logits, targets, k=3)

    labels = list(range(len(label_names)))
    report = classification_report(
        targets,
        preds,
        labels=labels,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(targets, preds, labels=labels)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "top3_accuracy": top3_acc,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "predictions": preds.tolist(),
        "targets": targets.tolist(),
    }
