"""Clean metric helpers for audited rerun experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    r2_score,
)


NA_REASON_NO_SCORES = "top3_not_available_without_scores"


@dataclass(frozen=True)
class TopKResult:
    """Top-k accuracy result with an optional NA reason."""

    value: float
    reason: str | None = None

    @property
    def is_na(self) -> bool:
        return math.isnan(self.value)


def softmax(scores: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    arr = np.asarray(scores, dtype=float)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_topk_accuracy_clean(
    scores: np.ndarray | None,
    targets: np.ndarray,
    k: int = 3,
) -> TopKResult:
    """Compute top-k accuracy without treating missing scores as zero."""
    if scores is None:
        return TopKResult(float("nan"), NA_REASON_NO_SCORES)

    score_arr = np.asarray(scores)
    target_arr = np.asarray(targets)
    if score_arr.ndim != 2:
        raise ValueError(f"scores must be 2D, got shape {score_arr.shape}")
    if target_arr.ndim != 1:
        raise ValueError(f"targets must be 1D, got shape {target_arr.shape}")
    if score_arr.shape[0] != target_arr.shape[0]:
        raise ValueError("scores and targets must have the same number of rows")

    k_eff = min(int(k), score_arr.shape[1])
    topk = np.argsort(score_arr, axis=1)[:, -k_eff:]
    hits = np.any(topk == target_arr[:, None], axis=1)
    return TopKResult(float(np.mean(hits)), None)


def expected_calibration_error(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute ECE from probabilities and integer targets."""
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == targets
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (conf > left) & (conf <= right)
        if left == 0.0:
            mask = (conf >= left) & (conf <= right)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(correct[mask]))
        bin_conf = float(np.mean(conf[mask]))
        ece += float(np.mean(mask)) * abs(bin_acc - bin_conf)
    return float(ece)


def multiclass_brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    """Compute multiclass Brier score."""
    one_hot = np.zeros_like(probs, dtype=float)
    one_hot[np.arange(len(targets)), targets] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_clean_classification_metrics(
    targets: np.ndarray,
    predictions: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    label_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute audited classification metrics.

    Missing score-based metrics are represented as NaN plus a reason. They are
    never replaced by zero.
    """
    target_arr = np.asarray(targets, dtype=int)
    if scores is not None:
        score_arr = np.asarray(scores, dtype=float)
        pred_arr = score_arr.argmax(axis=1)
    elif predictions is not None:
        score_arr = None
        pred_arr = np.asarray(predictions, dtype=int)
    else:
        raise ValueError("Either predictions or scores must be provided")

    if pred_arr.shape[0] != target_arr.shape[0]:
        raise ValueError("predictions and targets must have the same number of rows")

    if label_names:
        labels = list(range(len(label_names)))
        names = label_names
    elif score_arr is not None:
        labels = list(range(score_arr.shape[1]))
        names = [str(label) for label in labels]
    else:
        labels = sorted(np.unique(np.concatenate([target_arr, pred_arr])).tolist())
        names = [str(label) for label in labels]

    accuracy = float(accuracy_score(target_arr, pred_arr))
    top3 = compute_topk_accuracy_clean(score_arr, target_arr, k=3)
    if not top3.is_na and top3.value + 1e-12 < accuracy:
        raise ValueError("Top-3 accuracy cannot be lower than accuracy")

    precision, recall, f1, support = precision_recall_fscore_support(
        target_arr,
        pred_arr,
        labels=labels,
        zero_division=0,
    )
    per_class = [
        {
            "class_id": int(label),
            "class_name": str(name),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
            "error_rate": float(1.0 - r),
        }
        for label, name, p, r, f, s in zip(labels, names, precision, recall, f1, support)
    ]

    metrics: dict[str, Any] = {
        "accuracy": accuracy,
        "macro_f1": float(f1_score(target_arr, pred_arr, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(target_arr, pred_arr, average="weighted", zero_division=0)),
        "top3_accuracy": top3.value,
        "top3_reason": top3.reason,
        "confusion_matrix": confusion_matrix(target_arr, pred_arr, labels=labels).tolist(),
        "per_class": per_class,
        "predictions": pred_arr.tolist(),
        "targets": target_arr.tolist(),
    }

    if score_arr is not None:
        probs = softmax(score_arr)
        metrics["ece"] = expected_calibration_error(probs, target_arr)
        metrics["nll"] = float(log_loss(target_arr, probs, labels=labels))
        metrics["brier"] = multiclass_brier_score(probs, target_arr)
    else:
        metrics["ece"] = float("nan")
        metrics["nll"] = float("nan")
        metrics["brier"] = float("nan")
    return metrics


def compute_score_regression_metrics(reference: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute score regression metrics for timbre scoring."""
    y_true = np.asarray(reference, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("reference and predicted score arrays must have the same shape")
    diff = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }
