"""Calibration metrics."""

from __future__ import annotations

import numpy as np


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    x = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(x)
    return exp / exp.sum(axis=1, keepdims=True)


def negative_log_likelihood(logits: np.ndarray, targets: np.ndarray) -> float:
    probs = softmax_probs(logits)
    p = probs[np.arange(len(targets)), targets]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


def brier_score(logits: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    probs = softmax_probs(logits)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(targets)), targets] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    logits: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> float:
    probs = softmax_probs(logits)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def calibration_metrics(logits: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    from piano_timbre_hapa.evaluation.metrics import compute_classification_metrics

    label_names = [str(i) for i in range(logits.shape[1])]
    cls = compute_classification_metrics(logits, targets, label_names)
    probs = softmax_probs(logits)
    return {
        "nll": negative_log_likelihood(logits, targets),
        "brier_score": brier_score(logits, targets, logits.shape[1]),
        "ece": expected_calibration_error(logits, targets),
        "accuracy": cls["accuracy"],
        "macro_f1": cls["macro_f1"],
        "top3_accuracy": cls["top3_accuracy"],
        "mean_confidence": float(probs.max(axis=1).mean()),
    }
