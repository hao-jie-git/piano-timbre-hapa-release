"""Aggregate slice-level probabilities to audio-level predictions."""

from __future__ import annotations

import numpy as np


def aggregate_probabilities(
    probabilities: np.ndarray,
    method: str = "confidence_weighted",
    min_confidence: float | None = None,
) -> np.ndarray:
    """Aggregate slice probabilities into a single distribution."""
    if probabilities.ndim != 2:
        raise ValueError(f"probabilities must be 2D, got shape {probabilities.shape}")
    if probabilities.size == 0:
        raise ValueError("probabilities array is empty.")

    confidences = probabilities.max(axis=1)
    mask = np.ones(len(probabilities), dtype=bool)
    if min_confidence is not None:
        mask = confidences >= min_confidence
    probs = probabilities[mask]
    conf = confidences[mask]
    if probs.size == 0:
        probs = probabilities
        conf = confidences

    method = method.lower()
    if method in ("average", "average_prob", "mean"):
        return probs.mean(axis=0)
    if method in ("confidence_weighted", "weighted"):
        weights = conf / max(conf.sum(), 1e-8)
        return (probs * weights[:, None]).sum(axis=0)
    if method in ("max_confidence", "max"):
        return probs[int(np.argmax(conf))]
    if method in ("filtered_average", "filtered"):
        return probs.mean(axis=0)
    raise ValueError(f"Unsupported aggregation method: {method}")


def topk_from_probabilities(
    probabilities: np.ndarray,
    label_names: list[str],
    k: int = 3,
) -> list[dict]:
    """Return top-k classes with probabilities."""
    k = min(k, len(probabilities))
    indices = np.argsort(probabilities)[::-1][:k]
    return [
        {
            "class_id": int(idx),
            "class_name": label_names[int(idx)],
            "probability": float(probabilities[int(idx)]),
        }
        for idx in indices
    ]


def compute_slice_stability(
    probabilities: np.ndarray,
    predicted_labels: np.ndarray,
) -> dict:
    """Compute consistency metrics across slices."""
    confidences = probabilities.max(axis=1)
    num_slices = int(len(predicted_labels))
    if num_slices == 0:
        return {
            "num_slices": 0,
            "mean_confidence": 0.0,
            "std_confidence": 0.0,
            "majority_class_ratio": 0.0,
            "prediction_entropy": 0.0,
        }

    counts = np.bincount(predicted_labels, minlength=probabilities.shape[1])
    majority_ratio = float(counts.max() / num_slices)
    mean_probs = probabilities.mean(axis=0)
    entropy = float(-np.sum(mean_probs * np.log(mean_probs + 1e-12)))

    return {
        "num_slices": num_slices,
        "mean_confidence": float(confidences.mean()),
        "std_confidence": float(confidences.std()),
        "majority_class_ratio": majority_ratio,
        "prediction_entropy": entropy,
    }
