"""Probability-weighted timbre scoring from 8-class predictions.

Timbre scores are not invented by the model. They weight human subjective
scores (bass/mid/treble/avg) from the training-set score table by predicted
class probabilities. Poor classification or calibration will affect scores.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from piano_timbre_hapa.scoring.score_table import SCORE_KEYS, validate_score_table

logger = logging.getLogger(__name__)


def _validate_probs(class_probs: np.ndarray, num_classes: int = 8) -> np.ndarray:
    probs = np.asarray(class_probs, dtype=np.float64).reshape(-1)
    if probs.shape[0] != num_classes:
        raise ValueError(f"class_probs length must be {num_classes}, got {probs.shape[0]}.")
    if np.any(probs < 0):
        raise ValueError("class_probs must be non-negative.")
    return probs


def predict_scores_from_probs(
    class_probs: np.ndarray,
    score_table: dict[int, dict[str, float]],
    normalize: bool = True,
    num_classes: int = 8,
) -> dict[str, float]:
    """Compute bass/mid/treble/avg scores as sum_i p_i * score_table[i]."""
    validate_score_table(score_table, num_classes=num_classes)
    probs = _validate_probs(class_probs, num_classes=num_classes)

    prob_sum = float(probs.sum())
    if not np.isclose(prob_sum, 1.0):
        if normalize:
            if prob_sum <= 0:
                raise ValueError("class_probs sum to zero; cannot normalize.")
            logger.info("Normalizing class_probs (sum was %.6f).", prob_sum)
            probs = probs / prob_sum
        else:
            raise ValueError(f"class_probs must sum to 1 (got {prob_sum:.6f}).")

    result: dict[str, float] = {}
    for field in SCORE_KEYS:
        weighted = sum(probs[i] * float(score_table[i][field]) for i in range(num_classes))
        result[field] = float(weighted)
    return result


def score_contributions(
    class_probs: np.ndarray,
    score_table: dict[int, dict[str, float]],
    score_field: str = "avg_score",
    top_k: int = 3,
    num_classes: int = 8,
) -> list[dict[str, Any]]:
    """Return top-k class contributions to a given score dimension."""
    validate_score_table(score_table, num_classes=num_classes)
    probs = _validate_probs(class_probs, num_classes=num_classes)
    if not np.isclose(probs.sum(), 1.0):
        probs = probs / probs.sum()

    contributions = []
    for class_id in range(num_classes):
        contributions.append(
            {
                "class_id": class_id,
                "class_name": score_table[class_id]["class_name"],
                "probability": float(probs[class_id]),
                "class_score": float(score_table[class_id][score_field]),
                "contribution": float(probs[class_id] * score_table[class_id][score_field]),
            }
        )
    contributions.sort(key=lambda item: item["contribution"], reverse=True)
    return contributions[:top_k]


def explain_score_prediction(
    class_probs: np.ndarray,
    score_table: dict[int, dict[str, float]],
    top_k: int = 3,
    num_classes: int = 8,
) -> str:
    """Generate a short natural-language explanation of the weighted score."""
    scores = predict_scores_from_probs(class_probs, score_table, num_classes=num_classes)
    top = score_contributions(class_probs, score_table, "avg_score", top_k=top_k, num_classes=num_classes)

    parts = [
        "Timbre scores are probability-weighted means of per-class subjective ratings "
        "from the training set (not model-invented quality scores).",
        f"Predicted bass={scores['bass_score']:.2f}, mid={scores['mid_score']:.2f}, "
        f"treble={scores['treble_score']:.2f}, avg={scores['avg_score']:.2f}.",
        f"Top-{top_k} contributors to avg_score:",
    ]
    for item in top:
        parts.append(
            f"  - {item['class_name']}: p={item['probability']:.3f}, "
            f"class_avg={item['class_score']:.2f}, contribution={item['contribution']:.3f}"
        )
    return "\n".join(parts)
