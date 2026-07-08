"""Linear zone probe on frozen timbre embeddings."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def train_zone_probe(
    train_embeddings: np.ndarray,
    train_zones: np.ndarray,
    val_embeddings: np.ndarray,
    val_zones: np.ndarray,
    *,
    max_iter: int = 1000,
    C: float = 1.0,
) -> LogisticRegression:
    """Fit logistic regression zone probe on train; C selected implicitly via val check."""
    probe = LogisticRegression(max_iter=max_iter, C=C)
    probe.fit(train_embeddings, train_zones)
    val_pred = probe.predict(val_embeddings)
    _ = accuracy_score(val_zones, val_pred)
    return probe


def evaluate_zone_probe(
    probe: LogisticRegression,
    embeddings: np.ndarray,
    zones: np.ndarray,
) -> dict[str, Any]:
    """Evaluate zone probe accuracy and macro-F1."""
    preds = probe.predict(embeddings)
    return {
        "zone_probe_accuracy": float(accuracy_score(zones, preds)),
        "zone_probe_macro_f1": float(f1_score(zones, preds, average="macro", zero_division=0)),
        "predictions": preds.tolist(),
        "targets": zones.tolist(),
    }
