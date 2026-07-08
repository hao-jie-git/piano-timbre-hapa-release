"""Evaluation helpers for sklearn ML baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from piano_timbre_hapa.evaluation.metrics import compute_classification_metrics
from piano_timbre_hapa.evaluation.reports import save_confusion_matrix_png


def _probabilities_from_pipeline(pipe: Pipeline, x: np.ndarray) -> np.ndarray | None:
    clf = pipe.named_steps["classifier"]
    if hasattr(pipe, "predict_proba"):
        try:
            return pipe.predict_proba(x)
        except Exception:
            pass
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(x)
    if hasattr(clf, "decision_function"):
        scores = clf.decision_function(x)
        if scores.ndim == 1:
            scores = np.stack([-scores, scores], axis=1)
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)
    return None


def evaluate_pipeline(
    pipe: Pipeline,
    x: np.ndarray,
    y: np.ndarray,
    label_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute classification metrics for a fitted pipeline."""
    probs = _probabilities_from_pipeline(pipe, x)
    if label_names is None:
        label_names = [str(i) for i in range(int(np.max(y)) + 1)]
    if probs is not None:
        metrics = compute_classification_metrics(probs, y, label_names)
    else:
        preds = pipe.predict(x)
        n_classes = int(np.max(y)) + 1
        one_hot = np.zeros((len(preds), n_classes), dtype=np.float64)
        one_hot[np.arange(len(preds)), preds.astype(int)] = 1.0
        metrics = compute_classification_metrics(one_hot, y, label_names)
    metrics["classification_report"] = classification_report(
        y, pipe.predict(x), output_dict=True, zero_division=0
    )
    metrics["confusion_matrix"] = confusion_matrix(y, pipe.predict(x)).tolist()
    return metrics


def save_ml_metrics(
    metrics: dict[str, Any],
    output_dir: Path,
    split: str,
    model_name: str,
    label_names: list[str] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"metrics_{split}_{model_name}.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report = metrics.get("classification_report", {})
    if report:
        pd.DataFrame(report).transpose().to_csv(
            output_dir / f"classification_report_{split}_{model_name}.csv"
        )

    cm = metrics.get("confusion_matrix")
    if cm is not None and label_names:
        save_confusion_matrix_png(
            np.array(cm),
            label_names,
            output_dir / f"confusion_matrix_{split}_{model_name}.png",
        )
