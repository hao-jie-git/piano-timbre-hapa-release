"""Confusion matrix and class-pair analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from piano_timbre_hapa.evaluation.reports import save_confusion_matrix_png


def build_confusion_pairs(
    records: list[dict[str, Any]],
    label_names: list[str],
) -> pd.DataFrame:
    """Build confused class pair table."""
    rows: list[dict[str, Any]] = []
    df = pd.DataFrame(records)
    wrong = df[~df["correct"]]
    if wrong.empty:
        return pd.DataFrame(
            columns=[
                "true_class",
                "pred_class",
                "count",
                "rate_within_true_class",
                "mean_top1_prob",
                "example_sample_ids",
            ]
        )
    for (true_name, pred_name), group in wrong.groupby(["true_class_name", "pred_class_name"]):
        true_total = len(df[df["true_class_name"] == true_name])
        rows.append(
            {
                "true_class": true_name,
                "pred_class": pred_name,
                "count": len(group),
                "rate_within_true_class": len(group) / max(true_total, 1),
                "mean_top1_prob": float(group["top1_prob"].mean()),
                "example_sample_ids": "|".join(str(s) for s in group["sample_id"].head(5)),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("count", ascending=False)


def save_confusion_artifacts(
    metrics: dict[str, Any],
    label_names: list[str],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cm = np.array(metrics["confusion_matrix"])
    save_confusion_matrix_png(cm, label_names, output_dir / "confusion_matrix.png")
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_cm = np.divide(cm, np.maximum(row_sums, 1)) * 100.0
    save_confusion_matrix_png(
        norm_cm.round(0).astype(int),
        label_names,
        output_dir / "normalized_confusion_matrix.png",
        title="Normalized Confusion Matrix (%)",
    )
    report = metrics["classification_report"]
    class_rows = []
    for name in label_names:
        if name in report:
            class_rows.append(
                {
                    "class_name": name,
                    "precision": report[name]["precision"],
                    "recall": report[name]["recall"],
                    "f1": report[name]["f1-score"],
                    "support": report[name]["support"],
                }
            )
    pd.DataFrame(class_rows).to_csv(output_dir / "class_metrics.csv", index=False)
