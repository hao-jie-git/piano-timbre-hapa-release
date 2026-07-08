"""Debiasing evaluation metrics for HAPA-lite (per-zone piano performance)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ZONE_NAMES = ("bass", "mid", "treble")


def compute_per_zone_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    zone_labels: np.ndarray,
    num_zones: int = 3,
) -> dict[str, Any]:
    """Compute piano classification metrics within each pitch zone."""
    preds = logits.argmax(axis=1)
    rows: list[dict[str, Any]] = []

    for zone_id in range(num_zones):
        mask = zone_labels == zone_id
        support = int(mask.sum())
        if support == 0:
            rows.append(
                {
                    "zone_id": zone_id,
                    "zone_name": ZONE_NAMES[zone_id] if zone_id < len(ZONE_NAMES) else str(zone_id),
                    "support": 0,
                    "accuracy": float("nan"),
                    "macro_f1": float("nan"),
                }
            )
            continue
        zone_targets = targets[mask]
        zone_preds = preds[mask]
        rows.append(
            {
                "zone_id": zone_id,
                "zone_name": ZONE_NAMES[zone_id],
                "support": support,
                "accuracy": float(accuracy_score(zone_targets, zone_preds)),
                "macro_f1": float(
                    f1_score(zone_targets, zone_preds, average="macro", zero_division=0)
                ),
            }
        )

    accuracies = [r["accuracy"] for r in rows if r["support"] > 0 and r["accuracy"] == r["accuracy"]]
    per_zone_acc_std = float(np.std(accuracies)) if accuracies else float("nan")

    return {
        "per_zone": rows,
        "per_zone_acc_std": per_zone_acc_std,
    }


def summarize_debias_metrics(
    piano_metrics: dict[str, Any],
    zone_adv_accuracy: float,
    zone_probe_metrics: dict[str, Any] | None,
    per_zone: dict[str, Any],
    model_name: str,
    checkpoint_path: str = "",
) -> dict[str, Any]:
    """Build a single-row debias summary for CSV export."""
    return {
        "model_name": model_name,
        "piano_accuracy": piano_metrics.get("accuracy"),
        "piano_macro_f1": piano_metrics.get("macro_f1"),
        "top3_accuracy": piano_metrics.get("top3_accuracy"),
        "zone_adv_accuracy": zone_adv_accuracy,
        "zone_probe_accuracy": (zone_probe_metrics or {}).get("zone_probe_accuracy"),
        "per_zone_acc_std": per_zone.get("per_zone_acc_std"),
        "checkpoint_path": checkpoint_path,
    }
