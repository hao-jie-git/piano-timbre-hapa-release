"""Build report tables from collected results (no fabricated metrics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def _pending_table(reason: str, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{"status": "pending", "reason": reason}], columns=["status", "reason"] + columns)


def build_all_tables(project_root: Path, collected: dict[str, Any]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}

    tables["dataset_summary_table"] = pd.DataFrame(
        [
            {"subset": "8_class", "train": 531, "validation": 68, "test": 69, "usage": "audio subset"},
            {"subset": "eval", "train": 14678, "validation": 1835, "test": 1839, "usage": "Mel DL subset"},
        ]
    )

    metrics = _load_metrics_json(collected, "experiments")
    if metrics:
        tables["main_model_metrics_table"] = pd.DataFrame([metrics])
    else:
        tables["main_model_metrics_table"] = _pending_table(
            "Run scripts/train_cnn.py and scripts/evaluate_cnn.py", []
        )

    tables["model_comparison_table"] = _build_comparison_table(project_root, collected)
    tables["ablation_table"] = _read_csv_or_pending(
        project_root, "outputs/ablation/**/ablation_summary.csv", "Run scripts/run_ablation.py"
    )
    tables["ml_baseline_table"] = _read_csv_or_pending(
        project_root, "outputs/ml_baselines/**/ml_baseline_results.csv", "Run scripts/train_ml_baselines.py"
    )
    tables["robustness_table"] = _read_csv_or_pending(
        project_root, "outputs/robustness/**/robustness_metrics.csv", "Run scripts/evaluate_robustness.py"
    )
    tables["calibration_table"] = _read_csv_or_pending(
        project_root, "outputs/calibration/**/calibration_comparison.csv", "Run scripts/calibrate_probabilities.py"
    )
    tables["scoring_table"] = _read_csv_or_pending(
        project_root, "outputs/tables/piano_score_table.csv", "Run scripts/build_score_table.py"
    )
    return tables


def _load_metrics_json(collected: dict, key: str) -> dict[str, Any]:
    path = collected.get("found", {}).get(key)
    if not path:
        return {}
    import json

    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _build_comparison_table(project_root: Path, collected: dict) -> pd.DataFrame:
    rows = []
    for path in sorted((project_root / "outputs" / "experiments").glob("**/metrics_summary.json")):
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"experiment": path.parent.name, **data.get("final_row", {})})
    if rows:
        return pd.DataFrame(rows)
    return _pending_table("Train and evaluate multiple backbones", [])


def _read_csv_or_pending(project_root: Path, pattern: str, reason: str) -> pd.DataFrame:
    matches = sorted(project_root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if matches:
        return pd.read_csv(matches[0])
    return _pending_table(reason, [])
