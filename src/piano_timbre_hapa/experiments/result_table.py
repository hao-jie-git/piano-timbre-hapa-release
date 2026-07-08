"""Build ablation summary tables from experiment output directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_ablation_table(result_dirs: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for exp_dir in result_dirs:
        meta_path = exp_dir / "ablation_meta.json"
        metrics_path = exp_dir / "val_metrics.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics: dict[str, Any] = {}
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        row = {**meta}
        row.update(
            {
                "val_accuracy": metrics.get("val_acc", metrics.get("accuracy")),
                "val_macro_f1": metrics.get("val_macro_f1", metrics.get("best_val_macro_f1")),
                "val_weighted_f1": metrics.get("val_weighted_f1"),
                "val_top3_accuracy": metrics.get("val_top3_acc", metrics.get("top3_accuracy")),
                "val_zone_accuracy": metrics.get("val_zone_acc", metrics.get("zone_accuracy")),
                "checkpoint_path": str(exp_dir / "best_model.pth") if (exp_dir / "best_model.pth").is_file() else "",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def save_ablation_outputs(df: pd.DataFrame, output_dir: Path, final_test: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_name = "final_test_results.csv" if final_test else "ablation_validation_results.csv"
    md_name = "final_test_results.md" if final_test else "ablation_validation_results.md"
    df.to_csv(output_dir / csv_name, index=False)
    try:
        df.to_markdown(output_dir / md_name, index=False)
    except ImportError:
        (output_dir / md_name).write_text(df.to_string(), encoding="utf-8")
    summary = {
        "num_experiments": len(df),
        "final_test_used_for_model_selection": final_test,
    }
    with (output_dir / "ablation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
