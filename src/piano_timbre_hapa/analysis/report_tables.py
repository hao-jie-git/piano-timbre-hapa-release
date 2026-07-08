"""Zone and pitch error rate tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from piano_timbre_hapa.utils.plotting import save_figure


def zone_pitch_tables(records: list[dict[str, Any]], output_dir: Path) -> dict[str, bool]:
    """Write zone/pitch error CSVs and plots when fields available."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    written: dict[str, bool] = {}

    if "zone" in df.columns and df["zone"].ne("NA").any():
        zone_df = (
            df.groupby("zone")
            .agg(accuracy=("correct", "mean"), count=("correct", "size"))
            .reset_index()
        )
        zone_df.to_csv(output_dir / "zone_error_rates.csv", index=False)
        _bar_plot(zone_df, "zone", "accuracy", output_dir / "accuracy_by_zone.png", "Accuracy by zone")
        written["zone"] = True
        pd.crosstab(df["true_class_name"], df["zone"]).to_csv(
            output_dir / "zone_confusion_summary.csv"
        )

    if "pitch" in df.columns and df["pitch"].ne("NA").any():
        df["pitch_bucket"] = df["pitch"].apply(_pitch_bucket)
        pitch_df = (
            df.groupby("pitch_bucket")
            .agg(accuracy=("correct", "mean"), count=("correct", "size"))
            .reset_index()
        )
        pitch_df.to_csv(output_dir / "pitch_error_rates.csv", index=False)
        _bar_plot(
            pitch_df,
            "pitch_bucket",
            "accuracy",
            output_dir / "accuracy_by_pitch.png",
            "Accuracy by pitch bucket",
        )
        written["pitch"] = True
    return written


def _pitch_bucket(pitch: Any) -> str:
    try:
        p = int(pitch)
        return f"{(p // 12) * 12}-{(p // 12) * 12 + 11}"
    except (TypeError, ValueError):
        return "unknown"


def _bar_plot(df: pd.DataFrame, x: str, y: str, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df[x].astype(str), df[y])
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.set_ylabel(y)
    plt.xticks(rotation=30, ha="right")
    save_figure(fig, path)
