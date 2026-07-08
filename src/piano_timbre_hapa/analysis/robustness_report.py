"""Markdown and plots for robustness evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from piano_timbre_hapa.utils.plotting import save_figure


def write_robustness_report(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_drop(df, "accuracy_drop_vs_clean", output_dir / "accuracy_drop_plot.png", "Accuracy drop vs clean")
    _plot_drop(
        df,
        "confidence_drop_vs_clean",
        output_dir / "confidence_drop_plot.png",
        "Confidence drop vs clean",
    )
    lines = [
        "# Robustness Report",
        "",
        "Spectrogram-level perturbations on Mel inputs.",
        "",
        "## Summary",
        df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(),
        "",
    ]
    (output_dir / "robustness_report.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_drop(df: pd.DataFrame, col: str, path: Path, title: str) -> None:
    if col not in df.columns:
        return
    import matplotlib.pyplot as plt

    plot_df = df[df["perturbation_name"] != "clean"].copy()
    if plot_df.empty:
        return
    labels = plot_df["perturbation_name"] + "_" + plot_df["severity"].astype(str)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, plot_df[col])
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    save_figure(fig, path)
