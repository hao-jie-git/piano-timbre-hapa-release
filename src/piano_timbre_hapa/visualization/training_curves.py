"""Plot training curves from CSV logs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from piano_timbre_hapa.utils.plotting import save_figure


def plot_training_curves(log_csv: Path, output_path: Path) -> None:
    """Plot loss and accuracy/F1 curves from train_log.csv."""
    if not log_csv.is_file():
        return

    df = pd.read_csv(log_csv)
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if "train_loss" in df.columns and "val_loss" in df.columns:
        axes[0].plot(df["epoch"], df["train_loss"], label="train_loss")
        axes[0].plot(df["epoch"], df["val_loss"], label="val_loss")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("loss")
        axes[0].legend()
        axes[0].set_title("Loss")

    metric_cols = [
        col
        for col in ("train_acc", "val_acc", "val_macro_f1", "val_weighted_f1", "val_top3_acc")
        if col in df.columns
    ]
    for col in metric_cols:
        axes[1].plot(df["epoch"], df[col], label=col)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score")
    axes[1].legend()
    axes[1].set_title("Metrics")

    fig.tight_layout()
    save_figure(fig, output_path)
