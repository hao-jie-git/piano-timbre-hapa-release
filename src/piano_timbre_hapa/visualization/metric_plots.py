"""Metric and training curve plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from piano_timbre_hapa.utils.plotting import save_figure


def plot_training_metrics(log_csv: Path, output_dir: Path) -> None:
    """Plot loss / accuracy / macro-F1 curves from train_log.csv."""
    df = pd.read_csv(log_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "train_loss" in df.columns or "train_loss_total" in df.columns:
        loss_col = "train_loss" if "train_loss" in df.columns else "train_loss_total"
        val_col = "val_loss" if "val_loss" in df.columns else "val_loss_total"
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df["epoch"], df[loss_col], label="train")
        if val_col in df.columns:
            ax.plot(df["epoch"], df[val_col], label="val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, output_dir / "training_loss_curve.png")

    acc_col = "val_acc" if "val_acc" in df.columns else "val_piano_acc"
    if acc_col in df.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df["epoch"], df[acc_col])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Validation Accuracy")
        fig.tight_layout()
        save_figure(fig, output_dir / "validation_accuracy_curve.png")

    f1_col = "val_macro_f1" if "val_macro_f1" in df.columns else "val_piano_macro_f1"
    if f1_col in df.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df["epoch"], df[f1_col])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro-F1")
        fig.tight_layout()
        save_figure(fig, output_dir / "macro_f1_curve.png")


def plot_ablation_bar_chart(df: pd.DataFrame, metric: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    x = df["experiment_id"] if "experiment_id" in df.columns else df.index.astype(str)
    ax.bar(x, df[metric])
    ax.set_ylabel(metric)
    ax.set_title(f"Ablation comparison: {metric}")
    fig.tight_layout()
    save_figure(fig, output_path)
