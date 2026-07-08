"""Plots for audio-level prediction results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from piano_timbre_hapa.utils.plotting import save_figure


def plot_class_probabilities(
    probabilities: np.ndarray,
    label_names: list[str],
    output_path: Path,
    title: str = "Audio-level Class Probabilities",
) -> None:
    """Bar chart of aggregated class probabilities."""
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(label_names))
    ax.bar(x, probabilities, color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels(label_names, rotation=45, ha="right")
    ax.set_ylabel("Probability")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_slice_confidence(
    confidences: np.ndarray,
    output_path: Path,
    title: str = "Per-slice Confidence",
) -> None:
    """Line plot of max probability per slice."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(np.arange(len(confidences)), confidences, marker="o", markersize=3)
    ax.set_xlabel("Slice index")
    ax.set_ylabel("Max probability")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)
