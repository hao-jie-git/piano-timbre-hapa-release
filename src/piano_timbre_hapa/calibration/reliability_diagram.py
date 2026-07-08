"""Reliability diagram and confidence histogram plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from piano_timbre_hapa.calibration.metrics import softmax_probs
from piano_timbre_hapa.utils.plotting import save_figure


def plot_reliability_diagram(
    logits: np.ndarray,
    targets: np.ndarray,
    path: Path,
    n_bins: int = 15,
    title: str = "Reliability Diagram",
) -> None:
    import matplotlib.pyplot as plt

    probs = softmax_probs(logits)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc, bin_conf = [], []
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.any():
            bin_acc.append(accuracies[mask].mean())
            bin_conf.append(confidences[mask].mean())
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
    ax.plot(bin_conf, bin_acc, marker="o", label="Model")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend()
    save_figure(fig, path)


def plot_confidence_histogram(logits: np.ndarray, path: Path, title: str = "Confidence") -> None:
    import matplotlib.pyplot as plt

    probs = softmax_probs(logits)
    confidences = probs.max(axis=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(confidences, bins=20, range=(0, 1))
    ax.set_title(title)
    ax.set_xlabel("Top-1 confidence")
    save_figure(fig, path)
