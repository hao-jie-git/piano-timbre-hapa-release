"""Timbre score visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from piano_timbre_hapa.utils.plotting import save_figure


def plot_score_radar(
    scores: dict[str, float],
    output_path: Path,
    title: str = "Timbre Scores",
) -> None:
    labels = ["bass", "mid", "treble", "avg"]
    values = [float(scores.get(f"{k}_score", scores.get(k, 0.0))) for k in labels]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values_cycle = values + values[:1]
    angles_cycle = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})
    ax.plot(angles_cycle, values_cycle, "o-", linewidth=2)
    ax.fill(angles_cycle, values_cycle, alpha=0.25)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)
