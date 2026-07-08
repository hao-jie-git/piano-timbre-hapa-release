"""Confusion matrix plotting wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from piano_timbre_hapa.evaluation.reports import save_confusion_matrix_png


def plot_confusion_matrix(
    matrix: np.ndarray,
    label_names: list[str],
    output_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    save_confusion_matrix_png(matrix, label_names, output_path, title=title)
