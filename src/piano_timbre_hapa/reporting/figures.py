"""Copy existing figures into report bundle."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any


FIGURE_SPECS = {
    "training_curve_best.png": "outputs/experiments/**/training_curves.png",
    "confusion_matrix_best.png": "outputs/error_analysis/**/confusion_matrix.png",
    "normalized_confusion_matrix_best.png": "outputs/error_analysis/**/normalized_confusion_matrix.png",
    "ablation_barplot.png": "outputs/ablation/**/ablation_comparison.png",
    "robustness_drop_plot.png": "outputs/robustness/**/accuracy_drop_plot.png",
    "reliability_before_after.png": "outputs/calibration/**/reliability_after.png",
    "grad_cam_example.png": "outputs/figures/**/*grad_cam*.png",
    "mel_spectrogram_example.png": "outputs/figures/**/*mel*.png",
    "embedding_by_class.png": "outputs/error_analysis/**/embedding_projection_by_class.png",
    "embedding_by_zone.png": "outputs/error_analysis/**/embedding_projection_by_zone.png",
}


def collect_figures(project_root: Path, figures_dir: Path) -> dict[str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    for dest_name, pattern in FIGURE_SPECS.items():
        matches = sorted(project_root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        dest = figures_dir / dest_name
        if matches:
            shutil.copy2(matches[0], dest)
            status[dest_name] = "copied"
        else:
            status[dest_name] = "pending"
    return status
