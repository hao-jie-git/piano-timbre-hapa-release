"""Embedding export and 2D projection plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from piano_timbre_hapa.utils.plotting import save_figure


def save_embedding_artifacts(records: list[dict[str, Any]], output_dir: Path) -> bool:
    """Save embedding CSV and 2D plots if embeddings present."""
    if not records or "embedding" not in records[0]:
        return False
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    vectors = []
    for rec in records:
        emb = rec.get("embedding")
        if emb is None:
            continue
        vectors.append(np.asarray(emb, dtype=np.float32))
        rows.append(
            {
                "sample_id": rec["sample_id"],
                "true_class_name": rec["true_class_name"],
                "zone": rec.get("zone", "NA"),
            }
        )
    if not vectors:
        return False
    matrix = np.stack(vectors, axis=0)
    reduced = _reduce_2d(matrix)
    df = pd.DataFrame(rows)
    df[["dim1", "dim2"]] = reduced
    df.to_csv(output_dir / "embedding_table.csv", index=False)
    _scatter(df, "true_class_name", output_dir / "embedding_projection_by_class.png", "Embeddings by class")
    if df["zone"].nunique() > 1:
        _scatter(df, "zone", output_dir / "embedding_projection_by_zone.png", "Embeddings by zone")
    return True


def _reduce_2d(matrix: np.ndarray) -> np.ndarray:
    try:
        from sklearn.manifold import TSNE

        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(matrix) - 1))
        return reducer.fit_transform(matrix)
    except Exception:
        from sklearn.decomposition import PCA

        return PCA(n_components=2, random_state=42).fit_transform(matrix)


def _scatter(df: pd.DataFrame, color_col: str, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, group in df.groupby(color_col):
        ax.scatter(group["dim1"], group["dim2"], label=str(label), alpha=0.7, s=20)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    save_figure(fig, path)
