"""2D embedding visualization with PCA / t-SNE."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from piano_timbre_hapa.utils.plotting import save_figure


def plot_embedding_2d(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    title: str = "Embedding 2D",
    method: str = "pca",
) -> None:
    if method == "tsne" and embeddings.shape[0] > 5:
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, embeddings.shape[0] - 1))
        coords = reducer.fit_transform(embeddings)
    else:
        coords = PCA(n_components=2, random_state=42).fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=12, alpha=0.8)
    fig.colorbar(scatter, ax=ax, label="label")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output_path)
