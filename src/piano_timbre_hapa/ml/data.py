"""Load DSP feature CSV splits for ML baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_ml_splits(
    feature_dir: Path,
    train_csv: str,
    validation_csv: str,
    test_csv: str,
    feature_prefix: str = "feat_",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
    """Load X/y arrays and metadata frames for train, validation, test."""
    paths = {
        "train": feature_dir / train_csv,
        "validation": feature_dir / validation_csv,
        "test": feature_dir / test_csv,
    }
    for split, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {split} features: {path}")

    limits = {
        "train": max_train_samples,
        "validation": max_val_samples,
        "test": max_test_samples,
    }
    result: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {}
    feature_cols_ref: list[str] | None = None

    for split, path in paths.items():
        df = pd.read_csv(path)
        if limits[split] is not None:
            df = df.head(int(limits[split]))
        feat_cols = [c for c in df.columns if c.startswith(feature_prefix)]
        if not feat_cols:
            raise ValueError(f"No columns with prefix '{feature_prefix}' in {path}")
        if feature_cols_ref is None:
            feature_cols_ref = feat_cols
        elif feat_cols != feature_cols_ref:
            raise ValueError(f"Feature columns mismatch for split {split}")

        x = df[feat_cols].to_numpy(dtype=np.float64)
        y = df["label"].to_numpy(dtype=np.int64)
        if np.isnan(x).any() or np.isinf(x).any():
            raise ValueError(f"Invalid feature values in {split} split.")
        result[split] = (x, y, df)

    return result
