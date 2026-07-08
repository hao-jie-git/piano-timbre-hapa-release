"""Label and score table utilities derived from Hugging Face datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Audio, Dataset

from piano_timbre_hapa.data.download import load_dataset_split
from piano_timbre_hapa.data.metadata import SCORE_FIELDS, build_class_mapping, get_class_label_names


def extract_class_mapping_from_dataset(ds: Dataset) -> dict[str, Any]:
    """Build class mapping dict from dataset ClassLabel feature."""
    class_names = get_class_label_names(ds)
    return build_class_mapping(class_names)


def build_score_table(
    hf_name: str,
    config_name: str,
    split: str,
    cache_dir: str | Path,
) -> pd.DataFrame:
    """Compute per-class mean score statistics from a dataset split."""
    ds = load_dataset_split(hf_name, config_name, split, cache_dir)
    if config_name == "8_class":
        ds = ds.cast_column("audio", Audio(decode=False))

    class_names = get_class_label_names(ds)
    rows: list[dict[str, Any]] = []
    labels = ds["label"]
    score_arrays = {field: ds[field] for field in SCORE_FIELDS}

    for class_id, class_name in enumerate(class_names):
        indices = [index for index, label in enumerate(labels) if label == class_id]
        if not indices:
            row = {
                "class_id": class_id,
                "class_name": class_name,
                **{field: float("nan") for field in SCORE_FIELDS},
            }
        else:
            row = {
                "class_id": class_id,
                "class_name": class_name,
            }
            for field in SCORE_FIELDS:
                values = [score_arrays[field][index] for index in indices]
                row[field] = float(sum(values) / len(values))
        rows.append(row)

    return pd.DataFrame(rows)


def save_class_mapping(mapping: dict[str, Any], path: str | Path) -> None:
    """Save class mapping JSON."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(mapping, file, indent=2, ensure_ascii=False)


def save_score_table(df: pd.DataFrame, path: str | Path) -> None:
    """Save score table CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
