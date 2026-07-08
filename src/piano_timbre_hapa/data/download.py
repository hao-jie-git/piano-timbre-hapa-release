"""Hugging Face dataset download utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset, load_dataset


def load_dataset_split(
    hf_name: str,
    config_name: str,
    split: str,
    cache_dir: str | Path,
) -> Dataset:
    """Load a single Hugging Face dataset split."""
    return load_dataset(
        hf_name,
        name=config_name,
        split=split,
        cache_dir=str(cache_dir),
    )


def summarize_dataset_split(
    ds: Dataset,
    config_name: str,
    split: str,
    cache_dir: str | Path,
) -> dict[str, Any]:
    """Summarize one dataset split."""
    features = list(ds.features.keys()) if ds.features is not None else []
    return {
        "config_name": config_name,
        "split": split,
        "num_rows": len(ds),
        "features": features,
        "columns": features,
        "cache_dir": str(cache_dir),
        "status": "ok",
    }


def download_requested_splits(
    hf_name: str,
    config_names: list[str],
    splits: list[str],
    cache_dir: str | Path,
) -> list[dict[str, Any]]:
    """Download and summarize requested dataset configs and splits."""
    summaries: list[dict[str, Any]] = []
    for config_name in config_names:
        for split in splits:
            ds = load_dataset_split(hf_name, config_name, split, cache_dir)
            summaries.append(summarize_dataset_split(ds, config_name, split, cache_dir))
    return summaries


def save_download_summary(
    summary: list[dict[str, Any]],
    csv_path: str | Path,
    json_path: str | Path,
) -> None:
    """Save download summary to CSV and JSON."""
    csv_path = Path(csv_path)
    json_path = Path(json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for item in summary:
        row = dict(item)
        row["features"] = ",".join(item.get("features", []))
        rows.append(row)

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
