"""Build, load, and validate class-level timbre score tables from train split only."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from piano_timbre_hapa.data.download import load_dataset_split
from piano_timbre_hapa.data.metadata import HF_DATASET_NAME, SCORE_FIELDS, get_class_label_names

SCORE_KEYS = ("bass_score", "mid_score", "treble_score", "avg_score")
DEFAULT_OUTPUT_STEM = "piano_score_table"


def build_score_table(
    dataset_name: str,
    subset: str,
    split: str,
    output_dir: str | Path,
    cache_dir: str | Path,
    *,
    score_consistency_tol: float = 1e-6,
) -> dict[int, dict[str, float]]:
    """Build per-class mean subjective scores from a Hugging Face split.

    Only train split should be used for production score tables.
    """
    if split == "test":
        raise ValueError("Refusing to build score table from test split.")

    ds = load_dataset_split(dataset_name, subset, split, cache_dir)
    class_names = get_class_label_names(ds)

    for field in SCORE_FIELDS:
        if field not in ds.column_names:
            raise KeyError(f"Required score field '{field}' missing from dataset.")

    accum: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {key: [] for key in SCORE_KEYS}
    )
    raw_by_class: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {key: [] for key in SCORE_KEYS}
    )

    labels = ds["label"]
    for index, label in enumerate(labels):
        class_id = int(label)
        for field in SCORE_KEYS:
            value = float(ds[field][index])
            accum[class_id][field].append(value)
            raw_by_class[class_id][field].append(value)

    num_classes = len(class_names)
    present_classes = sorted(accum.keys())
    if len(present_classes) != num_classes:
        missing = sorted(set(range(num_classes)) - set(present_classes))
        raise ValueError(
            f"Train split missing classes {missing}. "
            "Cannot build score table; do not use test split to fill gaps."
        )

    table: dict[int, dict[str, float]] = {}
    for class_id in range(num_classes):
        row_values = accum[class_id]
        if not row_values["bass_score"]:
            raise ValueError(f"No samples for class_id={class_id} in split={split}.")

        for field in SCORE_KEYS:
            values = row_values[field]
            if max(values) - min(values) > score_consistency_tol:
                import logging

                logging.getLogger(__name__).warning(
                    "Class %s (%s) has varying %s across samples: min=%.4f max=%.4f",
                    class_id,
                    class_names[class_id],
                    field,
                    min(values),
                    max(values),
                )

        table[class_id] = {
            "class_name": class_names[class_id],
            **{field: float(sum(row_values[field]) / len(row_values[field])) for field in SCORE_KEYS},
        }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_score_table_artifacts(table, output_dir, subset=subset, split=split, dataset_name=dataset_name)
    return table


def _save_score_table_artifacts(
    table: dict[int, dict[str, float]],
    output_dir: Path,
    *,
    subset: str,
    split: str,
    dataset_name: str,
) -> None:
    csv_path = output_dir / f"{DEFAULT_OUTPUT_STEM}.csv"
    json_path = output_dir / f"{DEFAULT_OUTPUT_STEM}.json"

    rows = []
    json_payload: dict[str, Any] = {
        "dataset_name": dataset_name,
        "subset": subset,
        "split": split,
        "classes": {},
    }
    for class_id in sorted(table.keys()):
        entry = table[class_id]
        rows.append(
            {
                "class_id": class_id,
                "class_name": entry["class_name"],
                **{k: entry[k] for k in SCORE_KEYS},
            }
        )
        json_payload["classes"][str(class_id)] = {
            "class_name": entry["class_name"],
            **{k: entry[k] for k in SCORE_KEYS},
        }

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_score_table(path: str | Path) -> dict[int, dict[str, float]]:
    """Load score table from JSON (preferred) or CSV."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Score table not found: {path}")

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "classes" in payload:
            raw = payload["classes"]
        else:
            raw = payload
        table: dict[int, dict[str, float]] = {}
        for key, entry in raw.items():
            class_id = int(key)
            table[class_id] = {
                "class_name": str(entry.get("class_name", f"class_{class_id}")),
                **{field: float(entry[field]) for field in SCORE_KEYS},
            }
        return table

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        table = {}
        for _, row in df.iterrows():
            class_id = int(row["class_id"])
            table[class_id] = {
                "class_name": str(row["class_name"]),
                **{field: float(row[field]) for field in SCORE_KEYS},
            }
        return table

    raise ValueError(f"Unsupported score table format: {path.suffix}")


def validate_score_table(score_table: dict[int, dict[str, float]], num_classes: int = 8) -> None:
    """Ensure score table has all classes and required score fields."""
    if len(score_table) != num_classes:
        raise ValueError(f"Expected {num_classes} classes, got {len(score_table)}.")
    for class_id in range(num_classes):
        if class_id not in score_table:
            raise ValueError(f"Missing class_id={class_id} in score table.")
        for field in SCORE_KEYS:
            if field not in score_table[class_id]:
                raise KeyError(f"class_id={class_id} missing field '{field}'.")
            value = score_table[class_id][field]
            if not isinstance(value, (int, float)) or value != value:
                raise ValueError(f"Invalid {field} for class_id={class_id}: {value!r}")


def build_default_score_table(
    cache_dir: str | Path,
    output_dir: str | Path,
    *,
    dataset_name: str = HF_DATASET_NAME,
    subset: str = "8_class",
    split: str = "train",
) -> dict[int, dict[str, float]]:
    """Convenience wrapper using project defaults (8_class train)."""
    return build_score_table(dataset_name, subset, split, output_dir, cache_dir)
