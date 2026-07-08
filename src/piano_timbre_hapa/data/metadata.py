"""Dataset metadata constants and helpers."""

from __future__ import annotations

from typing import Any

from datasets import ClassLabel, Dataset, Features

HF_DATASET_NAME = "ccmusic-database/pianos"
HF_DATASET_URL = "https://huggingface.co/datasets/ccmusic-database/pianos"

CONFIG_8_CLASS = "8_class"
CONFIG_EVAL = "eval"

SPLITS = ("train", "validation", "test")

SCORE_FIELDS = ("bass_score", "mid_score", "treble_score", "avg_score")

EXPECTED_CLASS_NAMES = (
    "PearlRiver",
    "YoungChang",
    "Steinway-T",
    "Hsinghai",
    "Kawai",
    "Steinway",
    "Kawai-G",
    "Yamaha",
)

EXPECTED_ROW_COUNTS: dict[tuple[str, str], int] = {
    ("8_class", "train"): 531,
    ("8_class", "validation"): 68,
    ("8_class", "test"): 69,
    ("eval", "train"): 14678,
    ("eval", "validation"): 1835,
    ("eval", "test"): 1839,
}


def get_feature_names(ds: Dataset) -> list[str]:
    """Return column names for a Hugging Face dataset split."""
    if ds.features is None:
        return []
    return list(ds.features.keys())


def get_class_label_names(ds: Dataset, field: str = "label") -> list[str]:
    """Extract human-readable class names from a ClassLabel feature."""
    if ds.features is None or field not in ds.features:
        raise KeyError(f"Field '{field}' not found in dataset features.")
    feature = ds.features[field]
    if not isinstance(feature, ClassLabel):
        raise TypeError(f"Field '{field}' is not ClassLabel (got {type(feature).__name__}).")
    return list(feature.names)


def build_class_mapping(class_names: list[str]) -> dict[str, Any]:
    """Build id-to-name and name-to-id mappings."""
    id_to_name = {index: name for index, name in enumerate(class_names)}
    name_to_id = {name: index for index, name in enumerate(class_names)}
    return {
        "num_classes": len(class_names),
        "id_to_name": id_to_name,
        "name_to_id": name_to_id,
        "class_names": class_names,
    }


def validate_class_names(class_names: list[str]) -> list[str]:
    """Return warnings when class names differ from project expectation."""
    warnings: list[str] = []
    if list(class_names) != list(EXPECTED_CLASS_NAMES):
        warnings.append(
            "Class label order differs from project expectation: "
            f"dataset={class_names}, expected={list(EXPECTED_CLASS_NAMES)}"
        )
    return warnings


def required_fields_for_config(config_name: str) -> list[str]:
    """Return required field names for a dataset config."""
    common = ["label", "pitch", "mel", *SCORE_FIELDS]
    if config_name == CONFIG_8_CLASS:
        return ["audio", *common]
    if config_name == CONFIG_EVAL:
        return common
    raise ValueError(f"Unknown config_name: {config_name}")


def check_required_fields(features: Features | None, config_name: str) -> list[str]:
    """Return missing required fields for a config."""
    if features is None:
        return list(required_fields_for_config(config_name))
    present = set(features.keys())
    return [field for field in required_fields_for_config(config_name) if field not in present]
