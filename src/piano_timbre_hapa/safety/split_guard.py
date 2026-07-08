"""Guard against test-split leakage in training and tuning stages."""

from __future__ import annotations

from typing import Any

_FORBIDDEN_STAGES = frozenset(
    {
        "train",
        "training",
        "tune",
        "tuning",
        "hpo",
        "calibrate",
        "calibration",
        "select",
        "selection",
        "fit",
    }
)

_SPLIT_KEYS = (
    "train_split",
    "val_split",
    "validation_split",
    "eval_split",
    "split",
    "forbidden_test_split",
    "allow_test_split",
)


def _iter_string_values(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, str):
                found.append((path, value))
            elif isinstance(value, (dict, list)):
                found.extend(_iter_string_values(value, path))
    elif isinstance(obj, list):
        for index, item in enumerate(obj):
            path = f"{prefix}[{index}]"
            if isinstance(item, str):
                found.append((path, item))
            elif isinstance(item, (dict, list)):
                found.extend(_iter_string_values(item, path))
    return found


def assert_no_test_in_training(config: dict, stage: str) -> None:
    """Raise ValueError if a train/tune/calibrate stage references test split."""
    stage_lower = stage.lower()
    if stage_lower not in _FORBIDDEN_STAGES:
        return

    data = config.get("data", {})
    search = config.get("search", {})

    if search.get("allow_test_split") is True:
        raise ValueError(
            f"Stage '{stage}': search.allow_test_split must be false for training/tuning."
        )

    for key in ("train_split", "val_split", "validation_split"):
        if data.get(key) == "test":
            raise ValueError(f"Stage '{stage}': data.{key} must not be 'test'.")

    for path, value in _iter_string_values(config):
        key_tail = path.split(".")[-1]
        if key_tail in _SPLIT_KEYS and value == "test":
            if "forbidden" in key_tail or key_tail == "allow_test_split":
                continue
            raise ValueError(
                f"Stage '{stage}': config path '{path}' references test split."
            )

    forbidden = data.get("forbidden_test_split")
    if forbidden and forbidden != "test":
        raise ValueError(
            f"Stage '{stage}': data.forbidden_test_split should be 'test', got {forbidden!r}."
        )
