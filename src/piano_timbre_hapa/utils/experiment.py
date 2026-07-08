"""Experiment directory and logging utilities."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


def create_experiment_dir(output_root: Path, experiment_name: str) -> Path:
    """Create timestamped experiment directory under output_root."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = output_root / f"{timestamp}_{experiment_name}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    return experiment_dir


def save_resolved_config(config: dict[str, Any], experiment_dir: Path) -> Path:
    """Save resolved YAML config into experiment directory."""
    path = experiment_dir / "config_resolved.yaml"
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)
    return path


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save dictionary as JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def append_train_log(row: dict[str, Any], log_path: Path) -> None:
    """Append one training log row to CSV (writes header on first row)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.is_file()
    with log_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_train_log_row(row: dict[str, Any], log_path: Path) -> None:
    """Alias for append_train_log."""
    append_train_log(row, log_path)
