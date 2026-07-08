"""Collect experiment outputs from outputs/ directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def collect_from_outputs(project_root: Path, sources: dict[str, str]) -> dict[str, Any]:
    """Scan configured output roots and return found/missing artifacts."""
    collected: dict[str, Any] = {"found": {}, "missing": []}
    outputs = project_root / "outputs"
    for key, pattern in sources.items():
        matches = sorted(outputs.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        if matches:
            collected["found"][key] = str(matches[0])
        else:
            collected["missing"].append(key)
    return collected


def latest_metrics(project_root: Path, glob_pattern: str) -> dict[str, Any]:
    paths = sorted(
        (project_root / "outputs").glob(glob_pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in paths:
        data = _read_json(path)
        if data:
            return data
    return {}
