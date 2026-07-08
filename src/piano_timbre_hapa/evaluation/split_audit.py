"""Dataset split leakage audit for clean reruns."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import Audio, Dataset

from piano_timbre_hapa.audio.pitch_zone import pitch_to_zone, pitch_zone_config_from_dict
from piano_timbre_hapa.data.download import load_dataset_split


EXPECTED_SPLIT_COUNTS = {
    "8_class": {"train": 531, "validation": 68, "test": 69},
    "eval": {"train": 14678, "validation": 1835, "test": 1839},
}


def _safe_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        for key in ("path", "filename", "file", "id"):
            if key in value:
                return str(value[key])
    return json.dumps(value, sort_keys=True, default=str)[:200]


def _hash_value(value: Any) -> str:
    """Hash a value without decoding audio."""
    hasher = hashlib.sha256()
    if isinstance(value, (bytes, bytearray)):
        hasher.update(bytes(value))
    elif hasattr(value, "tobytes") and hasattr(value, "size"):
        hasher.update(str(getattr(value, "mode", "")).encode("utf-8"))
        hasher.update(str(value.size).encode("utf-8"))
        hasher.update(value.tobytes())
    elif hasattr(value, "__array__"):
        arr = np.asarray(value)
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(arr.tobytes())
    elif isinstance(value, dict):
        if isinstance(value.get("bytes"), (bytes, bytearray)):
            hasher.update(bytes(value["bytes"]))
        elif value.get("path"):
            hasher.update(str(value["path"]).encode("utf-8"))
        else:
            hasher.update(json.dumps(value, sort_keys=True, default=str).encode("utf-8"))
    else:
        hasher.update(str(value).encode("utf-8"))
    return hasher.hexdigest()


def _load_split(hf_name: str, config_name: str, split: str, cache_dir: str | Path) -> Dataset:
    ds = load_dataset_split(hf_name, config_name, split, cache_dir)
    if config_name == "8_class" and "audio" in ds.features:
        ds = ds.cast_column("audio", Audio(decode=False))
    return ds


def audit_dataset_splits(
    hf_name: str,
    config_name: str,
    splits: list[str],
    cache_dir: str | Path,
    pitch_zone: dict | None = None,
    hash_limit: int | None = None,
) -> dict[str, Any]:
    """Audit split counts, distributions, and cross-split duplicate hashes."""
    pitch_cfg = pitch_zone_config_from_dict(pitch_zone)
    split_records: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {
        "hf_name": hf_name,
        "config_name": config_name,
        "splits": {},
        "overlap": {},
        "has_cross_split_overlap": False,
        "warnings": [],
    }

    for split in splits:
        ds = _load_split(hf_name, config_name, split, cache_dir)
        records: list[dict[str, Any]] = []
        label_counts: Counter[str] = Counter()
        pitch_counts: Counter[str] = Counter()
        zone_counts: Counter[str] = Counter()
        hashes: set[str] = set()
        sample_ids: set[str] = set()
        filenames: set[str] = set()

        for idx, row in enumerate(ds):
            sample_id = _safe_scalar(row.get("id") or row.get("sample_id") or f"{config_name}_{split}_{idx}")
            filename = _safe_scalar(row.get("filename") or row.get("file") or row.get("audio"))
            label = _safe_scalar(row.get("label"))
            pitch = row.get("pitch")
            zone_name = ""
            if pitch is not None:
                _, zone_name, _ = pitch_to_zone(
                    pitch,
                    pitch_format=pitch_cfg["pitch_format"],
                    boundaries=pitch_cfg["boundaries"],
                )
            content_value = row.get("mel") if "mel" in row else row.get("audio", sample_id)
            content_hash = _hash_value(content_value)

            records.append(
                {
                    "split": split,
                    "index": idx,
                    "sample_id": sample_id,
                    "filename": filename,
                    "label": label,
                    "pitch": _safe_scalar(pitch),
                    "zone": zone_name,
                    "content_hash": content_hash,
                }
            )
            sample_ids.add(sample_id)
            if filename:
                filenames.add(filename)
            label_counts[label] += 1
            if pitch is not None:
                pitch_counts[_safe_scalar(pitch)] += 1
            if zone_name:
                zone_counts[zone_name] += 1
            if hash_limit is None or idx < hash_limit:
                hashes.add(content_hash)

        expected = EXPECTED_SPLIT_COUNTS.get(config_name, {}).get(split)
        if expected is not None and expected != len(ds):
            summary["warnings"].append(
                f"{config_name}/{split} expected {expected} rows but found {len(ds)}"
            )
        if len(sample_ids) != len(records):
            summary["warnings"].append(f"{config_name}/{split} has duplicate sample ids")
        if filenames and len(filenames) != len(records):
            summary["warnings"].append(f"{config_name}/{split} has duplicate filenames")

        summary["splits"][split] = {
            "num_rows": len(ds),
            "expected_rows": expected,
            "label_distribution": dict(label_counts),
            "pitch_distribution": dict(pitch_counts),
            "zone_distribution": dict(zone_counts),
            "sample_id_count": len(sample_ids),
            "filename_count": len(filenames),
            "content_hash_count": len(hashes),
        }
        split_records[split] = records

    for left_idx, left in enumerate(splits):
        for right in splits[left_idx + 1 :]:
            left_df = pd.DataFrame(split_records[left])
            right_df = pd.DataFrame(split_records[right])
            overlap = {
                "sample_id_overlap": sorted(set(left_df["sample_id"]) & set(right_df["sample_id"])),
                "filename_overlap": sorted(set(left_df["filename"]) & set(right_df["filename"]) - {""}),
                "content_hash_overlap": sorted(set(left_df["content_hash"]) & set(right_df["content_hash"])),
            }
            if any(overlap.values()):
                summary["has_cross_split_overlap"] = True
            summary["overlap"][f"{left}_vs_{right}"] = {
                key: {"count": len(value), "examples": value[:10]} for key, value in overlap.items()
            }

    return summary


def split_audit_to_markdown(audit: dict[str, Any]) -> str:
    """Render split audit as Markdown."""
    lines = [
        "# Split Audit Clean Rerun",
        "",
        f"- Dataset: `{audit['hf_name']}`",
        f"- Config: `{audit['config_name']}`",
        f"- Cross split overlap: {'yes' if audit['has_cross_split_overlap'] else 'no'}",
        "",
        "## Split Summary",
        "",
    ]
    for split, row in audit["splits"].items():
        lines.extend(
            [
                f"### {split}",
                f"- Rows: {row['num_rows']}",
                f"- Expected rows: {row['expected_rows']}",
                f"- Label distribution: `{row['label_distribution']}`",
                f"- Zone distribution: `{row['zone_distribution']}`",
                "",
            ]
        )
    lines.extend(["## Overlap Checks", ""])
    for pair, row in audit["overlap"].items():
        lines.append(f"### {pair}")
        for key, value in row.items():
            lines.append(f"- {key}: {value['count']}")
        lines.append("")
    if audit["warnings"]:
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {warning}" for warning in audit["warnings"])
    return "\n".join(lines)


def write_split_audit(audit: dict[str, Any], json_path: Path, md_path: Path) -> None:
    """Write split audit JSON and Markdown."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(split_audit_to_markdown(audit), encoding="utf-8")
