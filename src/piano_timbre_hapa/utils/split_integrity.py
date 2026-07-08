"""Train / validation / test split integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from piano_timbre_hapa.data.download import load_dataset_split


def make_sample_id(config_name: str, split: str, index: int) -> str:
    """Build a stable sample identifier."""
    return f"{config_name}_{split}_{index}"


def content_fingerprint(row: dict[str, Any]) -> str:
    """Build a lightweight content hash from label, pitch, scores, and mel bytes."""
    parts = [
        str(row.get("label", "")),
        str(row.get("pitch", "")),
    ]
    for field in ("bass_score", "mid_score", "treble_score", "avg_score"):
        if field in row:
            parts.append(str(row[field]))

    mel = row.get("mel")
    if mel is not None:
        if hasattr(mel, "tobytes"):
            parts.append(hashlib.md5(mel.tobytes()).hexdigest())
        elif isinstance(mel, dict) and "bytes" in mel:
            parts.append(hashlib.md5(mel["bytes"]).hexdigest())
        else:
            parts.append(str(type(mel).__name__))

    payload = "|".join(parts).encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def collect_split_fingerprints(
    hf_name: str,
    config_name: str,
    split: str,
    cache_dir: str | Path,
    max_samples: int = 50,
) -> dict[str, Any]:
    """Collect sample ids and content fingerprints for a split (sampled)."""
    ds = load_dataset_split(hf_name, config_name, split, cache_dir)
    if "audio" in ds.column_names:
        ds = ds.select_columns([c for c in ds.column_names if c != "audio"])

    n = min(len(ds), max_samples)
    sample_ids: list[str] = []
    fingerprints: list[str] = []
    for index in range(n):
        row = ds[index]
        sample_ids.append(make_sample_id(config_name, split, index))
        fingerprints.append(content_fingerprint(row))

    return {
        "config_name": config_name,
        "split": split,
        "num_rows": len(ds),
        "sampled": n,
        "sample_ids": sample_ids,
        "fingerprints": fingerprints,
    }


def check_split_overlaps(
    hf_name: str,
    config_name: str,
    cache_dir: str | Path,
    splits: list[str] | None = None,
    max_samples: int = 50,
) -> dict[str, Any]:
    """Check pairwise overlap of sample ids and fingerprints between splits."""
    splits = splits or ["train", "validation", "test"]
    per_split = {
        split: collect_split_fingerprints(
            hf_name, config_name, split, cache_dir, max_samples=max_samples
        )
        for split in splits
    }

    overlaps: list[dict[str, Any]] = []
    for i, split_a in enumerate(splits):
        for split_b in splits[i + 1 :]:
            ids_a = set(per_split[split_a]["sample_ids"])
            ids_b = set(per_split[split_b]["sample_ids"])
            fp_a = set(per_split[split_a]["fingerprints"])
            fp_b = set(per_split[split_b]["fingerprints"])
            id_overlap = ids_a & ids_b
            fp_overlap = fp_a & fp_b
            overlaps.append(
                {
                    "split_a": split_a,
                    "split_b": split_b,
                    "sample_id_overlap_count": len(id_overlap),
                    "fingerprint_overlap_count": len(fp_overlap),
                    "sample_id_overlap": sorted(id_overlap)[:10],
                    "fingerprint_overlap": sorted(fp_overlap)[:10],
                }
            )

    any_overlap = any(
        o["sample_id_overlap_count"] > 0 or o["fingerprint_overlap_count"] > 0 for o in overlaps
    )

    return {
        "config_name": config_name,
        "splits_checked": splits,
        "max_samples_per_split": max_samples,
        "per_split": per_split,
        "overlaps": overlaps,
        "passed": not any_overlap,
        "note": "Sample-based check; full dataset hash scan use --strict mode.",
    }


def save_split_integrity_report(report: dict[str, Any], path: str | Path) -> None:
    """Save split integrity report as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
