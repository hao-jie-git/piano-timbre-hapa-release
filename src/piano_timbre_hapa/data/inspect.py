"""Dataset inspection, statistics, and report generation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import Audio, Dataset

from piano_timbre_hapa.data.download import load_dataset_split
from piano_timbre_hapa.data.label_mapping import (
    build_score_table,
    extract_class_mapping_from_dataset,
    save_class_mapping,
    save_score_table,
)
from piano_timbre_hapa.data.metadata import (
    CONFIG_8_CLASS,
    CONFIG_EVAL,
    EXPECTED_ROW_COUNTS,
    HF_DATASET_NAME,
    HF_DATASET_URL,
    SCORE_FIELDS,
    check_required_fields,
    get_class_label_names,
    get_feature_names,
    validate_class_names,
)


def _prepare_dataset(ds: Dataset, config_name: str) -> Dataset:
    """Cast audio to no-decode for 8_class to avoid torchcodec dependency."""
    if config_name == CONFIG_8_CLASS and "audio" in ds.features:
        return ds.cast_column("audio", Audio(decode=False))
    return ds


def summarize_split(
    hf_name: str,
    config_name: str,
    split: str,
    cache_dir: str | Path,
) -> dict[str, Any]:
    """Summarize one split: fields, counts, distributions."""
    ds = load_dataset_split(hf_name, config_name, split, cache_dir)
    ds = _prepare_dataset(ds, config_name)

    features = list(ds.features.keys()) if ds.features else []
    missing = check_required_fields(ds.features, config_name)
    class_names = get_class_label_names(ds)

    labels = list(ds["label"])
    pitches = list(ds["pitch"])
    label_counts = Counter(labels)
    pitch_counts = Counter(pitches)

    mel_shapes: list[tuple[int, int]] = []
    mel_modes: list[str] = []
    sample_indices = range(min(50, len(ds)))
    for index in sample_indices:
        mel = ds[int(index)]["mel"]
        if hasattr(mel, "size"):
            width, height = mel.size
            mel_shapes.append((width, height))
            mel_modes.append(getattr(mel, "mode", "unknown"))

    score_stats: dict[str, dict[str, float]] = {}
    for field in SCORE_FIELDS:
        values = np.asarray(ds[field], dtype=np.float64)
        score_stats[field] = {
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    expected = EXPECTED_ROW_COUNTS.get((config_name, split))
    row_warning = None
    if expected is not None and len(ds) != expected:
        row_warning = f"expected {expected}, got {len(ds)}"

    return {
        "config_name": config_name,
        "split": split,
        "num_rows": len(ds),
        "features": features,
        "missing_fields": missing,
        "class_names": class_names,
        "label_distribution": {str(k): label_counts[k] for k in sorted(label_counts)},
        "pitch_distribution": {str(k): pitch_counts[k] for k in sorted(pitch_counts)},
        "unique_labels": len(label_counts),
        "unique_pitches": len(pitch_counts),
        "mel_sample_shapes": mel_shapes[:10],
        "mel_unique_shapes": sorted(set(mel_shapes)),
        "mel_modes": sorted(set(mel_modes)),
        "score_stats": score_stats,
        "row_count_warning": row_warning,
    }


def inspect_all_splits(
    hf_name: str,
    config_names: list[str],
    splits: list[str],
    cache_dir: str | Path,
) -> list[dict[str, Any]]:
    """Inspect all requested config/split combinations."""
    summaries: list[dict[str, Any]] = []
    for config_name in config_names:
        for split in splits:
            summaries.append(summarize_split(hf_name, config_name, split, cache_dir))
    return summaries


def summaries_to_dataframe(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten split summaries into an audit table."""
    rows = []
    for item in summaries:
        rows.append(
            {
                "config_name": item["config_name"],
                "split": item["split"],
                "num_rows": item["num_rows"],
                "features": ",".join(item["features"]),
                "missing_fields": ",".join(item["missing_fields"]) or "",
                "unique_labels": item["unique_labels"],
                "unique_pitches": item["unique_pitches"],
                "mel_unique_shapes": str(item["mel_unique_shapes"]),
                "row_count_warning": item.get("row_count_warning") or "",
            }
        )
    return pd.DataFrame(rows)


def score_summaries_to_dataframe(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten per-split score statistics."""
    rows = []
    for item in summaries:
        for field, stats in item["score_stats"].items():
            rows.append(
                {
                    "config_name": item["config_name"],
                    "split": item["split"],
                    "score_field": field,
                    "min": stats["min"],
                    "max": stats["max"],
                    "mean": stats["mean"],
                    "std": stats["std"],
                }
            )
    return pd.DataFrame(rows)


def plot_class_distribution(
    summaries: list[dict[str, Any]],
    config_name: str,
    class_names: list[str],
    output_path: str | Path,
) -> None:
    """Plot aggregated label counts across splits for one config."""
    counts = np.zeros(len(class_names), dtype=np.int64)
    for item in summaries:
        if item["config_name"] != config_name:
            continue
        for label_id, count in item["label_distribution"].items():
            counts[int(label_id)] += int(count)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(class_names))
    ax.bar(x, counts)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("Count")
    ax.set_title(f"Class distribution ({config_name})")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pitch_distribution(
    summaries: list[dict[str, Any]],
    config_name: str,
    pitch_names: list[str],
    output_path: str | Path,
) -> None:
    """Plot aggregated pitch counts across splits for one config."""
    pitch_count = len(pitch_names)
    counts = np.zeros(pitch_count, dtype=np.int64)
    for item in summaries:
        if item["config_name"] != config_name:
            continue
        for pitch_id, count in item["pitch_distribution"].items():
            pid = int(pitch_id)
            if 0 <= pid < pitch_count:
                counts[pid] += int(count)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(np.arange(pitch_count), counts, width=1.0)
    ax.set_xlabel("Pitch id")
    ax.set_ylabel("Count")
    ax.set_title(f"Pitch distribution ({config_name})")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_inspection_report(
    summaries: list[dict[str, Any]],
    class_mapping: dict[str, Any],
    cache_dir: str | Path,
    output_path: str | Path,
) -> None:
    """Write markdown inspection report."""
    cache_dir = Path(cache_dir)
    lines = [
        "# Dataset Inspection Report",
        "",
        f"- Dataset URL: {HF_DATASET_URL}",
        f"- HF name: `{HF_DATASET_NAME}`",
        f"- Local cache: `{cache_dir}`",
        "",
        "## Split summary",
        "",
        "| Config | Split | Rows | Features | Missing | Mel shapes |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]

    risks: list[str] = []
    for item in summaries:
        lines.append(
            f"| {item['config_name']} | {item['split']} | {item['num_rows']} | "
            f"{', '.join(item['features'])} | "
            f"{', '.join(item['missing_fields']) or '-'} | "
            f"{item['mel_unique_shapes']} |"
        )
        if item["missing_fields"]:
            risks.append(f"{item['config_name']}/{item['split']}: missing {item['missing_fields']}")
        if len(item["mel_unique_shapes"]) > 1:
            risks.append(
                f"{item['config_name']}/{item['split']}: inconsistent mel sizes {item['mel_unique_shapes']}"
            )
        if item.get("row_count_warning"):
            risks.append(f"{item['config_name']}/{item['split']}: {item['row_count_warning']}")

    lines.extend(
        [
            "",
            "## Class mapping",
            "",
            "```json",
            json.dumps(class_mapping, indent=2, ensure_ascii=False),
            "```",
            "",
            "## Pitch distribution (summary)",
            "",
        ]
    )
    for item in summaries:
        lines.append(
            f"- **{item['config_name']}/{item['split']}**: "
            f"{item['unique_pitches']} unique pitch ids"
        )

    lines.extend(["", "## Score distribution (summary)", ""])
    for item in summaries:
        lines.append(f"### {item['config_name']}/{item['split']}")
        for field, stats in item["score_stats"].items():
            lines.append(
                f"- `{field}`: min={stats['min']:.3f}, max={stats['max']:.3f}, "
                f"mean={stats['mean']:.3f}, std={stats['std']:.3f}"
            )
        lines.append("")

    lines.extend(["## Risks", ""])
    if risks:
        for risk in risks:
            lines.append(f"- {risk}")
    else:
        lines.append("- No critical issues detected.")

    lines.extend(
        [
            "",
            "## Recommendations for downstream modules",
            "",
            "- Use `eval` config for deep learning (Mel + label + pitch + scores).",
            "- Use `8_class` for raw audio workflows; cast `audio` with `decode=False` when torchcodec is absent.",
            "- Resize Mel images to 224x224 and replicate to 3 channels for ImageNet CNN backbones.",
            "- Keep official train/validation/test splits; never use test for training or model selection.",
            "- `PianoMelDataset` should return label, pitch, scores tensor, and optional metadata.",
            "- HAPA-lite can use pitch id (88 classes) for zone adversary; scores remain dataset-provided only.",
            "",
        ]
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_inspection(
    hf_name: str,
    config_names: list[str],
    splits: list[str],
    cache_dir: str | Path,
    table_dir: str | Path,
    figure_dir: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    """Run full inspection pipeline and write artifacts."""
    cache_dir = Path(cache_dir)
    table_dir = Path(table_dir)
    figure_dir = Path(figure_dir)

    summaries = inspect_all_splits(hf_name, config_names, splits, cache_dir)

    for item in summaries:
        if item["missing_fields"]:
            raise RuntimeError(
                f"Missing required fields for {item['config_name']}/{item['split']}: "
                f"{item['missing_fields']}"
            )

    ref_ds = load_dataset_split(hf_name, config_names[0], splits[0], cache_dir)
    class_mapping = extract_class_mapping_from_dataset(ref_ds)
    class_warnings = validate_class_names(class_mapping["class_names"])

    save_class_mapping(class_mapping, table_dir / "class_mapping.json")
    score_df = build_score_table(hf_name, CONFIG_EVAL, "train", cache_dir)
    save_score_table(score_df, table_dir / "score_table.csv")

    audit_df = summaries_to_dataframe(summaries)
    audit_df.to_csv(table_dir / "dataset_summary.csv", index=False)
    score_summaries_to_dataframe(summaries).to_csv(table_dir / "score_summary.csv", index=False)

    pitch_names = get_class_label_names(
        load_dataset_split(hf_name, CONFIG_EVAL, "train", cache_dir), "pitch"
    )
    for config_name in config_names:
        plot_class_distribution(
            summaries,
            config_name,
            class_mapping["class_names"],
            figure_dir / f"class_distribution_{config_name}.png",
        )
        plot_pitch_distribution(
            summaries,
            config_name,
            pitch_names,
            figure_dir / f"pitch_distribution_{config_name}.png",
        )

    generate_inspection_report(summaries, class_mapping, cache_dir, report_path)

    return {
        "summaries": summaries,
        "class_mapping": class_mapping,
        "class_warnings": class_warnings,
        "outputs": {
            "class_mapping": str(table_dir / "class_mapping.json"),
            "score_table": str(table_dir / "score_table.csv"),
            "dataset_summary": str(table_dir / "dataset_summary.csv"),
            "score_summary": str(table_dir / "score_summary.csv"),
            "report": str(report_path),
        },
    }
