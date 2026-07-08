"""Orchestrate validation error analysis outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from piano_timbre_hapa.analysis.confusion_analysis import (
    build_confusion_pairs,
    save_confusion_artifacts,
)
from piano_timbre_hapa.analysis.embedding_analysis import save_embedding_artifacts
from piano_timbre_hapa.analysis.report_tables import zone_pitch_tables
from piano_timbre_hapa.evaluation.split_predictor import collect_split_predictions, resolve_checkpoint
from piano_timbre_hapa.scoring.score_predictor import predict_scores_from_probs
from piano_timbre_hapa.scoring.score_table import load_score_table
from piano_timbre_hapa.utils.config import load_config


def run_error_analysis(
    project_root: Path,
    config_path: Path,
    checkpoint: str,
    split: str,
    output_dir: Path,
    max_samples: int | None = None,
    allow_random_checkpoint: bool = False,
    allow_test_readonly: bool = False,
) -> Path:
    if split == "test" and not allow_test_readonly:
        raise ValueError("Refusing test split analysis without --allow-test-readonly.")

    config = load_config(config_path)
    ckpt = resolve_checkpoint(
        project_root,
        checkpoint,
        allow_random=allow_random_checkpoint,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    score_table = None
    for rel in (
        "data/processed/piano_score_table.json",
        "outputs/tables/piano_score_table.json",
    ):
        st_path = project_root / rel
        if st_path.is_file():
            score_table = load_score_table(st_path)
            break

    result = collect_split_predictions(
        config,
        project_root,
        ckpt,
        split,
        max_samples=max_samples,
    )
    records = result["records"]
    for rec in records:
        if score_table is not None:
            probs = _one_hot_probs(rec, result["label_names"])
            scores = predict_scores_from_probs(probs, score_table)
            rec["pred_bass_score"] = scores["bass_score"]
            rec["pred_mid_score"] = scores["mid_score"]
            rec["pred_treble_score"] = scores["treble_score"]
            rec["pred_avg_score"] = scores["avg_score"]
        else:
            for k in ("pred_bass_score", "pred_mid_score", "pred_treble_score", "pred_avg_score"):
                rec[k] = "NA"

    export_records = [{k: v for k, v in r.items() if k != "embedding"} for r in records]
    pd.DataFrame(export_records).to_csv(output_dir / "predictions.csv", index=False)

    metrics = result["metrics"]
    save_confusion_artifacts(metrics, result["label_names"], output_dir)
    pairs = build_confusion_pairs(records, result["label_names"])
    pairs.to_csv(output_dir / "confusion_pairs.csv", index=False)
    zone_pitch_tables(records, output_dir)
    has_emb = save_embedding_artifacts(records, output_dir)
    _write_report(output_dir, metrics, records, split, has_emb, allow_test_readonly)
    return output_dir


def _one_hot_probs(rec: dict, label_names: list[str]) -> Any:
    import numpy as np

    probs = np.zeros(len(label_names), dtype=np.float64)
    idx = label_names.index(rec["pred_class_name"])
    probs[idx] = rec["top1_prob"]
    rest = max(0.0, 1.0 - rec["top1_prob"])
    others = [i for i in range(len(label_names)) if i != idx]
    if others:
        for i in others:
            probs[i] = rest / len(others)
    return probs


def _write_report(
    output_dir: Path,
    metrics: dict,
    records: list[dict],
    split: str,
    has_emb: bool,
    test_readonly: bool,
) -> None:
    df = pd.DataFrame(records)
    high_conf_wrong = df[(~df["correct"]) & (df["top1_prob"] >= 0.7)]
    low_conf_right = df[(df["correct"]) & (df["top1_prob"] < 0.4)]
    top3_fix = df[(~df["correct"]) & df.apply(
        lambda r: r["true_class_name"] in str(r["top3_classes"]).split("|"), axis=1
    )]

    lines = [
        "# Error Analysis Report",
        "",
        f"**Split:** {split}" + (" (test read-only)" if test_readonly else ""),
        "",
        "## 1. Basic Metrics",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Macro-F1: {metrics['macro_f1']:.4f}",
        f"- Weighted-F1: {metrics['weighted_f1']:.4f}",
        f"- Top-3 Accuracy: {metrics['top3_accuracy']:.4f}",
        "",
        "## 2. Class-wise Performance",
        "See `class_metrics.csv`.",
        "",
        "## 3. Most Confused Class Pairs",
        "See `confusion_pairs.csv`.",
        "",
        "## 4. Pitch / Zone Error Analysis",
        "See `zone_error_rates.csv` / `pitch_error_rates.csv` when available.",
        "",
        "## 5. Top-1 Wrong but Top-3 Correct Samples",
        f"Count: {len(top3_fix)}",
        "",
        "## 6. High-confidence Wrong Samples",
        f"Count: {len(high_conf_wrong)}",
        "",
        "## 7. Low-confidence Correct Samples",
        f"Count: {len(low_conf_right)}",
        "",
        "## 8. Embedding Analysis",
        "Embeddings saved." if has_emb else "Embeddings not available from model.",
        "",
        "## 9. Actionable Findings",
        "- Review confused pairs in `confusion_pairs.csv` for class similarity issues.",
        "- Compare zone accuracy if HAPA debiasing is enabled.",
        "- Findings based on validation only; do not tune on test.",
        "",
    ]
    (output_dir / "error_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")
