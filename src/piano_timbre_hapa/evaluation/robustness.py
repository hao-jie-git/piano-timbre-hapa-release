"""Robustness evaluation across perturbations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from piano_timbre_hapa.audio.perturbations import apply_perturbation, list_perturbation_specs
from piano_timbre_hapa.data.dataloaders import build_dataloader
from piano_timbre_hapa.data.piano_mel_dataset import PianoMelDataset
from piano_timbre_hapa.evaluation.metrics import compute_classification_metrics
from piano_timbre_hapa.evaluation.split_predictor import collect_split_predictions, resolve_checkpoint
from piano_timbre_hapa.models.model_factory import create_model
from piano_timbre_hapa.training.train_loop import get_device
from piano_timbre_hapa.utils.config import load_config
from piano_timbre_hapa.utils.paths import resolve_path


@torch.no_grad()
def evaluate_perturbation(
    model: torch.nn.Module,
    loader,
    label_names: list[str],
    perturbation: dict[str, Any],
    device: torch.device,
    max_samples: int | None,
    seed: int,
) -> dict[str, float]:
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    seen = 0
    for batch in loader:
        images = batch["image"]
        labels = batch["label"].cpu().numpy()
        perturbed: list[torch.Tensor] = []
        batch_labels: list[int] = []
        for i in range(images.shape[0]):
            if max_samples is not None and seen >= max_samples:
                break
            img = apply_perturbation(
                images[i],
                perturbation["name"],
                perturbation["severity"],
                seed=seed + seen,
            )
            perturbed.append(img)
            batch_labels.append(int(labels[i]))
            seen += 1
        if not perturbed:
            break
        batch_x = torch.stack(perturbed, dim=0).to(device)
        logits = model(batch_x)["logits"].cpu().numpy()
        all_logits.append(logits)
        all_targets.append(np.asarray(batch_labels))
        if max_samples is not None and seen >= max_samples:
            break

    logits_arr = np.concatenate(all_logits, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(logits_arr, targets_arr, label_names)
    probs = torch.softmax(torch.tensor(logits_arr), dim=1).numpy()
    metrics["mean_confidence"] = float(probs.max(axis=1).mean())
    return metrics


def run_robustness_evaluation(
    project_root: Path,
    config_path: Path,
    checkpoint: str,
    split: str,
    output_dir: Path,
    max_samples: int | None = None,
    allow_random_checkpoint: bool = False,
    seed: int = 42,
) -> Path:
    if split == "test":
        raise ValueError("Use validation split for robustness tuning; test is read-only final eval.")

    rob_cfg = load_config(config_path)
    base_rel = rob_cfg.get("base_eval_config", "configs/default.yaml")
    base_cfg = load_config(project_root / base_rel)
    data_cfg = base_cfg.get("data", {})
    train_cfg = base_cfg.get("training", {})
    model_cfg = base_cfg.get("model", {})

    ckpt = resolve_checkpoint(project_root, checkpoint, allow_random=allow_random_checkpoint)
    device = get_device(train_cfg.get("device", "auto"))
    dataset_config = data_cfg.get("dataset_config", "eval")
    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))

    loader = build_dataloader(
        config_name=dataset_config,
        split=split,
        batch_size=int(train_cfg.get("batch_size", 32)),
        num_workers=0,
        shuffle=False,
        transform_name="eval",
        cache_dir=cache_dir,
        image_size=int(data_cfg.get("image_size", 224)),
    )
    label_names = PianoMelDataset(
        "ccmusic-database/pianos", dataset_config, split, cache_dir, transform_name="eval"
    ).class_names

    model = create_model(
        model_name=model_cfg.get("name", model_cfg.get("backbone", "squeezenet1_1")),
        num_classes=int(model_cfg.get("num_classes", 8)),
        pretrained=False,
        return_embedding=False,
    ).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    specs = list_perturbation_specs(rob_cfg)
    rows: list[dict[str, Any]] = []
    clean_metrics: dict[str, float] | None = None

    for spec in specs:
        metrics = evaluate_perturbation(
            model, loader, label_names, spec, device, max_samples, seed
        )
        row = {
            "perturbation_name": spec["name"],
            "severity": spec["severity"],
            "split": split,
            "checkpoint": str(ckpt),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "top3_accuracy": metrics["top3_accuracy"],
            "mean_confidence": metrics["mean_confidence"],
        }
        if spec["name"] == "clean":
            clean_metrics = row
        rows.append(row)

    for row in rows:
        if clean_metrics:
            row["accuracy_drop_vs_clean"] = float(clean_metrics["accuracy"]) - float(row["accuracy"])
            row["confidence_drop_vs_clean"] = float(clean_metrics["mean_confidence"]) - float(
                row["mean_confidence"]
            )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "robustness_metrics.csv", index=False)
    summary = {
        "split": split,
        "checkpoint": str(ckpt),
        "num_perturbations": len(rows),
        "clean_accuracy": clean_metrics["accuracy"] if clean_metrics else None,
    }
    (output_dir / "robustness_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    from piano_timbre_hapa.analysis.robustness_report import write_robustness_report

    write_robustness_report(df, output_dir)

    pred = collect_split_predictions(
        base_cfg, project_root, ckpt, split, max_samples=max_samples
    )
    records_df = pd.DataFrame(pred["records"])
    if "zone" in records_df.columns and records_df["zone"].ne("NA").any():
        records_df.groupby("zone")["correct"].mean().reset_index().to_csv(
            output_dir / "metrics_by_zone.csv", index=False
        )
    if "pitch" in records_df.columns and records_df["pitch"].ne("NA").any():
        records_df["pitch_bucket"] = records_df["pitch"].astype(str)
        records_df.groupby("pitch_bucket")["correct"].mean().reset_index().to_csv(
            output_dir / "metrics_by_pitch_bucket.csv", index=False
        )
    return output_dir
