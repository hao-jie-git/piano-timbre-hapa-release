"""Collect model predictions on a dataset split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from piano_timbre_hapa.data.dataloaders import build_dataloader
from piano_timbre_hapa.data.piano_mel_dataset import PianoMelDataset
from piano_timbre_hapa.evaluation.metrics import compute_classification_metrics, compute_topk_accuracy
from piano_timbre_hapa.models.model_factory import create_model
from piano_timbre_hapa.training.train_loop import get_device
from piano_timbre_hapa.utils.paths import resolve_path


def resolve_checkpoint(
    project_root: Path,
    checkpoint: str | Path,
    allow_random: bool = False,
    device: torch.device | None = None,
) -> Path:
    """Resolve checkpoint path or create random weights checkpoint for smoke tests."""
    path = resolve_path(project_root, checkpoint)
    if path.is_file():
        return path
    if not allow_random:
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Run training first or pass --allow-random-checkpoint."
        )
    device = device or torch.device("cpu")
    ckpt_dir = project_root / "checkpoints" / "_smoke_random"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "random_smoke.pth"
    if not path.is_file():
        model = create_model("squeezenet1_1", num_classes=8, pretrained=False)
        torch.save({"model_state_dict": model.state_dict(), "epoch": 0}, path)
    return path


def collect_split_predictions(
    config: dict[str, Any],
    project_root: Path,
    checkpoint_path: Path,
    split: str,
    max_samples: int | None = None,
    device_name: str = "auto",
    temperature: float | None = None,
) -> dict[str, Any]:
    """Run inference on split and return per-sample records + metrics."""
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    dataset_config = data_cfg.get("dataset_config", "eval")
    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))
    device = get_device(device_name or train_cfg.get("device", "auto"))

    loader = build_dataloader(
        config_name=dataset_config,
        split=split,
        batch_size=int(train_cfg.get("batch_size", 32)),
        num_workers=int(train_cfg.get("num_workers", 0)),
        shuffle=False,
        transform_name="eval",
        cache_dir=cache_dir,
        image_size=int(data_cfg.get("image_size", 224)),
    )

    label_names = PianoMelDataset(
        "ccmusic-database/pianos",
        dataset_config,
        split,
        cache_dir,
        transform_name="eval",
    ).class_names

    model = create_model(
        model_name=model_cfg.get("name", model_cfg.get("backbone", "squeezenet1_1")),
        num_classes=int(model_cfg.get("num_classes", 8)),
        pretrained=False,
        freeze_backbone=False,
        return_embedding=bool(model_cfg.get("return_embedding", True)),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records: list[dict[str, Any]] = []
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    seen = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].cpu().numpy()
            outputs = model(images)
            logits = outputs["logits"]
            if temperature is not None and temperature > 0:
                logits = logits / temperature
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            logits_np = logits.cpu().numpy()
            embeddings = None
            if outputs.get("embedding") is not None:
                embeddings = outputs["embedding"].cpu().numpy()

            for i in range(len(labels)):
                if max_samples is not None and seen >= max_samples:
                    break
                true_label = int(labels[i])
                pred_label = int(probs[i].argmax())
                top3_idx = np.argsort(probs[i])[-3:][::-1]
                rec = {
                    "sample_id": batch.get("sample_id", [None] * len(labels))[i]
                    if isinstance(batch.get("sample_id"), list)
                    else f"{dataset_config}_{split}_{seen}",
                    "split": split,
                    "true_label": true_label,
                    "true_class_name": label_names[true_label],
                    "pred_label": pred_label,
                    "pred_class_name": label_names[pred_label],
                    "correct": pred_label == true_label,
                    "top1_prob": float(probs[i, pred_label]),
                    "top3_classes": "|".join(label_names[j] for j in top3_idx),
                    "top3_probs": "|".join(f"{probs[i, j]:.4f}" for j in top3_idx),
                    "pitch": _field(batch, "pitch", i),
                    "zone": _field(batch, "zone_label", i, alt="zone"),
                }
                for si, sname in enumerate(("bass_score", "mid_score", "treble_score", "avg_score")):
                    scores_t = batch.get("scores")
                    if scores_t is not None:
                        rec[sname] = float(scores_t[i, si].item())
                    else:
                        rec[sname] = "NA"
                if embeddings is not None:
                    rec["embedding"] = embeddings[i].tolist()
                records.append(rec)
                seen += 1
            all_logits.append(logits_np)
            all_targets.append(labels)
            if max_samples is not None and seen >= max_samples:
                break

    logits_arr = np.concatenate(all_logits, axis=0)[: len(records)]
    targets_arr = np.concatenate(all_targets, axis=0)[: len(records)]
    metrics = compute_classification_metrics(logits_arr, targets_arr, label_names)
    top3_wrong_right = sum(
        1 for r in records if not r["correct"] and r["true_class_name"] in r["top3_classes"].split("|")
    )
    metrics["top1_wrong_top3_right_count"] = top3_wrong_right
    return {
        "records": records,
        "metrics": metrics,
        "label_names": label_names,
        "logits": logits_arr,
        "targets": targets_arr,
    }


def _field(batch: dict, key: str, index: int, alt: str | None = None) -> Any:
    val = batch.get(key)
    if val is None and alt:
        val = batch.get(alt)
    if val is None:
        return "NA"
    if hasattr(val, "__getitem__"):
        v = val[index]
        return int(v.item()) if hasattr(v, "item") else v
    return val
