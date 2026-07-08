"""Evaluate HAPA-full on validation or test split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate HAPA-full.")
    parser.add_argument("--config", type=str, default="configs/hapa_full.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np
    import pandas as pd
    import torch

    from piano_timbre_hapa.data.dataloaders import build_dataloader
    from piano_timbre_hapa.data.piano_mel_dataset import PianoMelDataset
    from piano_timbre_hapa.evaluation.debias_metrics import compute_per_zone_metrics
    from piano_timbre_hapa.evaluation.metrics import compute_classification_metrics
    from piano_timbre_hapa.evaluation.reports import save_confusion_matrix_png
    from piano_timbre_hapa.models.hapa_full import HAPAFullModel
    from piano_timbre_hapa.training.train_loop import get_device, load_checkpoint
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.experiment import save_json
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path

    logger = get_logger("evaluate_hapa_full")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config = load_config(project_root / args.config)
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    harmonic_input = config.get("harmonic_input", {})
    input_mode = str(model_cfg.get("input_mode", "mel_harmonic"))
    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))
    dataset_config = data_cfg.get("dataset_config", "eval")
    device = get_device(config.get("training", {}).get("device", "auto"))
    pitch_zone = config.get("pitch_zone")

    loader = build_dataloader(
        config_name=dataset_config,
        split=args.split,
        batch_size=int(config.get("training", {}).get("batch_size", 16)),
        num_workers=0,
        shuffle=False,
        transform_name="eval",
        cache_dir=cache_dir,
        image_size=int(data_cfg.get("image_size", 224)),
        pitch_zone=pitch_zone,
        harmonic_input=harmonic_input if input_mode == "mel_harmonic" else None,
    )
    label_names = PianoMelDataset(
        data_cfg.get("dataset_name", "ccmusic-database/pianos"),
        dataset_config,
        args.split,
        cache_dir,
        pitch_zone=pitch_zone,
        harmonic_input=harmonic_input if input_mode == "mel_harmonic" else None,
    ).class_names

    model = HAPAFullModel(
        backbone_name=str(model_cfg.get("backbone_name", "resnet18")),
        num_piano_classes=int(model_cfg.get("num_piano_classes", 8)),
        num_zones=int(model_cfg.get("num_zones", 3)),
        embedding_dim=int(model_cfg.get("embedding_dim", 512)),
        pretrained=False,
        grl_lambda=float(model_cfg.get("grl_lambda", 1.0)),
        input_mode=input_mode,
        use_zone_adversary=bool(model_cfg.get("use_zone_adversary", True)),
    ).to(device)
    load_checkpoint(resolve_path(project_root, args.checkpoint), model, device=device)

    logits_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    zones_list: list[np.ndarray] = []
    zone_correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            images = batch["image"].to(device)
            labels = batch["label"]
            zones = batch["zone_label"]
            out = model(images)
            if out["zone_logits"] is not None:
                preds_zone = out["zone_logits"].argmax(1).cpu()
                zone_correct += int((preds_zone == zones).sum())
            total += labels.size(0)
            logits_list.append(out["logits"].cpu().numpy())
            targets_list.append(labels.numpy())
            zones_list.append(zones.numpy())
            if args.max_batches and batch_idx + 1 >= args.max_batches:
                break

    logits = np.concatenate(logits_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    zone_labels = np.concatenate(zones_list, axis=0)
    metrics = compute_classification_metrics(logits, targets, label_names)
    metrics["zone_accuracy"] = zone_correct / max(total, 1)
    per_zone = compute_per_zone_metrics(logits, targets, zone_labels)
    metrics["per_zone"] = per_zone

    out_dir = resolve_path(
        project_root,
        args.output_dir or f"outputs/metrics/hapa_full_{args.split}",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(metrics, out_dir / f"metrics_{args.split}.json")

    report_df = pd.DataFrame(metrics["classification_report"]).transpose()
    report_df.to_csv(out_dir / "classification_report.csv")
    save_confusion_matrix_png(
        np.array(metrics["confusion_matrix"]),
        label_names,
        out_dir / "confusion_matrix.png",
    )
    pd.DataFrame(per_zone["per_zone"]).to_csv(out_dir / "per_zone_metrics.csv", index=False)

    logger.info(
        "split=%s acc=%.4f macro_f1=%.4f top3=%.4f zone_acc=%.4f",
        args.split,
        metrics["accuracy"],
        metrics["macro_f1"],
        metrics.get("top3_accuracy", float("nan")),
        metrics["zone_accuracy"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
