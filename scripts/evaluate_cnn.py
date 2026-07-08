"""Evaluate trained CNN checkpoint on validation or test split."""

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
    parser = argparse.ArgumentParser(description="Evaluate CNN checkpoint.")
    parser.add_argument("--config", type=str, default="configs/train_squeezenet.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset-config", type=str, default=None)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--experiment-name", type=str, default="cnn_eval")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=None,
        help="Optional experiment directory to write evaluation outputs.",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=None,
        help="Path to calibration_temperature.json from validation fit.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--allow-random-checkpoint", action="store_true")
    parser.add_argument("--allow-test-readonly", action="store_true")
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from piano_timbre_hapa.data.dataloaders import build_dataloader
    from piano_timbre_hapa.data.piano_mel_dataset import PianoMelDataset

    import numpy as np

    import torch
    from piano_timbre_hapa.evaluation.metrics import compute_classification_metrics
    from piano_timbre_hapa.evaluation.reports import (
        save_classification_report_csv,
        save_confusion_matrix_png,
        save_metrics_json,
    )
    from piano_timbre_hapa.models.model_factory import create_model
    from piano_timbre_hapa.training.train_loop import get_device
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.experiment import save_json
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path

    logger = get_logger("evaluate_cnn")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    from piano_timbre_hapa.evaluation.split_predictor import resolve_checkpoint

    if args.split == "test" and not args.allow_test_readonly:
        logger.error("Refusing test split without --allow-test-readonly.")
        return 1

    try:
        checkpoint_path = resolve_checkpoint(
            project_root,
            args.checkpoint,
            allow_random=args.allow_random_checkpoint,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    config = load_config(project_root / args.config)
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})

    dataset_config = args.dataset_config or data_cfg.get("dataset_config", "eval")
    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))
    batch_size = args.batch_size or int(train_cfg.get("batch_size", 32))
    device = get_device(args.device or train_cfg.get("device", "auto"))

    loader = build_dataloader(
        config_name=dataset_config,
        split=args.split,
        batch_size=batch_size,
        num_workers=int(train_cfg.get("num_workers", 0)),
        shuffle=False,
        transform_name="eval",
        cache_dir=cache_dir,
        image_size=int(data_cfg.get("image_size", 224)),
    )

    label_names = PianoMelDataset(
        "ccmusic-database/pianos",
        dataset_config,
        args.split,
        cache_dir,
        transform_name="eval",
    ).class_names

    model = create_model(
        model_name=model_cfg.get("name", "squeezenet1_1"),
        num_classes=int(model_cfg.get("num_classes", 8)),
        pretrained=False,
        freeze_backbone=False,
        return_embedding=bool(model_cfg.get("return_embedding", False)),
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    temperature = None
    if args.calibration:
        from piano_timbre_hapa.calibration.temperature_scaling import load_temperature

        temperature = load_temperature(resolve_path(project_root, args.calibration))
        logger.info("Using calibration temperature: %.4f", temperature)

    seen = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].cpu().numpy()
            outputs = model(images)
            logits = outputs["logits"]
            if temperature is not None:
                logits = logits / temperature
            logits = logits.cpu().numpy()
            for i in range(len(labels)):
                if args.max_samples is not None and seen >= args.max_samples:
                    break
                all_logits.append(logits[i : i + 1])
                all_targets.append(labels[i : i + 1])
                seen += 1
            if args.max_samples is not None and seen >= args.max_samples:
                break

    logits_arr = np.concatenate(all_logits, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(logits_arr, targets_arr, label_names)

    if args.experiment_dir:
        eval_root = resolve_path(project_root, args.experiment_dir)
        eval_root.mkdir(parents=True, exist_ok=True)
        metrics_path = eval_root / f"eval_{args.split}_metrics.json"
        report_path = eval_root / f"eval_{args.split}_classification_report.csv"
        figure_path = eval_root / f"eval_{args.split}_confusion_matrix.png"
    else:
        metrics_path = resolve_path(project_root, f"outputs/metrics/{args.experiment_name}_metrics.json")
        report_path = resolve_path(project_root, f"outputs/tables/{args.experiment_name}_classification_report.csv")
        figure_path = resolve_path(project_root, f"outputs/figures/{args.experiment_name}_confusion_matrix.png")

    save_metrics_json(metrics, metrics_path)
    if args.experiment_dir:
        save_json(
            {
                "split": args.split,
                "checkpoint": str(checkpoint_path),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "top3_accuracy": metrics["top3_accuracy"],
            },
            eval_root / f"eval_{args.split}_summary.json",
        )
    save_classification_report_csv(metrics["classification_report"], report_path)
    save_confusion_matrix_png(
        metrics["confusion_matrix"],
        label_names,
        figure_path,
        title=f"{args.experiment_name} ({args.split})",
    )

    logger.info("Accuracy: %.4f", metrics["accuracy"])
    logger.info("Macro-F1: %.4f", metrics["macro_f1"])
    logger.info("Weighted-F1: %.4f", metrics["weighted_f1"])
    logger.info("Top-3 Accuracy: %.4f", metrics["top3_accuracy"])
    logger.info("Metrics JSON: %s", metrics_path)
    logger.info("Report CSV: %s", report_path)
    logger.info("Confusion matrix: %s", figure_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
