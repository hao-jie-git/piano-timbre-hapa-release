"""Train CNN baseline on piano Mel spectrograms."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


def _format_checkpoint_dir(template: str, experiment_name: str) -> str:
    return template.replace("{experiment_name}", experiment_name)


def _safe_num_workers(config_value: int) -> int:
    """Return 0 on Windows (HF multiprocessing issues); honour config elsewhere."""
    import sys
    if sys.platform == "win32":
        return 0
    return max(0, config_value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CNN baseline.")
    parser.add_argument("--config", type=str, default="configs/train_cnn_advanced.yaml")
    parser.add_argument("--dataset-config", type=str, default=None)
    parser.add_argument("--train-split", type=str, default=None)
    parser.add_argument("--val-split", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--experiment-name", type=str, default="squeezenet_baseline")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from piano_timbre_hapa.data.dataloaders import build_dataloader
    from piano_timbre_hapa.data.piano_mel_dataset import PianoMelDataset

    import torch
    import torch.optim as optim
    from piano_timbre_hapa.losses import build_loss, compute_class_weights_from_train_split
    from piano_timbre_hapa.models.model_factory import create_model
    from piano_timbre_hapa.training.early_stopping import EarlyStopping
    from piano_timbre_hapa.training.schedulers import build_scheduler
    from piano_timbre_hapa.training.train_loop import get_device
    from piano_timbre_hapa.training.trainer import Trainer
    from piano_timbre_hapa.safety.split_guard import assert_no_test_in_training
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.experiment import (
        append_train_log_row,
        create_experiment_dir,
        save_json,
        save_resolved_config,
    )
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path
    from piano_timbre_hapa.utils.seed import set_seed
    from piano_timbre_hapa.visualization.training_curves import plot_training_curves

    logger = get_logger("train_cnn")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config = load_config(project_root / args.config)
    assert_no_test_in_training(config, "train")
    set_seed(config.get("project", {}).get("seed", 42))

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    paths_cfg = config.get("paths", {})
    loss_cfg = config.get("loss", {})
    aug_cfg = config.get("augmentation", {})

    dataset_config = args.dataset_config or data_cfg.get("dataset_config", "eval")
    train_split = args.train_split or data_cfg.get("train_split", "train")
    val_split = args.val_split or data_cfg.get("val_split", "validation")

    if train_split == "test" or val_split == "test":
        logger.error("Refusing to train: test split must not be used for train or validation.")
        return 1
    if train_split != "train":
        logger.warning("Non-standard train_split=%s (expected train).", train_split)
    if val_split != "validation":
        logger.warning("Non-standard val_split=%s (expected validation).", val_split)

    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))
    batch_size = args.batch_size or int(train_cfg.get("batch_size", 32))
    epochs = args.epochs or int(train_cfg.get("epochs", 30))
    num_workers = _safe_num_workers(int(train_cfg.get("num_workers", 0)))
    device = get_device(args.device or train_cfg.get("device", "auto"))
    num_classes = int(model_cfg.get("num_classes", data_cfg.get("num_classes", 8)))
    logger.info("Using device: %s", device)

    train_aug = aug_cfg if aug_cfg.get("enabled", False) else None
    train_loader = build_dataloader(
        config_name=dataset_config,
        split=train_split,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        transform_name="train",
        cache_dir=cache_dir,
        image_size=int(data_cfg.get("image_size", 224)),
        augmentation=train_aug,
    )
    val_loader = build_dataloader(
        config_name=dataset_config,
        split=val_split,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        transform_name="eval",
        cache_dir=cache_dir,
        image_size=int(data_cfg.get("image_size", 224)),
        augmentation=None,
    )

    label_names = PianoMelDataset(
        "ccmusic-database/pianos",
        dataset_config,
        train_split,
        cache_dir,
        transform_name="eval",
    ).class_names

    class_weights = None
    if loss_cfg.get("use_class_weights", False):
        class_weights = compute_class_weights_from_train_split(
            hf_name="ccmusic-database/pianos",
            config_name=dataset_config,
            train_split=train_split,
            cache_dir=cache_dir,
            num_classes=num_classes,
        )
        logger.info("Computed class weights from train split only.")

    model = create_model(
        model_name=model_cfg.get("name", "squeezenet1_1"),
        num_classes=num_classes,
        pretrained=bool(model_cfg.get("pretrained", True)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
        return_embedding=bool(model_cfg.get("return_embedding", False)),
    ).to(device)

    criterion = build_loss(loss_cfg, class_weights=class_weights)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    scheduler = None
    scheduler_name = train_cfg.get("scheduler")
    if scheduler_name:
        scheduler = build_scheduler(optimizer, scheduler_name, {**train_cfg, "epochs": epochs})

    early_stopping = None
    patience = train_cfg.get("early_stopping_patience")
    if patience is not None and int(patience) > 0:
        monitor = train_cfg.get("monitor_metric", "val_macro_f1")
        mode = "max" if "f1" in monitor or "acc" in monitor else "min"
        early_stopping = EarlyStopping(patience=int(patience), mode=mode)

    experiment_root = resolve_path(project_root, paths_cfg.get("experiment_dir", "outputs/experiments"))
    experiment_dir = create_experiment_dir(experiment_root, args.experiment_name)
    save_resolved_config(config, experiment_dir)
    log_path = experiment_dir / "train_log.csv"

    ckpt_template = paths_cfg.get("checkpoint_dir", "checkpoints/{experiment_name}")
    checkpoint_dir = resolve_path(
        project_root, _format_checkpoint_dir(ckpt_template, args.experiment_name)
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        label_names=label_names,
        scheduler=scheduler,
        early_stopping=early_stopping,
        monitor_metric=train_cfg.get("monitor_metric", "val_macro_f1"),
        checkpoint_dir=checkpoint_dir,
        config=config,
    )

    def on_epoch_end(epoch: int, row: dict, is_best: bool) -> None:
        append_train_log_row(row, log_path)
        logger.info(
            "Epoch %s train_loss=%.4f val_macro_f1=%.4f val_weighted_f1=%.4f val_top3=%.4f%s",
            epoch,
            row["train_loss"],
            row["val_macro_f1"],
            row["val_weighted_f1"],
            row["val_top3_acc"],
            " [best]" if is_best else "",
        )

    log_rows = trainer.train(epochs=epochs, max_batches=args.max_batches, on_epoch_end=on_epoch_end)

    plot_training_curves(log_path, experiment_dir / "training_curves.png")

    best_metrics = {
        "best_epoch": trainer.best_epoch,
        "monitor_metric": train_cfg.get("monitor_metric", "val_macro_f1"),
        "best_value": trainer.best_monitor_value,
    }
    save_json(best_metrics, experiment_dir / "best_metrics.json")
    save_json(
        {"epochs_run": len(log_rows), "final_row": log_rows[-1] if log_rows else {}},
        experiment_dir / "metrics_summary.json",
    )
    save_json(
        {
            "experiment_name": args.experiment_name,
            "experiment_dir": str(experiment_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "best_epoch": trainer.best_epoch,
            "monitor_metric": train_cfg.get("monitor_metric", "val_macro_f1"),
            "best_value": trainer.best_monitor_value,
        },
        checkpoint_dir / "checkpoint_meta.json",
    )
    (experiment_dir / "best_epoch.txt").write_text(str(trainer.best_epoch), encoding="utf-8")

    logger.info("Experiment directory: %s", experiment_dir)
    logger.info("Checkpoints saved to %s", checkpoint_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
