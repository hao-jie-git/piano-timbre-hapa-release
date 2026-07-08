"""Train ResNet18 for continuous piano-music recognition on 8_class audio."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


def _safe_num_workers(config_value: int) -> int:
    if sys.platform == "win32":
        return 0
    return max(0, config_value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train continuous-music ResNet18.")
    parser.add_argument("--config", type=str, default="configs/train_continuous_music.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from piano_timbre_hapa.data.continuous_music_dataset import ContinuousMusicDataset
    from piano_timbre_hapa.audio.canonical_mel import CanonicalMelConfig
    from piano_timbre_hapa.losses import build_loss, compute_class_weights_from_train_split
    from piano_timbre_hapa.models.model_factory import create_model
    from piano_timbre_hapa.safety.split_guard import assert_no_test_in_training
    from piano_timbre_hapa.training.early_stopping import EarlyStopping
    from piano_timbre_hapa.training.schedulers import build_scheduler
    from piano_timbre_hapa.training.trainer import Trainer
    from piano_timbre_hapa.training.train_loop import get_device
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

    import torch
    import torch.optim as optim
    from torch.utils.data import DataLoader

    logger = get_logger("train_continuous_music")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config = load_config(project_root / args.config)
    assert_no_test_in_training(config, "train")
    set_seed(config.get("project", {}).get("seed", 42))

    data_cfg = config.get("data", {})
    audio_cfg = config.get("audio", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    paths_cfg = config.get("paths", {})
    loss_cfg = config.get("loss", {})
    aug_cfg = config.get("augmentation", {})

    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))
    mel_cfg = CanonicalMelConfig.from_dict({**audio_cfg, "image_size": data_cfg.get("image_size", 224)})

    batch_size = args.batch_size or int(train_cfg.get("batch_size", 16))
    epochs = args.epochs or int(train_cfg.get("epochs", 40))
    num_workers = _safe_num_workers(int(train_cfg.get("num_workers", 0)))
    device = get_device(args.device or train_cfg.get("device", "auto"))
    num_classes = int(model_cfg.get("num_classes", 8))
    logger.info("Using device: %s", device)

    train_ds = ContinuousMusicDataset(
        split=data_cfg.get("train_split", "train"),
        cache_dir=cache_dir,
        augment=bool(aug_cfg.get("enabled", True)),
        chord_prob=float(aug_cfg.get("chord_prob", 0.35)),
        env_aug_prob=float(aug_cfg.get("env_aug_prob", 0.6)),
        mel_cfg=mel_cfg,
    )
    val_ds = ContinuousMusicDataset(
        split=data_cfg.get("val_split", "validation"),
        cache_dir=cache_dir,
        augment=False,
        mel_cfg=mel_cfg,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda"
    )
    label_names = train_ds.class_names

    class_weights = None
    if loss_cfg.get("use_class_weights", False):
        class_weights = compute_class_weights_from_train_split(
            hf_name="ccmusic-database/pianos",
            config_name="8_class",
            train_split="train",
            cache_dir=cache_dir,
            num_classes=num_classes,
        )

    model = create_model(
        model_name=model_cfg.get("name", "resnet18"),
        num_classes=num_classes,
        pretrained=bool(model_cfg.get("pretrained", True)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
        return_embedding=bool(model_cfg.get("return_embedding", False)),
    ).to(device)

    criterion = build_loss(loss_cfg, class_weights=class_weights).to(device)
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
    experiment_dir = create_experiment_dir(experiment_root, "continuous_music_resnet18")
    save_resolved_config(config, experiment_dir)
    log_path = experiment_dir / "train_log.csv"

    checkpoint_dir = resolve_path(project_root, paths_cfg.get("checkpoint_dir", "checkpoints/production/continuous_music_resnet18"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(config, checkpoint_dir)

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
            "Epoch %s train_loss=%.4f val_macro_f1=%.4f val_acc=%.4f%s",
            epoch,
            row["train_loss"],
            row["val_macro_f1"],
            row.get("val_acc", 0.0),
            " [best]" if is_best else "",
        )

    log_rows = trainer.train(epochs=epochs, max_batches=args.max_batches, on_epoch_end=on_epoch_end)
    plot_training_curves(log_path, experiment_dir / "training_curves.png")

    save_json(
        {
            "experiment_dir": str(experiment_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "best_epoch": trainer.best_epoch,
            "monitor_metric": train_cfg.get("monitor_metric", "val_macro_f1"),
            "best_value": trainer.best_monitor_value,
        },
        checkpoint_dir / "checkpoint_meta.json",
    )
    save_resolved_config(config, experiment_dir)
    # Also save resolved config next to checkpoints for inference loader.
    import shutil

    resolved_src = experiment_dir / "config_resolved.yaml"
    resolved_dst = checkpoint_dir / "config_resolved.yaml"
    if resolved_src.is_file():
        shutil.copy2(resolved_src, resolved_dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
