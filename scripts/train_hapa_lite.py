"""Train HAPA-lite with piano + zone adversarial losses."""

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
    import sys
    if sys.platform == "win32":
        return 0
    return max(0, config_value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train HAPA-lite model.")
    parser.add_argument("--config", type=str, default="configs/hapa_lite.yaml")
    parser.add_argument("--experiment-name", type=str, default="hapa_lite")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import numpy as np
    import torch
    import torch.nn as nn
    from tqdm import tqdm

    from piano_timbre_hapa.data.dataloaders import build_dataloader
    from piano_timbre_hapa.data.piano_mel_dataset import PianoMelDataset
    from piano_timbre_hapa.evaluation.metrics import compute_classification_metrics
    from piano_timbre_hapa.losses import build_loss
    from piano_timbre_hapa.models.hapa_lite import HAPALiteModel
    from piano_timbre_hapa.training.early_stopping import EarlyStopping
    from piano_timbre_hapa.training.train_loop import get_device, save_checkpoint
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

    logger = get_logger("train_hapa_lite")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config = load_config(project_root / args.config)
    assert_no_test_in_training(config, "train")
    set_seed(config.get("project", {}).get("seed", 42))

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    loss_cfg = config.get("loss", {})

    train_split = data_cfg.get("train_split", "train")
    val_split = data_cfg.get("val_split", "validation")
    if train_split == "test" or val_split == "test":
        logger.error("Refusing to train with test split.")
        return 1

    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))
    dataset_config = data_cfg.get("dataset_config", "eval")
    batch_size = int(train_cfg.get("batch_size", 16))
    epochs = args.max_epochs or int(train_cfg.get("epochs", 20))
    device = get_device(args.device or train_cfg.get("device", "auto"))
    lambda_adv = float(loss_cfg.get("lambda_adv", 0.2))
    lambda_warmup = str(loss_cfg.get("lambda_warmup", "none"))

    exp_dir = create_experiment_dir(
        resolve_path(project_root, config.get("paths", {}).get("output_dir", "outputs")),
        f"{args.experiment_name}",
    )
    save_resolved_config(config, exp_dir)

    pitch_zone = config.get("pitch_zone")
    _nw = _safe_num_workers(int(train_cfg.get("num_workers", 0)))
    train_loader = build_dataloader(
        config_name=dataset_config,
        split=train_split,
        batch_size=batch_size,
        num_workers=_nw,
        shuffle=True,
        transform_name="train",
        cache_dir=cache_dir,
        image_size=int(data_cfg.get("image_size", 224)),
        pitch_zone=pitch_zone,
    )
    val_loader = build_dataloader(
        config_name=dataset_config,
        split=val_split,
        batch_size=batch_size,
        num_workers=_nw,
        shuffle=False,
        transform_name="eval",
        cache_dir=cache_dir,
        image_size=int(data_cfg.get("image_size", 224)),
        pitch_zone=pitch_zone,
    )

    label_names = PianoMelDataset(
        data_cfg.get("dataset_name", "ccmusic-database/pianos"),
        dataset_config,
        train_split,
        cache_dir,
        pitch_zone=pitch_zone,
    ).class_names

    model = HAPALiteModel(
        backbone_name=str(model_cfg.get("backbone_name", "resnet18")),
        num_piano_classes=int(model_cfg.get("num_piano_classes", 8)),
        num_zones=int(model_cfg.get("num_zones", 3)),
        embedding_dim=int(model_cfg.get("embedding_dim", 512)),
        pretrained=bool(model_cfg.get("pretrained", True)),
        grl_lambda=float(model_cfg.get("grl_lambda", 1.0)),
    ).to(device)

    piano_loss_fn = build_loss({**loss_cfg, "name": loss_cfg.get("piano_loss", "focal")})
    zone_loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    early_stopping = EarlyStopping(patience=int(train_cfg.get("early_stopping_patience", 5)))
    best_macro_f1 = float("-inf")
    log_path = exp_dir / "train_log.csv"
    if log_path.exists():
        log_path.unlink()

    for epoch in range(1, epochs + 1):
        model.train()
        if lambda_warmup.startswith("linear_") and lambda_warmup.endswith("epoch"):
            warmup_epochs = max(1, int(lambda_warmup.removeprefix("linear_").removesuffix("epoch")))
            effective_lambda_adv = lambda_adv * min(1.0, epoch / warmup_epochs)
        else:
            effective_lambda_adv = lambda_adv
        train_loss_total = train_loss_piano = train_loss_zone = 0.0
        train_piano_correct = train_zone_correct = train_total = 0

        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"train {epoch}", leave=False)):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            zones = batch["zone_label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(images)
            loss_piano = piano_loss_fn(out["logits"], labels)
            loss_zone = zone_loss_fn(out["zone_logits"], zones)
            loss_total = loss_piano + effective_lambda_adv * loss_zone
            loss_total.backward()
            optimizer.step()

            bs = labels.size(0)
            train_loss_total += float(loss_total) * bs
            train_loss_piano += float(loss_piano) * bs
            train_loss_zone += float(loss_zone) * bs
            train_piano_correct += int((out["logits"].argmax(1) == labels).sum())
            train_zone_correct += int((out["zone_logits"].argmax(1) == zones).sum())
            train_total += bs
            if args.max_train_batches and batch_idx + 1 >= args.max_train_batches:
                break

        model.eval()
        val_logits: list[np.ndarray] = []
        val_targets: list[np.ndarray] = []
        val_zone_logits: list[np.ndarray] = []
        val_zones: list[np.ndarray] = []
        val_loss_total = val_loss_piano = val_loss_zone = 0.0
        val_total = 0
        zone_adv_correct = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc=f"val {epoch}", leave=False)):
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                zones = batch["zone_label"].to(device)
                out = model(images)
                loss_piano = piano_loss_fn(out["logits"], labels)
                loss_zone = zone_loss_fn(out["zone_logits"], zones)
                loss_total = loss_piano + effective_lambda_adv * loss_zone

                bs = labels.size(0)
                val_loss_total += float(loss_total) * bs
                val_loss_piano += float(loss_piano) * bs
                val_loss_zone += float(loss_zone) * bs
                val_total += bs
                zone_adv_correct += int((out["zone_logits"].argmax(1) == zones).sum())

                val_logits.append(out["logits"].cpu().numpy())
                val_targets.append(labels.cpu().numpy())
                val_zone_logits.append(out["zone_logits"].cpu().numpy())
                val_zones.append(zones.cpu().numpy())
                if args.max_val_batches and batch_idx + 1 >= args.max_val_batches:
                    break

        val_logits_np = np.concatenate(val_logits, axis=0)
        val_targets_np = np.concatenate(val_targets, axis=0)
        piano_metrics = compute_classification_metrics(val_logits_np, val_targets_np, label_names)

        row = {
            "epoch": epoch,
            "train_loss_total": train_loss_total / max(train_total, 1),
            "train_loss_piano": train_loss_piano / max(train_total, 1),
            "train_loss_zone": train_loss_zone / max(train_total, 1),
            "train_piano_acc": train_piano_correct / max(train_total, 1),
            "train_zone_adv_acc": train_zone_correct / max(train_total, 1),
            "val_loss_total": val_loss_total / max(val_total, 1),
            "val_loss_piano": val_loss_piano / max(val_total, 1),
            "val_loss_zone": val_loss_zone / max(val_total, 1),
            "val_piano_acc": piano_metrics["accuracy"],
            "val_piano_macro_f1": piano_metrics["macro_f1"],
            "val_zone_adv_acc": zone_adv_correct / max(val_total, 1),
            "lambda_adv": effective_lambda_adv,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        append_train_log_row(row, log_path)
        logger.info(
            "epoch %d val_macro_f1=%.4f val_zone_adv_acc=%.4f",
            epoch,
            row["val_piano_macro_f1"],
            row["val_zone_adv_acc"],
        )

        if row["val_piano_macro_f1"] >= best_macro_f1:
            best_macro_f1 = row["val_piano_macro_f1"]
            save_checkpoint(
                exp_dir / "best_model.pth",
                model,
                optimizer,
                epoch,
                row,
                config,
                label_names=label_names,
            )

        early_stopping.step(row["val_piano_macro_f1"])
        if early_stopping.should_stop:
            break

    save_json(
        {"best_val_macro_f1": best_macro_f1, "experiment_dir": str(exp_dir)},
        exp_dir / "metrics_validation.json",
    )
    if log_path.is_file():
        plot_training_curves(log_path, exp_dir / "training_curves.png")
    logger.info("Training finished. Experiment dir: %s", exp_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
