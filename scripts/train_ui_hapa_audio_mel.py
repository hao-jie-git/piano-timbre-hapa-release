"""Train a HAPA-full UI adapter on upload-style Mel tensors from 8_class audio."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import Audio
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


def main() -> int:
    project_root = find_project_root()
    sys.path.insert(0, str(project_root / "src"))

    from piano_timbre_hapa.audio.audio_to_mel import mel_to_model_tensor, waveform_to_log_mel
    from piano_timbre_hapa.data.download import load_dataset_split
    from piano_timbre_hapa.data.harmonic_transforms import build_harmonic_input
    from piano_timbre_hapa.data.metadata import EXPECTED_CLASS_NAMES
    from piano_timbre_hapa.features.feature_io import decode_hf_audio
    from piano_timbre_hapa.models.hapa_full import HAPAFullModel
    from piano_timbre_hapa.training.train_loop import get_device, save_checkpoint
    from piano_timbre_hapa.utils.seed import set_seed

    set_seed(42)
    device = get_device("cuda")
    output_dir = project_root / "outputs" / "experiments" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_ui_hapa_audio_mel"
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "data": {
            "dataset_name": "ccmusic-database/pianos",
            "dataset_config": "8_class",
            "sample_rate": 22050,
            "n_mels": 128,
            "n_fft": 2048,
            "hop_length": 256,
            "image_size": 224,
            "num_classes": 8,
        },
        "harmonic_input": {
            "enabled": True,
            "mode": "soft_attention",
            "sample_rate": 22050,
            "n_mels": 224,
            "n_frames": 224,
            "fmin": 20.0,
            "fmax": 8000.0,
            "max_harmonics": 4,
            "bandwidth_bins": 1.5,
            "decay": 0.85,
            "normalize_mask": True,
            "strength": 0.0,
        },
        "model": {
            "backbone_name": "resnet18",
            "num_piano_classes": 8,
            "num_zones": 3,
            "embedding_dim": 512,
            "grl_lambda": 1.0,
            "input_mode": "mel_harmonic",
            "use_zone_adversary": True,
        },
        "training": {
            "device": "cuda",
            "batch_size": 16,
            "epochs": 10,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
        },
        "labels": list(EXPECTED_CLASS_NAMES),
    }
    (output_dir / "config_resolved.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    harmonic_cfg = config["harmonic_input"]

    def build_split(split: str) -> TensorDataset:
        ds = load_dataset_split(
            "ccmusic-database/pianos",
            "8_class",
            split,
            project_root / "data" / "raw" / "hf_datasets_cache",
        ).cast_column("audio", Audio(decode=False))
        inputs: list[torch.Tensor] = []
        labels: list[int] = []
        for row in tqdm(ds, desc=f"build {split}", leave=False):
            y, sr = decode_hf_audio(row["audio"], target_sr=int(config["data"]["sample_rate"]))
            log_mel = waveform_to_log_mel(
                y,
                sr=sr,
                n_mels=int(config["data"]["n_mels"]),
                n_fft=int(config["data"]["n_fft"]),
                hop_length=int(config["data"]["hop_length"]),
            )
            mel = mel_to_model_tensor(log_mel, image_size=int(config["data"]["image_size"]))
            harmonic, _mask = build_harmonic_input(mel, int(row.get("pitch", 39)), harmonic_cfg)
            inputs.append(harmonic.to(dtype=torch.float32))
            labels.append(int(row["label"]))
        return TensorDataset(torch.stack(inputs), torch.tensor(labels, dtype=torch.long))

    train_set = build_split("train")
    val_set = build_split("validation")
    train_loader = DataLoader(train_set, batch_size=int(config["training"]["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_set, batch_size=int(config["training"]["batch_size"]), shuffle=False)

    model = HAPAFullModel(pretrained=True, **config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    loss_fn = nn.CrossEntropyLoss()
    best_macro_f1 = -1.0
    log_rows: list[dict] = []

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()
        train_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"train {epoch}", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)["logits"]
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * labels.size(0)

        model.eval()
        val_logits = []
        val_targets = []
        with torch.no_grad():
            for images, labels in val_loader:
                logits = model(images.to(device))["logits"].cpu()
                val_logits.append(logits.numpy())
                val_targets.append(labels.numpy())
        y_true = np.concatenate(val_targets)
        y_pred = np.concatenate(val_logits).argmax(axis=1)
        val_acc = float(accuracy_score(y_true, y_pred))
        val_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        row = {
            "epoch": epoch,
            "train_loss": train_loss / len(train_set),
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
        }
        print(row)
        log_rows.append(row)
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            save_checkpoint(output_dir / "best_model.pth", model, optimizer, epoch, row, config)

    save_checkpoint(output_dir / "last_model.pth", model, optimizer, int(config["training"]["epochs"]), log_rows[-1], config)
    with (output_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
    (output_dir / "val_metrics.json").write_text(
        json.dumps({"val_macro_f1": best_macro_f1}, indent=2),
        encoding="utf-8",
    )
    print(f"Training finished. Experiment dir: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
