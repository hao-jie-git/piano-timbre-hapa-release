"""Slice-level CNN predictor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from piano_timbre_hapa.models.model_factory import create_model


class PianoSlicePredictor:
    """Load checkpoint and predict class probabilities for Mel batches."""

    def __init__(
        self,
        checkpoint_path: Path,
        config: dict[str, Any],
        device: str | None = None,
        temperature: float | None = None,
    ) -> None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. Run training first (scripts/train_cnn.py)."
            )

        self.config = config
        self.device = self._resolve_device(device or config.get("training", {}).get("device", "cpu"))
        model_cfg = config.get("model", {})
        self.label_names: list[str] = self._load_label_names(config)

        self.model = create_model(
            model_name=model_cfg.get("name", "squeezenet1_1"),
            num_classes=int(model_cfg.get("num_classes", 8)),
            pretrained=False,
            freeze_backbone=False,
            return_embedding=bool(model_cfg.get("return_embedding", False)),
        ).to(self.device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.temperature = temperature

    @staticmethod
    def _resolve_device(device_name: str) -> torch.device:
        if device_name == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_name)

    @staticmethod
    def _load_label_names(config: dict[str, Any]) -> list[str]:
        from piano_timbre_hapa.data.metadata import EXPECTED_CLASS_NAMES

        names = config.get("data", {}).get("class_names")
        if names:
            return list(names)
        return list(EXPECTED_CLASS_NAMES)

    @torch.no_grad()
    def predict_mel_batch(self, mel_images: torch.Tensor) -> dict[str, Any]:
        """Predict probabilities for a batch of Mel tensors (N, C, H, W)."""
        mel_images = mel_images.to(self.device)
        outputs = self.model(mel_images)
        logits = outputs["logits"]
        if self.temperature is not None and self.temperature > 0:
            logits = logits / self.temperature
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        return {
            "probabilities": probs,
            "predictions": preds,
            "logits": logits.cpu().numpy(),
        }

    def predict_slices(self, slice_tensors: list[torch.Tensor], batch_size: int = 16) -> dict[str, Any]:
        """Predict each slice tensor and return stacked probabilities."""
        if not slice_tensors:
            raise ValueError("No audio slices to predict.")

        all_probs: list[np.ndarray] = []
        all_preds: list[int] = []

        for start in range(0, len(slice_tensors), batch_size):
            batch = torch.stack(slice_tensors[start : start + batch_size])
            result = self.predict_mel_batch(batch)
            all_probs.append(result["probabilities"])
            all_preds.extend(result["predictions"].tolist())

        probabilities = np.concatenate(all_probs, axis=0)
        predictions = np.array(all_preds, dtype=np.int64)
        return {
            "probabilities": probabilities,
            "predictions": predictions,
            "label_names": self.label_names,
        }
