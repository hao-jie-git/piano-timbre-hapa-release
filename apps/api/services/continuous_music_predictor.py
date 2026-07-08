"""Continuous-music inference: canonical Mel + onset slicing + vote."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch

from apps.api.services.model_registry import ModelEntry
from piano_timbre_hapa.audio.audio_to_mel import onset_energy_slice
from piano_timbre_hapa.audio.canonical_mel import CanonicalMelConfig, audio_to_model_tensor, load_mono_resampled
from piano_timbre_hapa.data.metadata import EXPECTED_CLASS_NAMES
from piano_timbre_hapa.models.model_factory import create_model
from piano_timbre_hapa.training.train_loop import get_device, load_checkpoint
from piano_timbre_hapa.utils.config import load_config


@lru_cache(maxsize=2)
def _load_model(checkpoint_path: str, config_path: str, device_name: str):
    config = load_config(Path(config_path))
    model_cfg = config.get("model", {})
    audio_cfg = config.get("audio", {})
    mel_cfg = CanonicalMelConfig.from_dict({**audio_cfg, **config.get("data", {})})
    device = get_device(device_name)
    model = create_model(
        model_name=str(model_cfg.get("name", "resnet18")),
        num_classes=int(model_cfg.get("num_classes", 8)),
        pretrained=False,
        freeze_backbone=False,
        return_embedding=False,
    ).to(device)
    load_checkpoint(Path(checkpoint_path), model, device=device)
    model.eval()
    return model, mel_cfg, device


class ContinuousMusicPredictor:
    """Predict piano class from continuous audio using note-level slicing."""

    def __init__(self, model_entry: ModelEntry) -> None:
        self.model_entry = model_entry
        self.label_names = list(EXPECTED_CLASS_NAMES)

    def predict_audio(
        self,
        audio_path: Path,
        *,
        sample_rate: int | None = None,
        device: str = "auto",
        min_confidence: float = 0.35,
        max_slices: int = 40,
        sliding_overlap: float = 0.5,
    ) -> tuple[dict, list[dict]]:
        model, mel_cfg, torch_device = _load_model(
            str(self.model_entry.checkpoint_path),
            str(self.model_entry.config_path),
            device,
        )
        target_sr = sample_rate or mel_cfg.sample_rate
        y, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        y = load_mono_resampled(y, sr, mel_cfg.sample_rate)

        chunks, meta = onset_energy_slice(
            y,
            mel_cfg.sample_rate,
            note_window_seconds=mel_cfg.note_window_seconds,
            max_slices=max_slices,
        )
        # Also add fixed sliding windows for robustness on legato/passages.
        # Denser sliding (higher overlap) => finer temporal coverage.
        sliding_overlap = min(max(sliding_overlap, 0.0), 0.9)
        win = int(mel_cfg.note_window_seconds * mel_cfg.sample_rate)
        hop = max(int(win * (1.0 - sliding_overlap)), 1)
        if len(y) > win:
            for start in range(0, len(y) - win, hop):
                seg = y[start : start + win]
                chunks.append(seg)
                meta.append({"slice_index": len(meta), "start_sample": start, "num_samples": win})
        # Cap total slices
        if len(chunks) > max_slices:
            chunks = chunks[:max_slices]
            meta = meta[:max_slices]

        all_probs: list[np.ndarray] = []
        all_preds: list[int] = []
        with torch.no_grad():
            for start in range(0, len(chunks), 16):
                batch_tensors = []
                for chunk in chunks[start : start + 16]:
                    batch_tensors.append(
                        audio_to_model_tensor(chunk, mel_cfg.sample_rate, cfg=mel_cfg, transform_name="eval")
                    )
                batch = torch.stack(batch_tensors).to(torch_device)
                logits = model(batch)["logits"]
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)
                all_preds.extend(np.argmax(probs, axis=1).tolist())

        probabilities = np.concatenate(all_probs, axis=0)
        confidences = probabilities.max(axis=1)
        mask = confidences >= min_confidence
        if not mask.any():
            mask = np.ones(len(confidences), dtype=bool)

        filtered = probabilities[mask]
        conf = confidences[mask]
        weights = conf / max(conf.sum(), 1e-12)
        agg = (filtered * weights[:, None]).sum(axis=0)

        return {
            "probabilities": probabilities,
            "predictions": np.asarray(all_preds, dtype=np.int64),
            "aggregated": agg,
            "label_names": self.label_names,
        }, meta
