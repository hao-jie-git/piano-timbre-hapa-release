"""HAPA-full inference adapter for uploaded audio."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch

from apps.api.services.model_registry import ModelEntry
from piano_timbre_hapa.audio.audio_to_mel import (
    DATASET_MEL_HOP_LENGTH,
    DATASET_MEL_N_FFT,
    DATASET_MEL_N_MELS,
    EVAL_KEY_EST_SECONDS,
    EVAL_MAX_SECONDS,
    onset_energy_slice,
    slice_audio,
    waveform_to_eval_mel_image,
)
from piano_timbre_hapa.data.harmonic_transforms import _mel_tensor_from_pil, build_harmonic_input
from piano_timbre_hapa.data.metadata import EXPECTED_CLASS_NAMES
from piano_timbre_hapa.models.hapa_full import HAPAFullModel
from piano_timbre_hapa.training.train_loop import get_device, load_checkpoint
from piano_timbre_hapa.utils.config import load_config


def _estimate_key_index(y: np.ndarray, sr: int) -> int:
    """Estimate MIDI-like piano key index from pyin median f0."""
    try:
        f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("A0"), fmax=librosa.note_to_hz("C8"), sr=sr)
        valid = f0[~np.isnan(f0)]
        if valid.size:
            midi = int(round(float(librosa.hz_to_midi(np.median(valid)))))
            return int(np.clip(midi - 21, 0, 87))
    except Exception:
        pass
    return 39


@lru_cache(maxsize=2)
def _load_hapa_model(checkpoint_path: str, config_path: str, device_name: str):
    config = load_config(Path(config_path))
    model_cfg = config.get("model", {})
    device = get_device(device_name)
    model = HAPAFullModel(
        backbone_name=str(model_cfg.get("backbone_name", "resnet18")),
        num_piano_classes=int(model_cfg.get("num_piano_classes", 8)),
        num_zones=int(model_cfg.get("num_zones", 3)),
        embedding_dim=int(model_cfg.get("embedding_dim", 512)),
        pretrained=False,
        grl_lambda=float(model_cfg.get("grl_lambda", 1.0)),
        input_mode=str(model_cfg.get("input_mode", "mel_harmonic")),
        use_zone_adversary=bool(model_cfg.get("use_zone_adversary", True)),
    ).to(device)
    load_checkpoint(Path(checkpoint_path), model, device=device)
    model.eval()
    return model, config, device


class HapaUploadPredictor:
    def __init__(self, model_entry: ModelEntry) -> None:
        self.model_entry = model_entry
        self.label_names = list(EXPECTED_CLASS_NAMES)

    def predict_audio(
        self,
        audio_path: Path,
        *,
        sample_rate: int,
        window_seconds: float,
        hop_seconds: float,
        device: str,
        segmentation_mode: str = "fixed",
    ) -> tuple[dict, list[dict]]:
        model, config, torch_device = _load_hapa_model(
            str(self.model_entry.checkpoint_path),
            str(self.model_entry.config_path),
            device,
        )
        y, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
        if len(y) > int(EVAL_MAX_SECONDS * sr):
            y = y[: int(EVAL_MAX_SECONDS * sr)]
        if segmentation_mode == "onset_energy":
            chunks, meta = onset_energy_slice(y, sr, note_window_seconds=window_seconds)
        else:
            chunks = slice_audio(y, sr, window_seconds=window_seconds, hop_seconds=hop_seconds)
            meta = [
                {"slice_index": i, "start_sample": i * int(hop_seconds * sr), "num_samples": len(c)}
                for i, c in enumerate(chunks)
            ]
        harmonic_cfg = dict(config.get("harmonic_input", {}))
        harmonic_cfg.setdefault("n_mels", 224)
        harmonic_cfg.setdefault("n_frames", 224)
        # Match the ccmusic dataset Mel-image rendering the HAPA checkpoint trained on.
        n_fft = DATASET_MEL_N_FFT
        hop_length = DATASET_MEL_HOP_LENGTH
        n_mels = DATASET_MEL_N_MELS
        key_index = _estimate_key_index(y[: int(EVAL_KEY_EST_SECONDS * sr)], sr)

        tensors = []
        for chunk in chunks:
            # HAPA harmonic input is built from a grayscale [0,1] Mel (matching training's
            # _mel_tensor_from_pil), NOT the ImageNet-normalized image the CNN models use.
            pil_mel = waveform_to_eval_mel_image(chunk, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
            raw_mel = _mel_tensor_from_pil(pil_mel, int(self.model_entry.input_size))
            harmonic_input, _mask = build_harmonic_input(raw_mel, key_index, harmonic_cfg)
            tensors.append(harmonic_input.to(dtype=torch.float32))

        all_probs = []
        all_preds = []
        with torch.no_grad():
            for start in range(0, len(tensors), 16):
                batch = torch.stack(tensors[start : start + 16]).to(torch_device)
                logits = model(batch)["logits"]
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)
                all_preds.extend(np.argmax(probs, axis=1).tolist())
        probabilities = np.concatenate(all_probs, axis=0)
        return {
            "probabilities": probabilities,
            "predictions": np.asarray(all_preds, dtype=np.int64),
            "label_names": self.label_names,
        }, meta
