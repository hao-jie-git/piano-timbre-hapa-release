"""HAPA dedup top-5 ensemble inference adapter for uploaded audio."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch

from apps.api.services.hapa_predictor import _estimate_key_index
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
from piano_timbre_hapa.data.harmonic_transforms import _mel_tensor_from_pil
from piano_timbre_hapa.data.metadata import EXPECTED_CLASS_NAMES
from piano_timbre_hapa.models.hapa_ensemble_vote import HAPAEnsembleTop5Model
from piano_timbre_hapa.training.train_loop import get_device
from piano_timbre_hapa.utils.config import load_config
from piano_timbre_hapa.utils.paths import find_project_root


@lru_cache(maxsize=1)
def _load_ensemble_model(manifest_path: str, device_name: str) -> tuple[HAPAEnsembleTop5Model, torch.device]:
    device = get_device(device_name)
    model = HAPAEnsembleTop5Model.from_manifest(
        manifest_path=manifest_path,
        project_root=find_project_root(),
        device=device,
    )
    model.eval()
    return model, device


class HapaEnsembleUploadPredictor:
    def __init__(self, model_entry: ModelEntry) -> None:
        self.model_entry = model_entry
        self.label_names = list(EXPECTED_CLASS_NAMES)
        manifest_cfg = load_config(model_entry.config_path)
        data_cfg = manifest_cfg.get("data") or {}
        # Match the ccmusic dataset Mel-image rendering the HAPA members trained on.
        self.sample_rate = int(data_cfg.get("sample_rate", 22050))
        self.n_mels = DATASET_MEL_N_MELS
        self.n_fft = DATASET_MEL_N_FFT
        self.hop_length = DATASET_MEL_HOP_LENGTH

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
        model, torch_device = _load_ensemble_model(str(self.model_entry.config_path), device)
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
        key_index = _estimate_key_index(y[: int(EVAL_KEY_EST_SECONDS * sr)], sr)

        raw_tensors: list[torch.Tensor] = []
        for index, chunk in enumerate(chunks):
            # The ensemble rebuilds each member's harmonic input from channel 0, which must
            # be the grayscale [0,1] Mel used in training (not an ImageNet-normalized image).
            pil_mel = waveform_to_eval_mel_image(
                chunk, sr=sr, n_fft=self.n_fft, hop_length=self.hop_length, n_mels=self.n_mels
            )
            raw_mel = _mel_tensor_from_pil(pil_mel, int(self.model_entry.input_size))
            raw_tensors.append(raw_mel.to(dtype=torch.float32))
            if meta[index]["slice_index"] != index:
                meta[index]["slice_index"] = index

        all_probs: list[np.ndarray] = []
        all_preds: list[int] = []
        with torch.no_grad():
            for start in range(0, len(raw_tensors), 8):
                batch_mel = torch.stack(raw_tensors[start : start + 8]).to(torch_device)
                batch_size = batch_mel.shape[0]
                key_tensor = torch.full((batch_size,), key_index, dtype=torch.long, device=torch_device)
                vote_logits = model(batch_mel, key_index=key_tensor)["logits"]
                probs = torch.softmax(vote_logits, dim=1).cpu().numpy()
                all_probs.append(probs)
                all_preds.extend(np.argmax(probs, axis=1).tolist())

        probabilities = np.concatenate(all_probs, axis=0)
        return {
            "probabilities": probabilities,
            "predictions": np.asarray(all_preds, dtype=np.int64),
            "label_names": self.label_names,
        }, meta
