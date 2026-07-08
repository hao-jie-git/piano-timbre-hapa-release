"""Canonical audio→Mel pipeline shared by continuous-music train and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import librosa
import matplotlib
import numpy as np
import torch
from PIL import Image

from piano_timbre_hapa.data.transforms import build_transform, ensure_three_channels

# Single source of truth for continuous-music recognition.
CANONICAL_MEL_CFG: dict[str, Any] = {
    "sample_rate": 44100,
    "n_fft": 2048,
    "hop_length": 256,
    "n_mels": 128,
    "fmin": 20.0,
    "fmax": 16000.0,
    "window_seconds": 0.5,
    "note_window_seconds": 0.5,
    "image_size": 224,
    "colormap": "viridis",
}


@dataclass(frozen=True)
class CanonicalMelConfig:
    sample_rate: int = 44100
    n_fft: int = 2048
    hop_length: int = 256
    n_mels: int = 128
    fmin: float = 20.0
    fmax: float = 16000.0
    window_seconds: float = 0.5
    note_window_seconds: float = 0.5
    image_size: int = 224
    colormap: str = "viridis"

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None = None) -> CanonicalMelConfig:
        merged = {**CANONICAL_MEL_CFG, **(cfg or {})}
        return cls(
            sample_rate=int(merged["sample_rate"]),
            n_fft=int(merged["n_fft"]),
            hop_length=int(merged["hop_length"]),
            n_mels=int(merged["n_mels"]),
            fmin=float(merged["fmin"]),
            fmax=float(merged["fmax"]),
            window_seconds=float(merged.get("window_seconds", merged.get("note_window_seconds", 0.5))),
            note_window_seconds=float(merged.get("note_window_seconds", 0.5)),
            image_size=int(merged["image_size"]),
            colormap=str(merged.get("colormap", "viridis")),
        )


def load_mono_resampled(y: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Return peak-normalized mono float32 at target_sr."""
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    peak = float(np.abs(y).max())
    if peak > 1e-8:
        y = y * (0.9 / peak)
    return y


def waveform_to_canonical_log_mel(y: np.ndarray, sr: int, cfg: CanonicalMelConfig | None = None) -> np.ndarray:
    """Compute log-power Mel spectrogram (n_mels × time)."""
    c = cfg or CanonicalMelConfig()
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=c.n_fft,
        hop_length=c.hop_length,
        n_mels=c.n_mels,
        fmin=c.fmin,
        fmax=c.fmax,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def log_mel_to_pil_image(log_mel: np.ndarray, colormap: str = "viridis") -> Image.Image:
    """Map log-Mel to RGB PIL using matplotlib colormap (matches eval-style images)."""
    mel_min = float(log_mel.min())
    mel_max = float(log_mel.max())
    if mel_max - mel_min < 1e-8:
        norm = np.zeros_like(log_mel)
    else:
        norm = (log_mel - mel_min) / (mel_max - mel_min)
    cmap = matplotlib.colormaps[colormap]
    rgb = cmap(norm)[..., :3]
    image = (rgb * 255.0).astype(np.uint8)
    return Image.fromarray(image).convert("RGB")


def audio_to_model_tensor(
    y: np.ndarray,
    sr: int,
    cfg: CanonicalMelConfig | None = None,
    transform_name: str = "eval",
) -> torch.Tensor:
    """Full pipeline: waveform → CHW float tensor ready for ResNet."""
    c = cfg or CanonicalMelConfig()
    y = load_mono_resampled(y, sr, c.sample_rate)
    log_mel = waveform_to_canonical_log_mel(y, c.sample_rate, c)
    pil = log_mel_to_pil_image(log_mel, colormap=c.colormap)
    transform = build_transform(transform_name, image_size=c.image_size)
    return ensure_three_channels(transform(pil)).to(dtype=torch.float32)


def extract_center_window(y: np.ndarray, sr: int, window_seconds: float) -> np.ndarray:
    """Extract a fixed-length window from the center (or pad if shorter)."""
    win = int(window_seconds * sr)
    if len(y) <= win:
        out = np.zeros(win, dtype=np.float32)
        out[: len(y)] = y
        return out
    start = (len(y) - win) // 2
    return y[start : start + win].copy()
