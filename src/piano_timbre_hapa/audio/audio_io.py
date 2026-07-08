"""Audio file loading utilities."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np


def load_audio(path: Path, sample_rate: int) -> tuple[np.ndarray, int]:
    """Load audio as mono float32 waveform resampled to sample_rate."""
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    y, sr = librosa.load(path, sr=sample_rate, mono=True)
    y = np.asarray(y, dtype=np.float32)
    return normalize_waveform(y), sr


def normalize_waveform(y: np.ndarray, peak: float = 0.99) -> np.ndarray:
    """Peak-normalize waveform to avoid clipping."""
    max_val = float(np.max(np.abs(y))) if y.size else 0.0
    if max_val <= 1e-8:
        return y
    return y * (peak / max_val)
